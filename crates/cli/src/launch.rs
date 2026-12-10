//! `bawley launch <tool>` — connect local coding agents (`claude`, `codex`,
//! `hull`, `opencode`) to a local Bawley server (matching `ollama launch`).
//!
//! Responsibilities:
//! - Resolve the target model (explicit `--model`, or first installed alias).
//! - Reuse an already-running local `bawley serve` on `127.0.0.1:<port>`, or
//!   start one with a coding-agent-ready context (`16384` + `q8_0` KV cache by
//!   default) and stop it cleanly when the tool exits.
//! - Write non-destructive provider configs (`--config`, and provider entry
//!   for Hull / OpenCode) without clobbering existing user settings.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, Stdio};
use std::time::{Duration, Instant};

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_store::aliases;
use bawley_store::layout::StoreLayout;

pub const DEFAULT_LAUNCH_CONTEXT: u64 = 32768;
pub const DEFAULT_LAUNCH_KV_PRECISION: &str = "q8_0";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaunchTool {
    Claude,
    Codex,
    Hull,
    OpenCode,
}

impl LaunchTool {
    pub const ALL: &'static [LaunchTool] = &[
        LaunchTool::Claude,
        LaunchTool::Codex,
        LaunchTool::Hull,
        LaunchTool::OpenCode,
    ];

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claudecode" => Ok(Self::Claude),
            "codex" | "codex-cli" => Ok(Self::Codex),
            "hull" | "hull-code" | "hullcode" => Ok(Self::Hull),
            "opencode" | "open-code" => Ok(Self::OpenCode),
            other => Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unknown launch tool {other:?}"),
            )
            .with_action(
                "Supported tools: claude, codex, hull, opencode. Run `bawley launch` to list them.",
            )),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Hull => "hull",
            Self::OpenCode => "opencode",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Claude => "Claude Code",
            Self::Codex => "Codex CLI",
            Self::Hull => "Hull Code",
            Self::OpenCode => "OpenCode",
        }
    }

    pub fn binary(self) -> &'static str {
        self.id()
    }

    pub fn api_surface(self) -> &'static str {
        match self {
            Self::Claude => "Anthropic (/v1/messages)",
            Self::Codex => "OpenAI Responses (/v1/responses)",
            Self::Hull => "OpenAI-compatible (/v1/chat/completions)",
            Self::OpenCode => "OpenAI-compatible (/v1/chat/completions)",
        }
    }

    pub fn config_path(self, home: &Path) -> PathBuf {
        match self {
            Self::Claude => home.join(".claude").join("settings.json"),
            Self::Codex => home.join(".codex").join("config.toml"),
            Self::Hull => home.join(".config").join("hull").join("hull.jsonc"),
            Self::OpenCode => home.join(".config").join("opencode").join("opencode.json"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LaunchOptions<'a> {
    pub tool: Option<&'a str>,
    pub model: Option<&'a str>,
    pub config_only: bool,
    pub port: u16,
    pub context: u64,
    pub kv_precision: &'a str,
    pub memory_budget: Option<&'a str>,
    pub passthrough: &'a [String],
    pub json: bool,
    pub data_dir: Option<&'a Path>,
}

pub fn run_launch(opts: LaunchOptions<'_>) -> Result<ExitCode> {
    let Some(tool_raw) = opts.tool else {
        return list_tools(opts.json);
    };
    let tool = LaunchTool::parse(tool_raw)?;
    let layout = resolve_layout(opts.data_dir)?;
    let home = resolve_home()?;

    let installed = list_installed_model_names(&layout);
    let model = match opts.model {
        Some(m) if !m.trim().is_empty() => m.trim().to_string(),
        _ => installed.first().cloned().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                "no installed models found in the local store",
            )
            .with_action(
                "Pull a model first, e.g. `bawley pull qwen3.5:2b`, or pass `--model <alias>`.",
            )
        })?,
    };

    let base_url = format!("http://127.0.0.1:{}", opts.port);
    let api_base_url = format!("{base_url}/v1");

    // Reuse existing API token if the user already has a running authenticated server.
    let server_already_running = check_healthz(opts.port);
    let api_token = if server_already_running {
        read_api_token(&layout).unwrap_or_else(|| "bawley".to_string())
    } else {
        "bawley".to_string()
    };

    let mut provider_models = installed;
    if !provider_models.iter().any(|m| m == &model) {
        provider_models.insert(0, model.clone());
    }

    if opts.config_only {
        let path = write_tool_config(
            tool,
            &home,
            &base_url,
            &api_base_url,
            &api_token,
            &model,
            &provider_models,
        )?;
        if opts.json {
            let v = serde_json::json!({
                "tool": tool.id(),
                "display_name": tool.display_name(),
                "model": model,
                "base_url": base_url,
                "api_surface": tool.api_surface(),
                "config_path": path.display().to_string(),
                "configured": true,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string())
            );
        } else {
            println!("Configured {} for Bawley:", tool.display_name());
            println!("  config:   {}", path.display());
            println!("  endpoint: {base_url}");
            println!("  model:    {model}");
            println!(
                "\nStart Bawley in another terminal with:\n  bawley serve --port {} --context {} --kv-precision {} --no-auth",
                opts.port, opts.context, opts.kv_precision
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    let binary_path = find_in_path(tool.binary()).ok_or_else(|| {
        BawleyError::new(
            ErrorCode::Unavailable,
            format!("{} (`{}`) is not installed or not in PATH", tool.display_name(), tool.binary()),
        )
        .with_action(format!(
            "Install `{}` first, or run `bawley launch {} --config --model {model}` to write its configuration.",
            tool.binary(),
            tool.id()
        ))
    })?;

    // Hull and OpenCode read custom providers from their config files, so ensure
    // the `provider.bawley` entry is present before launching.
    if matches!(tool, LaunchTool::Hull | LaunchTool::OpenCode) {
        let _ = write_tool_config(
            tool,
            &home,
            &base_url,
            &api_base_url,
            &api_token,
            &model,
            &provider_models,
        )?;
    }

    // Start a managed local `bawley serve` if one is not already listening.
    let _server_guard = if server_already_running {
        eprintln!(
            "bawley launch: reusing running server at {base_url} for {} (model: {model})",
            tool.display_name()
        );
        None
    } else {
        eprintln!(
            "bawley launch: starting local server on {base_url} (context={}, kv={}, model={model})...",
            opts.context, opts.kv_precision
        );
        Some(spawn_managed_server(
            &layout,
            opts.data_dir,
            opts.port,
            opts.context,
            opts.kv_precision,
            opts.memory_budget,
        )?)
    };

    let (args, envs) = build_launch_command(
        tool,
        &base_url,
        &api_base_url,
        &api_token,
        &model,
        opts.passthrough,
    );

    let mut cmd = Command::new(&binary_path);
    cmd.args(&args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for (k, v) in envs {
        cmd.env(k, v);
    }

    let status = cmd.status().map_err(|e| {
        BawleyError::new(
            ErrorCode::WorkerFailed,
            format!("failed to launch `{}`: {e}", binary_path.display()),
        )
    })?;

    let code = status.code().unwrap_or(1);
    Ok(ExitCode::from(code.clamp(0, 255) as u8))
}

fn list_tools(json: bool) -> Result<ExitCode> {
    if json {
        let entries: Vec<serde_json::Value> = LaunchTool::ALL
            .iter()
            .map(|t| {
                let path = find_in_path(t.binary());
                serde_json::json!({
                    "id": t.id(),
                    "name": t.display_name(),
                    "binary": t.binary(),
                    "installed": path.is_some(),
                    "path": path.map(|p| p.display().to_string()),
                    "api_surface": t.api_surface(),
                })
            })
            .collect();
        let out = serde_json::json!({ "tools": entries });
        println!(
            "{}",
            serde_json::to_string_pretty(&out).unwrap_or_else(|_| out.to_string())
        );
        return Ok(ExitCode::SUCCESS);
    }

    println!("Supported tools for `bawley launch`:\n");
    println!("{:<12} {:<14} {:<12} API", "TOOL", "NAME", "STATUS");
    for t in LaunchTool::ALL {
        let status = if find_in_path(t.binary()).is_some() {
            "installed"
        } else {
            "not found"
        };
        println!(
            "{:<12} {:<14} {:<12} {}",
            t.id(),
            t.display_name(),
            status,
            t.api_surface()
        );
    }
    println!("\nExamples:");
    println!("  bawley launch claude --model qwen3.5:9b");
    println!("  bawley launch codex --model qwen3.5:9b");
    println!("  bawley launch hull --model qwen3.5:9b");
    println!("  bawley launch opencode --model qwen3.5:9b");
    println!("  bawley launch claude --config --model qwen3.5:9b   # write config only");
    Ok(ExitCode::SUCCESS)
}

pub fn build_launch_command(
    tool: LaunchTool,
    base_url: &str,
    api_base_url: &str,
    api_token: &str,
    model: &str,
    passthrough: &[String],
) -> (Vec<String>, Vec<(String, String)>) {
    let mut args = Vec::new();
    let mut envs = Vec::new();

    match tool {
        LaunchTool::Claude => {
            envs.push(("ANTHROPIC_BASE_URL".into(), base_url.to_string()));
            envs.push(("ANTHROPIC_AUTH_TOKEN".into(), api_token.to_string()));
            envs.push(("ANTHROPIC_API_KEY".into(), String::new()));
            envs.push((
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(),
                "1".into(),
            ));
            args.push("--model".into());
            args.push(model.to_string());
            args.extend(passthrough.iter().cloned());
        }
        LaunchTool::Codex => {
            envs.push(("BAWLEY_API_KEY".into(), api_token.to_string()));
            args.push("-c".into());
            args.push("model_provider=\"bawley\"".into());
            args.push("-c".into());
            args.push("model_providers.bawley.name=\"Bawley\"".into());
            args.push("-c".into());
            args.push(format!(
                "model_providers.bawley.base_url=\"{api_base_url}\""
            ));
            args.push("-c".into());
            args.push("model_providers.bawley.wire_api=\"responses\"".into());
            args.push("-c".into());
            args.push("model_providers.bawley.env_key=\"BAWLEY_API_KEY\"".into());
            args.push("-m".into());
            args.push(model.to_string());
            args.extend(passthrough.iter().cloned());
        }
        LaunchTool::Hull => {
            let qualified = format!("bawley/{model}");
            if passthrough.first().map(String::as_str) == Some("run") {
                args.push("run".into());
                args.push("--model".into());
                args.push(qualified);
                args.extend(passthrough.iter().skip(1).cloned());
            } else {
                args.push("--model".into());
                args.push(qualified);
                args.extend(passthrough.iter().cloned());
            }
        }
        LaunchTool::OpenCode => {
            let qualified = format!("bawley/{model}");
            if passthrough.first().map(String::as_str) == Some("run") {
                args.push("run".into());
                args.push("--model".into());
                args.push(qualified);
                args.extend(passthrough.iter().skip(1).cloned());
            } else {
                // Top-level `opencode` reads the active model from opencode.json /
                // OPENCODE_CONFIG_CONTENT rather than a top-level --model flag.
                let override_cfg = serde_json::json!({ "model": qualified });
                envs.push(("OPENCODE_CONFIG_CONTENT".into(), override_cfg.to_string()));
                args.extend(passthrough.iter().cloned());
            }
        }
    }

    (args, envs)
}

pub fn write_tool_config(
    tool: LaunchTool,
    home: &Path,
    base_url: &str,
    api_base_url: &str,
    api_token: &str,
    model: &str,
    models: &[String],
) -> Result<PathBuf> {
    let path = tool.config_path(home);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            BawleyError::new(
                ErrorCode::Io,
                format!("cannot create {}: {e}", parent.display()),
            )
        })?;
    }

    match tool {
        LaunchTool::Claude => {
            let existing = fs::read_to_string(&path).ok();
            let updated = merge_claude_settings(existing.as_deref(), base_url, api_token, model)?;
            write_atomic(&path, updated.as_bytes())?;
        }
        LaunchTool::Codex => {
            let existing = fs::read_to_string(&path).ok();
            let updated = merge_codex_toml(existing.as_deref(), api_base_url);
            write_atomic(&path, updated.as_bytes())?;
        }
        LaunchTool::Hull | LaunchTool::OpenCode => {
            let existing = fs::read_to_string(&path).ok();
            let updated =
                merge_opencode_provider_json(existing.as_deref(), api_base_url, api_token, models)?;
            write_atomic(&path, updated.as_bytes())?;
        }
    }

    Ok(path)
}

pub fn merge_claude_settings(
    existing: Option<&str>,
    base_url: &str,
    api_token: &str,
    model: &str,
) -> Result<String> {
    let mut root = parse_json_object_or_empty(existing, "Claude settings.json")?;
    let obj = root.as_object_mut().expect("object guaranteed");
    let env_val = obj
        .entry("env".to_string())
        .or_insert_with(|| serde_json::json!({}));
    if !env_val.is_object() {
        *env_val = serde_json::json!({});
    }
    let env_obj = env_val.as_object_mut().unwrap();
    env_obj.insert("ANTHROPIC_BASE_URL".into(), serde_json::json!(base_url));
    env_obj.insert("ANTHROPIC_AUTH_TOKEN".into(), serde_json::json!(api_token));
    env_obj.insert("ANTHROPIC_API_KEY".into(), serde_json::json!(""));
    env_obj.insert(
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(),
        serde_json::json!("1"),
    );
    obj.insert("model".into(), serde_json::json!(model));

    let mut out = serde_json::to_string_pretty(&root).map_err(|e| {
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot serialize settings.json: {e}"),
        )
    })?;
    out.push('\n');
    Ok(out)
}

pub fn merge_opencode_provider_json(
    existing: Option<&str>,
    api_base_url: &str,
    api_token: &str,
    models: &[String],
) -> Result<String> {
    let mut root = parse_json_object_or_empty(existing, "provider config")?;
    let obj = root.as_object_mut().expect("object guaranteed");
    let provider_val = obj
        .entry("provider".to_string())
        .or_insert_with(|| serde_json::json!({}));
    if !provider_val.is_object() {
        *provider_val = serde_json::json!({});
    }
    let provider_obj = provider_val.as_object_mut().unwrap();

    let mut model_map = serde_json::Map::new();
    // Preserve any user-defined Bawley model entries already in the file.
    if let Some(existing_models) = provider_obj
        .get("bawley")
        .and_then(|b| b.get("models"))
        .and_then(|m| m.as_object())
    {
        for (k, v) in existing_models {
            model_map.insert(k.clone(), v.clone());
        }
    }
    for m in models {
        model_map
            .entry(m.clone())
            .or_insert_with(|| serde_json::json!({ "name": m }));
    }

    provider_obj.insert(
        "bawley".into(),
        serde_json::json!({
            "npm": "@ai-sdk/openai-compatible",
            "name": "Bawley",
            "options": {
                "baseURL": api_base_url,
                "apiKey": api_token,
            },
            "models": model_map,
        }),
    );

    let mut out = serde_json::to_string_pretty(&root).map_err(|e| {
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot serialize provider config: {e}"),
        )
    })?;
    out.push('\n');
    Ok(out)
}

/// Non-destructively insert or replace the `[model_providers.bawley]` section
/// in `~/.codex/config.toml` without touching any other lines or comments.
pub fn merge_codex_toml(existing: Option<&str>, api_base_url: &str) -> String {
    let block = format!(
        "[model_providers.bawley]\nname = \"Bawley\"\nbase_url = \"{api_base_url}\"\nwire_api = \"responses\"\nenv_key = \"BAWLEY_API_KEY\"\n"
    );

    let Some(content) = existing else {
        return block;
    };
    if content.trim().is_empty() {
        return block;
    }

    let lines: Vec<&str> = content.lines().collect();
    let mut out = Vec::with_capacity(lines.len() + 8);
    let mut i = 0;
    let mut replaced = false;

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "[model_providers.bawley]" {
            replaced = true;
            for bl in block.lines() {
                out.push(bl.to_string());
            }
            i += 1;
            while i < lines.len() {
                let next = lines[i].trim();
                if next.starts_with('[') && !next.starts_with("[[") || next.starts_with("[[") {
                    break;
                }
                i += 1;
            }
            continue;
        }
        out.push(lines[i].to_string());
        i += 1;
    }

    if !replaced {
        if out.last().is_some_and(|l| !l.trim().is_empty()) {
            out.push(String::new());
        }
        for bl in block.lines() {
            out.push(bl.to_string());
        }
    }

    let mut result = out.join("\n");
    result.push('\n');
    result
}

/// Strip JSONC `//` line comments, `/* ... */` block comments, and trailing
/// commas outside string literals so `~/.config/hull/hull.jsonc` parses cleanly.
pub fn strip_jsonc(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut no_comments = String::with_capacity(input.len());
    let mut i = 0;
    let mut in_string = false;
    let mut escaped = false;

    while i < bytes.len() {
        let ch = bytes[i] as char;
        if in_string {
            no_comments.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if ch == '"' {
            in_string = true;
            no_comments.push(ch);
            i += 1;
            continue;
        }
        if ch == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    no_comments.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        no_comments.push(ch);
        i += 1;
    }

    // Remove trailing commas before `}` or `]` outside strings.
    let cb = no_comments.as_bytes();
    let mut cleaned = String::with_capacity(no_comments.len());
    let mut j = 0;
    in_string = false;
    escaped = false;
    while j < cb.len() {
        let ch = cb[j] as char;
        if in_string {
            cleaned.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            j += 1;
            continue;
        }
        if ch == '"' {
            in_string = true;
            cleaned.push(ch);
            j += 1;
            continue;
        }
        if ch == ',' {
            let mut k = j + 1;
            while k < cb.len() && (cb[k] as char).is_ascii_whitespace() {
                k += 1;
            }
            if k < cb.len() && (cb[k] == b'}' || cb[k] == b']') {
                j += 1;
                continue;
            }
        }
        cleaned.push(ch);
        j += 1;
    }
    cleaned
}

fn parse_json_object_or_empty(existing: Option<&str>, label: &str) -> Result<serde_json::Value> {
    let Some(raw) = existing else {
        return Ok(serde_json::json!({}));
    };
    if raw.trim().is_empty() {
        return Ok(serde_json::json!({}));
    }
    let cleaned = strip_jsonc(raw);
    let parsed: serde_json::Value = serde_json::from_str(&cleaned).map_err(|e| {
        BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("existing {label} is not valid JSON/JSONC: {e}"),
        )
        .with_action("Fix the syntax error in that config file before retrying `bawley launch`.")
    })?;
    if !parsed.is_object() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("existing {label} must contain a top-level JSON object"),
        ));
    }
    Ok(parsed)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("bawley-tmp-{}", std::process::id()));
    let mut f = fs::File::create(&tmp).map_err(|e| {
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot create {}: {e}", tmp.display()),
        )
    })?;
    f.write_all(bytes).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot write {}: {e}", tmp.display()),
        )
    })?;
    let _ = f.sync_all();
    drop(f);
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot replace {}: {e}", path.display()),
        )
    })
}

struct ManagedServerGuard {
    child: Child,
}

impl Drop for ManagedServerGuard {
    fn drop(&mut self) {
        let pid = self.child.id() as libc::pid_t;
        // SAFETY: sending SIGTERM to our own spawned child process.
        unsafe {
            libc::kill(pid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_managed_server(
    layout: &StoreLayout,
    data_dir: Option<&Path>,
    port: u16,
    context: u64,
    kv_precision: &str,
    memory_budget: Option<&str>,
) -> Result<ManagedServerGuard> {
    let exe = std::env::current_exe().map_err(|e| {
        BawleyError::new(
            ErrorCode::WorkerFailed,
            format!("cannot locate current bawley binary: {e}"),
        )
    })?;

    let control_dir = layout.control_dir();
    let _ = fs::create_dir_all(&control_dir);
    let log_path = control_dir.join("launch-serve.log");
    let log_file = fs::File::create(&log_path).map_err(|e| {
        BawleyError::new(
            ErrorCode::Io,
            format!("cannot create {}: {e}", log_path.display()),
        )
    })?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| BawleyError::new(ErrorCode::Io, format!("cannot clone log handle: {e}")))?;

    let mut cmd = Command::new(&exe);
    if let Some(dir) = data_dir {
        cmd.arg("--data-dir").arg(dir);
    }
    cmd.arg("serve")
        .arg("--port")
        .arg(port.to_string())
        .arg("--context")
        .arg(context.to_string())
        .arg("--kv-precision")
        .arg(kv_precision)
        .arg("--no-auth");
    if let Some(budget) = memory_budget {
        cmd.arg("--memory-budget").arg(budget);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    let mut child = cmd.spawn().map_err(|e| {
        BawleyError::new(
            ErrorCode::WorkerFailed,
            format!("failed to start `bawley serve`: {e}"),
        )
    })?;

    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if check_healthz(port) {
            return Ok(ManagedServerGuard { child });
        }
        if let Ok(Some(status)) = child.try_wait() {
            let tail = fs::read_to_string(&log_path).unwrap_or_default();
            return Err(BawleyError::new(
                ErrorCode::WorkerFailed,
                format!("`bawley serve` exited early with {status}: {}", tail.trim()),
            )
            .with_action(format!("Inspect {} for details.", log_path.display())));
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let _ = child.kill();
    let _ = child.wait();
    Err(BawleyError::new(
        ErrorCode::WorkerFailed,
        format!("timed out waiting for `bawley serve` on 127.0.0.1:{port}"),
    )
    .with_action(format!("Inspect {} for details.", log_path.display())))
}

fn check_healthz(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req =
        format!("GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    let Ok(n) = stream.read(&mut buf) else {
        return false;
    };
    std::str::from_utf8(&buf[..n])
        .map(|s| s.starts_with("HTTP/1.1 200"))
        .unwrap_or(false)
}

fn read_api_token(layout: &StoreLayout) -> Option<String> {
    let raw = fs::read_to_string(layout.control_dir().join("api-token")).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn list_installed_model_names(layout: &StoreLayout) -> Vec<String> {
    let mut names = Vec::new();
    if let Ok(reg) = aliases::AliasRegistry::load(layout) {
        for alias in reg.aliases.keys() {
            names.push(alias.clone());
        }
    }
    if names.is_empty() {
        if let Ok(manifests) = aliases::list_manifests(layout) {
            for m in manifests {
                names.push(m.artifact_id.as_str().to_string());
            }
        }
    }
    names
}

fn resolve_layout(data_dir: Option<&Path>) -> Result<StoreLayout> {
    match data_dir {
        Some(p) => Ok(StoreLayout::open(p)),
        None => StoreLayout::resolve(),
    }
}

fn resolve_home() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                "HOME environment variable is not set",
            )
        })
}

fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_jsonc_preserves_urls_and_removes_comments_and_trailing_commas() {
        let input = r#"{
            // top comment
            "url": "http://127.0.0.1:8378/v1", /* inline */
            "arr": [1, 2,],
        }"#;
        let cleaned = strip_jsonc(input);
        let parsed: serde_json::Value = serde_json::from_str(&cleaned).unwrap();
        assert_eq!(parsed["url"], "http://127.0.0.1:8378/v1");
        assert_eq!(parsed["arr"], serde_json::json!([1, 2]));
    }

    #[test]
    fn merge_claude_settings_preserves_existing_keys() {
        let existing = r#"{"theme": "dark", "env": {"FOO": "bar"}}"#;
        let out = merge_claude_settings(
            Some(existing),
            "http://127.0.0.1:8378",
            "bawley",
            "qwen3.5:9b",
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["theme"], "dark");
        assert_eq!(v["env"]["FOO"], "bar");
        assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8378");
        assert_eq!(v["env"]["ANTHROPIC_AUTH_TOKEN"], "bawley");
        assert_eq!(v["env"]["ANTHROPIC_API_KEY"], "");
        assert_eq!(v["model"], "qwen3.5:9b");
    }

    #[test]
    fn merge_opencode_provider_preserves_other_providers_and_models() {
        let existing = r#"{
            // Hull config
            "provider": {
                "anthropic": { "name": "Anthropic" },
                "bawley": { "models": { "existing:1b": { "name": "existing:1b" } } },
            },
        }"#;
        let out = merge_opencode_provider_json(
            Some(existing),
            "http://127.0.0.1:8378/v1",
            "bawley",
            &["qwen3.5:9b".to_string()],
        )
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["provider"]["anthropic"]["name"], "Anthropic");
        assert_eq!(v["provider"]["bawley"]["npm"], "@ai-sdk/openai-compatible");
        assert_eq!(
            v["provider"]["bawley"]["options"]["baseURL"],
            "http://127.0.0.1:8378/v1"
        );
        assert_eq!(
            v["provider"]["bawley"]["models"]["existing:1b"]["name"],
            "existing:1b"
        );
        assert_eq!(
            v["provider"]["bawley"]["models"]["qwen3.5:9b"]["name"],
            "qwen3.5:9b"
        );
    }

    #[test]
    fn merge_codex_toml_appends_and_updates_without_clobbering() {
        let initial = "model = \"gpt-5\"\n\n[mcp_servers.foo]\ncommand = \"bar\"\n";
        let added = merge_codex_toml(Some(initial), "http://127.0.0.1:8378/v1");
        assert!(added.contains("model = \"gpt-5\""));
        assert!(added.contains("[mcp_servers.foo]"));
        assert!(added.contains("[model_providers.bawley]"));
        assert!(added.contains("wire_api = \"responses\""));

        let updated = merge_codex_toml(Some(&added), "http://127.0.0.1:9000/v1");
        assert_eq!(updated.matches("[model_providers.bawley]").count(), 1);
        assert!(updated.contains("base_url = \"http://127.0.0.1:9000/v1\""));
        assert!(updated.contains("[mcp_servers.foo]"));
    }

    #[test]
    fn build_launch_command_wires_all_four_tools() {
        let (args, envs) = build_launch_command(
            LaunchTool::Claude,
            "http://127.0.0.1:8378",
            "http://127.0.0.1:8378/v1",
            "tok",
            "qwen3.5:2b",
            &["-p".into(), "hi".into()],
        );
        assert_eq!(args, vec!["--model", "qwen3.5:2b", "-p", "hi"]);
        assert!(envs.contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:8378".into())));

        let (args, envs) = build_launch_command(
            LaunchTool::Codex,
            "http://127.0.0.1:8378",
            "http://127.0.0.1:8378/v1",
            "tok",
            "qwen3.5:2b",
            &["exec".into(), "hi".into()],
        );
        assert!(args.contains(&"model_providers.bawley.wire_api=\"responses\"".to_string()));
        assert_eq!(args.last().unwrap(), "hi");
        assert!(envs.contains(&("BAWLEY_API_KEY".into(), "tok".into())));

        let (args, _) = build_launch_command(
            LaunchTool::Hull,
            "http://127.0.0.1:8378",
            "http://127.0.0.1:8378/v1",
            "tok",
            "qwen3.5:2b",
            &["run".into(), "hi".into()],
        );
        assert_eq!(args, vec!["run", "--model", "bawley/qwen3.5:2b", "hi"]);

        let (args, _) = build_launch_command(
            LaunchTool::OpenCode,
            "http://127.0.0.1:8378",
            "http://127.0.0.1:8378/v1",
            "tok",
            "qwen3.5:2b",
            &["run".into(), "hi".into()],
        );
        assert_eq!(args, vec!["run", "--model", "bawley/qwen3.5:2b", "hi"]);
    }
}
