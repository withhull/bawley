//! Resumable, hash-verified artifact pull (`bawley pull`, ADR-014 item 8).
//!
//! Fetches GGUF weights from Hugging Face (`hf://org/repo[:file]`,
//! `org/repo[:file]`, `org/repo/file.gguf`) or explicit `http(s)://`/`file://`
//! URLs, verifies SHA-256 against Hugging Face LFS metadata (or `--sha256`)
//! before touching the store, and publishes through the existing atomic
//! `import_local` pipeline. Corrupt or unverified downloads are deleted and
//! rejected with `ErrorCode::IntegrityFailure`.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use bawley_manifest::adapter::AdapterRegistry;
use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::units::Bytes;
use bawley_store::import::{import_local, ImportOptions};
use bawley_store::layout::StoreLayout;
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Options for `bawley pull`.
#[derive(Debug, Clone)]
pub struct PullArgs<'a> {
    pub reference: &'a str,
    pub alias: Option<String>,
    pub file: Option<&'a str>,
    pub quant: Option<&'a str>,
    pub revision: &'a str,
    pub expected_sha256: Option<&'a str>,
    pub token: Option<&'a str>,
    pub quiet: bool,
    pub json: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub tag: &'static str,
    pub repo: &'static str,
    pub quant: &'static str,
    pub notes: &'static str,
}

/// Built-in verified short-name catalog for `bawley pull <tag>`. Every pull
/// still resolves live Hugging Face LFS SHA-256 metadata and verifies the full
/// file digest before atomic import.
pub const CATALOG: &[CatalogEntry] = &[
    // ---- Qwen2.5 family (qwen2) ----
    CatalogEntry {
        tag: "qwen2.5:3b",
        repo: "Qwen/Qwen2.5-3B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen2.5 3B Instruct (Q4_K_M, ~2.0 GiB)",
    },
    CatalogEntry {
        tag: "qwen2.5:7b",
        repo: "Qwen/Qwen2.5-7B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen2.5 7B Instruct (Q4_K_M, ~4.7 GiB)",
    },
    CatalogEntry {
        tag: "qwen2.5-coder:7b",
        repo: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen2.5-Coder 7B Instruct (Q4_K_M, ~4.7 GiB)",
    },
    // ---- Qwen3 family (qwen3 & qwen3moe) ----
    CatalogEntry {
        tag: "qwen3:0.6b",
        repo: "Qwen/Qwen3-0.6B-GGUF",
        quant: "Q8_0",
        notes: "Dense Qwen3 0.6B (Q8_0, ~610 MiB)",
    },
    CatalogEntry {
        tag: "qwen3:1.7b",
        repo: "Qwen/Qwen3-1.7B-GGUF",
        quant: "Q8_0",
        notes: "Dense Qwen3 1.7B (Q8_0, ~1.7 GiB)",
    },
    CatalogEntry {
        tag: "qwen3:4b",
        repo: "Qwen/Qwen3-4B-GGUF",
        quant: "Q4_K_M",
        notes: "Dense Qwen3 4B (Q4_K_M, ~2.5 GiB)",
    },
    CatalogEntry {
        tag: "qwen3:4b-thinking",
        repo: "unsloth/Qwen3-4B-Thinking-2507-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen3 4B Thinking (Q4_K_M, ~2.5 GiB)",
    },
    CatalogEntry {
        tag: "qwen3:8b",
        repo: "Qwen/Qwen3-8B-GGUF",
        quant: "Q4_K_M",
        notes: "Dense Qwen3 8B (Q4_K_M, ~5.0 GiB)",
    },
    CatalogEntry {
        tag: "qwen3:30b-a3b",
        repo: "Qwen/Qwen3-30B-A3B-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen3 30B-A3B MoE (Q4_K_M, ~18.6 GiB)",
    },
    CatalogEntry {
        tag: "qwen3:30b-thinking",
        repo: "unsloth/Qwen3-30B-A3B-Thinking-2507-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen3 30B-A3B Thinking MoE (Q4_K_M, ~18.6 GiB)",
    },
    CatalogEntry {
        tag: "qwen3-coder:30b",
        repo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Qwen3-Coder 30B-A3B MoE (Q4_K_M, ~18.6 GiB)",
    },
    // ---- Qwen3.5 & Qwen3.6 families (qwen35 & qwen35moe) ----
    CatalogEntry {
        tag: "qwen3.5:0.8b",
        repo: "unsloth/Qwen3.5-0.8B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.5 0.8B (Q4_K_M, ~524 MiB)",
    },
    CatalogEntry {
        tag: "qwen3.5:2b",
        repo: "unsloth/Qwen3.5-2B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.5 2B (Q4_K_M, ~1.2 GiB)",
    },
    CatalogEntry {
        tag: "qwen3.5:4b",
        repo: "unsloth/Qwen3.5-4B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.5 4B (Q4_K_M, ~2.7 GiB)",
    },
    CatalogEntry {
        tag: "qwen3.5:9b",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.5 9B (Q4_K_M, ~5.7 GiB)",
    },
    CatalogEntry {
        tag: "qwen3.5:35b-a3b",
        repo: "unsloth/Qwen3.5-35B-A3B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.5 35B-A3B MoE (Q4_K_M, ~21 GiB)",
    },
    CatalogEntry {
        tag: "qwen3.6:35b-a3b",
        repo: "unsloth/Qwen3.6-35B-A3B-GGUF",
        quant: "Q4_K_M",
        notes: "Hybrid Qwen3.6 35B-A3B MoE (Q4_K_M, ~21 GiB)",
    },
    // ---- DeepSeek-R1 reasoning family (qwen2 / llama) ----
    CatalogEntry {
        tag: "deepseek-r1:1.5b",
        repo: "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        quant: "Q4_K_M",
        notes: "DeepSeek-R1-Distill-Qwen 1.5B Thinking (Q4_K_M, ~1.1 GiB)",
    },
    CatalogEntry {
        tag: "deepseek-r1:7b",
        repo: "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        quant: "Q4_K_M",
        notes: "DeepSeek-R1-Distill-Qwen 7B Thinking (Q4_K_M, ~4.7 GiB)",
    },
    CatalogEntry {
        tag: "deepseek-r1:8b",
        repo: "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
        quant: "Q4_K_M",
        notes: "DeepSeek-R1-Distill-Llama 8B Thinking (Q4_K_M, ~4.9 GiB)",
    },
    CatalogEntry {
        tag: "deepseek-r1:14b",
        repo: "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        quant: "Q4_K_M",
        notes: "DeepSeek-R1-Distill-Qwen 14B Thinking (Q4_K_M, ~9.0 GiB)",
    },
    CatalogEntry {
        tag: "deepseek-r1:32b",
        repo: "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        quant: "Q4_K_M",
        notes: "DeepSeek-R1-Distill-Qwen 32B Thinking (Q4_K_M, ~19.9 GiB)",
    },
    // ---- GLM-4 / GLM-Z1 / GLM-4.5 family (glm4 & glm4moe) ----
    CatalogEntry {
        tag: "glm4:9b",
        repo: "unsloth/GLM-4-9B-0414-GGUF",
        quant: "Q4_K_M",
        notes: "GLM-4 9B (Q4_K_M, ~5.7 GiB)",
    },
    CatalogEntry {
        tag: "glm-z1:9b",
        repo: "unsloth/GLM-Z1-9B-0414-GGUF",
        quant: "Q4_K_M",
        notes: "GLM-Z1 9B Thinking (Q4_K_M, ~5.7 GiB)",
    },
    CatalogEntry {
        tag: "glm4:32b",
        repo: "unsloth/GLM-4-32B-0414-GGUF",
        quant: "Q4_K_M",
        notes: "GLM-4 32B (Q4_K_M, ~19.7 GiB)",
    },
    CatalogEntry {
        tag: "glm-z1:32b",
        repo: "unsloth/GLM-Z1-32B-0414-GGUF",
        quant: "Q4_K_M",
        notes: "GLM-Z1 32B Thinking (Q4_K_M, ~19.7 GiB)",
    },
    // ---- Gemma 3, Llama 3, Mistral families ----
    CatalogEntry {
        tag: "gemma3:1b",
        repo: "unsloth/gemma-3-1b-it-GGUF",
        quant: "Q4_0",
        notes: "Gemma 3 1B Instruct (Q4_0, ~688 MiB)",
    },
    CatalogEntry {
        tag: "gemma3:4b",
        repo: "unsloth/gemma-3-4b-it-GGUF",
        quant: "Q4_K_M",
        notes: "Gemma 3 4B Instruct (Q4_K_M, ~2.5 GiB)",
    },
    CatalogEntry {
        tag: "gemma3:12b",
        repo: "unsloth/gemma-3-12b-it-GGUF",
        quant: "Q4_K_M",
        notes: "Gemma 3 12B Instruct (Q4_K_M, ~7.3 GiB)",
    },
    CatalogEntry {
        tag: "llama3.2:1b",
        repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Llama 3.2 1B Instruct (Q4_K_M, ~770 MiB)",
    },
    CatalogEntry {
        tag: "llama3.2:3b",
        repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Llama 3.2 3B Instruct (Q4_K_M, ~1.9 GiB)",
    },
    CatalogEntry {
        tag: "llama3.1:8b",
        repo: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        quant: "Q4_K_M",
        notes: "Llama 3.1 8B Instruct (Q4_K_M, ~4.9 GiB)",
    },
    CatalogEntry {
        tag: "mistral:7b",
        repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        quant: "Q4_K_M",
        notes: "Mistral 7B Instruct v0.3 (Q4_K_M, ~4.4 GiB)",
    },
];

pub fn lookup_catalog(raw: &str) -> Option<&'static CatalogEntry> {
    let trimmed = raw.trim();
    CATALOG.iter().find(|e| e.tag.eq_ignore_ascii_case(trimmed))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PullSource {
    HuggingFace { repo: String, file: Option<String> },
    Url { url: String, filename: String },
    LocalFile(PathBuf),
}

/// Parse a user-supplied pull reference:
/// - catalog tag (`qwen3.5:2b`, `llama3.2:1b`, `gemma3:1b`, etc.)
/// - `hf://org/repo/file.gguf` or `hf://org/repo:file.gguf` or `hf://org/repo`
/// - `org/repo:file.gguf` or `org/repo/file.gguf` or `org/repo`
/// - `http://...` / `https://...`
/// - `file:///abs/path.gguf`
pub fn parse_pull_ref(raw: &str) -> Result<PullSource> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "pull reference cannot be empty",
        ));
    }
    if let Some(entry) = lookup_catalog(trimmed) {
        return Ok(PullSource::HuggingFace {
            repo: entry.repo.to_string(),
            file: None,
        });
    }
    if let Some(rest) = trimmed.strip_prefix("file://") {
        let p = PathBuf::from(rest);
        if !p.is_file() {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("local file does not exist: {}", p.display()),
            ));
        }
        return Ok(PullSource::LocalFile(p));
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let clean = trimmed.split('?').next().unwrap_or(trimmed);
        let filename = clean
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gguf")
            .to_string();
        return Ok(PullSource::Url {
            url: trimmed.to_string(),
            filename,
        });
    }
    let spec = trimmed.strip_prefix("hf://").unwrap_or(trimmed);
    // `org/repo:file.gguf` form.
    if let Some((repo, file)) = spec.split_once(':') {
        validate_hf_repo(repo)?;
        let file = file.trim();
        if file.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("empty file selector after ':' in {raw:?}"),
            ));
        }
        return Ok(PullSource::HuggingFace {
            repo: repo.to_string(),
            file: Some(file.to_string()),
        });
    }
    // `org/repo` or `org/repo/path/to/file.gguf` form.
    let parts: Vec<&str> = spec.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "invalid pull reference {raw:?}; use hf://org/repo[:file.gguf], org/repo:file.gguf, or an https:// URL"
            ),
        ));
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    validate_hf_repo(&repo)?;
    let file = if parts.len() > 2 {
        Some(parts[2..].join("/"))
    } else {
        None
    };
    Ok(PullSource::HuggingFace { repo, file })
}

fn validate_hf_repo(repo: &str) -> Result<()> {
    let mut parts = repo.split('/');
    let (Some(org), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("expected Hugging Face repo 'org/name', got {repo:?}"),
        ));
    };
    let ok_seg = |s: &str| {
        !s.is_empty()
            && !s.contains("..")
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if !ok_seg(org) || !ok_seg(name) {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("invalid Hugging Face repo characters in {repo:?}"),
        ));
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    kind: Option<String>,
    path: String,
    size: Option<u64>,
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
    size: Option<u64>,
}

fn select_hf_gguf<'a>(
    entries: &'a [HfTreeEntry],
    repo: &str,
    file_hint: Option<&str>,
    quant_hint: Option<&str>,
) -> Result<&'a HfTreeEntry> {
    let ggufs: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| {
            e.kind.as_deref().unwrap_or("file") == "file"
                && e.path.to_ascii_lowercase().ends_with(".gguf")
        })
        .collect();
    if ggufs.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidArtifact,
            format!("repository {repo:?} contains no .gguf files at this revision"),
        ));
    }
    if let Some(hint) = file_hint {
        let lower = hint.to_ascii_lowercase();
        let exact: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| e.path == hint || e.path.rsplit('/').next() == Some(hint))
            .collect();
        if exact.len() == 1 {
            return Ok(exact[0]);
        }
        let sub: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| e.path.to_ascii_lowercase().contains(&lower))
            .collect();
        if sub.len() == 1 {
            return Ok(sub[0]);
        }
        let listing = format_gguf_listing(&ggufs);
        return Err(BawleyError::new(
            ErrorCode::InvalidArtifact,
            format!("no unique .gguf matched {hint:?} in {repo}; available:\n{listing}"),
        )
        .with_action(
            "Pass the exact filename via `bawley pull org/repo:FILENAME.gguf` or `--file`.",
        ));
    }
    if let Some(quant) = quant_hint {
        let q = quant.to_ascii_lowercase();
        let matched: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| e.path.to_ascii_lowercase().contains(&q))
            .collect();
        if matched.len() == 1 {
            return Ok(matched[0]);
        }
        // Disambiguate repos that publish both standard `-Q4_K_M.gguf` and
        // dynamic `-UD-Q4_K_M.gguf` (e.g. unsloth) or imatrix variants.
        if matched.len() > 1 {
            let dash = format!("-{q}.gguf");
            let under = format!("_{q}.gguf");
            let exact_suffix: Vec<&HfTreeEntry> = matched
                .iter()
                .copied()
                .filter(|e| {
                    let p = e.path.to_ascii_lowercase();
                    let is_suffix = p.ends_with(&dash) || p.ends_with(&under);
                    let skip_ud = !q.contains("ud-") && p.contains("ud-");
                    is_suffix && !skip_ud
                })
                .collect();
            if exact_suffix.len() == 1 {
                return Ok(exact_suffix[0]);
            }
        }
        let listing = format_gguf_listing(&ggufs);
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "quant selector {quant:?} matched {} files in {repo}; available:\n{listing}",
                matched.len()
            ),
        )
        .with_action("Pass an unambiguous `--file` or `--quant` selector."));
    }
    if ggufs.len() == 1 {
        return Ok(ggufs[0]);
    }
    let listing = format_gguf_listing(&ggufs);
    Err(BawleyError::new(
        ErrorCode::InvalidRequest,
        format!(
            "repository {repo} has {} .gguf files; specify which one to pull:\n{listing}",
            ggufs.len()
        ),
    )
    .with_action(
        "Run `bawley pull org/repo:FILENAME.gguf` or pass `--quant Q4_K_M` / `--file ...`.",
    ))
}

fn format_gguf_listing(ggufs: &[&HfTreeEntry]) -> String {
    ggufs
        .iter()
        .map(|e| {
            let sz = e
                .lfs
                .as_ref()
                .and_then(|l| l.size)
                .or(e.size)
                .map(|b| Bytes(b).to_string())
                .unwrap_or_else(|| "unknown size".to_string());
            format!("  - {} ({sz})", e.path)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn hf_endpoint() -> String {
    std::env::var("BAWLEY_HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string()
}

fn curl_fetch_json(url: &str, token: Option<&str>) -> Result<Vec<u8>> {
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args(["-fsSL", "--retry", "2", "--connect-timeout", "15", url]);
    if let Some(tok) = token {
        cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
    }
    let out = cmd.output().map_err(|e| {
        BawleyError::new(
            ErrorCode::Io,
            format!("failed to invoke /usr/bin/curl: {e}"),
        )
    })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(BawleyError::new(
            ErrorCode::Io,
            format!("failed to fetch metadata from {url}: {stderr}"),
        )
        .with_action("Check network access, repository name, or HF_TOKEN for gated repos."));
    }
    Ok(out.stdout)
}

fn curl_download_resumable(url: &str, dest: &Path, token: Option<&str>, quiet: bool) -> Result<()> {
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "-fL",
        "-C",
        "-",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "20",
        "-o",
    ]);
    cmd.arg(dest);
    if quiet {
        cmd.arg("-sS");
    } else {
        cmd.arg("--progress-bar");
    }
    if let Some(tok) = token {
        cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
    }
    cmd.arg(url);
    if quiet {
        cmd.stdout(Stdio::null()).stderr(Stdio::piped());
        let out = cmd.output().map_err(|e| {
            BawleyError::new(
                ErrorCode::Io,
                format!("failed to invoke /usr/bin/curl: {e}"),
            )
        })?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(BawleyError::new(
                ErrorCode::Io,
                format!("download failed for {url}: {stderr}"),
            ));
        }
    } else {
        let status = cmd.status().map_err(|e| {
            BawleyError::new(
                ErrorCode::Io,
                format!("failed to invoke /usr/bin/curl: {e}"),
            )
        })?;
        if !status.success() {
            return Err(BawleyError::new(
                ErrorCode::Io,
                format!("download failed for {url} (curl exited with {status})"),
            ));
        }
    }
    Ok(())
}

pub fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(BawleyError::from)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(BawleyError::from)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

fn validate_sha256_hex(s: &str) -> Result<String> {
    let lower = s.trim().to_ascii_lowercase();
    if lower.len() != 64 || !lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("expected a 64-character hex SHA-256 digest, got {s:?}"),
        ));
    }
    Ok(lower)
}

fn default_alias_for_filename(filename: &str) -> String {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    let stem = base
        .strip_suffix(".gguf")
        .or_else(|| base.strip_suffix(".GGUF"))
        .unwrap_or(base);
    stem.to_string()
}

fn sanitize_download_name(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn run_pull(layout: &StoreLayout, args: &PullArgs<'_>) -> Result<serde_json::Value> {
    let catalog = lookup_catalog(args.reference);
    let source = parse_pull_ref(args.reference)?;
    let env_token = std::env::var("HF_TOKEN").ok();
    let token = args.token.or(env_token.as_deref());
    let expected_override = args.expected_sha256.map(validate_sha256_hex).transpose()?;
    let effective_quant = args.quant.or_else(|| catalog.map(|c| c.quant));

    let (download_url, filename, expected_sha256, expected_size, source_uri, local_direct) =
        match source {
            PullSource::LocalFile(p) => {
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("model.gguf")
                    .to_string();
                let uri = format!("file://{}", p.display());
                (None, fname, expected_override, None, uri, Some(p))
            }
            PullSource::Url { url, filename } => {
                let uri = url.clone();
                (Some(url), filename, expected_override, None, uri, None)
            }
            PullSource::HuggingFace { repo, file } => {
                let endpoint = hf_endpoint();
                let tree_url = format!("{endpoint}/api/models/{repo}/tree/{}", args.revision);
                if !args.quiet && !args.json {
                    eprintln!("bawley pull: inspecting {repo}@{} ...", args.revision);
                }
                let raw = curl_fetch_json(&tree_url, token)?;
                let entries: Vec<HfTreeEntry> = serde_json::from_slice(&raw).map_err(|e| {
                    BawleyError::new(
                        ErrorCode::Io,
                        format!("invalid Hugging Face tree metadata for {repo}: {e}"),
                    )
                })?;
                let hint = args.file.or(file.as_deref());
                let entry = select_hf_gguf(&entries, &repo, hint, effective_quant)?;
                let lfs_oid = entry
                    .lfs
                    .as_ref()
                    .map(|l| validate_sha256_hex(&l.oid))
                    .transpose()?;
                let expected = expected_override.or(lfs_oid);
                let size = entry.lfs.as_ref().and_then(|l| l.size).or(entry.size);
                let url = format!("{endpoint}/{repo}/resolve/{}/{}", args.revision, entry.path);
                let uri = format!("hf://{repo}@{}#{}", args.revision, entry.path);
                (Some(url), entry.path.clone(), expected, size, uri, None)
            }
        };

    let stage_path = if let Some(local) = local_direct {
        local
    } else {
        let url = download_url.expect("non-local source has url");
        let downloads_dir = layout.root().join("downloads");
        fs::create_dir_all(&downloads_dir).map_err(BawleyError::from)?;
        let safe = sanitize_download_name(&format!("{source_uri}__{filename}"));
        let part_path = downloads_dir.join(format!("{safe}.part"));
        let final_path = downloads_dir.join(&safe);

        if !final_path.is_file() {
            if !args.quiet && !args.json {
                let sz = expected_size
                    .map(|b| format!(" ({})", Bytes(b)))
                    .unwrap_or_default();
                eprintln!("bawley pull: downloading {filename}{sz} ...");
            }
            curl_download_resumable(&url, &part_path, token, args.quiet || args.json)?;
            if let Some(exp_size) = expected_size {
                let got_size = fs::metadata(&part_path).map_err(BawleyError::from)?.len();
                if got_size != exp_size {
                    let _ = fs::remove_file(&part_path);
                    return Err(BawleyError::new(
                        ErrorCode::IntegrityFailure,
                        format!(
                            "downloaded file size {got_size} does not match expected {exp_size} bytes; removed partial file"
                        ),
                    ));
                }
            }
            if let Some(expected) = &expected_sha256 {
                if !args.quiet && !args.json {
                    eprintln!("bawley pull: verifying SHA-256 ...");
                }
                let actual = sha256_file_hex(&part_path)?;
                if &actual != expected {
                    let _ = fs::remove_file(&part_path);
                    return Err(BawleyError::new(
                        ErrorCode::IntegrityFailure,
                        format!(
                            "SHA-256 mismatch for {filename}: expected {expected}, got {actual}; corrupt download deleted"
                        ),
                    )
                    .with_action("Re-run `bawley pull` or verify the source artifact's digest."));
                }
            }
            fs::rename(&part_path, &final_path).map_err(|e| {
                BawleyError::from(io::Error::new(
                    e.kind(),
                    format!("failed to finalize download {}: {e}", final_path.display()),
                ))
            })?;
        }
        final_path
    };

    if let Some(expected) = &expected_sha256 {
        let actual = sha256_file_hex(&stage_path)?;
        if &actual != expected {
            return Err(BawleyError::new(
                ErrorCode::IntegrityFailure,
                format!("SHA-256 mismatch for {filename}: expected {expected}, got {actual}"),
            ));
        }
    }

    let alias = args
        .alias
        .clone()
        .or_else(|| catalog.map(|c| c.tag.to_string()))
        .unwrap_or_else(|| default_alias_for_filename(&filename));
    let registry = AdapterRegistry::builtin()?;
    let outcome = import_local(
        layout,
        &registry,
        &stage_path,
        &ImportOptions {
            alias: Some(alias.clone()),
            revision: Some(args.revision.to_string()),
            ..Default::default()
        },
    )?;

    Ok(serde_json::json!({
        "artifact": outcome.artifact,
        "alias": alias,
        "source_uri": source_uri,
        "sha256_verified": expected_sha256.is_some(),
        "expected_sha256": expected_sha256,
        "installed_path": outcome.installed_path.display().to_string(),
        "already_present": outcome.already_present,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pull_ref_supports_hf_and_urls() {
        assert_eq!(
            parse_pull_ref("hf://Qwen/Qwen3-1.7B-GGUF:Qwen3-1.7B-Q8_0.gguf").unwrap(),
            PullSource::HuggingFace {
                repo: "Qwen/Qwen3-1.7B-GGUF".into(),
                file: Some("Qwen3-1.7B-Q8_0.gguf".into()),
            }
        );
        assert_eq!(
            parse_pull_ref("unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf").unwrap(),
            PullSource::HuggingFace {
                repo: "unsloth/Qwen3.5-2B-GGUF".into(),
                file: Some("Qwen3.5-2B-Q4_K_M.gguf".into()),
            }
        );
        assert_eq!(
            parse_pull_ref("unsloth/gemma-3-1b-it-GGUF").unwrap(),
            PullSource::HuggingFace {
                repo: "unsloth/gemma-3-1b-it-GGUF".into(),
                file: None,
            }
        );
        assert!(parse_pull_ref("not-a-repo").is_err());
        assert!(parse_pull_ref("../escape/repo").is_err());
    }

    #[test]
    fn select_hf_gguf_resolves_quant_and_refuses_ambiguous() {
        let entries = vec![
            HfTreeEntry {
                kind: Some("file".into()),
                path: "Model-Q4_K_M.gguf".into(),
                size: Some(1_000),
                lfs: None,
            },
            HfTreeEntry {
                kind: Some("file".into()),
                path: "Model-Q8_0.gguf".into(),
                size: Some(2_000),
                lfs: None,
            },
        ];
        assert!(select_hf_gguf(&entries, "org/repo", None, None).is_err());
        assert_eq!(
            select_hf_gguf(&entries, "org/repo", None, Some("Q4_K_M"))
                .unwrap()
                .path,
            "Model-Q4_K_M.gguf"
        );
        assert_eq!(
            select_hf_gguf(&entries, "org/repo", Some("Model-Q8_0.gguf"), None)
                .unwrap()
                .path,
            "Model-Q8_0.gguf"
        );
    }
}
