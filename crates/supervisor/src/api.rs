//! Local control and inference API (FR-13).
//!
//! Loopback-only HTTP with a generated bearer credential (0600 file),
//! Host/Origin validation, strict request schemas that reject unsupported
//! fields explicitly, SSE streaming, cancellation via client disconnect or
//! the control endpoint, and typed error bodies. Administrative operations
//! live on the authenticated control surface; installing models or reading
//! arbitrary paths is not callable through the inference schema.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;

use chine_manifest::error::{ChineError, ErrorCode};
use chine_manifest::ids::{now_unix_ms, secure_random_hex};

use crate::bundle::{ChatMessageSpec, ChatRole, RequestMode, RequestSpec};
use crate::runtime::{RunEvent, Runtime};

pub const DEFAULT_PORT: u16 = 8378;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_CONNECTIONS: usize = 16;

// ---- request schemas (strict: unknown fields are rejected explicitly) ----

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Ollama-style keep-alive for the serving model from this request on:
    /// a duration (`"5m"`), seconds, `0` (unload right after) or negative /
    /// `"forever"` (keep loaded). Extension field (ADR-012 step 4).
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
    /// LM Studio-style idle TTL in seconds (an alias of `keep_alive`).
    #[serde(default)]
    pub ttl: Option<serde_json::Value>,
}

/// The request's keep-alive (`keep_alive` or `ttl`, never both).
fn request_keep_alive(
    keep_alive: Option<&serde_json::Value>,
    ttl: Option<&serde_json::Value>,
) -> Result<Option<Option<std::time::Duration>>, ChineError> {
    match (keep_alive, ttl) {
        (Some(_), Some(_)) => Err(ChineError::new(
            ErrorCode::InvalidRequest,
            "set keep_alive or ttl, not both",
        )),
        (Some(k), None) => crate::runtime::keep_alive_from_json(k).map(Some),
        (None, Some(t)) => match t.as_f64() {
            Some(secs) if secs >= 0.0 => crate::runtime::keep_alive_from_json(t).map(Some),
            _ => Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "ttl must be a non-negative number of seconds",
            )),
        },
        (None, None) => Ok(None),
    }
}

/// Body of `/control/load` and `/control/unload`.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelControlRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    ttl: Option<serde_json::Value>,
}

fn validate_chat_request(req: &ChatCompletionRequest) -> Result<(), ChineError> {
    if req.messages.is_empty() {
        return Err(ChineError::new(
            ErrorCode::InvalidRequest,
            "messages must contain at least one message",
        ));
    }
    for m in &req.messages {
        match m.role.as_str() {
            "system" | "user" | "assistant" => {}
            other => {
                return Err(ChineError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "role {other:?} is not supported; supported roles: system, user, assistant"
                    ),
                ))
            }
        }
    }
    if let Some(t) = req.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "temperature must be within 0.0..=2.0",
            ));
        }
    }
    if let Some(p) = req.top_p {
        if !(0.0..=1.0).contains(&p) {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "top_p must be within 0.0..=1.0",
            ));
        }
    }
    if let Some(stop) = &req.stop {
        if stop.len() > 4 {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "at most 4 stop sequences are supported",
            ));
        }
        if stop.iter().any(|s| s.is_empty()) {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "stop sequences must be non-empty",
            ));
        }
    }
    if let Some(0) = req.max_tokens {
        return Err(ChineError::new(
            ErrorCode::InvalidRequest,
            "max_tokens must be positive",
        ));
    }
    Ok(())
}

// ---- HTTP plumbing ----

struct HttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn read_request(stream: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, ChineError> {
    let mut request_line = String::new();
    match stream.read_line(&mut request_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err(ChineError::from(e)),
    }
    let request_line = request_line.trim_end();
    let mut parts = request_line.split(' ');
    let (method, path) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(p), Some(v)) if v.starts_with("HTTP/1.") => (m.to_string(), p.to_string()),
        _ => {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "malformed request line",
            ))
        }
    };
    if path.len() > 2048 {
        return Err(ChineError::new(
            ErrorCode::InvalidRequest,
            "request path is too long",
        ));
    }
    let mut headers = BTreeMap::new();
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        stream.read_line(&mut line).map_err(ChineError::from)?;
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                "request headers exceed the size cap",
            ));
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    // Body: Content-Length only; chunked transfer is not part of the subset.
    let mut body = Vec::new();
    if let Some(te) = headers.get("transfer-encoding") {
        return Err(ChineError::new(
            ErrorCode::InvalidRequest,
            format!("transfer-encoding {te:?} is not supported; use content-length"),
        ));
    }
    if let Some(len) = headers.get("content-length") {
        let len: usize = len
            .parse()
            .map_err(|_| ChineError::new(ErrorCode::InvalidRequest, "invalid content-length"))?;
        if len > MAX_BODY_BYTES {
            return Err(ChineError::new(
                ErrorCode::InvalidRequest,
                format!("request body exceeds {MAX_BODY_BYTES} bytes"),
            ));
        }
        body.resize(len, 0);
        stream.read_exact(&mut body).map_err(ChineError::from)?;
    }
    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn respond_json(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    value: &serde_json::Value,
) -> std::io::Result<()> {
    let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()
}

fn respond_error(stream: &mut TcpStream, err: &ChineError) {
    let status = match err.code() {
        ErrorCode::InvalidRequest => 400,
        ErrorCode::QueueFull => 429,
        ErrorCode::Cancelled => 499,
        ErrorCode::UnsupportedArchitecture
        | ErrorCode::UnsupportedQuantization
        | ErrorCode::ContextExceedsBudget => 422,
        ErrorCode::WorkerFailed | ErrorCode::Internal => 500,
        ErrorCode::MemoryPressurePause => 503,
        _ => 500,
    };
    let _ = respond_json(stream, status, "error", &err.to_json());
}

// ---- authentication ----

/// Load or create the local API credential. The file lives in the store's
/// control directory with user-only permissions and is never logged.
pub fn load_or_create_token(control_dir: &std::path::Path) -> Result<String, ChineError> {
    std::fs::create_dir_all(control_dir).map_err(ChineError::from)?;
    let path = control_dir.join("api-token");
    if path.exists() {
        let token = std::fs::read_to_string(&path).map_err(ChineError::from)?;
        let token = token.trim().to_string();
        if !token.is_empty() {
            return Ok(token);
        }
    }
    let token = secure_random_hex(32)?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &token).map_err(ChineError::from)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
            .map_err(ChineError::from)?;
    }
    std::fs::rename(&tmp, &path).map_err(ChineError::from)?;
    Ok(token)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---- server ----

pub struct ApiServer {
    runtime: Arc<Runtime>,
    token: String,
    listener: TcpListener,
    conn_count: Arc<AtomicU64>,
}

impl ApiServer {
    pub fn bind(
        runtime: Arc<Runtime>,
        port: u16,
        token: Option<String>,
    ) -> Result<Self, ChineError> {
        let token = match token {
            Some(t) => t,
            None => load_or_create_token(&runtime.layout.control_dir())?,
        };
        // Loopback only, by construction (PRD §16).
        let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| {
            ChineError::new(
                ErrorCode::InvalidConfiguration,
                format!("cannot bind 127.0.0.1:{port}: {e}"),
            )
            .with_source(e)
        })?;
        Ok(Self {
            runtime,
            token,
            listener,
            conn_count: Arc::new(AtomicU64::new(0)),
        })
    }

    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.listener
            .local_addr()
            .unwrap_or_else(|_| "127.0.0.1:0".parse().expect("literal"))
    }

    /// Serve until `shutdown` is set. One accept loop plus bounded
    /// per-connection threads.
    pub fn serve(self, shutdown: Arc<AtomicBool>) -> Result<(), ChineError> {
        self.listener
            .set_nonblocking(true)
            .map_err(ChineError::from)?;
        while !shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    // BSD sockets inherit O_NONBLOCK from the listener; a
                    // non-blocking connection fails reads with EAGAIN when
                    // a client's bytes arrive after the headers. Connection
                    // threads use blocking I/O bounded by read timeouts.
                    if let Err(e) = stream.set_nonblocking(false) {
                        return Err(ChineError::from(e));
                    }
                    if self.conn_count.load(Ordering::Relaxed) >= MAX_CONNECTIONS as u64 {
                        let mut s = stream;
                        let err = ChineError::new(
                            ErrorCode::QueueFull,
                            "too many concurrent connections",
                        );
                        respond_error(&mut s, &err);
                        continue;
                    }
                    let runtime = self.runtime.clone();
                    let token = self.token.clone();
                    let count = self.conn_count.clone();
                    count.fetch_add(1, Ordering::Relaxed);
                    std::thread::Builder::new()
                        .name("chine-http".into())
                        .spawn(move || {
                            let _guard = ConnGuard(count);
                            let _ = handle_connection(runtime, token, stream);
                        })
                        .map_err(ChineError::from)?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    use std::os::unix::io::AsRawFd;
                    let mut pfd = libc::pollfd {
                        fd: self.listener.as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // Wake immediately on any incoming TCP connection, or every
                    // 50 ms to observe `shutdown` without busy-spinning.
                    // SAFETY: `pfd` points to a valid single `pollfd` for the live listener fd.
                    unsafe {
                        libc::poll(&mut pfd, 1, 50);
                    }
                }
                Err(e) => return Err(ChineError::from(e)),
            }
        }
        Ok(())
    }
}

struct ConnGuard(Arc<AtomicU64>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

fn handle_connection(
    runtime: Arc<Runtime>,
    token: String,
    stream: TcpStream,
) -> Result<(), ChineError> {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .map_err(ChineError::from)?;
    let mut reader = BufReader::new(stream.try_clone().map_err(ChineError::from)?);
    let mut stream = stream;
    let request = match read_request(&mut reader) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) => {
            respond_error(&mut stream, &e);
            return Ok(());
        }
    };

    // Host validation.
    if let Some(host) = request.headers.get("host") {
        let host_ok = host == "127.0.0.1"
            || host.starts_with("127.0.0.1:")
            || host == "localhost"
            || host.starts_with("localhost:");
        if !host_ok {
            respond_error(
                &mut stream,
                &ChineError::new(
                    ErrorCode::InvalidRequest,
                    format!("Host {host:?} is not accepted; bind is loopback-only"),
                ),
            );
            return Ok(());
        }
    } else {
        respond_error(
            &mut stream,
            &ChineError::new(ErrorCode::InvalidRequest, "Host header is required"),
        );
        return Ok(());
    }
    // Origin: CORS is off.
    if let Some(origin) = request.headers.get("origin") {
        if origin != "null" {
            respond_error(
                &mut stream,
                &ChineError::new(
                    ErrorCode::InvalidRequest,
                    "cross-origin requests are not enabled",
                ),
            );
            return Ok(());
        }
    }

    let path = request.path.split('?').next().unwrap_or("").to_string();

    // Public health probe (no auth, no data).
    if request.method == "GET" && path == "/healthz" {
        let _ = respond_json(&mut stream, 200, "OK", &serde_json::json!({"status":"ok"}));
        return Ok(());
    }

    // Everything else requires the bearer token.
    let authorized = request
        .headers
        .get("authorization")
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|presented| constant_time_eq(presented.as_bytes(), token.as_bytes()))
        .unwrap_or(false);
    if !authorized {
        let _ = respond_json(
            &mut stream,
            401,
            "Unauthorized",
            &serde_json::json!({
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "missing or invalid bearer token",
                    "action": "Read the token from the control directory api-token file."
                }
            }),
        );
        return Ok(());
    }

    match (request.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let models = list_models(&runtime);
            let _ = respond_json(&mut stream, 200, "OK", &models);
            Ok(())
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(runtime, stream, &request.body);
            Ok(())
        }
        ("GET", "/control/status") => {
            let status = runtime.status();
            let _ = respond_json(
                &mut stream,
                200,
                "OK",
                &serde_json::to_value(status).unwrap_or_else(|_| serde_json::json!({})),
            );
            Ok(())
        }
        ("POST", "/control/load") => {
            match control_load(&runtime, &request.body) {
                Ok(v) => {
                    let _ = respond_json(&mut stream, 200, "OK", &v);
                }
                Err(e) => respond_error(&mut stream, &e),
            }
            Ok(())
        }
        ("POST", "/control/unload") => {
            // Unload one model ({"model": ...}) or every idle model now
            // (ADR-012 step 4). A running generation is never interrupted:
            // its worker is busy.
            let target = match parse_control(&request.body) {
                Ok(c) => c.model,
                Err(e) => {
                    respond_error(&mut stream, &e);
                    return Ok(());
                }
            };
            let unloaded = match target {
                Some(model) => match runtime.resolve_artifact(&model) {
                    Ok((artifact, _)) => runtime.unload_model(artifact.artifact_id.as_str()),
                    Err(e) => {
                        respond_error(&mut stream, &e);
                        return Ok(());
                    }
                },
                None => runtime.unload_idle(),
            };
            match unloaded {
                Some(n) => {
                    let _ =
                        respond_json(&mut stream, 200, "OK", &serde_json::json!({"unloaded": n}));
                }
                None => respond_error(
                    &mut stream,
                    &ChineError::new(
                        ErrorCode::QueueFull,
                        "a generation is running; its model is not idle",
                    )
                    .with_action("Retry after the active request finishes, or cancel it first."),
                ),
            }
            Ok(())
        }
        ("POST", "/control/cancel") => {
            let cancelled = runtime.cancel_active();
            let _ = respond_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"cancelled": cancelled}),
            );
            Ok(())
        }
        ("GET", "/control/bench/latest") => {
            match latest_bench(&runtime) {
                Ok(value) => {
                    let _ = respond_json(&mut stream, 200, "OK", &value);
                }
                Err(e) => respond_error(&mut stream, &e),
            }
            Ok(())
        }
        _ => {
            respond_error(
                &mut stream,
                &ChineError::new(
                    ErrorCode::InvalidRequest,
                    format!("no route for {} {path}", request.method),
                ),
            );
            Ok(())
        }
    }
}

fn parse_control(body: &[u8]) -> Result<ModelControlRequest, ChineError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(ModelControlRequest::default());
    }
    serde_json::from_slice(body).map_err(|e| {
        ChineError::new(
            ErrorCode::InvalidRequest,
            format!("control body must be {{\"model\", \"keep_alive\" | \"ttl\"}}: {e}"),
        )
    })
}

/// `POST /control/load {"model", "keep_alive"?}`: load (or keep) a model
/// under the same admission as a request, and set its keep-alive.
fn control_load(runtime: &Arc<Runtime>, body: &[u8]) -> Result<serde_json::Value, ChineError> {
    let c = parse_control(body)?;
    let model = c
        .model
        .ok_or_else(|| ChineError::new(ErrorCode::InvalidRequest, "load needs a model"))?;
    let keep_alive = request_keep_alive(c.keep_alive.as_ref(), c.ttl.as_ref())?;
    let (artifact, adapter) = runtime.resolve_artifact(&model)?;
    let plan = runtime.plan_for(
        &artifact,
        &adapter,
        runtime.default_budget,
        runtime.default_context,
        runtime.default_max_output,
    )?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;
    let artifact_ref = chine_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    runtime.preload(&plan, &artifact_ref, keep_alive)?;
    let loaded = runtime
        .status()
        .loaded_models
        .into_iter()
        .find(|m| m.artifact_id == artifact.artifact_id.as_str());
    Ok(serde_json::json!({"loaded": loaded}))
}

fn list_models(runtime: &Runtime) -> serde_json::Value {
    let mut data = Vec::new();
    let aliases = chine_store::aliases::AliasRegistry::load(&runtime.layout).unwrap_or_default();
    let reverse: BTreeMap<&str, &String> = aliases
        .aliases
        .iter()
        .map(|(a, id)| (id.as_str(), a))
        .collect();
    if let Ok(manifests) = chine_store::aliases::list_manifests(&runtime.layout) {
        for m in manifests {
            let id = m.artifact_id.as_str();
            data.push(serde_json::json!({
                "id": id,
                "object": "model",
                "created": m.created_unix_ms / 1000,
                "owned_by": "chine",
                "chine": {
                    "alias": reverse.get(id).map(|a| a.as_str()),
                    "arch_id": m.arch_id,
                    "quant_label": m.quant_label,
                    "file_bytes": m.file_bytes,
                    "context_length": m.advertised_context_length,
                    "adapter_certification": runtime.registry.find(
                        m.arch_id.as_deref().unwrap_or("")).map(|a| a.certification_state()),
                }
            }));
        }
    }
    serde_json::json!({"object": "list", "data": data})
}

fn latest_bench(runtime: &Runtime) -> Result<serde_json::Value, ChineError> {
    let dir = runtime.layout.bench_dir();
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|e| e == "json").unwrap_or(false) {
                if let Ok(meta) = entry.metadata() {
                    let t = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
                    if newest.as_ref().map(|(bt, _)| t > *bt).unwrap_or(true) {
                        newest = Some((t, path));
                    }
                }
            }
        }
    }
    match newest {
        Some((_, path)) => {
            let bytes = std::fs::read(&path).map_err(ChineError::from)?;
            serde_json::from_slice(&bytes).map_err(|e| {
                chine_manifest::error::json_error(
                    e,
                    ErrorCode::IntegrityFailure,
                    "benchmark record",
                )
            })
        }
        None => Err(ChineError::new(
            ErrorCode::InvalidRequest,
            "no benchmark runs recorded yet",
        )),
    }
}

fn handle_chat_completions(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let request: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            // Strict schemas: unknown/unsupported fields are rejected
            // explicitly, with the supported subset stated.
            let err = ChineError::new(
                ErrorCode::InvalidRequest,
                format!("request does not match the supported chat-completions subset: {e}"),
            )
            .with_action(
                "Supported fields: model, messages[{role,content}], stream, max_tokens, temperature, top_p, stop, seed; extensions keep_alive, ttl.",
            );
            respond_error(&mut stream, &err);
            return;
        }
    };
    if let Err(e) = validate_chat_request(&request) {
        respond_error(&mut stream, &e);
        return;
    }
    let keep_alive = match request_keep_alive(request.keep_alive.as_ref(), request.ttl.as_ref()) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };

    // B1 order: resolve the model bundle (tokenizer + template), render the
    // model-specific chat prompt, tokenize it, count the actual prompt
    // tokens, validate the context/output allowance — and only then admit a
    // plan and execute under the typed request.
    let (artifact, adapter) = match runtime.resolve_artifact(&request.model) {
        Ok(v) => v,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let bundle = match runtime.open_bundle(&artifact) {
        Ok(b) => b,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let max_tokens = request.max_tokens.unwrap_or(runtime.default_max_output);
    let sampling = chine_backend::SamplingPolicy {
        temperature: request.temperature.unwrap_or(0.0) as f32,
        top_p: request.top_p.map(|p| p as f32),
    };
    let stop = request.stop.clone().unwrap_or_default();
    let seed = request.seed.unwrap_or_else(now_unix_ms);
    let messages: Vec<ChatMessageSpec> = request
        .messages
        .iter()
        .map(|m| ChatMessageSpec {
            role: ChatRole::parse(&m.role).expect("validated role"),
            content: m.content.clone(),
        })
        .collect();
    let spec = {
        let bundle_guard = bundle.lock().expect("bundle lock");
        match RequestSpec::chat(
            &bundle_guard,
            messages,
            max_tokens,
            stop,
            seed,
            sampling,
            request.stream,
            runtime.default_context,
        ) {
            Ok(s) => s,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        }
    };

    let plan = match runtime.plan_for(
        &artifact,
        &adapter,
        runtime.default_budget,
        runtime.default_context,
        max_tokens,
    ) {
        Ok(p) => p,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    if let Err(e) = runtime.plan_admitted(&plan) {
        respond_error(&mut stream, &e);
        return;
    }
    if let Err(e) = runtime.admit_engine(&plan) {
        respond_error(&mut stream, &e);
        return;
    }

    let ticket = match runtime.submit() {
        Ok(t) => t,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let artifact_ref = chine_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let run = match runtime.start_run(
        &ticket,
        plan.clone(),
        artifact_ref,
        crate::runtime::RunRequest {
            prompt_tokens: spec.prompt_tokens.clone(),
            max_output_tokens: spec.max_output_tokens,
            stop: spec.stop.clone(),
            seed: spec.seed,
            sampling: spec.sampling,
            ignore_eos: false,
            keep_alive,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };

    let meta = CompletionMeta {
        completion_id: format!("chatcmpl-{}", &run.request_id[4..]),
        created: now_unix_ms() / 1000,
        model: request.model.clone(),
        plan: plan.clone(),
        spec,
    };

    if meta.spec.stream {
        stream_sse(&mut stream, &runtime, &run, &meta);
    } else {
        collect_json(&mut stream, &runtime, &run, &meta);
    }
}

/// Per-request metadata shared by the JSON and SSE serializers.
struct CompletionMeta {
    completion_id: String,
    created: u64,
    model: String,
    plan: chine_manifest::plan::ExecutionPlan,
    spec: RequestSpec,
}

fn chine_extension(
    identity: &chine_manifest::records::EngineIdentity,
    meta: &CompletionMeta,
    run: &crate::runtime::ActiveRun,
) -> serde_json::Value {
    let mode = match &meta.spec.mode {
        RequestMode::Chat { template, .. } => serde_json::json!({
            "kind": "chat",
            "chat_template": template,
        }),
        RequestMode::Raw { .. } => serde_json::json!({"kind": "raw"}),
    };
    serde_json::json!({
        "request_id": run.request_id,
        "plan_id": meta.plan.plan_id.as_str(),
        "mode": meta.plan.mode.as_str(),
        "planned_engine": meta.plan.engine.engine,
        "engine_availability": meta.plan.engine.availability,
        "backend": identity.engine,
        "certified": identity.certified,
        "confidence": meta.plan.confidence,
        "performance_class": meta.plan.performance_class,
        "synthetic_output": chine_backend::is_synthetic_engine(&identity.engine),
        "tokenizer": meta.spec.tokenizer_label,
        "prompt": mode,
        "prompt_tokens": meta.spec.prompt_tokens.len(),
        "sampling": {
            "temperature": meta.spec.sampling.temperature,
            "top_p": meta.spec.sampling.top_p,
            "greedy": meta.spec.sampling.is_greedy(),
            "seed": meta.spec.seed,
        },
    })
}

fn collect_json(
    stream: &mut TcpStream,
    runtime: &Runtime,
    run: &crate::runtime::ActiveRun,
    meta: &CompletionMeta,
) {
    let mut text = String::new();
    loop {
        match run.events.recv() {
            Ok(RunEvent::Token { text: t, .. }) => {
                text.push_str(&t);
            }
            Ok(RunEvent::State(_)) => {}
            Ok(RunEvent::Done {
                reason,
                committed,
                generated,
                timing: _,
            }) => {
                // The load completed before Done: read the run-scoped
                // snapshot, never the busy worker's lock.
                let identity = run
                    .identity
                    .get()
                    .cloned()
                    .unwrap_or_else(|| runtime.declared_identity());
                let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
                let body = serde_json::json!({
                    "id": meta.completion_id,
                    "object": "chat.completion",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": normalize_finish(&reason),
                    }],
                    "usage": {
                        // Actual tokenized prompt; visible-token completion
                        // count from the worker's own accounting.
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": committed,
                        "total_tokens": prompt_tokens + committed,
                    },
                    "chine": chine_extension(&identity, meta, run),
                });
                let mut body = body;
                body["chine"]["generated_tokens"] = serde_json::json!(generated);
                let _ = respond_json(stream, 200, "OK", &body);
                return;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                let err = ChineError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action);
                respond_error(stream, &err);
                return;
            }
            Err(_) => {
                let err = ChineError::new(
                    ErrorCode::WorkerFailed,
                    "run event stream closed unexpectedly",
                );
                respond_error(stream, &err);
                return;
            }
        }
    }
}

fn normalize_finish(reason: &str) -> serde_json::Value {
    match reason {
        "length" => serde_json::json!("length"),
        "cancelled" => serde_json::json!("cancelled"),
        _ => serde_json::json!("stop"),
    }
}

fn stream_sse(
    stream: &mut TcpStream,
    runtime: &Runtime,
    run: &crate::runtime::ActiveRun,
    meta: &CompletionMeta,
) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).is_err() {
        run.request_cancel();
        return;
    }
    let _ = stream.flush();

    let mut first = true;
    // The engine identity is read from the run-scoped snapshot exactly
    // once, at the first content chunk.
    let mut identity: Option<chine_manifest::records::EngineIdentity> = None;
    let mut role_sent = false;
    loop {
        match run.events.recv() {
            Ok(RunEvent::State(_state)) => {
                // State transitions are reflected in the extension object of
                // the next chunk rather than as separate SSE events to stay
                // within the OpenAI subset.
            }
            Ok(RunEvent::Token { index: _, text }) => {
                if first {
                    // First content chunk also carries the role delta.
                    let _ = first;
                    first = false;
                }
                // Read the resolved identity from the run-scoped snapshot
                // once (it is published after the load, before any token).
                // Querying the worker here would deadlock against the
                // generation lock once the event channel fills (Gate B
                // review finding 1).
                let identity = identity.get_or_insert_with(|| {
                    run.identity
                        .get()
                        .cloned()
                        .unwrap_or_else(|| runtime.declared_identity())
                });
                let chunk = serde_json::json!({
                    "id": meta.completion_id,
                    "object": "chat.completion.chunk",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "delta": if !role_sent {
                            role_sent = true;
                            serde_json::json!({"role": "assistant", "content": text})
                        } else {
                            serde_json::json!({"content": text})
                        },
                        "finish_reason": serde_json::Value::Null,
                    }],
                    "chine": {
                        "request_id": run.request_id,
                        "backend": identity.engine,
                        "synthetic_output": chine_backend::is_synthetic_engine(&identity.engine),
                    },
                });
                if write_sse(stream, &chunk.to_string()).is_err() {
                    // Client disconnected: prompt cancellation, never fake it.
                    run.request_cancel();
                    return;
                }
            }
            Ok(RunEvent::Done {
                reason,
                committed,
                generated,
                timing: _,
            }) => {
                let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
                let chunk = serde_json::json!({
                    "id": meta.completion_id,
                    "object": "chat.completion.chunk",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": normalize_finish(&reason),
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": committed,
                        "total_tokens": prompt_tokens + committed,
                    },
                    "chine": {
                        "request_id": run.request_id,
                        "plan_id": meta.plan.plan_id.as_str(),
                        "committed_tokens": committed,
                        "generated_tokens": generated,
                    },
                });
                let _ = write_sse(stream, &chunk.to_string());
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                runtime.logger.info(
                    "SSE_DONE",
                    [("request_id".to_string(), serde_json::json!(run.request_id))]
                        .into_iter()
                        .collect(),
                );
                return;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                let err = ChineError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action);
                let _ = write_sse(stream, &err.to_json().to_string());
                let _ = stream.write_all(b"data: [DONE]\n\n");
                let _ = stream.flush();
                return;
            }
            Err(_) => return,
        }
    }
}

fn write_sse(stream: &mut TcpStream, json: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(json.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

/// Format the token file path for display; the token value itself is never
/// printed.
pub fn token_file_path(runtime: &Runtime) -> PathBuf {
    runtime.layout.control_dir().join("api-token")
}

#[cfg(test)]
mod tests {
    #[test]
    fn request_keep_alive_accepts_ollama_and_lm_studio_forms() {
        use std::time::Duration;
        let ka = |k: Option<serde_json::Value>, t: Option<serde_json::Value>| {
            super::request_keep_alive(k.as_ref(), t.as_ref())
        };
        let j = |v: serde_json::Value| Some(v);
        assert_eq!(ka(None, None).unwrap(), None, "unset leaves the model's");
        assert_eq!(
            ka(j("5m".into()), None).unwrap(),
            Some(Some(Duration::from_secs(300)))
        );
        assert_eq!(
            ka(j(30.into()), None).unwrap(),
            Some(Some(Duration::from_secs(30)))
        );
        assert_eq!(ka(j(0.into()), None).unwrap(), Some(Some(Duration::ZERO)));
        assert_eq!(
            ka(j((-1).into()), None).unwrap(),
            Some(None),
            "negative keeps"
        );
        assert_eq!(ka(j("forever".into()), None).unwrap(), Some(None));
        assert_eq!(
            ka(None, j(120.into())).unwrap(),
            Some(Some(Duration::from_secs(120)))
        );
        assert!(ka(j("5m".into()), j(5.into())).is_err(), "not both");
        assert!(ka(None, j((-1).into())).is_err(), "ttl is non-negative");
        assert!(ka(j("soon".into()), None).is_err());
        assert!(ka(j(true.into()), None).is_err());
        assert!(ka(j(1e12.into()), None).is_err(), "bounded");
    }

    use super::*;
    use crate::runtime::RuntimeOptions;
    use chine_manifest::testing::{write_synthetic, SyntheticConfig};
    use chine_manifest::units::Bytes;
    use chine_store::layout::StoreLayout;

    fn test_server() -> (tempfile::TempDir, Arc<Runtime>, ApiServer, String) {
        let dir = tempfile::tempdir().unwrap();
        let layout = StoreLayout::open(dir.path().join("store"));
        let src = dir.path().join("m.gguf");
        write_synthetic(&src, &SyntheticConfig::tiny_qwen3()).unwrap();
        let registry = chine_manifest::adapter::AdapterRegistry::builtin().unwrap();
        chine_store::import::import_local(
            &layout,
            &registry,
            &src,
            &chine_store::import::ImportOptions {
                alias: Some("local".into()),
                ..Default::default()
            },
        )
        .unwrap();
        let runtime = Runtime::open(RuntimeOptions {
            data_dir: Some(layout.root().to_path_buf()),
            engine_mode: crate::runtime::EngineMode::InProcess,
            queue_capacity: 4,
            default_budget: Some(Bytes::parse("2GiB").unwrap()),
            default_context: 2048,
            default_max_output: 64,
            governor_poll: Duration::from_millis(200),
            monitor: true,
            allow_test_engine: true,
            ..Default::default()
        })
        .unwrap();
        let server = ApiServer::bind(runtime.clone(), 0, None).unwrap();
        let token = server.token.clone();
        (dir, runtime, server, token)
    }

    fn raw_request(addr: std::net::SocketAddr, req: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = stream.read_to_string(&mut out);
        out
    }

    #[test]
    fn auth_host_and_origin_are_enforced() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let handle = {
            let shutdown = Arc::new(AtomicBool::new(false));
            let s2 = shutdown.clone();
            let h = std::thread::spawn(move || server.serve(s2));
            (h, shutdown)
        };

        // No token: 401.
        let resp = raw_request(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert!(resp.contains("401"), "{resp}");

        // Bad host: rejected.
        let resp = raw_request(
            addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: evil.example\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(resp.contains("400"), "{resp}");

        // Origin set: rejected.
        let resp = raw_request(
            addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://example.com\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(resp.contains("400"), "{resp}");

        // Authorized: lists the model.
        let resp = raw_request(
            addr,
            &format!(
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            ),
        );
        assert!(resp.contains("200"), "{resp}");
        assert!(resp.contains("\"object\":\"list\""), "{resp}");
        assert!(resp.contains("qwen3"), "{resp}");

        handle.1.store(true, Ordering::Relaxed);
        let _ = handle.0.join();
        runtime.shutdown();
    }

    #[test]
    fn chat_completions_streams_and_finishes() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
            "stream": false
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = raw_request(addr, &req);
        assert!(resp.contains("200"), "{resp}");
        assert!(resp.contains("[ref:0]"), "{resp}");
        assert!(resp.contains("\"synthetic_output\":true"), "{resp}");

        // Unsupported field: explicit rejection.
        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function"}]
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = raw_request(addr, &req);
        assert!(resp.contains("400"), "{resp}");
        assert!(resp.contains("INVALID_REQUEST"), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn sse_streams_chunks_until_done() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "stream please"}],
            "max_tokens": 4,
            "stream": true
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let resp = raw_request(addr, &req);
        assert!(resp.contains("text/event-stream"), "{resp}");
        assert!(resp.contains("chat.completion.chunk"), "{resp}");
        assert!(resp.contains("data: [DONE]"), "{resp}");
        assert!(resp.contains("\"finish_reason\":\"length\""), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn token_file_is_created_with_user_only_permissions() {
        let dir = tempfile::tempdir().unwrap();
        let token = load_or_create_token(dir.path()).unwrap();
        assert_eq!(token.len(), 64);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.path().join("api-token"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        let again = load_or_create_token(dir.path()).unwrap();
        assert_eq!(token, again);
    }

    /// Issue a chat-completions request and return the raw HTTP response.
    fn chat_request(addr: std::net::SocketAddr, token: &str, body: &serde_json::Value) -> String {
        let body = body.to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        raw_request(addr, &req)
    }

    #[test]
    fn a_body_arriving_after_the_headers_is_read_not_rejected() {
        // Regression: accepted sockets inherited the listener's O_NONBLOCK
        // on macOS, so a body that arrived after the headers failed the
        // read with EAGAIN (os error 35) and the client got a 500.
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 2
        })
        .to_string();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(head.as_bytes()).unwrap();
        stream.flush().unwrap();
        std::thread::sleep(Duration::from_millis(300));
        stream.write_all(body.as_bytes()).unwrap();
        let mut resp = String::new();
        let _ = stream.read_to_string(&mut resp);
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    fn response_json(resp: &str) -> serde_json::Value {
        let body = resp.split("\r\n\r\n").nth(1).expect("response body");
        serde_json::from_str(body).unwrap_or_else(|e| panic!("not JSON ({e}): {resp}"))
    }

    /// Collect the visible text from an SSE response body.
    fn sse_text(resp: &str) -> String {
        let mut text = String::new();
        for line in resp.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(payload) {
                if let Some(content) = chunk["choices"][0]["delta"]["content"].as_str() {
                    text.push_str(content);
                }
            }
        }
        text
    }

    #[test]
    fn chat_prompts_are_rendered_and_tokenized_with_the_model_contract() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [
                    {"role": "system", "content": "You are terse."},
                    {"role": "user", "content": "hello"}
                ],
                "max_tokens": 3,
                "stream": false
            }),
        );
        assert!(resp.contains("200"), "{resp}");
        let body = response_json(&resp);
        // Usage accounts for the actual rendered+tokenized prompt.
        let prompt_tokens = body["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(prompt_tokens > 0, "{body}");
        assert_eq!(body["usage"]["completion_tokens"], 3);
        assert_eq!(
            body["usage"]["total_tokens"].as_u64().unwrap(),
            prompt_tokens + 3
        );
        // The request is reported as a chat with the recognized template,
        // and greedy by default.
        assert_eq!(body["chine"]["prompt"]["kind"], "chat");
        assert_eq!(body["chine"]["prompt"]["chat_template"], "qwen3-chatml");
        assert_eq!(body["chine"]["sampling"]["greedy"], true);
        assert_eq!(body["chine"]["generated_tokens"], 3);

        // Nonzero temperature is refused by the synthetic engine instead of
        // silently generating greedily.
        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
                "temperature": 1.0
            }),
        );
        assert!(resp.contains("UNAVAILABLE"), "{resp}");
        assert!(!resp.contains("200 OK"), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn streaming_and_non_streaming_agree_and_unicode_roundtrips() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let request = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "héllo 🐎 日本語"}],
            "max_tokens": 4,
        });
        let mut non_stream = request.clone();
        non_stream["stream"] = serde_json::json!(false);
        let mut stream = request.clone();
        stream["stream"] = serde_json::json!(true);

        let resp_a = chat_request(addr, &token, &non_stream);
        let body_a = response_json(&resp_a);
        assert_eq!(body_a["choices"][0]["finish_reason"], "length");
        let text_a = body_a["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string();

        let resp_b = chat_request(addr, &token, &stream);
        assert!(resp_b.contains("text/event-stream"), "{resp_b}");
        let text_b = sse_text(&resp_b);

        assert_eq!(
            text_a, text_b,
            "visible output must be identical across transports"
        );
        // Unicode content tokenized and rendered without loss.
        assert!(
            body_a["usage"]["prompt_tokens"].as_u64().unwrap() > 0,
            "{body_a}"
        );
        assert!(resp_b.contains("\"completion_tokens\":4"), "{resp_b}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn stop_sequences_are_trimmed_from_visible_output() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "stop early"}],
                "max_tokens": 8,
                "stop": ["[ref:2]"]
            }),
        );
        assert!(resp.contains("200"), "{resp}");
        let body = response_json(&resp);
        let text = body["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(text, "[ref:0][ref:1]");
        assert!(!text.contains("[ref:2]"), "stop marker leaked: {text:?}");
        assert_eq!(body["usage"]["completion_tokens"], 2);
        // The stop token was generated (and billed honestly as generated),
        // but only visible tokens count as completion tokens.
        assert!(body["chine"]["generated_tokens"].as_u64().unwrap() >= 2);

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn stop_completing_inside_a_single_piece_drops_the_trailing_text() {
        // Gate B review finding 4: the stop completes before the end of the
        // newest token's text; the visible prefix is released and the stop
        // plus everything after it in that piece is dropped.
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "stop inside a piece"}],
                "max_tokens": 5,
                "stop": ["ref:1"]
            }),
        );
        assert!(resp.contains("200"), "{resp}");
        let body = response_json(&resp);
        let text = body["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(text, "[ref:0][");
        assert!(!text.contains("ref:1"), "stop marker leaked: {text:?}");
        // Both materialized pieces contributed visible bytes.
        assert_eq!(body["usage"]["completion_tokens"], 2);

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    /// Long-stream regression through the actual HTTP SSE endpoint with an
    /// isolated worker (Gate B review finding 1): more than 256 streamed
    /// chunks must arrive progressively while generation is still running —
    /// the consumer must never block on the generating worker. Then a
    /// disconnect must cancel promptly, and the worker must stay reused.
    #[test]
    fn long_sse_stream_never_waits_on_the_generating_worker() {
        let Some(worker_exe) = crate::test_worker_bin() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let layout = StoreLayout::open(dir.path().join("store"));
        let src = dir.path().join("m.gguf");
        write_synthetic(&src, &SyntheticConfig::tiny_qwen3()).unwrap();
        let registry = chine_manifest::adapter::AdapterRegistry::builtin().unwrap();
        chine_store::import::import_local(
            &layout,
            &registry,
            &src,
            &chine_store::import::ImportOptions {
                alias: Some("local".into()),
                ..Default::default()
            },
        )
        .unwrap();
        // Test aid: a slow producer (2 ms/token) so "streaming while
        // generating" is observable, not a burst after completion.
        let execution = crate::options::ExecutionOptions {
            per_token_delay_ms: Some(2),
            ..Default::default()
        };
        let runtime = Runtime::open(RuntimeOptions {
            data_dir: Some(layout.root().to_path_buf()),
            engine_mode: crate::runtime::EngineMode::Isolated,
            worker_exe: Some(worker_exe),
            queue_capacity: 4,
            default_budget: Some(Bytes::parse("2GiB").unwrap()),
            default_context: 2048,
            default_max_output: 64,
            governor_poll: Duration::from_millis(200),
            monitor: true,
            allow_test_engine: true,
            execution,
            ..Default::default()
        })
        .unwrap();
        let server = ApiServer::bind(runtime.clone(), 0, None).unwrap();
        let token = server.token.clone();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let status_text = |token: &str| -> String {
            let req = format!(
                "GET /control/status HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
            );
            let resp = raw_request(addr, &req);
            resp.split("\r\n\r\n")
                .nth(1)
                .unwrap_or_default()
                .to_string()
        };

        // 700 chunks per stream: far beyond the 256-event channel capacity.
        let body = serde_json::json!({
            "model": "local",
            "messages": [{"role": "user", "content": "long stream"}],
            "max_tokens": 700,
            "stream": true,
        })
        .to_string();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );

        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut reader = BufReader::new(stream);

        let mut collected = String::new();
        let mut saw_content_while_active = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 {
                break;
            }
            collected.push_str(&line);
            if !saw_content_while_active
                && line.starts_with("data: ")
                && line.contains("\"content\"")
            {
                // Generation is still running (700 tokens at >=2 ms each,
                // the first chunk arrives after a few milliseconds): the
                // status must report the request active while its content
                // already flows.
                let status: serde_json::Value =
                    serde_json::from_str(&status_text(&token)).expect("status json");
                assert!(
                    status["active_request"].as_str().is_some(),
                    "content arrived only at completion; status: {status}"
                );
                assert_eq!(status["active_state"].as_str(), Some("generating"));
                saw_content_while_active = true;
            }
            if line.trim_end() == "data: [DONE]" {
                break;
            }
        }
        assert!(
            saw_content_while_active,
            "the stream produced no content chunks: {collected}"
        );
        assert!(
            collected.contains("\"finish_reason\":\"length\""),
            "stream must finish with length: {collected}"
        );
        assert!(
            collected.contains("\"committed_tokens\":700"),
            "all 700 tokens committed: {collected}"
        );

        // Disconnect responsiveness: read one chunk, drop the connection.
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        let mut reader = BufReader::new(stream);
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).unwrap_or(0);
            if n == 0 || (line.starts_with("data: ") && line.contains("\"content\"")) {
                break;
            }
        }
        drop(reader);
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        loop {
            let status: serde_json::Value =
                serde_json::from_str(&status_text(&token)).expect("status json");
            if status["active_request"].is_null() {
                assert_eq!(status["worker_generation"], 1, "{status}");
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "cancellation not honoured: {status}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        // Server remains healthy and the worker stayed reused.
        let health = raw_request(
            addr,
            "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert!(health.contains("200"), "{health}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn max_tokens_beyond_context_is_rejected_before_admission() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4096
            }),
        );
        assert!(resp.contains("CONTEXT_EXCEEDS_BUDGET"), "{resp}");
        assert!(!resp.contains("200 OK"), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn validation_rejects_bad_fields() {
        let base = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "x".into(),
            }],
            stream: false,
            max_tokens: None,
            temperature: Some(1.0),
            top_p: None,
            stop: None,
            seed: None,
            keep_alive: None,
            ttl: None,
        };
        assert!(validate_chat_request(&base).is_ok());
        let bad_role = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "tool".into(),
                content: "x".into(),
            }],
            stream: false,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: None,
            seed: None,
            keep_alive: None,
            ttl: None,
        };
        assert!(validate_chat_request(&bad_role).is_err());
        let bad_temp = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "x".into(),
            }],
            stream: false,
            max_tokens: None,
            temperature: Some(3.0),
            top_p: None,
            stop: None,
            seed: None,
            keep_alive: None,
            ttl: None,
        };
        assert!(validate_chat_request(&bad_temp).is_err());
        let empty_stop = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "x".into(),
            }],
            stream: false,
            max_tokens: None,
            temperature: None,
            top_p: None,
            stop: Some(vec!["".into()]),
            seed: None,
            keep_alive: None,
            ttl: None,
        };
        assert!(validate_chat_request(&empty_stop).is_err());
    }
}
