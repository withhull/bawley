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

use bawley_backend::ResponseFormat;
use bawley_manifest::error::{BawleyError, ErrorCode};
use bawley_manifest::ids::{now_unix_ms, secure_random_hex};

use crate::bundle::{
    parse_tool_calls, ChatMessageSpec, ChatRole, RequestMode, RequestSpec, ToolCallSpec, ToolSpec,
};
use crate::runtime::{RunEvent, Runtime};

pub const DEFAULT_PORT: u16 = 8378;
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_CONNECTIONS: usize = 16;

// ---- request schemas (strict: unknown fields are rejected explicitly) ----

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiImageUrl {
    pub url: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub detail: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiContentPart {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub image_url: Option<OpenAiImageUrl>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiToolCallFunction {
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiToolCallFunction,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OpenAiFunctionDef,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum OpenAiStop {
    One(String),
    Many(Vec<String>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiJsonSchemaPayload {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<OpenAiJsonSchemaPayload>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenAiStreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<OpenAiContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    #[serde(default)]
    pub max_completion_tokens: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stop: Option<OpenAiStop>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub tools: Option<Vec<OpenAiTool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub response_format: Option<OpenAiResponseFormat>,
    /// Ollama-style keep-alive for the serving model from this request on:
    /// a duration (`"5m"`), seconds, `0` (unload right after) or negative /
    /// `"forever"` (keep loaded). Extension field (ADR-012 step 4).
    #[serde(default)]
    pub keep_alive: Option<serde_json::Value>,
    /// LM Studio-style idle TTL in seconds (an alias of `keep_alive`).
    #[serde(default)]
    pub ttl: Option<serde_json::Value>,
    // Standard OpenAI / Vercel AI SDK metadata fields sent by Hull, OpenCode, and SDKs.
    #[serde(default)]
    #[allow(dead_code)]
    pub user: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    pub store: Option<bool>,
    #[serde(default)]
    #[allow(dead_code)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    pub service_tier: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub prompt_cache_key: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub safety_identifier: Option<String>,
}

// ---- Anthropic /v1/messages request schemas (Claude Code / Anthropic SDK) ----

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicTextBlock {
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicMessageContent {
    Text(String),
    Blocks(Vec<AnthropicContentBlock>),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum AnthropicContentBlock {
    Text {
        #[serde(default)]
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        #[serde(default)]
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<AnthropicToolResultContent>,
    },
    Thinking {
        #[serde(default)]
        #[allow(dead_code)]
        thinking: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
struct AnthropicImageSource {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    #[allow(dead_code)]
    media_type: Option<String>,
    #[serde(default)]
    data: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicTextBlock>),
}

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: AnthropicMessageContent,
}

#[derive(Debug, Deserialize)]
struct AnthropicTool {
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    input_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AnthropicMessagesRequest {
    model: String,
    #[serde(default)]
    max_tokens: Option<u64>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    tools: Option<Vec<AnthropicTool>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    top_k: Option<u32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    #[allow(dead_code)]
    metadata: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    thinking: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    betas: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    output_config: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    context_management: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    service_tier: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    container: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    speed: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    cache_control: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    mcp_servers: Option<serde_json::Value>,
    #[serde(default)]
    #[allow(dead_code)]
    inference_geo: Option<String>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    ttl: Option<serde_json::Value>,
}

// ---- OpenAI Responses API (/v1/responses, Codex CLI & OpenAI Responses SDK) ----

#[derive(Debug, Deserialize)]
struct OpenAiResponsesRequest {
    model: String,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    input: Option<serde_json::Value>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    max_output_tokens: Option<u64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    text: Option<serde_json::Value>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    ttl: Option<serde_json::Value>,
}

/// Pure-Rust RFC 4648 base64 decoder (ignores ASCII whitespace) for multimodal
/// image attachments across OpenAI, Anthropic, and Ollama endpoints.
fn decode_base64(input: &str) -> Result<Vec<u8>, BawleyError> {
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "base64 image payload is empty",
        ));
    }
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in clean {
        if b == b'=' {
            break;
        }
        let Some(v) = val(b) else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "invalid base64 character in image payload",
            ));
        };
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn decode_openai_image_url(url: &str) -> Result<Vec<u8>, BawleyError> {
    if let Some(rest) = url.strip_prefix("data:") {
        let Some((meta, payload)) = rest.split_once(',') else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "malformed data: URI in image_url (expected data:image/...;base64,<data>)",
            ));
        };
        if !meta.ends_with(";base64") {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "only base64-encoded data: URIs are accepted in image_url",
            ));
        }
        decode_base64(payload)
    } else {
        Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "remote image URLs are refused (no outbound SSRF); supply a base64 data: URI",
        ))
    }
}

fn parse_openai_content(
    content: Option<&OpenAiContent>,
) -> Result<(String, Vec<Vec<u8>>), BawleyError> {
    match content {
        None => Ok((String::new(), Vec::new())),
        Some(OpenAiContent::Text(s)) => Ok((s.clone(), Vec::new())),
        Some(OpenAiContent::Parts(parts)) => {
            let mut out = String::new();
            let mut images = Vec::new();
            for p in parts {
                match p.kind.as_str() {
                    "text" => {
                        if let Some(t) = &p.text {
                            out.push_str(t);
                        }
                    }
                    "image_url" => {
                        let Some(img) = &p.image_url else {
                            return Err(BawleyError::new(
                                ErrorCode::InvalidRequest,
                                "content part type \"image_url\" requires an image_url object",
                            ));
                        };
                        images.push(decode_openai_image_url(&img.url)?);
                    }
                    other => {
                        return Err(BawleyError::new(
                            ErrorCode::InvalidRequest,
                            format!(
                                "content part type {other:?} is not supported; accepted types are \"text\" and \"image_url\""
                            ),
                        ));
                    }
                }
            }
            Ok((out, images))
        }
    }
}

fn parse_openai_response_format(
    fmt: Option<&OpenAiResponseFormat>,
) -> Result<Option<ResponseFormat>, BawleyError> {
    let Some(fmt) = fmt else {
        return Ok(None);
    };
    let parsed = match fmt.kind.as_str() {
        "text" => {
            if fmt.json_schema.is_some() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "response_format type \"text\" does not accept json_schema",
                ));
            }
            ResponseFormat::Text
        }
        "json_object" => {
            if fmt.json_schema.is_some() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "response_format type \"json_object\" does not accept json_schema",
                ));
            }
            ResponseFormat::JsonObject
        }
        "json_schema" => {
            let Some(js) = fmt.json_schema.as_ref() else {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "response_format type \"json_schema\" requires a json_schema object",
                ));
            };
            ResponseFormat::JsonSchema {
                name: js.name.clone(),
                schema: js.schema.clone(),
                strict: js.strict.unwrap_or(true),
            }
        }
        other => {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "response_format type {other:?} is not supported; use \"text\", \"json_object\", or \"json_schema\""
                ),
            ));
        }
    };
    parsed.validate()?;
    Ok(Some(parsed))
}

fn resolve_openai_tools(
    tools: Option<&[OpenAiTool]>,
    tool_choice: Option<&serde_json::Value>,
) -> Result<Vec<ToolSpec>, BawleyError> {
    let mut specs = Vec::new();
    if let Some(list) = tools {
        for t in list {
            if t.kind != "function" {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("tool type {:?} is not supported; use \"function\"", t.kind),
                ));
            }
            if t.function.name.trim().is_empty() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "tool function.name must be non-empty",
                ));
            }
            specs.push(ToolSpec {
                name: t.function.name.clone(),
                description: t.function.description.clone(),
                parameters: t
                    .function
                    .parameters
                    .clone()
                    .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
            });
        }
    }
    if let Some(tc) = tool_choice {
        match tc {
            serde_json::Value::String(s) => match s.as_str() {
                "none" => {
                    specs.clear();
                }
                "auto" | "required" => {}
                other => {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!(
                            "tool_choice {other:?} is not supported; use \"auto\", \"none\", \"required\", or {{\"type\":\"function\",\"function\":{{\"name\":...}}}}"
                        ),
                    ));
                }
            },
            serde_json::Value::Object(obj) => {
                let kind = obj.get("type").and_then(|v| v.as_str());
                let name = obj
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str());
                if kind != Some("function") || name.is_none() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "object tool_choice must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
                    ));
                }
                let wanted = name.unwrap();
                let filtered: Vec<ToolSpec> =
                    specs.into_iter().filter(|t| t.name == wanted).collect();
                if filtered.is_empty() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!("tool_choice names unknown tool {wanted:?}"),
                    ));
                }
                specs = filtered;
            }
            _ => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "tool_choice must be a string or function selector object",
                ));
            }
        }
    }
    Ok(specs)
}

/// The request's keep-alive (`keep_alive` or `ttl`, never both).
fn request_keep_alive(
    keep_alive: Option<&serde_json::Value>,
    ttl: Option<&serde_json::Value>,
) -> Result<Option<Option<std::time::Duration>>, BawleyError> {
    match (keep_alive, ttl) {
        (Some(_), Some(_)) => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "set keep_alive or ttl, not both",
        )),
        (Some(k), None) => crate::runtime::keep_alive_from_json(k).map(Some),
        (None, Some(t)) => match t.as_f64() {
            Some(secs) if secs >= 0.0 => crate::runtime::keep_alive_from_json(t).map(Some),
            _ => Err(BawleyError::new(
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

fn validate_chat_request(req: &ChatCompletionRequest) -> Result<(), BawleyError> {
    if req.messages.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "messages must contain at least one message",
        ));
    }
    for m in &req.messages {
        match m.role.as_str() {
            "system" | "user" | "assistant" | "tool" => {}
            other => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "role {other:?} is not supported; supported roles: system, user, assistant, tool"
                    ),
                ))
            }
        }
        parse_openai_content(m.content.as_ref())?;
        if let Some(calls) = &m.tool_calls {
            for tc in calls {
                if tc.kind != "function" {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!(
                            "tool_call type {:?} is not supported; use \"function\"",
                            tc.kind
                        ),
                    ));
                }
            }
        }
    }
    if let Some(t) = req.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "temperature must be within 0.0..=2.0",
            ));
        }
    }
    if let Some(p) = req.top_p {
        if !(0.0..=1.0).contains(&p) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "top_p must be within 0.0..=1.0",
            ));
        }
    }
    if let Some(stop) = &req.stop {
        let stops: Vec<&str> = match stop {
            OpenAiStop::One(s) => vec![s.as_str()],
            OpenAiStop::Many(v) => v.iter().map(|s| s.as_str()).collect(),
        };
        if stops.len() > 4 {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "at most 4 stop sequences are supported",
            ));
        }
        if stops.iter().any(|s| s.is_empty()) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "stop sequences must be non-empty",
            ));
        }
    }
    if let (Some(a), Some(b)) = (req.max_tokens, req.max_completion_tokens) {
        if a != b {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "set max_tokens or max_completion_tokens, not conflicting values",
            ));
        }
    }
    if let Some(0) = req.max_tokens.or(req.max_completion_tokens) {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "max_tokens must be positive",
        ));
    }
    parse_openai_response_format(req.response_format.as_ref())?;
    resolve_openai_tools(req.tools.as_deref(), req.tool_choice.as_ref())?;
    Ok(())
}

// ---- HTTP plumbing ----

struct HttpRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

fn read_request(stream: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>, BawleyError> {
    let mut request_line = String::new();
    match stream.read_line(&mut request_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err(BawleyError::from(e)),
    }
    let request_line = request_line.trim_end();
    let mut parts = request_line.split(' ');
    let (method, path) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(p), Some(v)) if v.starts_with("HTTP/1.") => (m.to_string(), p.to_string()),
        _ => {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "malformed request line",
            ))
        }
    };
    if path.len() > 2048 {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "request path is too long",
        ));
    }
    let mut headers = BTreeMap::new();
    let mut header_bytes = request_line.len();
    loop {
        let mut line = String::new();
        stream.read_line(&mut line).map_err(BawleyError::from)?;
        header_bytes += line.len();
        if header_bytes > MAX_HEADER_BYTES {
            return Err(BawleyError::new(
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
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("transfer-encoding {te:?} is not supported; use content-length"),
        ));
    }
    if let Some(len) = headers.get("content-length") {
        let len: usize = len
            .parse()
            .map_err(|_| BawleyError::new(ErrorCode::InvalidRequest, "invalid content-length"))?;
        if len > MAX_BODY_BYTES {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("request body exceeds {MAX_BODY_BYTES} bytes"),
            ));
        }
        body.resize(len, 0);
        stream.read_exact(&mut body).map_err(BawleyError::from)?;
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

fn respond_error(stream: &mut TcpStream, err: &BawleyError) {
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
pub fn load_or_create_token(control_dir: &std::path::Path) -> Result<String, BawleyError> {
    std::fs::create_dir_all(control_dir).map_err(BawleyError::from)?;
    let path = control_dir.join("api-token");
    if path.exists() {
        let token = std::fs::read_to_string(&path).map_err(BawleyError::from)?;
        let token = token.trim().to_string();
        if !token.is_empty() {
            return Ok(token);
        }
    }
    let token = secure_random_hex(32)?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &token).map_err(BawleyError::from)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
            .map_err(BawleyError::from)?;
    }
    std::fs::rename(&tmp, &path).map_err(BawleyError::from)?;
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
    require_auth: bool,
    listener: TcpListener,
    conn_count: Arc<AtomicU64>,
}

impl ApiServer {
    pub fn bind(
        runtime: Arc<Runtime>,
        port: u16,
        token: Option<String>,
    ) -> Result<Self, BawleyError> {
        Self::bind_with_auth(runtime, port, token, true)
    }

    /// Bind on `127.0.0.1:port` (always loopback-only). When `require_auth` is
    /// `false` (explicit user opt-in via `bawley serve --no-auth`), local
    /// harnesses such as Ollama clients or Open WebUI can connect without
    /// presenting a bearer credential while Host/Origin checks remain enforced.
    pub fn bind_with_auth(
        runtime: Arc<Runtime>,
        port: u16,
        token: Option<String>,
        require_auth: bool,
    ) -> Result<Self, BawleyError> {
        let token = match token {
            Some(t) => t,
            None => load_or_create_token(&runtime.layout.control_dir())?,
        };
        // Loopback only, by construction (PRD §16).
        let listener = TcpListener::bind(("127.0.0.1", port)).map_err(|e| {
            BawleyError::new(
                ErrorCode::InvalidConfiguration,
                format!("cannot bind 127.0.0.1:{port}: {e}"),
            )
            .with_source(e)
        })?;
        Ok(Self {
            runtime,
            token,
            require_auth,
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
    pub fn serve(self, shutdown: Arc<AtomicBool>) -> Result<(), BawleyError> {
        self.listener
            .set_nonblocking(true)
            .map_err(BawleyError::from)?;
        while !shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    // BSD sockets inherit O_NONBLOCK from the listener; a
                    // non-blocking connection fails reads with EAGAIN when
                    // a client's bytes arrive after the headers. Connection
                    // threads use blocking I/O bounded by read timeouts.
                    if let Err(e) = stream.set_nonblocking(false) {
                        return Err(BawleyError::from(e));
                    }
                    if self.conn_count.load(Ordering::Relaxed) >= MAX_CONNECTIONS as u64 {
                        let mut s = stream;
                        let err = BawleyError::new(
                            ErrorCode::QueueFull,
                            "too many concurrent connections",
                        );
                        respond_error(&mut s, &err);
                        continue;
                    }
                    let runtime = self.runtime.clone();
                    let token = self.token.clone();
                    let require_auth = self.require_auth;
                    let count = self.conn_count.clone();
                    count.fetch_add(1, Ordering::Relaxed);
                    std::thread::Builder::new()
                        .name("bawley-http".into())
                        .spawn(move || {
                            let _guard = ConnGuard(count);
                            let _ = handle_connection(runtime, token, require_auth, stream);
                        })
                        .map_err(BawleyError::from)?;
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
                Err(e) => return Err(BawleyError::from(e)),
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
    require_auth: bool,
    stream: TcpStream,
) -> Result<(), BawleyError> {
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .map_err(BawleyError::from)?;
    let mut reader = BufReader::new(stream.try_clone().map_err(BawleyError::from)?);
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
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("Host {host:?} is not accepted; bind is loopback-only"),
                ),
            );
            return Ok(());
        }
    } else {
        respond_error(
            &mut stream,
            &BawleyError::new(ErrorCode::InvalidRequest, "Host header is required"),
        );
        return Ok(());
    }
    // Origin: CORS is off.
    if let Some(origin) = request.headers.get("origin") {
        if origin != "null" {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "cross-origin requests are not enabled",
                ),
            );
            return Ok(());
        }
    }

    let path = request.path.split('?').next().unwrap_or("").to_string();

    // Public health probes (no auth, no data). `GET /` matches Ollama's
    // liveness probe (`"Bawley is running"`).
    if request.method == "GET" && path == "/healthz" {
        let _ = respond_json(&mut stream, 200, "OK", &serde_json::json!({"status":"ok"}));
        return Ok(());
    }
    if request.method == "GET" && path == "/" {
        let body = b"Bawley is running";
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
            body.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(body);
        let _ = stream.flush();
        return Ok(());
    }

    // Everything else requires the local API token via either
    // `Authorization: Bearer <token>` (OpenAI/control) or `x-api-key: <token>`
    // (Anthropic / Claude Code), unless explicitly started with `--no-auth`
    // on loopback.
    if require_auth {
        let bearer_ok = request
            .headers
            .get("authorization")
            .and_then(|v| v.strip_prefix("Bearer "))
            .map(|presented| constant_time_eq(presented.as_bytes(), token.as_bytes()))
            .unwrap_or(false);
        let x_api_key_ok = request
            .headers
            .get("x-api-key")
            .map(|presented| constant_time_eq(presented.as_bytes(), token.as_bytes()))
            .unwrap_or(false);
        let authorized = bearer_ok || x_api_key_ok;
        if !authorized {
            let _ = respond_json(
                &mut stream,
                401,
                "Unauthorized",
                &serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": "authentication_error",
                        "code": "UNAUTHORIZED",
                        "message": "missing or invalid API token",
                        "action": "Pass Authorization: Bearer <token> or x-api-key: <token> from the control directory api-token file."
                    }
                }),
            );
            return Ok(());
        }
    }

    match (request.method.as_str(), path.as_str()) {
        ("GET", "/v1/models") => {
            let models = list_models(&runtime);
            let _ = respond_json(&mut stream, 200, "OK", &models);
            Ok(())
        }
        ("POST", "/v1/completions") => {
            handle_openai_completions(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/v1/embeddings") => {
            handle_openai_embeddings(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/v1/responses") => {
            handle_openai_responses(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/v1/messages") => {
            handle_anthropic_messages(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/v1/messages/count_tokens") => {
            handle_anthropic_count_tokens(runtime, stream, &request.body);
            Ok(())
        }
        ("GET", "/api/version") => {
            let _ = respond_json(
                &mut stream,
                200,
                "OK",
                &serde_json::json!({"version": env!("CARGO_PKG_VERSION")}),
            );
            Ok(())
        }
        ("GET", "/api/tags") => {
            let tags = ollama_tags(&runtime);
            let _ = respond_json(&mut stream, 200, "OK", &tags);
            Ok(())
        }
        ("GET", "/api/ps") => {
            let ps = ollama_ps(&runtime);
            let _ = respond_json(&mut stream, 200, "OK", &ps);
            Ok(())
        }
        ("POST", "/api/show") => {
            match ollama_show(&runtime, &request.body) {
                Ok(v) => {
                    let _ = respond_json(&mut stream, 200, "OK", &v);
                }
                Err(e) => respond_error(&mut stream, &e),
            }
            Ok(())
        }
        ("POST", "/api/generate") => {
            handle_ollama_generate(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/api/chat") => {
            handle_ollama_chat(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/api/embed") => {
            handle_ollama_embed(runtime, stream, &request.body);
            Ok(())
        }
        ("POST", "/api/embeddings") => {
            handle_ollama_embeddings_legacy(runtime, stream, &request.body);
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
                    &BawleyError::new(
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
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("no route for {} {path}", request.method),
                ),
            );
            Ok(())
        }
    }
}

fn parse_control(body: &[u8]) -> Result<ModelControlRequest, BawleyError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(ModelControlRequest::default());
    }
    serde_json::from_slice(body).map_err(|e| {
        BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("control body must be {{\"model\", \"keep_alive\" | \"ttl\"}}: {e}"),
        )
    })
}

/// `POST /control/load {"model", "keep_alive"?}`: load (or keep) a model
/// under the same admission as a request, and set its keep-alive.
fn control_load(runtime: &Arc<Runtime>, body: &[u8]) -> Result<serde_json::Value, BawleyError> {
    let c = parse_control(body)?;
    let model = c
        .model
        .ok_or_else(|| BawleyError::new(ErrorCode::InvalidRequest, "load needs a model"))?;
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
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
    let aliases = bawley_store::aliases::AliasRegistry::load(&runtime.layout).unwrap_or_default();
    let reverse: BTreeMap<&str, &String> = aliases
        .aliases
        .iter()
        .map(|(a, id)| (id.as_str(), a))
        .collect();
    if let Ok(manifests) = bawley_store::aliases::list_manifests(&runtime.layout) {
        for m in manifests {
            let id = m.artifact_id.as_str();
            data.push(serde_json::json!({
                "id": id,
                "object": "model",
                "created": m.created_unix_ms / 1000,
                "owned_by": "bawley",
                "bawley": {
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

fn latest_bench(runtime: &Runtime) -> Result<serde_json::Value, BawleyError> {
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
            let bytes = std::fs::read(&path).map_err(BawleyError::from)?;
            serde_json::from_slice(&bytes).map_err(|e| {
                bawley_manifest::error::json_error(
                    e,
                    ErrorCode::IntegrityFailure,
                    "benchmark record",
                )
            })
        }
        None => Err(BawleyError::new(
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
            let err = BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("request does not match the supported chat-completions subset: {e}"),
            )
            .with_action(
                "Supported fields: model, messages, stream, stream_options, max_tokens, max_completion_tokens, temperature, top_p, stop, seed, tools, tool_choice, response_format; extensions keep_alive, ttl.",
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
    let tools = match resolve_openai_tools(request.tools.as_deref(), request.tool_choice.as_ref()) {
        Ok(t) => t,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let response_format = match parse_openai_response_format(request.response_format.as_ref()) {
        Ok(rf) => rf,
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
    let max_tokens = request
        .max_tokens
        .or(request.max_completion_tokens)
        .unwrap_or(runtime.default_max_output);
    let sampling = bawley_backend::SamplingPolicy {
        temperature: request.temperature.unwrap_or(0.0) as f32,
        top_p: request.top_p.map(|p| p as f32),
    };
    let stop = match &request.stop {
        None => Vec::new(),
        Some(OpenAiStop::One(s)) => vec![s.clone()],
        Some(OpenAiStop::Many(v)) => v.clone(),
    };
    let seed = request.seed.unwrap_or_else(now_unix_ms);
    let mut messages: Vec<ChatMessageSpec> = Vec::with_capacity(request.messages.len());
    let mut images: Vec<Vec<u8>> = Vec::new();
    for m in &request.messages {
        let (content, msg_images) = match parse_openai_content(m.content.as_ref()) {
            Ok(c) => c,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
        images.extend(msg_images);
        let tool_calls = m
            .tool_calls
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(idx, tc)| {
                let args = match &tc.function.arguments {
                    serde_json::Value::String(s) => serde_json::from_str(s)
                        .unwrap_or_else(|_| serde_json::Value::String(s.clone())),
                    other => other.clone(),
                };
                ToolCallSpec {
                    id: tc.id.clone().unwrap_or_else(|| format!("call_hist_{idx}")),
                    name: tc.function.name.clone(),
                    arguments: args,
                }
            })
            .collect();
        messages.push(ChatMessageSpec {
            role: ChatRole::parse(&m.role).expect("validated role"),
            content,
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        });
    }
    let spec = {
        let bundle_guard = bundle.lock().expect("bundle lock");
        match RequestSpec::chat_with_options(
            &bundle_guard,
            messages,
            &tools,
            response_format,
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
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
            response_format: spec.response_format.clone(),
            images,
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
    plan: bawley_manifest::plan::ExecutionPlan,
    spec: RequestSpec,
}

fn bawley_extension(
    identity: &bawley_manifest::records::EngineIdentity,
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
        "synthetic_output": bawley_backend::is_synthetic_engine(&identity.engine),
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
                let (message_obj, finish_reason) = if meta.spec.tools_enabled {
                    let parsed = parse_tool_calls(&text, "call", &run.request_id[4..]);
                    if !parsed.tool_calls.is_empty() {
                        let tc_json: Vec<serde_json::Value> = parsed
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                serde_json::json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments.to_string(),
                                    }
                                })
                            })
                            .collect();
                        let content_val = if parsed.text.is_empty() {
                            serde_json::Value::Null
                        } else {
                            serde_json::Value::String(parsed.text)
                        };
                        (
                            serde_json::json!({
                                "role": "assistant",
                                "content": content_val,
                                "tool_calls": tc_json,
                            }),
                            serde_json::json!("tool_calls"),
                        )
                    } else {
                        (
                            serde_json::json!({"role": "assistant", "content": text}),
                            normalize_finish(&reason),
                        )
                    }
                } else {
                    (
                        serde_json::json!({"role": "assistant", "content": text}),
                        normalize_finish(&reason),
                    )
                };
                let body = serde_json::json!({
                    "id": meta.completion_id,
                    "object": "chat.completion",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "message": message_obj,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        // Actual tokenized prompt; visible-token completion
                        // count from the worker's own accounting.
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": committed,
                        "total_tokens": prompt_tokens + committed,
                    },
                    "bawley": bawley_extension(&identity, meta, run),
                });
                let mut body = body;
                body["bawley"]["generated_tokens"] = serde_json::json!(generated);
                let _ = respond_json(stream, 200, "OK", &body);
                return;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                let err = BawleyError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action);
                respond_error(stream, &err);
                return;
            }
            Err(_) => {
                let err = BawleyError::new(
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
    let mut identity: Option<bawley_manifest::records::EngineIdentity> = None;
    let mut role_sent = false;
    // When tools are enabled, buffer at most `<tool_call>` lookahead (10 bytes)
    // until `<tool_call>` appears, then hold the remainder so raw XML tags
    // never leak as text deltas and structured `delta.tool_calls` are emitted.
    let mut tool_pending = String::new();
    let mut buffering_tools = false;
    let emit_text_chunk = |stream: &mut TcpStream,
                           identity: &mut Option<bawley_manifest::records::EngineIdentity>,
                           role_sent: &mut bool,
                           piece: &str|
     -> bool {
        if piece.is_empty() {
            return true;
        }
        let id = identity.get_or_insert_with(|| {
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
                "delta": if !*role_sent {
                    *role_sent = true;
                    serde_json::json!({"role": "assistant", "content": piece})
                } else {
                    serde_json::json!({"content": piece})
                },
                "finish_reason": serde_json::Value::Null,
            }],
            "bawley": {
                "request_id": run.request_id,
                "backend": id.engine,
                "synthetic_output": bawley_backend::is_synthetic_engine(&id.engine),
            },
        });
        write_sse(stream, &chunk.to_string()).is_ok()
    };

    loop {
        match run.events.recv() {
            Ok(RunEvent::State(_state)) => {
                // State transitions are reflected in the extension object of
                // the next chunk rather than as separate SSE events to stay
                // within the OpenAI subset.
            }
            Ok(RunEvent::Token { index: _, text }) => {
                if first {
                    let _ = first;
                    first = false;
                }
                if !meta.spec.tools_enabled {
                    if !emit_text_chunk(stream, &mut identity, &mut role_sent, &text) {
                        run.request_cancel();
                        return;
                    }
                } else if buffering_tools {
                    tool_pending.push_str(&text);
                } else {
                    tool_pending.push_str(&text);
                    if let Some(pos) = tool_pending.find("<tool_call>") {
                        let safe = tool_pending[..pos].to_string();
                        tool_pending = tool_pending[pos..].to_string();
                        buffering_tools = true;
                        if !emit_text_chunk(stream, &mut identity, &mut role_sent, &safe) {
                            run.request_cancel();
                            return;
                        }
                    } else {
                        let keep_tail = safe_tool_tag_prefix_len(&tool_pending);
                        let flush_len = tool_pending.len() - keep_tail;
                        if flush_len > 0 {
                            let safe = tool_pending[..flush_len].to_string();
                            tool_pending = tool_pending[flush_len..].to_string();
                            if !emit_text_chunk(stream, &mut identity, &mut role_sent, &safe) {
                                run.request_cancel();
                                return;
                            }
                        }
                    }
                }
            }
            Ok(RunEvent::Done {
                reason,
                committed,
                generated,
                timing: _,
            }) => {
                let mut final_finish = normalize_finish(&reason);
                if meta.spec.tools_enabled && !tool_pending.is_empty() {
                    let parsed = parse_tool_calls(&tool_pending, "call", &run.request_id[4..]);
                    if !parsed.text.is_empty() {
                        let _ =
                            emit_text_chunk(stream, &mut identity, &mut role_sent, &parsed.text);
                    }
                    if !parsed.tool_calls.is_empty() {
                        final_finish = serde_json::json!("tool_calls");
                        for (idx, tc) in parsed.tool_calls.iter().enumerate() {
                            let mut delta = serde_json::json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments.to_string(),
                                    }
                                }]
                            });
                            if !role_sent {
                                role_sent = true;
                                delta["role"] = serde_json::json!("assistant");
                            }
                            let tc_chunk = serde_json::json!({
                                "id": meta.completion_id,
                                "object": "chat.completion.chunk",
                                "created": meta.created,
                                "model": meta.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": serde_json::Value::Null,
                                }],
                            });
                            let _ = write_sse(stream, &tc_chunk.to_string());
                        }
                    }
                }
                let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
                let chunk = serde_json::json!({
                    "id": meta.completion_id,
                    "object": "chat.completion.chunk",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": final_finish,
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": committed,
                        "total_tokens": prompt_tokens + committed,
                    },
                    "bawley": {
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
                let err = BawleyError::new(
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

fn write_named_sse(stream: &mut TcpStream, event: &str, json: &str) -> std::io::Result<()> {
    stream.write_all(b"event: ")?;
    stream.write_all(event.as_bytes())?;
    stream.write_all(b"\ndata: ")?;
    stream.write_all(json.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

/// Longest suffix of `s` that is a non-empty strict prefix of `<tool_call>`.
fn safe_tool_tag_prefix_len(s: &str) -> usize {
    const TAG: &[u8] = b"<tool_call>";
    let bytes = s.as_bytes();
    let max = bytes.len().min(TAG.len() - 1);
    for len in (1..=max).rev() {
        if bytes.ends_with(&TAG[..len]) {
            return len;
        }
    }
    0
}

// ---- Anthropic /v1/messages handler (Claude Code & Anthropic SDKs) ----

fn respond_anthropic_error(stream: &mut TcpStream, err: &BawleyError) {
    let (status, err_type) = match err.code() {
        ErrorCode::InvalidRequest => (400, "invalid_request_error"),
        ErrorCode::QueueFull => (429, "rate_limit_error"),
        ErrorCode::Cancelled => (499, "invalid_request_error"),
        ErrorCode::UnsupportedArchitecture
        | ErrorCode::UnsupportedQuantization
        | ErrorCode::ContextExceedsBudget => (422, "invalid_request_error"),
        ErrorCode::MemoryPressurePause => (529, "overloaded_error"),
        _ => (500, "api_error"),
    };
    let body = serde_json::json!({
        "type": "error",
        "error": {
            "type": err_type,
            "code": err.code().as_str(),
            "message": err.message(),
            "action": err.action(),
        }
    });
    let _ = respond_json(stream, status, "error", &body);
}

type ParsedAnthropicMessages = (Vec<ChatMessageSpec>, Vec<ToolSpec>, u64, Vec<Vec<u8>>);

fn parse_anthropic_messages(
    req: &AnthropicMessagesRequest,
    require_max_tokens: bool,
) -> Result<ParsedAnthropicMessages, BawleyError> {
    let max_tokens = match req.max_tokens {
        Some(0) => {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "max_tokens must be positive",
            ));
        }
        Some(n) => n,
        None if require_max_tokens => {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "max_tokens is required",
            ));
        }
        None => 1,
    };
    if req.messages.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "messages must contain at least one message",
        ));
    }
    if let Some(t) = req.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "temperature must be within 0.0..=2.0",
            ));
        }
    }
    if let Some(p) = req.top_p {
        if !(0.0..=1.0).contains(&p) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "top_p must be within 0.0..=1.0",
            ));
        }
    }
    if let Some(stops) = &req.stop_sequences {
        if stops.len() > 4 {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "at most 4 stop_sequences are supported",
            ));
        }
        if stops.iter().any(|s| s.is_empty()) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "stop_sequences must be non-empty",
            ));
        }
    }

    let mut messages = Vec::new();
    if let Some(sys) = &req.system {
        let sys_text = match sys {
            AnthropicSystem::Text(s) => s.clone(),
            AnthropicSystem::Blocks(blocks) => {
                let mut joined = String::new();
                for b in blocks {
                    if !b.kind.is_empty() && b.kind != "text" {
                        continue;
                    }
                    if !joined.is_empty() && !b.text.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(&b.text);
                }
                joined
            }
        };
        if !sys_text.is_empty() {
            messages.push(ChatMessageSpec::text(ChatRole::System, sys_text));
        }
    }

    let mut images: Vec<Vec<u8>> = Vec::new();
    for m in &req.messages {
        let role = match m.role.as_str() {
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            other => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("Anthropic message role {other:?} is not supported; use \"user\" or \"assistant\""),
                ));
            }
        };
        match &m.content {
            AnthropicMessageContent::Text(s) => {
                messages.push(ChatMessageSpec::text(role, s.clone()));
            }
            AnthropicMessageContent::Blocks(blocks) => {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results: Vec<(String, String)> = Vec::new();
                for block in blocks {
                    match block {
                        AnthropicContentBlock::Text { text, .. } => {
                            text_parts.push(text.clone());
                        }
                        AnthropicContentBlock::Thinking { .. } | AnthropicContentBlock::Other => {
                            // Accepted cleanly when sent/echoed by Claude Code or Anthropic SDKs.
                        }
                        AnthropicContentBlock::Image { source } => {
                            if source.kind != "base64" {
                                return Err(BawleyError::new(
                                    ErrorCode::InvalidRequest,
                                    format!(
                                        "Anthropic image source type {:?} is not supported; use \"base64\"",
                                        source.kind
                                    ),
                                ));
                            }
                            let Some(data) = source.data.as_deref() else {
                                return Err(BawleyError::new(
                                    ErrorCode::InvalidRequest,
                                    "Anthropic base64 image block is missing source.data",
                                ));
                            };
                            images.push(decode_base64(data)?);
                        }
                        AnthropicContentBlock::ToolUse {
                            id, name, input, ..
                        } => {
                            tool_calls.push(ToolCallSpec {
                                id: id.clone(),
                                name: name.clone(),
                                arguments: input.clone(),
                            });
                        }
                        AnthropicContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            ..
                        } => {
                            let body = match content {
                                None => String::new(),
                                Some(AnthropicToolResultContent::Text(s)) => s.clone(),
                                Some(AnthropicToolResultContent::Blocks(bs)) => bs
                                    .iter()
                                    .map(|b| b.text.as_str())
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                            };
                            tool_results.push((tool_use_id.clone(), body));
                        }
                    }
                }
                if !tool_results.is_empty() {
                    for (id, body) in tool_results {
                        messages.push(ChatMessageSpec {
                            role: ChatRole::Tool,
                            content: body,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(id),
                            name: None,
                        });
                    }
                    if !text_parts.is_empty() {
                        messages.push(ChatMessageSpec::text(ChatRole::User, text_parts.join("\n")));
                    }
                } else {
                    messages.push(ChatMessageSpec {
                        role,
                        content: text_parts.join("\n"),
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
            }
        }
    }

    let mut tools: Vec<ToolSpec> = req
        .tools
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|t| !t.name.trim().is_empty())
        .map(|t| ToolSpec {
            name: t.name.clone(),
            description: t.description.clone(),
            parameters: t
                .input_schema
                .clone()
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
        })
        .collect();

    if let Some(tc) = &req.tool_choice {
        let kind = tc.get("type").and_then(|v| v.as_str());
        match kind {
            Some("none") => tools.clear(),
            Some("auto") | Some("any") => {}
            Some("tool") => {
                let wanted = tc.get("name").and_then(|v| v.as_str()).ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "tool_choice type \"tool\" requires a tool name",
                    )
                })?;
                let filtered: Vec<ToolSpec> =
                    tools.into_iter().filter(|t| t.name == wanted).collect();
                if filtered.is_empty() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!("tool_choice names unknown tool {wanted:?}"),
                    ));
                }
                tools = filtered;
            }
            _ => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "Anthropic tool_choice.type must be \"auto\", \"any\", \"none\", or \"tool\"",
                ));
            }
        }
    }

    Ok((messages, tools, max_tokens, images))
}

fn handle_anthropic_count_tokens(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let request: AnthropicMessagesRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let err = BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("invalid /v1/messages/count_tokens request: {e}"),
            );
            respond_anthropic_error(&mut stream, &err);
            return;
        }
    };
    let (messages, tools, _, _) = match parse_anthropic_messages(&request, false) {
        Ok(v) => v,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let (artifact, _) = match runtime.resolve_artifact(&request.model) {
        Ok(v) => v,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let bundle = match runtime.open_bundle(&artifact) {
        Ok(b) => b,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let count = {
        let bundle_guard = bundle.lock().expect("bundle lock");
        let rendered = match bundle_guard.render_chat_with_tools(&messages, &tools) {
            Ok(s) => s,
            Err(e) => {
                respond_anthropic_error(&mut stream, &e);
                return;
            }
        };
        match bundle_guard.encode(&rendered, false) {
            Ok(ids) => ids.len() as u64,
            Err(e) => {
                respond_anthropic_error(&mut stream, &e);
                return;
            }
        }
    };
    let _ = respond_json(
        &mut stream,
        200,
        "OK",
        &serde_json::json!({ "input_tokens": count }),
    );
}

fn handle_anthropic_messages(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let request: AnthropicMessagesRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let err = BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("request does not match the supported Anthropic /v1/messages subset: {e}"),
            )
            .with_action(
                "Supported fields: model, max_tokens, messages, system, tools, tool_choice, stop_sequences, temperature, top_p, stream, metadata; extensions keep_alive, ttl.",
            );
            respond_anthropic_error(&mut stream, &err);
            return;
        }
    };
    let (messages, tools, max_tokens, images) = match parse_anthropic_messages(&request, true) {
        Ok(v) => v,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(request.keep_alive.as_ref(), request.ttl.as_ref()) {
        Ok(k) => k,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };

    let (artifact, adapter) = match runtime.resolve_artifact(&request.model) {
        Ok(v) => v,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let bundle = match runtime.open_bundle(&artifact) {
        Ok(b) => b,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let sampling = bawley_backend::SamplingPolicy {
        temperature: request.temperature.unwrap_or(0.0) as f32,
        top_p: request.top_p.map(|p| p as f32),
    };
    let stop = request.stop_sequences.clone().unwrap_or_default();
    let seed = now_unix_ms();
    let (spec, effective_max_tokens) = {
        let bundle_guard = bundle.lock().expect("bundle lock");
        let rendered = match bundle_guard.render_chat_with_tools(&messages, &tools) {
            Ok(s) => s,
            Err(e) => {
                respond_anthropic_error(&mut stream, &e);
                return;
            }
        };
        let prompt_len = match bundle_guard.encode(&rendered, false) {
            Ok(ids) => ids.len() as u64,
            Err(e) => {
                respond_anthropic_error(&mut stream, &e);
                return;
            }
        };
        // Claude Code routinely sends a fixed max_tokens ceiling (e.g. 32000);
        // clamp to remaining context room when the prompt itself fits, while
        // still failing closed if the prompt exceeds the admitted context.
        let effective = if prompt_len < runtime.default_context {
            max_tokens.min((runtime.default_context - prompt_len).max(1))
        } else {
            max_tokens
        };
        match RequestSpec::chat_with_options(
            &bundle_guard,
            messages,
            &tools,
            None,
            effective,
            stop,
            seed,
            sampling,
            request.stream,
            runtime.default_context,
        ) {
            Ok(s) => (s, effective),
            Err(e) => {
                respond_anthropic_error(&mut stream, &e);
                return;
            }
        }
    };

    let plan = match runtime.plan_for(
        &artifact,
        &adapter,
        runtime.default_budget,
        runtime.default_context,
        effective_max_tokens,
    ) {
        Ok(p) => p,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    if let Err(e) = runtime.plan_admitted(&plan) {
        respond_anthropic_error(&mut stream, &e);
        return;
    }
    if let Err(e) = runtime.admit_engine(&plan) {
        respond_anthropic_error(&mut stream, &e);
        return;
    }
    let ticket = match runtime.submit() {
        Ok(t) => t,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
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
            response_format: None,
            images,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_anthropic_error(&mut stream, &e);
            return;
        }
    };

    let meta = CompletionMeta {
        completion_id: format!("msg_{}", &run.request_id[4..]),
        created: now_unix_ms() / 1000,
        model: request.model.clone(),
        plan: plan.clone(),
        spec,
    };

    if meta.spec.stream {
        stream_anthropic_sse(&mut stream, &runtime, &run, &meta);
    } else {
        collect_anthropic_json(&mut stream, &runtime, &run, &meta);
    }
}

fn anthropic_stop_reason(reason: &str, has_tool_use: bool) -> &'static str {
    if has_tool_use {
        return "tool_use";
    }
    match reason {
        "length" => "max_tokens",
        "stop" => "stop_sequence",
        _ => "end_turn",
    }
}

fn collect_anthropic_json(
    stream: &mut TcpStream,
    runtime: &Runtime,
    run: &crate::runtime::ActiveRun,
    meta: &CompletionMeta,
) {
    let mut text = String::new();
    loop {
        match run.events.recv() {
            Ok(RunEvent::Token { text: t, .. }) => text.push_str(&t),
            Ok(RunEvent::State(_)) => {}
            Ok(RunEvent::Done {
                reason,
                committed,
                generated,
                timing: _,
            }) => {
                let identity = run
                    .identity
                    .get()
                    .cloned()
                    .unwrap_or_else(|| runtime.declared_identity());
                let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
                let mut content = Vec::new();
                let mut has_tool_use = false;
                if meta.spec.tools_enabled {
                    let parsed = parse_tool_calls(&text, "toolu", &run.request_id[4..]);
                    if !parsed.text.is_empty() || parsed.tool_calls.is_empty() {
                        content.push(serde_json::json!({
                            "type": "text",
                            "text": parsed.text,
                        }));
                    }
                    for tc in parsed.tool_calls {
                        has_tool_use = true;
                        content.push(serde_json::json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }));
                    }
                } else {
                    content.push(serde_json::json!({
                        "type": "text",
                        "text": text,
                    }));
                }
                let mut body = serde_json::json!({
                    "id": meta.completion_id,
                    "type": "message",
                    "role": "assistant",
                    "model": meta.model,
                    "content": content,
                    "stop_reason": anthropic_stop_reason(&reason, has_tool_use),
                    "stop_sequence": serde_json::Value::Null,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": committed,
                    },
                    "bawley": bawley_extension(&identity, meta, run),
                });
                body["bawley"]["generated_tokens"] = serde_json::json!(generated);
                let _ = respond_json(stream, 200, "OK", &body);
                return;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                let err = BawleyError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action);
                respond_anthropic_error(stream, &err);
                return;
            }
            Err(_) => {
                let err = BawleyError::new(
                    ErrorCode::WorkerFailed,
                    "run event stream closed unexpectedly",
                );
                respond_anthropic_error(stream, &err);
                return;
            }
        }
    }
}

fn stream_anthropic_sse(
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

    let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
    let msg_start = serde_json::json!({
        "type": "message_start",
        "message": {
            "id": meta.completion_id,
            "type": "message",
            "role": "assistant",
            "model": meta.model,
            "content": [],
            "stop_reason": serde_json::Value::Null,
            "stop_sequence": serde_json::Value::Null,
            "usage": {
                "input_tokens": prompt_tokens,
                "output_tokens": 0,
            },
        }
    });
    if write_named_sse(stream, "message_start", &msg_start.to_string()).is_err() {
        run.request_cancel();
        return;
    }

    let mut next_block_index = 0usize;
    let mut text_block_open: Option<usize> = None;
    let mut tool_pending = String::new();
    let mut buffering_tools = false;

    let emit_text_delta = |stream: &mut TcpStream,
                           next_block_index: &mut usize,
                           text_block_open: &mut Option<usize>,
                           piece: &str|
     -> bool {
        if piece.is_empty() {
            return true;
        }
        let idx = match *text_block_open {
            Some(i) => i,
            None => {
                let i = *next_block_index;
                *next_block_index += 1;
                *text_block_open = Some(i);
                let start = serde_json::json!({
                    "type": "content_block_start",
                    "index": i,
                    "content_block": {"type": "text", "text": ""},
                });
                if write_named_sse(stream, "content_block_start", &start.to_string()).is_err() {
                    return false;
                }
                i
            }
        };
        let delta = serde_json::json!({
            "type": "content_block_delta",
            "index": idx,
            "delta": {"type": "text_delta", "text": piece},
        });
        write_named_sse(stream, "content_block_delta", &delta.to_string()).is_ok()
    };

    loop {
        match run.events.recv() {
            Ok(RunEvent::State(_)) => {}
            Ok(RunEvent::Token { text, .. }) => {
                if !meta.spec.tools_enabled {
                    if !emit_text_delta(stream, &mut next_block_index, &mut text_block_open, &text)
                    {
                        run.request_cancel();
                        return;
                    }
                } else if buffering_tools {
                    tool_pending.push_str(&text);
                } else {
                    tool_pending.push_str(&text);
                    if let Some(pos) = tool_pending.find("<tool_call>") {
                        let safe = tool_pending[..pos].to_string();
                        tool_pending = tool_pending[pos..].to_string();
                        buffering_tools = true;
                        if !emit_text_delta(
                            stream,
                            &mut next_block_index,
                            &mut text_block_open,
                            &safe,
                        ) {
                            run.request_cancel();
                            return;
                        }
                    } else {
                        let keep_tail = safe_tool_tag_prefix_len(&tool_pending);
                        let flush_len = tool_pending.len() - keep_tail;
                        if flush_len > 0 {
                            let safe = tool_pending[..flush_len].to_string();
                            tool_pending = tool_pending[flush_len..].to_string();
                            if !emit_text_delta(
                                stream,
                                &mut next_block_index,
                                &mut text_block_open,
                                &safe,
                            ) {
                                run.request_cancel();
                                return;
                            }
                        }
                    }
                }
            }
            Ok(RunEvent::Done {
                reason,
                committed,
                generated: _,
                timing: _,
            }) => {
                let mut has_tool_use = false;
                let mut parsed_calls = Vec::new();
                if meta.spec.tools_enabled && !tool_pending.is_empty() {
                    let parsed = parse_tool_calls(&tool_pending, "toolu", &run.request_id[4..]);
                    if !parsed.text.is_empty() {
                        let _ = emit_text_delta(
                            stream,
                            &mut next_block_index,
                            &mut text_block_open,
                            &parsed.text,
                        );
                    }
                    parsed_calls = parsed.tool_calls;
                }
                if let Some(idx) = text_block_open.take() {
                    let stop = serde_json::json!({
                        "type": "content_block_stop",
                        "index": idx,
                    });
                    let _ = write_named_sse(stream, "content_block_stop", &stop.to_string());
                }
                for tc in parsed_calls {
                    has_tool_use = true;
                    let idx = next_block_index;
                    next_block_index += 1;
                    let start = serde_json::json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {},
                        },
                    });
                    let _ = write_named_sse(stream, "content_block_start", &start.to_string());
                    let delta = serde_json::json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": tc.arguments.to_string(),
                        },
                    });
                    let _ = write_named_sse(stream, "content_block_delta", &delta.to_string());
                    let stop = serde_json::json!({
                        "type": "content_block_stop",
                        "index": idx,
                    });
                    let _ = write_named_sse(stream, "content_block_stop", &stop.to_string());
                }
                let msg_delta = serde_json::json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": anthropic_stop_reason(&reason, has_tool_use),
                        "stop_sequence": serde_json::Value::Null,
                    },
                    "usage": {
                        "output_tokens": committed,
                    },
                });
                let _ = write_named_sse(stream, "message_delta", &msg_delta.to_string());
                let _ = write_named_sse(
                    stream,
                    "message_stop",
                    &serde_json::json!({"type": "message_stop"}).to_string(),
                );
                runtime.logger.info(
                    "ANTHROPIC_SSE_DONE",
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
                let err = serde_json::json!({
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "code": code,
                        "message": message,
                        "action": action,
                    }
                });
                let _ = write_named_sse(stream, "error", &err.to_string());
                return;
            }
            Err(_) => return,
        }
    }
}

// ---- OpenAI /v1/responses handler (Codex CLI & OpenAI Responses SDK) ----

fn extract_responses_content_text(val: Option<&serde_json::Value>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    if !out.is_empty() && !s.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(s);
                } else if let Some(obj) = part.as_object() {
                    let text = obj
                        .get("text")
                        .and_then(|t| t.as_str())
                        .or_else(|| obj.get("content").and_then(|t| t.as_str()));
                    if let Some(s) = text {
                        if !out.is_empty() && !s.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(s);
                    }
                }
            }
            out
        }
        other => other.to_string(),
    }
}

type ParsedResponsesInput = (Vec<ChatMessageSpec>, Vec<ToolSpec>, Option<ResponseFormat>);

fn parse_openai_responses(
    req: &OpenAiResponsesRequest,
) -> Result<ParsedResponsesInput, BawleyError> {
    if let Some(t) = req.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "temperature must be within 0.0..=2.0",
            ));
        }
    }
    if let Some(p) = req.top_p {
        if !(0.0..=1.0).contains(&p) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "top_p must be within 0.0..=1.0",
            ));
        }
    }
    if let Some(0) = req.max_output_tokens {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "max_output_tokens must be positive",
        ));
    }

    let mut messages = Vec::new();
    if let Some(inst) = req.instructions.as_deref() {
        if !inst.is_empty() {
            messages.push(ChatMessageSpec::text(ChatRole::System, inst.to_string()));
        }
    }

    match req.input.as_ref() {
        None => {}
        Some(serde_json::Value::String(s)) => {
            messages.push(ChatMessageSpec::text(ChatRole::User, s.clone()));
        }
        Some(serde_json::Value::Array(items)) => {
            for item in items {
                let Some(obj) = item.as_object() else {
                    if let Some(s) = item.as_str() {
                        messages.push(ChatMessageSpec::text(ChatRole::User, s.to_string()));
                    }
                    continue;
                };
                let kind = obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("message");
                match kind {
                    "message" => {
                        let role_str = obj.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let role = ChatRole::parse(role_str).ok_or_else(|| {
                            BawleyError::new(
                                ErrorCode::InvalidRequest,
                                format!("unsupported /v1/responses message role {role_str:?}"),
                            )
                        })?;
                        let content = extract_responses_content_text(obj.get("content"));
                        if role == ChatRole::System {
                            if !content.is_empty() {
                                if let Some(first) =
                                    messages.first_mut().filter(|m| m.role == ChatRole::System)
                                {
                                    if !first.content.is_empty() {
                                        first.content.push_str("\n\n");
                                    }
                                    first.content.push_str(&content);
                                } else {
                                    messages.insert(
                                        0,
                                        ChatMessageSpec::text(ChatRole::System, content),
                                    );
                                }
                            }
                        } else {
                            messages.push(ChatMessageSpec::text(role, content));
                        }
                    }
                    "function_call" => {
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let name = obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let args = match obj.get("arguments") {
                            Some(serde_json::Value::String(s)) => serde_json::from_str(s)
                                .unwrap_or_else(|_| serde_json::Value::String(s.clone())),
                            Some(other) => other.clone(),
                            None => serde_json::json!({}),
                        };
                        let tc = ToolCallSpec {
                            id: call_id,
                            name,
                            arguments: args,
                        };
                        if let Some(last) = messages.last_mut() {
                            if last.role == ChatRole::Assistant {
                                last.tool_calls.push(tc);
                                continue;
                            }
                        }
                        messages.push(ChatMessageSpec {
                            role: ChatRole::Assistant,
                            content: String::new(),
                            tool_calls: vec![tc],
                            tool_call_id: None,
                            name: None,
                        });
                    }
                    "function_call_output" => {
                        let call_id = obj
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0")
                            .to_string();
                        let output = extract_responses_content_text(obj.get("output"));
                        messages.push(ChatMessageSpec {
                            role: ChatRole::Tool,
                            content: output,
                            tool_calls: Vec::new(),
                            tool_call_id: Some(call_id),
                            name: None,
                        });
                    }
                    // Reasoning / item_reference / built-in metadata items are accepted cleanly.
                    _ => {}
                }
            }
        }
        Some(other) => {
            messages.push(ChatMessageSpec::text(ChatRole::User, other.to_string()));
        }
    }

    if messages.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "/v1/responses requires a non-empty input",
        ));
    }

    let mut tools = Vec::new();
    if let Some(raw_tools) = req.tools.as_deref() {
        for t in raw_tools {
            let Some(obj) = t.as_object() else { continue };
            let kind = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if kind == "function" {
                // Support both Responses flat format (`name`, `description`, `parameters`)
                // and Chat Completions nested format (`function: { name, ... }`).
                let src = obj
                    .get("function")
                    .and_then(|v| v.as_object())
                    .unwrap_or(obj);
                if let Some(name) = src
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    tools.push(ToolSpec {
                        name: name.to_string(),
                        description: src
                            .get("description")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                        parameters: src.get("parameters").cloned().unwrap_or_else(
                            || serde_json::json!({"type": "object", "properties": {}}),
                        ),
                    });
                }
            } else if kind == "custom" {
                if let Some(name) = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                {
                    tools.push(ToolSpec {
                        name: name.to_string(),
                        description: obj
                            .get("description")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string()),
                        parameters: serde_json::json!({
                            "type": "object",
                            "properties": { "input": { "type": "string" } },
                            "required": ["input"]
                        }),
                    });
                }
            }
        }
    }

    if let Some(tc) = req.tool_choice.as_ref() {
        match tc {
            serde_json::Value::String(s) if s == "none" => tools.clear(),
            serde_json::Value::Object(obj)
                if obj.get("type").and_then(|v| v.as_str()) == Some("function") =>
            {
                if let Some(wanted) = obj.get("name").and_then(|v| v.as_str()) {
                    if tools.iter().any(|t| t.name == wanted) {
                        tools.retain(|t| t.name == wanted);
                    }
                }
            }
            _ => {}
        }
    }

    let response_format = if let Some(fmt) = req
        .text
        .as_ref()
        .and_then(|t| t.get("format"))
        .and_then(|f| f.as_object())
    {
        match fmt.get("type").and_then(|v| v.as_str()) {
            Some("json_object") => {
                let rf = ResponseFormat::JsonObject;
                rf.validate()?;
                Some(rf)
            }
            Some("json_schema") => {
                let name = fmt
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("response")
                    .to_string();
                let schema = fmt.get("schema").cloned().ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "text.format type \"json_schema\" requires a schema object",
                    )
                })?;
                let strict = fmt.get("strict").and_then(|v| v.as_bool()).unwrap_or(true);
                let rf = ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                };
                rf.validate()?;
                Some(rf)
            }
            _ => None,
        }
    } else {
        None
    };

    Ok((messages, tools, response_format))
}

fn handle_openai_responses(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let request: OpenAiResponsesRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let err = BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("invalid /v1/responses request: {e}"),
            );
            respond_error(&mut stream, &err);
            return;
        }
    };
    let (messages, tools, response_format) = match parse_openai_responses(&request) {
        Ok(v) => v,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(request.keep_alive.as_ref(), request.ttl.as_ref()) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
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
    let max_tokens = request
        .max_output_tokens
        .unwrap_or(runtime.default_max_output);
    let sampling = bawley_backend::SamplingPolicy {
        temperature: request.temperature.unwrap_or(0.0) as f32,
        top_p: request.top_p.map(|p| p as f32),
    };
    let seed = now_unix_ms();
    let (spec, effective_max_tokens) = {
        let bundle_guard = bundle.lock().expect("bundle lock");
        let rendered = match bundle_guard.render_chat_with_tools(&messages, &tools) {
            Ok(s) => s,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
        let prompt_len = match bundle_guard.encode(&rendered, false) {
            Ok(ids) => ids.len() as u64,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
        let effective = if prompt_len < runtime.default_context {
            max_tokens.min((runtime.default_context - prompt_len).max(1))
        } else {
            max_tokens
        };
        match RequestSpec::chat_with_options(
            &bundle_guard,
            messages,
            &tools,
            response_format.clone(),
            effective,
            Vec::new(),
            seed,
            sampling,
            request.stream,
            runtime.default_context,
        ) {
            Ok(s) => (s, effective),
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
        effective_max_tokens,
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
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
            response_format,
            images: Vec::new(),
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };

    let meta = CompletionMeta {
        completion_id: format!("resp_{}", &run.request_id[4..]),
        created: now_unix_ms() / 1000,
        model: request.model.clone(),
        plan: plan.clone(),
        spec,
    };

    if meta.spec.stream {
        stream_responses_sse(&mut stream, &runtime, &run, &meta);
    } else {
        collect_responses_json(&mut stream, &runtime, &run, &meta);
    }
}

fn build_responses_object(
    meta: &CompletionMeta,
    status: &str,
    output: Vec<serde_json::Value>,
    output_text: &str,
    input_tokens: u64,
    output_tokens: u64,
) -> serde_json::Value {
    serde_json::json!({
        "id": meta.completion_id,
        "object": "response",
        "created_at": meta.created,
        "status": status,
        "error": serde_json::Value::Null,
        "incomplete_details": if status == "incomplete" {
            serde_json::json!({"reason": "max_output_tokens"})
        } else {
            serde_json::Value::Null
        },
        "model": meta.model,
        "output": output,
        "output_text": output_text,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "input_tokens_details": { "cached_tokens": 0 },
            "output_tokens_details": { "reasoning_tokens": 0 }
        }
    })
}

fn collect_responses_json(
    stream: &mut TcpStream,
    runtime: &Runtime,
    run: &crate::runtime::ActiveRun,
    meta: &CompletionMeta,
) {
    let mut text = String::new();
    loop {
        match run.events.recv() {
            Ok(RunEvent::Token { text: t, .. }) => text.push_str(&t),
            Ok(RunEvent::State(_)) => {}
            Ok(RunEvent::Done {
                reason,
                committed,
                generated,
                timing: _,
            }) => {
                let identity = run
                    .identity
                    .get()
                    .cloned()
                    .unwrap_or_else(|| runtime.declared_identity());
                let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
                let suffix = &run.request_id[4..];
                let mut output = Vec::new();
                let visible_text: String;
                if meta.spec.tools_enabled {
                    let parsed = parse_tool_calls(&text, "call", suffix);
                    visible_text = parsed.text.clone();
                    if !parsed.text.is_empty() || parsed.tool_calls.is_empty() {
                        output.push(serde_json::json!({
                            "id": format!("msg_{suffix}"),
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [{
                                "type": "output_text",
                                "text": parsed.text,
                                "annotations": [],
                            }],
                        }));
                    }
                    for (idx, tc) in parsed.tool_calls.into_iter().enumerate() {
                        output.push(serde_json::json!({
                            "id": format!("fc_{suffix}_{idx}"),
                            "type": "function_call",
                            "status": "completed",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments.to_string(),
                        }));
                    }
                } else {
                    visible_text = text.clone();
                    output.push(serde_json::json!({
                        "id": format!("msg_{suffix}"),
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": text,
                            "annotations": [],
                        }],
                    }));
                }
                let status = if reason == "length" {
                    "incomplete"
                } else {
                    "completed"
                };
                let mut body = build_responses_object(
                    meta,
                    status,
                    output,
                    &visible_text,
                    prompt_tokens,
                    committed,
                );
                body["bawley"] = bawley_extension(&identity, meta, run);
                body["bawley"]["generated_tokens"] = serde_json::json!(generated);
                let _ = respond_json(stream, 200, "OK", &body);
                return;
            }
            Ok(RunEvent::Error {
                code,
                message,
                action,
            }) => {
                let err = BawleyError::new(
                    serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                        .unwrap_or(ErrorCode::WorkerFailed),
                    message,
                )
                .with_action(action);
                respond_error(stream, &err);
                return;
            }
            Err(_) => {
                let err = BawleyError::new(
                    ErrorCode::WorkerFailed,
                    "run event stream closed unexpectedly",
                );
                respond_error(stream, &err);
                return;
            }
        }
    }
}

fn stream_responses_sse(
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

    let prompt_tokens = meta.spec.prompt_tokens.len() as u64;
    let suffix = &run.request_id[4..];
    let msg_id = format!("msg_{suffix}");
    let mut seq = 0u64;
    let emit_ev = |stream: &mut TcpStream,
                   seq: &mut u64,
                   kind: &str,
                   mut payload: serde_json::Value|
     -> bool {
        payload["type"] = serde_json::json!(kind);
        payload["sequence_number"] = serde_json::json!(*seq);
        *seq += 1;
        write_named_sse(stream, kind, &payload.to_string()).is_ok()
    };

    let init_resp = build_responses_object(meta, "in_progress", Vec::new(), "", prompt_tokens, 0);
    if !emit_ev(
        stream,
        &mut seq,
        "response.created",
        serde_json::json!({ "response": init_resp }),
    ) || !emit_ev(
        stream,
        &mut seq,
        "response.in_progress",
        serde_json::json!({ "response": init_resp }),
    ) {
        run.request_cancel();
        return;
    }

    let mut next_output_index = 0usize;
    let mut text_output_index: Option<usize> = None;
    let mut accumulated_text = String::new();
    let mut tool_pending = String::new();
    let mut buffering_tools = false;

    let emit_text = |stream: &mut TcpStream,
                     seq: &mut u64,
                     next_output_index: &mut usize,
                     text_output_index: &mut Option<usize>,
                     accumulated_text: &mut String,
                     piece: &str|
     -> bool {
        if piece.is_empty() {
            return true;
        }
        let out_idx = match *text_output_index {
            Some(i) => i,
            None => {
                let i = *next_output_index;
                *next_output_index += 1;
                *text_output_index = Some(i);
                let item = serde_json::json!({
                    "id": msg_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                });
                if !emit_ev(
                    stream,
                    seq,
                    "response.output_item.added",
                    serde_json::json!({ "output_index": i, "item": item }),
                ) {
                    return false;
                }
                let part = serde_json::json!({
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                });
                if !emit_ev(
                    stream,
                    seq,
                    "response.content_part.added",
                    serde_json::json!({
                        "item_id": msg_id,
                        "output_index": i,
                        "content_index": 0,
                        "part": part,
                    }),
                ) {
                    return false;
                }
                i
            }
        };
        accumulated_text.push_str(piece);
        emit_ev(
            stream,
            seq,
            "response.output_text.delta",
            serde_json::json!({
                "item_id": msg_id,
                "output_index": out_idx,
                "content_index": 0,
                "delta": piece,
            }),
        )
    };

    loop {
        match run.events.recv() {
            Ok(RunEvent::State(_)) => {}
            Ok(RunEvent::Token { text, .. }) => {
                if !meta.spec.tools_enabled {
                    if !emit_text(
                        stream,
                        &mut seq,
                        &mut next_output_index,
                        &mut text_output_index,
                        &mut accumulated_text,
                        &text,
                    ) {
                        run.request_cancel();
                        return;
                    }
                } else if buffering_tools {
                    tool_pending.push_str(&text);
                } else {
                    tool_pending.push_str(&text);
                    if let Some(pos) = tool_pending.find("<tool_call>") {
                        let safe = tool_pending[..pos].to_string();
                        tool_pending = tool_pending[pos..].to_string();
                        buffering_tools = true;
                        if !emit_text(
                            stream,
                            &mut seq,
                            &mut next_output_index,
                            &mut text_output_index,
                            &mut accumulated_text,
                            &safe,
                        ) {
                            run.request_cancel();
                            return;
                        }
                    } else {
                        let keep_tail = safe_tool_tag_prefix_len(&tool_pending);
                        let flush_len = tool_pending.len() - keep_tail;
                        if flush_len > 0 {
                            let safe = tool_pending[..flush_len].to_string();
                            tool_pending = tool_pending[flush_len..].to_string();
                            if !emit_text(
                                stream,
                                &mut seq,
                                &mut next_output_index,
                                &mut text_output_index,
                                &mut accumulated_text,
                                &safe,
                            ) {
                                run.request_cancel();
                                return;
                            }
                        }
                    }
                }
            }
            Ok(RunEvent::Done {
                reason,
                committed,
                generated: _,
                timing: _,
            }) => {
                let mut parsed_calls = Vec::new();
                if meta.spec.tools_enabled && !tool_pending.is_empty() {
                    let parsed = parse_tool_calls(&tool_pending, "call", suffix);
                    if !parsed.text.is_empty() {
                        let _ = emit_text(
                            stream,
                            &mut seq,
                            &mut next_output_index,
                            &mut text_output_index,
                            &mut accumulated_text,
                            &parsed.text,
                        );
                    }
                    parsed_calls = parsed.tool_calls;
                }
                let mut final_output = Vec::new();
                if let Some(out_idx) = text_output_index.take() {
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.output_text.done",
                        serde_json::json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "text": accumulated_text,
                        }),
                    );
                    let part = serde_json::json!({
                        "type": "output_text",
                        "text": accumulated_text,
                        "annotations": [],
                    });
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.content_part.done",
                        serde_json::json!({
                            "item_id": msg_id,
                            "output_index": out_idx,
                            "content_index": 0,
                            "part": part,
                        }),
                    );
                    let done_item = serde_json::json!({
                        "id": msg_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [part],
                    });
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.output_item.done",
                        serde_json::json!({ "output_index": out_idx, "item": done_item }),
                    );
                    final_output.push(done_item);
                }
                for (fc_i, tc) in parsed_calls.into_iter().enumerate() {
                    let out_idx = next_output_index;
                    next_output_index += 1;
                    let item_id = format!("fc_{suffix}_{fc_i}");
                    let args_str = tc.arguments.to_string();
                    let added_item = serde_json::json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": "",
                    });
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.output_item.added",
                        serde_json::json!({ "output_index": out_idx, "item": added_item }),
                    );
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.function_call_arguments.delta",
                        serde_json::json!({
                            "item_id": item_id,
                            "output_index": out_idx,
                            "delta": args_str,
                        }),
                    );
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.function_call_arguments.done",
                        serde_json::json!({
                            "item_id": item_id,
                            "output_index": out_idx,
                            "arguments": args_str,
                        }),
                    );
                    let done_item = serde_json::json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": tc.id,
                        "name": tc.name,
                        "arguments": args_str,
                    });
                    let _ = emit_ev(
                        stream,
                        &mut seq,
                        "response.output_item.done",
                        serde_json::json!({ "output_index": out_idx, "item": done_item }),
                    );
                    final_output.push(done_item);
                }
                let status = if reason == "length" {
                    "incomplete"
                } else {
                    "completed"
                };
                let completed = build_responses_object(
                    meta,
                    status,
                    final_output,
                    &accumulated_text,
                    prompt_tokens,
                    committed,
                );
                let ev_name = if status == "incomplete" {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                let _ = emit_ev(
                    stream,
                    &mut seq,
                    ev_name,
                    serde_json::json!({ "response": completed }),
                );
                runtime.logger.info(
                    "OPENAI_RESPONSES_SSE_DONE",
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
                let _ = emit_ev(
                    stream,
                    &mut seq,
                    "error",
                    serde_json::json!({
                        "code": code,
                        "message": message,
                        "action": action,
                    }),
                );
                return;
            }
            Err(_) => return,
        }
    }
}

// ---- OpenAI /v1/completions (raw text completions for eval harnesses) ----

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiCompletionRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u64>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    stop: Option<OpenAiStop>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    ttl: Option<serde_json::Value>,
}

fn handle_openai_completions(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let request: OpenAiCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("request does not match the supported /v1/completions subset: {e}"),
                )
                .with_action(
                    "Supported fields: model, prompt, stream, max_tokens, temperature, top_p, stop, seed, keep_alive, ttl.",
                ),
            );
            return;
        }
    };
    if request.prompt.is_empty() {
        respond_error(
            &mut stream,
            &BawleyError::new(ErrorCode::InvalidRequest, "prompt must be non-empty"),
        );
        return;
    }
    let keep_alive = match request_keep_alive(request.keep_alive.as_ref(), request.ttl.as_ref()) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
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
    let sampling = bawley_backend::SamplingPolicy {
        temperature: request.temperature.unwrap_or(0.0) as f32,
        top_p: request.top_p.map(|p| p as f32),
    };
    let stop = match &request.stop {
        None => Vec::new(),
        Some(OpenAiStop::One(s)) => vec![s.clone()],
        Some(OpenAiStop::Many(v)) => v.clone(),
    };
    let seed = request.seed.unwrap_or_else(now_unix_ms);
    let spec = {
        let guard = bundle.lock().expect("bundle lock");
        match RequestSpec::raw(
            &guard,
            request.prompt.clone(),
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
    if let Err(e) = runtime
        .plan_admitted(&plan)
        .and_then(|_| runtime.admit_engine(&plan))
    {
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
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
            response_format: None,
            images: Vec::new(),
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let completion_id = format!("cmpl-{}", &run.request_id[4..]);
    let created = now_unix_ms() / 1000;
    let prompt_tokens = spec.prompt_tokens.len() as u64;
    if request.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
        if stream.write_all(head.as_bytes()).is_err() {
            run.request_cancel();
            return;
        }
        let _ = stream.flush();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text, .. }) => {
                    let chunk = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": request.model,
                        "choices": [{"text": text, "index": 0, "finish_reason": serde_json::Value::Null}],
                    });
                    if write_sse(&mut stream, &chunk.to_string()).is_err() {
                        run.request_cancel();
                        return;
                    }
                }
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let final_chunk = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": request.model,
                        "choices": [{"text": "", "index": 0, "finish_reason": normalize_finish(&reason)}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": committed,
                            "total_tokens": prompt_tokens + committed,
                        }
                    });
                    let _ = write_sse(&mut stream, &final_chunk.to_string());
                    let _ = write_sse(&mut stream, "[DONE]");
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let err = serde_json::json!({"error": {"code": code, "message": message, "action": action}});
                    let _ = write_sse(&mut stream, &err.to_string());
                    return;
                }
                Err(_) => return,
            }
        }
    } else {
        let mut text = String::new();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text: t, .. }) => text.push_str(&t),
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let body = serde_json::json!({
                        "id": completion_id,
                        "object": "text_completion",
                        "created": created,
                        "model": request.model,
                        "choices": [{
                            "text": text,
                            "index": 0,
                            "finish_reason": normalize_finish(&reason),
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": committed,
                            "total_tokens": prompt_tokens + committed,
                        }
                    });
                    let _ = respond_json(&mut stream, 200, "OK", &body);
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let err = BawleyError::new(
                        serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                            .unwrap_or(ErrorCode::WorkerFailed),
                        message,
                    )
                    .with_action(action);
                    respond_error(&mut stream, &err);
                    return;
                }
                Err(_) => {
                    respond_error(
                        &mut stream,
                        &BawleyError::new(
                            ErrorCode::WorkerFailed,
                            "run event stream closed unexpectedly",
                        ),
                    );
                    return;
                }
            }
        }
    }
}

// ---- Ollama-compatible HTTP API (/api/tags, /api/ps, /api/show, /api/generate, /api/chat) ----

fn ollama_timestamp(unix_ms: u64) -> String {
    let secs = (unix_ms / 1000) as libc::time_t;
    let nanos = (unix_ms % 1000) * 1_000_000;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: `secs` and `tm` are valid stack locals passed to POSIX `gmtime_r`.
    let ok = unsafe { !libc::gmtime_r(&secs, &mut tm).is_null() };
    if ok {
        format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:09}Z",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec,
            nanos
        )
    } else {
        "1970-01-01T00:00:00Z".to_string()
    }
}

fn ollama_tags(runtime: &Runtime) -> serde_json::Value {
    let aliases = bawley_store::aliases::AliasRegistry::load(&runtime.layout).unwrap_or_default();
    let mut reverse: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (alias, id) in &aliases.aliases {
        reverse.entry(id.as_str()).or_default().push(alias.as_str());
    }
    let mut models = Vec::new();
    if let Ok(manifests) = bawley_store::aliases::list_manifests(&runtime.layout) {
        for m in manifests {
            let id = m.artifact_id.as_str();
            let names: Vec<String> = match reverse.get(id) {
                Some(list) if !list.is_empty() => list.iter().map(|s| (*s).to_string()).collect(),
                _ => vec![id.to_string()],
            };
            let family = m.arch_id.clone().unwrap_or_else(|| "unknown".into());
            let quant = m.quant_label.clone().unwrap_or_else(|| "unknown".into());
            let modified = ollama_timestamp(m.created_unix_ms);
            for name in names {
                models.push(serde_json::json!({
                    "name": name,
                    "model": name,
                    "modified_at": modified,
                    "size": m.file_bytes,
                    "digest": id,
                    "details": {
                        "parent_model": "",
                        "format": format!("{:?}", m.format).to_ascii_lowercase(),
                        "family": family,
                        "families": [family],
                        "parameter_size": "",
                        "quantization_level": quant,
                    }
                }));
            }
        }
    }
    serde_json::json!({"models": models})
}

fn ollama_ps(runtime: &Runtime) -> serde_json::Value {
    let aliases = bawley_store::aliases::AliasRegistry::load(&runtime.layout).unwrap_or_default();
    let reverse: BTreeMap<&str, &str> = aliases
        .aliases
        .iter()
        .map(|(a, id)| (id.as_str(), a.as_str()))
        .collect();
    let status = runtime.status();
    let models: Vec<serde_json::Value> = status
        .loaded_models
        .into_iter()
        .map(|m| {
            let name = reverse
                .get(m.artifact_id.as_str())
                .copied()
                .unwrap_or(&m.artifact_id);
            let expires = m
                .expires_in_ms
                .map(|rem| ollama_timestamp(now_unix_ms().saturating_add(rem)))
                .unwrap_or_else(|| "0001-01-01T00:00:00Z".into());
            serde_json::json!({
                "name": name,
                "model": name,
                "size": m.charged_bytes,
                "digest": m.artifact_id,
                "size_vram": m.charged_bytes,
                "expires_at": expires,
            })
        })
        .collect();
    serde_json::json!({"models": models})
}

#[derive(Debug, Deserialize)]
struct OllamaShowRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

fn ollama_show(runtime: &Runtime, body: &[u8]) -> Result<serde_json::Value, BawleyError> {
    let req: OllamaShowRequest = serde_json::from_slice(body).map_err(|e| {
        BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("invalid /api/show request: {e}"),
        )
    })?;
    let target = req
        .model
        .or(req.name)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| BawleyError::new(ErrorCode::InvalidRequest, "/api/show requires 'model'"))?;
    let (artifact, adapter) = runtime.resolve_artifact(&target)?;
    let family = artifact.arch_id.clone().unwrap_or_else(|| "unknown".into());
    let quant = artifact
        .quant_label
        .clone()
        .unwrap_or_else(|| "unknown".into());
    Ok(serde_json::json!({
        "modelfile": format!("FROM {}", target),
        "details": {
            "parent_model": "",
            "format": format!("{:?}", artifact.format).to_ascii_lowercase(),
            "family": family,
            "families": [family],
            "quantization_level": quant,
        },
        "model_info": {
            "general.architecture": family,
            "bawley.artifact_id": artifact.artifact_id.as_str(),
            "bawley.file_bytes": artifact.file_bytes,
            "bawley.context_length": artifact.advertised_context_length,
            "bawley.adapter_certification": adapter.certification_state(),
        },
    }))
}

#[derive(Debug, Default, Deserialize)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    num_predict: Option<i64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<OpenAiStop>,
}

fn parse_ollama_format(
    format: Option<&serde_json::Value>,
) -> Result<Option<ResponseFormat>, BawleyError> {
    match format {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) if s.is_empty() => Ok(None),
        Some(serde_json::Value::String(s)) if s == "json" => Ok(Some(ResponseFormat::JsonObject)),
        Some(serde_json::Value::Object(_)) => Ok(Some(ResponseFormat::JsonSchema {
            name: "ollama_schema".into(),
            schema: format.unwrap().clone(),
            strict: true,
        })),
        Some(other) => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("unsupported Ollama format {other}; expected \"json\" or a JSON Schema object"),
        )),
    }
}

fn ollama_default_stream() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateRequest {
    model: String,
    prompt: String,
    #[serde(default = "ollama_default_stream")]
    stream: bool,
    #[serde(default)]
    format: Option<serde_json::Value>,
    #[serde(default)]
    options: Option<OllamaOptions>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaChatMessage {
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Option<Vec<OllamaToolCall>>,
    #[serde(default)]
    tool_name: Option<String>,
    #[serde(default)]
    images: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaToolCall {
    function: OpenAiToolCallFunction,
}

#[derive(Debug, Deserialize)]
struct OllamaChatRequest {
    model: String,
    messages: Vec<OllamaChatMessage>,
    #[serde(default = "ollama_default_stream")]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<OpenAiTool>>,
    #[serde(default)]
    format: Option<serde_json::Value>,
    #[serde(default)]
    options: Option<OllamaOptions>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
}

fn write_ndjson_line(stream: &mut TcpStream, value: &serde_json::Value) -> std::io::Result<()> {
    let mut line = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
    line.push(b'\n');
    stream.write_all(&line)?;
    stream.flush()
}

fn handle_ollama_generate(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let req: OllamaGenerateRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid /api/generate request: {e}"),
                ),
            );
            return;
        }
    };
    if req.prompt.is_empty() {
        respond_error(
            &mut stream,
            &BawleyError::new(ErrorCode::InvalidRequest, "prompt must be non-empty"),
        );
        return;
    }
    let mut images = Vec::with_capacity(req.images.len());
    for raw_b64 in &req.images {
        match decode_base64(raw_b64) {
            Ok(bytes) => images.push(bytes),
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        }
    }
    let response_format = match parse_ollama_format(req.format.as_ref()) {
        Ok(rf) => rf,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(req.keep_alive.as_ref(), None) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let opts = req.options.unwrap_or_default();
    let max_tokens = match opts.num_predict {
        Some(n) if n > 0 => n as u64,
        _ => runtime.default_max_output,
    };
    let sampling = bawley_backend::SamplingPolicy {
        temperature: opts.temperature.unwrap_or(0.0) as f32,
        top_p: opts.top_p.map(|p| p as f32),
    };
    let stop = match opts.stop {
        None => Vec::new(),
        Some(OpenAiStop::One(s)) => vec![s],
        Some(OpenAiStop::Many(v)) => v,
    };
    let seed = opts.seed.unwrap_or_else(now_unix_ms);
    let (artifact, adapter) = match runtime.resolve_artifact(&req.model) {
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
    let mut spec = {
        let guard = bundle.lock().expect("bundle lock");
        match RequestSpec::raw(
            &guard,
            req.prompt,
            max_tokens,
            stop,
            seed,
            sampling,
            req.stream,
            runtime.default_context,
        ) {
            Ok(s) => s,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        }
    };
    spec.response_format = response_format;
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
    if let Err(e) = runtime
        .plan_admitted(&plan)
        .and_then(|_| runtime.admit_engine(&plan))
    {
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let started = std::time::Instant::now();
    let run = match runtime.start_run(
        &ticket,
        plan,
        artifact_ref,
        crate::runtime::RunRequest {
            prompt_tokens: spec.prompt_tokens.clone(),
            max_output_tokens: spec.max_output_tokens,
            stop: spec.stop.clone(),
            seed: spec.seed,
            sampling: spec.sampling,
            ignore_eos: false,
            keep_alive,
            response_format: spec.response_format.clone(),
            images,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let prompt_tokens = spec.prompt_tokens.len() as u64;
    if req.stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(head.as_bytes()).is_err() {
            run.request_cancel();
            return;
        }
        let _ = stream.flush();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text, .. }) => {
                    let line = serde_json::json!({
                        "model": req.model,
                        "created_at": ollama_timestamp(now_unix_ms()),
                        "response": text,
                        "done": false,
                    });
                    if write_ndjson_line(&mut stream, &line).is_err() {
                        run.request_cancel();
                        return;
                    }
                }
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let line = serde_json::json!({
                        "model": req.model,
                        "created_at": ollama_timestamp(now_unix_ms()),
                        "response": "",
                        "done": true,
                        "done_reason": normalize_finish(&reason),
                        "total_duration": started.elapsed().as_nanos() as u64,
                        "prompt_eval_count": prompt_tokens,
                        "eval_count": committed,
                    });
                    let _ = write_ndjson_line(&mut stream, &line);
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let _ = write_ndjson_line(
                        &mut stream,
                        &serde_json::json!({"error": format!("{code}: {message} ({action})")}),
                    );
                    return;
                }
                Err(_) => return,
            }
        }
    } else {
        let mut text = String::new();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text: t, .. }) => text.push_str(&t),
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let body = serde_json::json!({
                        "model": req.model,
                        "created_at": ollama_timestamp(now_unix_ms()),
                        "response": text,
                        "done": true,
                        "done_reason": normalize_finish(&reason),
                        "total_duration": started.elapsed().as_nanos() as u64,
                        "prompt_eval_count": prompt_tokens,
                        "eval_count": committed,
                    });
                    let _ = respond_json(&mut stream, 200, "OK", &body);
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let err = BawleyError::new(
                        serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                            .unwrap_or(ErrorCode::WorkerFailed),
                        message,
                    )
                    .with_action(action);
                    respond_error(&mut stream, &err);
                    return;
                }
                Err(_) => {
                    respond_error(
                        &mut stream,
                        &BawleyError::new(
                            ErrorCode::WorkerFailed,
                            "run event stream closed unexpectedly",
                        ),
                    );
                    return;
                }
            }
        }
    }
}

fn handle_ollama_chat(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let req: OllamaChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid /api/chat request: {e}"),
                ),
            );
            return;
        }
    };
    if req.messages.is_empty() {
        respond_error(
            &mut stream,
            &BawleyError::new(ErrorCode::InvalidRequest, "messages must be non-empty"),
        );
        return;
    }
    let tools = match resolve_openai_tools(req.tools.as_deref(), None) {
        Ok(t) => t,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let response_format = match parse_ollama_format(req.format.as_ref()) {
        Ok(rf) => rf,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(req.keep_alive.as_ref(), None) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let opts = req.options.unwrap_or_default();
    let max_tokens = match opts.num_predict {
        Some(n) if n > 0 => n as u64,
        _ => runtime.default_max_output,
    };
    let sampling = bawley_backend::SamplingPolicy {
        temperature: opts.temperature.unwrap_or(0.0) as f32,
        top_p: opts.top_p.map(|p| p as f32),
    };
    let stop = match opts.stop {
        None => Vec::new(),
        Some(OpenAiStop::One(s)) => vec![s],
        Some(OpenAiStop::Many(v)) => v,
    };
    let seed = opts.seed.unwrap_or_else(now_unix_ms);
    let mut messages = Vec::with_capacity(req.messages.len());
    let mut images: Vec<Vec<u8>> = Vec::new();
    for m in &req.messages {
        for raw_b64 in &m.images {
            match decode_base64(raw_b64) {
                Ok(bytes) => images.push(bytes),
                Err(e) => {
                    respond_error(&mut stream, &e);
                    return;
                }
            }
        }
        let Some(role) = ChatRole::parse(&m.role) else {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unsupported message role {:?}", m.role),
                ),
            );
            return;
        };
        let tool_calls = m
            .tool_calls
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(idx, tc)| ToolCallSpec {
                id: format!("ollama_call_{idx}"),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            })
            .collect();
        messages.push(ChatMessageSpec {
            role,
            content: m.content.clone(),
            tool_calls,
            tool_call_id: None,
            name: m.tool_name.clone(),
        });
    }
    let (artifact, adapter) = match runtime.resolve_artifact(&req.model) {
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
    let spec = {
        let guard = bundle.lock().expect("bundle lock");
        match RequestSpec::chat_with_options(
            &guard,
            messages,
            &tools,
            response_format,
            max_tokens,
            stop,
            seed,
            sampling,
            req.stream,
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
    if let Err(e) = runtime
        .plan_admitted(&plan)
        .and_then(|_| runtime.admit_engine(&plan))
    {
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
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let started = std::time::Instant::now();
    let run = match runtime.start_run(
        &ticket,
        plan,
        artifact_ref,
        crate::runtime::RunRequest {
            prompt_tokens: spec.prompt_tokens.clone(),
            max_output_tokens: spec.max_output_tokens,
            stop: spec.stop.clone(),
            seed: spec.seed,
            sampling: spec.sampling,
            ignore_eos: false,
            keep_alive,
            response_format: spec.response_format.clone(),
            images,
        },
    ) {
        Ok(r) => r,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let prompt_tokens = spec.prompt_tokens.len() as u64;
    if req.stream && !spec.tools_enabled {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(head.as_bytes()).is_err() {
            run.request_cancel();
            return;
        }
        let _ = stream.flush();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text, .. }) => {
                    let line = serde_json::json!({
                        "model": req.model,
                        "created_at": ollama_timestamp(now_unix_ms()),
                        "message": {"role": "assistant", "content": text},
                        "done": false,
                    });
                    if write_ndjson_line(&mut stream, &line).is_err() {
                        run.request_cancel();
                        return;
                    }
                }
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let line = serde_json::json!({
                        "model": req.model,
                        "created_at": ollama_timestamp(now_unix_ms()),
                        "message": {"role": "assistant", "content": ""},
                        "done": true,
                        "done_reason": normalize_finish(&reason),
                        "total_duration": started.elapsed().as_nanos() as u64,
                        "prompt_eval_count": prompt_tokens,
                        "eval_count": committed,
                    });
                    let _ = write_ndjson_line(&mut stream, &line);
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let _ = write_ndjson_line(
                        &mut stream,
                        &serde_json::json!({"error": format!("{code}: {message} ({action})")}),
                    );
                    return;
                }
                Err(_) => return,
            }
        }
    } else {
        // Non-streaming or tool-enabled streaming: collect full output so
        // structured tool_calls are parsed cleanly before emitting.
        let mut text = String::new();
        loop {
            match run.events.recv() {
                Ok(RunEvent::Token { text: t, .. }) => text.push_str(&t),
                Ok(RunEvent::State(_)) => {}
                Ok(RunEvent::Done {
                    reason, committed, ..
                }) => {
                    let msg = if spec.tools_enabled {
                        let parsed = parse_tool_calls(&text, "call", &run.request_id[4..]);
                        if !parsed.tool_calls.is_empty() {
                            let tc: Vec<serde_json::Value> = parsed
                                .tool_calls
                                .iter()
                                .map(|c| {
                                    serde_json::json!({
                                        "function": {
                                            "name": c.name,
                                            "arguments": c.arguments,
                                        }
                                    })
                                })
                                .collect();
                            serde_json::json!({
                                "role": "assistant",
                                "content": parsed.text,
                                "tool_calls": tc,
                            })
                        } else {
                            serde_json::json!({"role": "assistant", "content": text})
                        }
                    } else {
                        serde_json::json!({"role": "assistant", "content": text})
                    };
                    if req.stream {
                        let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                        if stream.write_all(head.as_bytes()).is_err() {
                            return;
                        }
                        let _ = write_ndjson_line(
                            &mut stream,
                            &serde_json::json!({
                                "model": req.model,
                                "created_at": ollama_timestamp(now_unix_ms()),
                                "message": msg,
                                "done": false,
                            }),
                        );
                        let _ = write_ndjson_line(
                            &mut stream,
                            &serde_json::json!({
                                "model": req.model,
                                "created_at": ollama_timestamp(now_unix_ms()),
                                "message": {"role": "assistant", "content": ""},
                                "done": true,
                                "done_reason": normalize_finish(&reason),
                                "total_duration": started.elapsed().as_nanos() as u64,
                                "prompt_eval_count": prompt_tokens,
                                "eval_count": committed,
                            }),
                        );
                    } else {
                        let body = serde_json::json!({
                            "model": req.model,
                            "created_at": ollama_timestamp(now_unix_ms()),
                            "message": msg,
                            "done": true,
                            "done_reason": normalize_finish(&reason),
                            "total_duration": started.elapsed().as_nanos() as u64,
                            "prompt_eval_count": prompt_tokens,
                            "eval_count": committed,
                        });
                        let _ = respond_json(&mut stream, 200, "OK", &body);
                    }
                    return;
                }
                Ok(RunEvent::Error {
                    code,
                    message,
                    action,
                }) => {
                    let err = BawleyError::new(
                        serde_json::from_value::<ErrorCode>(serde_json::Value::String(code))
                            .unwrap_or(ErrorCode::WorkerFailed),
                        message,
                    )
                    .with_action(action);
                    respond_error(&mut stream, &err);
                    return;
                }
                Err(_) => {
                    respond_error(
                        &mut stream,
                        &BawleyError::new(
                            ErrorCode::WorkerFailed,
                            "run event stream closed unexpectedly",
                        ),
                    );
                    return;
                }
            }
        }
    }
}

// ---- Embeddings: OpenAI /v1/embeddings + Ollama /api/embed & /api/embeddings ----

const MAX_EMBED_BATCH: usize = 64;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EmbedInput {
    One(String),
    Many(Vec<String>),
}

impl EmbedInput {
    fn into_vec(self) -> Result<Vec<String>, BawleyError> {
        let items = match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        };
        if items.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "embedding input must be non-empty",
            ));
        }
        if items.len() > MAX_EMBED_BATCH {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "embedding batch of {} inputs exceeds cap {MAX_EMBED_BATCH}",
                    items.len()
                ),
            ));
        }
        if items.iter().any(|s| s.is_empty()) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "embedding inputs must be non-empty strings",
            ));
        }
        Ok(items)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiEmbeddingsRequest {
    model: String,
    input: EmbedInput,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    #[allow(dead_code)]
    user: Option<String>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
    #[serde(default)]
    ttl: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaEmbedRequest {
    model: String,
    input: EmbedInput,
    #[serde(default)]
    #[allow(dead_code)]
    truncate: Option<bool>,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct OllamaLegacyEmbeddingsRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    keep_alive: Option<serde_json::Value>,
}

fn encode_f32_base64(values: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn compute_embeddings_batch(
    runtime: &Arc<Runtime>,
    model: &str,
    inputs: &[String],
    keep_alive: Option<Option<Duration>>,
) -> Result<(Vec<Vec<f32>>, u64, bawley_manifest::records::EngineIdentity), BawleyError> {
    let (artifact, adapter) = runtime.resolve_artifact(model)?;
    let bundle = runtime.open_bundle(&artifact)?;
    let mut tokenized = Vec::with_capacity(inputs.len());
    let mut total_tokens = 0u64;
    {
        let guard = bundle.lock().expect("bundle lock");
        for text in inputs {
            let toks = guard.encode(text, false)?;
            if toks.is_empty() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "embedding input produced zero tokens",
                ));
            }
            if toks.len() as u64 > runtime.default_context {
                return Err(BawleyError::new(
                    ErrorCode::ContextExceedsBudget,
                    format!(
                        "embedding input of {} tokens exceeds admitted context {} (inputs are never silently truncated)",
                        toks.len(),
                        runtime.default_context
                    ),
                ));
            }
            total_tokens = total_tokens.saturating_add(toks.len() as u64);
            tokenized.push(toks);
        }
    }
    let plan = runtime.plan_for(
        &artifact,
        &adapter,
        runtime.default_budget,
        runtime.default_context,
        1,
    )?;
    runtime.plan_admitted(&plan)?;
    runtime.admit_engine(&plan)?;
    let artifact_ref = bawley_backend::ArtifactRef::from_record(
        &artifact,
        &runtime.layout.artifact_payload_path(&artifact.artifact_id),
    );
    let mut out = Vec::with_capacity(tokenized.len());
    let mut last_identity = runtime.declared_identity();
    for toks in &tokenized {
        let (vec, id) = runtime.embed(&plan, &artifact_ref, toks, true, keep_alive)?;
        last_identity = id;
        out.push(vec);
    }
    Ok((out, total_tokens, last_identity))
}

fn handle_openai_embeddings(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let req: OpenAiEmbeddingsRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid /v1/embeddings request: {e}"),
                )
                .with_action("Supported fields: model, input (string or array), encoding_format (float|base64), dimensions, user, keep_alive, ttl."),
            );
            return;
        }
    };
    let encoding = req.encoding_format.as_deref().unwrap_or("float");
    if !matches!(encoding, "float" | "base64") {
        respond_error(
            &mut stream,
            &BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("unsupported encoding_format {encoding:?}; use \"float\" or \"base64\""),
            ),
        );
        return;
    }
    let inputs = match req.input.into_vec() {
        Ok(v) => v,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(req.keep_alive.as_ref(), req.ttl.as_ref()) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let (vectors, total_tokens, identity) =
        match compute_embeddings_batch(&runtime, &req.model, &inputs, keep_alive) {
            Ok(v) => v,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
    let dims = vectors.first().map(|v| v.len()).unwrap_or(0);
    if let Some(requested_dims) = req.dimensions {
        if requested_dims != dims {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "requested dimensions {requested_dims} do not match the model's native hidden dimension {dims}; embeddings are never silently truncated"
                    ),
                ),
            );
            return;
        }
    }
    let data: Vec<serde_json::Value> = vectors
        .iter()
        .enumerate()
        .map(|(idx, vec)| {
            let emb_val = if encoding == "base64" {
                serde_json::Value::String(encode_f32_base64(vec))
            } else {
                serde_json::json!(vec)
            };
            serde_json::json!({
                "object": "embedding",
                "index": idx,
                "embedding": emb_val,
            })
        })
        .collect();
    let resp = serde_json::json!({
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        },
        "bawley": {
            "backend": identity.engine,
            "certified": identity.certified,
            "pooling": "last-token-l2",
            "dimensions": dims,
            "synthetic_output": bawley_backend::is_synthetic_engine(&identity.engine),
        }
    });
    let _ = respond_json(&mut stream, 200, "OK", &resp);
}

fn handle_ollama_embed(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let req: OllamaEmbedRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid /api/embed request: {e}"),
                ),
            );
            return;
        }
    };
    let inputs = match req.input.into_vec() {
        Ok(v) => v,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let keep_alive = match request_keep_alive(req.keep_alive.as_ref(), None) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let started = std::time::Instant::now();
    let (vectors, total_tokens, _identity) =
        match compute_embeddings_batch(&runtime, &req.model, &inputs, keep_alive) {
            Ok(v) => v,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
    let resp = serde_json::json!({
        "model": req.model,
        "embeddings": vectors,
        "total_duration": started.elapsed().as_nanos() as u64,
        "prompt_eval_count": total_tokens,
    });
    let _ = respond_json(&mut stream, 200, "OK", &resp);
}

fn handle_ollama_embeddings_legacy(runtime: Arc<Runtime>, mut stream: TcpStream, body: &[u8]) {
    let req: OllamaLegacyEmbeddingsRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            respond_error(
                &mut stream,
                &BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid /api/embeddings request: {e}"),
                ),
            );
            return;
        }
    };
    if req.prompt.is_empty() {
        respond_error(
            &mut stream,
            &BawleyError::new(ErrorCode::InvalidRequest, "prompt must be non-empty"),
        );
        return;
    }
    let keep_alive = match request_keep_alive(req.keep_alive.as_ref(), None) {
        Ok(k) => k,
        Err(e) => {
            respond_error(&mut stream, &e);
            return;
        }
    };
    let (vectors, _total_tokens, _identity) =
        match compute_embeddings_batch(&runtime, &req.model, &[req.prompt], keep_alive) {
            Ok(v) => v,
            Err(e) => {
                respond_error(&mut stream, &e);
                return;
            }
        };
    let resp = serde_json::json!({
        "embedding": vectors.into_iter().next().unwrap_or_default(),
    });
    let _ = respond_json(&mut stream, 200, "OK", &resp);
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
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};
    use bawley_manifest::units::Bytes;
    use bawley_store::layout::StoreLayout;

    fn test_server() -> (tempfile::TempDir, Arc<Runtime>, ApiServer, String) {
        let dir = tempfile::tempdir().unwrap();
        let layout = StoreLayout::open(dir.path().join("store"));
        let src = dir.path().join("m.gguf");
        write_synthetic(&src, &SyntheticConfig::tiny_qwen3()).unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        bawley_store::import::import_local(
            &layout,
            &registry,
            &src,
            &bawley_store::import::ImportOptions {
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
        assert_eq!(body["bawley"]["prompt"]["kind"], "chat");
        assert_eq!(body["bawley"]["prompt"]["chat_template"], "qwen3-chatml");
        assert_eq!(body["bawley"]["sampling"]["greedy"], true);
        assert_eq!(body["bawley"]["generated_tokens"], 3);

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
        assert!(body["bawley"]["generated_tokens"].as_u64().unwrap() >= 2);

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
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        bawley_store::import::import_local(
            &layout,
            &registry,
            &src,
            &bawley_store::import::ImportOptions {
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
                content: Some(OpenAiContent::Text("x".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            temperature: Some(1.0),
            ..Default::default()
        };
        assert!(validate_chat_request(&base).is_ok());
        let bad_role = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "narrator".into(),
                content: Some(OpenAiContent::Text("x".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            ..Default::default()
        };
        assert!(validate_chat_request(&bad_role).is_err());
        let bad_temp = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(OpenAiContent::Text("x".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            temperature: Some(3.0),
            ..Default::default()
        };
        assert!(validate_chat_request(&bad_temp).is_err());
        let empty_stop = ChatCompletionRequest {
            model: "m".into(),
            messages: vec![ChatMessage {
                role: "user".into(),
                content: Some(OpenAiContent::Text("x".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            stop: Some(OpenAiStop::Many(vec!["".into()])),
            ..Default::default()
        };
        assert!(validate_chat_request(&empty_stop).is_err());
    }

    #[test]
    fn anthropic_messages_supports_x_api_key_json_sse_and_tool_history() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let send_anthropic = |body: &serde_json::Value| -> String {
            let body = body.to_string();
            let req = format!(
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: {token}\r\nanthropic-version: 2023-06-01\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            raw_request(addr, &req)
        };

        // 1. Non-streaming JSON with system blocks (cache_control), tools, and
        //    multi-turn tool_use + tool_result blocks (Claude Code shape).
        let resp = send_anthropic(&serde_json::json!({
            "model": "local",
            "max_tokens": 4,
            "system": [{"type": "text", "text": "You are a coding assistant.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }
            }],
            "messages": [
                {"role": "user", "content": "Check main.rs"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "main.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}"}
                ]}
            ]
        }));
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");
        let body = response_json(&resp);
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert!(body["id"].as_str().unwrap().starts_with("msg_"));
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["stop_reason"], "max_tokens");
        assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(body["usage"]["output_tokens"], 4);

        // 2. Streaming Anthropic SSE event sequence.
        let sse = send_anthropic(&serde_json::json!({
            "model": "local",
            "max_tokens": 3,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(sse.contains("text/event-stream"), "{sse}");
        assert!(sse.contains("event: message_start\n"), "{sse}");
        assert!(sse.contains("event: content_block_start\n"), "{sse}");
        assert!(sse.contains("event: content_block_delta\n"), "{sse}");
        assert!(sse.contains("\"type\":\"text_delta\""), "{sse}");
        assert!(sse.contains("event: content_block_stop\n"), "{sse}");
        assert!(sse.contains("event: message_delta\n"), "{sse}");
        assert!(sse.contains("event: message_stop\n"), "{sse}");

        // 3. Unknown field in Anthropic request fails closed with Anthropic error envelope.
        let bad = send_anthropic(&serde_json::json!({
            "model": "local",
            "max_tokens": 3,
            "unknown_knob": 42,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(bad.contains("400"), "{bad}");
        let err_body = response_json(&bad);
        assert_eq!(err_body["type"], "error");
        assert_eq!(err_body["error"]["type"], "invalid_request_error");
        assert_eq!(err_body["error"]["code"], "INVALID_REQUEST");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn openai_tools_and_response_format_are_validated_and_never_silently_dropped() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        // OpenAI tools accepted and rendered via declared Qwen3 template.
        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "weather in Paris"}],
                "max_tokens": 3,
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                    }
                }]
            }),
        );
        assert!(resp.starts_with("HTTP/1.1 200"), "{resp}");

        // response_format on synthetic test engine is refused cleanly (never silently ignored).
        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "give json"}],
                "max_tokens": 8,
                "response_format": {"type": "json_object"}
            }),
        );
        assert!(resp.contains("UNAVAILABLE"), "{resp}");
        assert!(!resp.starts_with("HTTP/1.1 200"), "{resp}");

        // Unknown OpenAI field still fails closed.
        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "hi"}],
                "logit_bias": {"1": 1.0}
            }),
        );
        assert!(resp.contains("400"), "{resp}");
        assert!(resp.contains("INVALID_REQUEST"), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn ollama_and_openai_completions_endpoints_work_end_to_end() {
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        let send = |method: &str,
                    path: &str,
                    auth: bool,
                    body: Option<serde_json::Value>|
         -> String {
            let mut stream = TcpStream::connect(addr).unwrap();
            let payload = body
                .map(|b| serde_json::to_string(&b).unwrap())
                .unwrap_or_default();
            let auth_hdr = if auth {
                format!("Authorization: Bearer {token}\r\n")
            } else {
                String::new()
            };
            let req = if payload.is_empty() {
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{auth_hdr}Connection: close\r\n\r\n",
                    addr.port()
                )
            } else {
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{auth_hdr}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    addr.port(),
                    payload.len()
                )
            };
            stream.write_all(req.as_bytes()).unwrap();
            let mut out = String::new();
            stream.read_to_string(&mut out).unwrap();
            out
        };

        // Public liveness probe (`GET /`) matches Ollama readiness check without auth.
        let root = send("GET", "/", false, None);
        assert!(root.starts_with("HTTP/1.1 200"), "{root}");
        assert!(root.ends_with("Bawley is running"), "{root}");

        // Ollama /api/version, /api/tags, /api/ps, /api/show.
        let ver = send("GET", "/api/version", true, None);
        assert!(ver.starts_with("HTTP/1.1 200"), "{ver}");
        assert!(response_json(&ver)["version"].is_string());

        let tags = send("GET", "/api/tags", true, None);
        assert!(tags.starts_with("HTTP/1.1 200"), "{tags}");
        let tags_json = response_json(&tags);
        assert_eq!(tags_json["models"][0]["name"], "local");
        assert_eq!(tags_json["models"][0]["details"]["format"], "gguf");

        let show = send(
            "POST",
            "/api/show",
            true,
            Some(serde_json::json!({"model": "local"})),
        );
        assert!(show.starts_with("HTTP/1.1 200"), "{show}");
        assert_eq!(response_json(&show)["details"]["format"], "gguf");

        // Ollama /api/generate (non-streaming JSON and streaming NDJSON).
        let gen_json = send(
            "POST",
            "/api/generate",
            true,
            Some(serde_json::json!({
                "model": "local",
                "prompt": "hello",
                "stream": false,
                "options": {"num_predict": 3}
            })),
        );
        assert!(gen_json.starts_with("HTTP/1.1 200"), "{gen_json}");
        let gj = response_json(&gen_json);
        assert_eq!(gj["done"], true);
        assert!(gj["eval_count"].as_u64().unwrap_or(0) > 0);

        let gen_ndjson = send(
            "POST",
            "/api/generate",
            true,
            Some(serde_json::json!({
                "model": "local",
                "prompt": "hello",
                "options": {"num_predict": 3}
            })),
        );
        assert!(gen_ndjson.starts_with("HTTP/1.1 200"), "{gen_ndjson}");
        assert!(gen_ndjson.contains("application/x-ndjson"), "{gen_ndjson}");
        assert!(gen_ndjson.contains("\"done\":true"), "{gen_ndjson}");

        // Ollama /api/chat (streaming NDJSON and non-streaming JSON).
        let chat_ndjson = send(
            "POST",
            "/api/chat",
            true,
            Some(serde_json::json!({
                "model": "local",
                "messages": [{"role": "user", "content": "hi"}],
                "options": {"num_predict": 3}
            })),
        );
        assert!(chat_ndjson.starts_with("HTTP/1.1 200"), "{chat_ndjson}");
        assert!(
            chat_ndjson.contains("\"role\":\"assistant\""),
            "{chat_ndjson}"
        );
        assert!(chat_ndjson.contains("\"done\":true"), "{chat_ndjson}");

        // Ollama /api/ps returns a JSON models array (populated when isolated workers are resident).
        let ps = send("GET", "/api/ps", true, None);
        assert!(ps.starts_with("HTTP/1.1 200"), "{ps}");
        assert!(response_json(&ps)["models"].is_array());

        // OpenAI /v1/completions (JSON + SSE).
        let cmpl = send(
            "POST",
            "/v1/completions",
            true,
            Some(serde_json::json!({
                "model": "local",
                "prompt": "hello world",
                "max_tokens": 3
            })),
        );
        assert!(cmpl.starts_with("HTTP/1.1 200"), "{cmpl}");
        let cj = response_json(&cmpl);
        assert_eq!(cj["object"], "text_completion");
        assert!(cj["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);

        let cmpl_sse = send(
            "POST",
            "/v1/completions",
            true,
            Some(serde_json::json!({
                "model": "local",
                "prompt": "hello world",
                "max_tokens": 3,
                "stream": true
            })),
        );
        assert!(cmpl_sse.starts_with("HTTP/1.1 200"), "{cmpl_sse}");
        assert!(cmpl_sse.contains("data: [DONE]"), "{cmpl_sse}");

        // Embeddings endpoints validate schemas and fail closed on the synthetic
        // test engine (never fabricating fake embedding vectors).
        let emb_oai = send(
            "POST",
            "/v1/embeddings",
            true,
            Some(serde_json::json!({"model": "local", "input": "hello"})),
        );
        assert!(emb_oai.contains("UNAVAILABLE"), "{emb_oai}");
        let emb_ollama = send(
            "POST",
            "/api/embed",
            true,
            Some(serde_json::json!({"model": "local", "input": ["hello", "world"]})),
        );
        assert!(emb_ollama.contains("UNAVAILABLE"), "{emb_ollama}");
        let emb_bad_fmt = send(
            "POST",
            "/v1/embeddings",
            true,
            Some(serde_json::json!({"model": "local", "input": "hi", "encoding_format": "int8"})),
        );
        assert!(emb_bad_fmt.contains("INVALID_REQUEST"), "{emb_bad_fmt}");

        // Base64 helper round-trip sanity check.
        assert_eq!(encode_f32_base64(&[1.0f32]), "AACAPw==");

        // OpenAI /v1/responses (Codex CLI wire_api = "responses"): JSON + SSE + tool history.
        let resp_json = send(
            "POST",
            "/v1/responses",
            true,
            Some(serde_json::json!({
                "model": "local",
                "instructions": "You are a coding assistant.",
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "check status"}]},
                    {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": "{\"cmd\":\"git status\"}"},
                    {"type": "function_call_output", "call_id": "call_1", "output": "clean"}
                ],
                "tools": [
                    {"type": "function", "name": "shell", "description": "Run shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
                ],
                "max_output_tokens": 4,
                "store": false,
                "reasoning": {"effort": "low"}
            })),
        );
        assert!(resp_json.starts_with("HTTP/1.1 200"), "{resp_json}");
        let rj = response_json(&resp_json);
        assert_eq!(rj["object"], "response");
        assert!(rj["id"].as_str().unwrap_or("").starts_with("resp_"));
        assert!(rj["output"].is_array());
        assert!(rj["usage"]["input_tokens"].as_u64().unwrap_or(0) > 0);
        assert!(rj["usage"]["output_tokens"].as_u64().unwrap_or(0) > 0);

        let resp_sse = send(
            "POST",
            "/v1/responses",
            true,
            Some(serde_json::json!({
                "model": "local",
                "input": "hello codex",
                "max_output_tokens": 4,
                "stream": true
            })),
        );
        assert!(resp_sse.starts_with("HTTP/1.1 200"), "{resp_sse}");
        assert!(resp_sse.contains("event: response.created"), "{resp_sse}");
        assert!(
            resp_sse.contains("event: response.output_text.delta"),
            "{resp_sse}"
        );
        assert!(
            resp_sse.contains("event: response.completed")
                || resp_sse.contains("event: response.incomplete"),
            "{resp_sse}"
        );

        // Anthropic /v1/messages/count_tokens + Claude Code extra beta/thinking fields.
        let cnt = send(
            "POST",
            "/v1/messages/count_tokens",
            true,
            Some(serde_json::json!({
                "model": "local",
                "system": [{"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}],
                "tools": [{"type": "custom", "name": "bash", "description": "Run bash", "input_schema": {"type": "object"}, "defer_loading": false}],
                "thinking": {"type": "enabled", "budget_tokens": 1024}
            })),
        );
        assert!(cnt.starts_with("HTTP/1.1 200"), "{cnt}");
        assert!(response_json(&cnt)["input_tokens"].as_u64().unwrap_or(0) > 0);

        let cc_msg = send(
            "POST",
            "/v1/messages",
            true,
            Some(serde_json::json!({
                "model": "local",
                "max_tokens": 4,
                "system": [{"type": "text", "text": "Claude Code system", "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "output_config": {"effort": "medium"},
                "context_management": {"edits": []},
                "top_k": 40
            })),
        );
        assert!(cc_msg.starts_with("HTTP/1.1 200"), "{cc_msg}");
        assert_eq!(response_json(&cc_msg)["type"], "message");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn hardening_soak_midstream_disconnects_and_clean_recovery() {
        use std::io::Write;
        let (_dir, runtime, server, token) = test_server();
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let s2 = shutdown.clone();
        let handle = std::thread::spawn(move || server.serve(s2));

        // 1. Abruptly drop TCP sockets mid-stream across SSE and NDJSON endpoints.
        for i in 0..8 {
            let mut stream = TcpStream::connect(addr).unwrap();
            let (path, body) = if i % 2 == 0 {
                (
                    "/v1/chat/completions",
                    serde_json::json!({
                        "model": "local",
                        "stream": true,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": format!("disconnect soak {i}")}]
                    }),
                )
            } else {
                (
                    "/api/generate",
                    serde_json::json!({
                        "model": "local",
                        "stream": true,
                        "prompt": format!("ndjson disconnect soak {i}"),
                        "options": {"num_predict": 32}
                    }),
                )
            };
            let payload = serde_json::to_string(&body).unwrap();
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                addr.port(),
                payload.len()
            );
            stream.write_all(req.as_bytes()).unwrap();
            // Read only a handful of bytes (or drop immediately) to force broken-pipe mid-stream.
            let mut tiny = [0u8; 32];
            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
            let _ = stream.read(&mut tiny);
            drop(stream);
        }

        // 2. Malformed/truncated HTTP frames must never wedge the accept loop.
        for junk in [
            &b"GARBAGE\r\n\r\n"[..],
            &b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 999999\r\n\r\n{"[..],
        ] {
            if let Ok(mut s) = TcpStream::connect(addr) {
                let _ = s.write_all(junk);
                drop(s);
            }
        }

        // 3. Server must remain completely healthy and serve a full completion.
        let resp = chat_request(
            addr,
            &token,
            &serde_json::json!({
                "model": "local",
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "post soak check"}]
            }),
        );
        assert!(
            resp.starts_with("HTTP/1.1 200"),
            "server must recover cleanly after mid-stream disconnect soak: {resp}"
        );
        assert!(resp.contains("\"choices\""), "{resp}");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
        runtime.shutdown();
    }

    #[test]
    fn multimodal_image_payloads_parse_across_openai_anthropic_and_ollama() {
        // Tiny valid base64 payload ("P6\n1 1\n255\n\x10\x20\x30")
        let b64 = "UDYKMSAxCjI1NQoQIDAK";
        let decoded = decode_base64(b64).unwrap();
        assert!(decoded.starts_with(b"P6\n1 1\n255\n"));

        // 1. OpenAI image_url accepts data: URI and refuses remote http:// URL (anti-SSRF).
        let openai_ok: OpenAiContent = serde_json::from_value(serde_json::json!([
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": format!("data:image/x-portable-pixmap;base64,{b64}")}}
        ]))
        .unwrap();
        let (text, imgs) = parse_openai_content(Some(&openai_ok)).unwrap();
        assert_eq!(text, "describe");
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0], decoded);

        let openai_ssrf: OpenAiContent = serde_json::from_value(serde_json::json!([
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
        ]))
        .unwrap();
        assert!(parse_openai_content(Some(&openai_ssrf)).is_err());

        // 2. Anthropic base64 image content block parses into images.
        let anth: AnthropicMessagesRequest = serde_json::from_value(serde_json::json!({
            "model": "local",
            "max_tokens": 16,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}
                ]
            }]
        }))
        .unwrap();
        let (msgs, _, _, anth_imgs) = parse_anthropic_messages(&anth, true).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(anth_imgs.len(), 1);
        assert_eq!(anth_imgs[0], decoded);

        // 3. Ollama /api/generate and /api/chat accept base64 `images` arrays.
        let og: OllamaGenerateRequest = serde_json::from_value(serde_json::json!({
            "model": "local",
            "prompt": "describe",
            "images": [b64]
        }))
        .unwrap();
        assert_eq!(og.images.len(), 1);
        assert_eq!(decode_base64(&og.images[0]).unwrap(), decoded);
    }
}
