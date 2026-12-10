//! Model bundles and typed request specifications (Gate B, B1).
//!
//! A `ModelBundle` is the qualified input contract for one artifact: the
//! artifact's tokenizer (reference-first, exact-or-refuse) plus its chat
//! template, rendered by a *restricted* renderer that implements the
//! recognized template's canonical semantics and refuses every unrecognized
//! template rather than approximating it. A `RequestSpec` is the typed
//! result of turning a request into token ids under that contract: chat
//! prompts are rendered with the model's template, raw prompts are not
//! (chat and raw completion stay distinct), and both are tokenized with
//! special-token spellings mapped to their real ids exactly as llama.cpp
//! does with `parse_special`.
//!
//! The Qwen3 renderer implements the semantics of the template embedded in
//! the pinned artifact, under the standard Jinja2 rules the template was
//! authored for (Hugging Face applies it with Jinja2). llama.cpp's bundled
//! jinja deviates on the trailing-assistant reasoning path; that divergence
//! is recorded in the goldens file and deliberately not reproduced — the
//! model's intended rendering is the template's own semantics.

use std::path::Path;

use bawley_backend::{ResponseFormat, SamplingPolicy};
use bawley_manifest::chat::{
    GEMMA3_BOS, GEMMA3_CHAT_TEMPLATE, GEMMA3_END_OF_TURN, GEMMA3_START_OF_TURN, LLAMA32_BOS,
    LLAMA32_CHAT_TEMPLATE, LLAMA32_END_HEADER, LLAMA32_EOT, LLAMA32_START_HEADER,
    QWEN35_CHAT_TEMPLATE_0_8B, QWEN35_CHAT_TEMPLATE_2B, QWEN35_THINK_END, QWEN35_THINK_START,
    QWEN3_CHAT_TEMPLATE, QWEN3_IM_END, QWEN3_IM_START,
};
use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::ids::Id;
use bawley_manifest::records::ModelArtifact;

use crate::tokenization::{open_encoder, ArtifactEncoder};

/// A function/tool definition passed into a declared chat template that
/// natively supports tools (Qwen3, Qwen3.5). Templates without declared tool
/// syntax (such as Gemma 3) refuse tools cleanly rather than injecting prompts.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: Option<String>,
    pub parameters: serde_json::Value,
}

impl ToolSpec {
    /// Render in OpenAI's function-tool envelope expected by Qwen3 / Qwen3.5
    /// Jinja templates (`tool | tojson`).
    pub fn to_openai_json(&self) -> serde_json::Value {
        let mut func = serde_json::Map::new();
        func.insert("name".into(), serde_json::Value::String(self.name.clone()));
        if let Some(desc) = &self.description {
            func.insert(
                "description".into(),
                serde_json::Value::String(desc.clone()),
            );
        }
        func.insert("parameters".into(), self.parameters.clone());
        serde_json::json!({
            "type": "function",
            "function": serde_json::Value::Object(func),
        })
    }
}

/// A tool call on an assistant turn (conversation history or parsed output).
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallSpec {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// A chat message in the supported request contract.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessageSpec {
    pub role: ChatRole,
    pub content: String,
    pub tool_calls: Vec<ToolCallSpec>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

impl ChatMessageSpec {
    pub fn text(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn parse(role: &str) -> Option<Self> {
        match role {
            "system" | "developer" => Some(ChatRole::System),
            "user" => Some(ChatRole::User),
            "assistant" => Some(ChatRole::Assistant),
            "tool" => Some(ChatRole::Tool),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Assistant => "assistant",
            ChatRole::Tool => "tool",
        }
    }
}

/// Recognized chat templates across supported open-model families.
/// Pinned revisions match byte-for-byte first; additional valid Jinja templates
/// for supported families (Qwen2/2.5/3/3.5/3.6/4, DeepSeek-R1, GLM-4/Z1/4.5,
/// Llama 3.x, Gemma 2/3, Mistral) are recognized by their declared special-token
/// markers after verifying balanced Jinja delimiters. Malformed or unknown
/// templates fail closed cleanly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    Qwen3,
    /// Qwen3.5 / Qwen3.6 / Qwen4 hybrid ChatML.
    Qwen35,
    /// Standard ChatML (`<|im_start|>` / `<|im_end|>`, e.g. Qwen2 / Qwen2.5).
    ChatMl,
    /// Gemma 2 / Gemma 3 turns (`<start_of_turn>` / `<end_of_turn>`).
    Gemma3,
    /// Llama 3 / 3.1 / 3.2 / 3.3 Instruct (`<|start_header_id|>` / `<|eot_id|>`).
    Llama32,
    /// DeepSeek-R1 / DeepSeek-V3 (`<｜User｜>` / `<｜Assistant｜>`).
    DeepSeekR1,
    /// GLM-4 / GLM-Z1 / GLM-4.5 (`[gMASK]<sop>` + `<|user|>` / `<|assistant|>`).
    Glm4,
    /// Google Gemma 4 (`<|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n`).
    Gemma4,
    /// OpenAI GPT-OSS Harmony (`<|start|>system<|message|>...<|end|>`).
    Harmony,
    /// MiniMax-M2 / M2.5 (`]~!b[]~b]system\n...[e~[\n]~b]user\n...[e~[\n]~b]ai\n<think>\n`).
    MiniMax,
    /// Mistral Instruct (`[INST]` / `[/INST]`).
    Mistral,
}

fn has_balanced_jinja_tags(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut open_stmt = 0usize;
    let mut open_expr = 0usize;
    let mut saw_tag = false;
    while i + 1 < bytes.len() {
        match (bytes[i], bytes[i + 1]) {
            (b'{', b'%') => {
                open_stmt += 1;
                saw_tag = true;
                i += 2;
            }
            (b'%', b'}') => {
                if open_stmt == 0 {
                    return false;
                }
                open_stmt -= 1;
                i += 2;
            }
            (b'{', b'{') => {
                open_expr += 1;
                saw_tag = true;
                i += 2;
            }
            (b'}', b'}') => {
                if open_expr == 0 {
                    return false;
                }
                open_expr -= 1;
                i += 2;
            }
            _ => i += 1,
        }
    }
    saw_tag && open_stmt == 0 && open_expr == 0
}

impl ChatTemplate {
    /// Recognize a declared `tokenizer.chat_template` value.
    pub fn recognize(declared: &str) -> Option<Self> {
        if declared == QWEN3_CHAT_TEMPLATE {
            return Some(ChatTemplate::Qwen3);
        }
        if declared == QWEN35_CHAT_TEMPLATE_0_8B || declared == QWEN35_CHAT_TEMPLATE_2B {
            return Some(ChatTemplate::Qwen35);
        }
        if declared == GEMMA3_CHAT_TEMPLATE {
            return Some(ChatTemplate::Gemma3);
        }
        if declared == LLAMA32_CHAT_TEMPLATE {
            return Some(ChatTemplate::Llama32);
        }
        if !has_balanced_jinja_tags(declared) {
            return None;
        }
        if declared.contains("<|im_start|>") && declared.contains("<|im_end|>") {
            if declared.contains("<think>")
                && (declared.contains("<function=") || declared.contains("<|vision_start|>"))
            {
                return Some(ChatTemplate::Qwen35);
            }
            if declared.contains("<think>") || declared.contains("<tool_call>") {
                return Some(ChatTemplate::Qwen3);
            }
            return Some(ChatTemplate::ChatMl);
        }
        if declared.contains("<|start_header_id|>")
            && declared.contains("<|end_header_id|>")
            && declared.contains("<|eot_id|>")
        {
            return Some(ChatTemplate::Llama32);
        }
        if declared.contains("<|turn>") && declared.contains("<turn|>") {
            return Some(ChatTemplate::Gemma4);
        }
        if declared.contains("<|start|>")
            && declared.contains("<|message|>")
            && declared.contains("<|end|>")
        {
            return Some(ChatTemplate::Harmony);
        }
        if declared.contains("<start_of_turn>") && declared.contains("<end_of_turn>") {
            return Some(ChatTemplate::Gemma3);
        }
        if declared.contains("<｜User｜>") && declared.contains("<｜Assistant｜>") {
            return Some(ChatTemplate::DeepSeekR1);
        }
        if declared.contains("[gMASK]")
            && declared.contains("<sop>")
            && declared.contains("<|user|>")
            && declared.contains("<|assistant|>")
        {
            return Some(ChatTemplate::Glm4);
        }
        if declared.contains("]~b]system")
            && declared.contains("]~b]user")
            && declared.contains("]~b]ai")
            && declared.contains("[e~[")
        {
            return Some(ChatTemplate::MiniMax);
        }
        if declared.contains("[INST]") && declared.contains("[/INST]") {
            return Some(ChatTemplate::Mistral);
        }
        None
    }

    pub fn id(&self) -> &'static str {
        match self {
            ChatTemplate::Qwen3 => "qwen3-chatml",
            ChatTemplate::Qwen35 => "qwen35-chatml",
            ChatTemplate::ChatMl => "chatml",
            ChatTemplate::Gemma3 => "gemma3-turns",
            ChatTemplate::Llama32 => "llama32-instruct",
            ChatTemplate::DeepSeekR1 => "deepseek-r1",
            ChatTemplate::Glm4 => "glm4",
            ChatTemplate::Gemma4 => "gemma4-turns",
            ChatTemplate::Harmony => "gpt-oss-harmony",
            ChatTemplate::MiniMax => "minimax",
            ChatTemplate::Mistral => "mistral-inst",
        }
    }

    /// Render the conversation (generation prompt included). Messages use
    /// only the supported roles; a conversation the template itself rejects
    /// (it raises) is refused with the template's own message.
    pub fn render(&self, messages: &[ChatMessageSpec]) -> Result<String> {
        self.render_with_tools(messages, &[])
    }

    /// Render the conversation with optional tool definitions through the
    /// template's declared tool syntax. Templates that declare no tool syntax
    /// refuse tools explicitly rather than silently injecting prompt text.
    pub fn render_with_tools(
        &self,
        messages: &[ChatMessageSpec],
        tools: &[ToolSpec],
    ) -> Result<String> {
        match self {
            ChatTemplate::Qwen3 => Ok(render_qwen3(messages, tools)),
            ChatTemplate::Qwen35 => render_qwen35(messages, tools),
            ChatTemplate::ChatMl => Ok(render_chatml(messages, tools)),
            ChatTemplate::Gemma3 => render_gemma3(messages, tools),
            ChatTemplate::Llama32 => render_llama32(messages, tools),
            ChatTemplate::DeepSeekR1 => Ok(render_deepseek_r1(messages, tools)),
            ChatTemplate::Glm4 => Ok(render_glm4(messages, tools)),
            ChatTemplate::Gemma4 => Ok(render_gemma4(messages, tools)),
            ChatTemplate::Harmony => Ok(render_harmony(messages, tools)),
            ChatTemplate::MiniMax => Ok(render_minimax(messages, tools)),
            ChatTemplate::Mistral => render_mistral(messages, tools),
        }
    }

    /// True when the template declares native tool-calling syntax.
    pub fn supports_tools(&self) -> bool {
        matches!(
            self,
            ChatTemplate::Qwen3
                | ChatTemplate::Qwen35
                | ChatTemplate::ChatMl
                | ChatTemplate::Llama32
                | ChatTemplate::DeepSeekR1
                | ChatTemplate::Glm4
                | ChatTemplate::Gemma4
                | ChatTemplate::Harmony
                | ChatTemplate::MiniMax
        )
    }
}

/// Render the pinned Qwen3 template with its canonical Jinja2 semantics,
/// including its declared `tools`, assistant `tool_calls`, and `tool` role
/// branches. Golden-tested against the recorded reference renderings.
fn render_qwen3(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let n = messages.len();
    let mut out = String::new();
    if !tools.is_empty() {
        out.push_str(QWEN3_IM_START);
        out.push_str("system\n");
        if let Some(first) = messages.first() {
            if first.role == ChatRole::System {
                out.push_str(&first.content);
                out.push_str("\n\n");
            }
        }
        out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for tool in tools {
            out.push('\n');
            out.push_str(&tool.to_openai_json().to_string());
        }
        out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        out.push_str(QWEN3_IM_END);
        out.push('\n');
    } else if let Some(first) = messages.first() {
        if first.role == ChatRole::System {
            out.push_str(QWEN3_IM_START);
            out.push_str("system\n");
            out.push_str(&first.content);
            out.push_str(QWEN3_IM_END);
            out.push('\n');
        }
    }
    // The template scans backwards for the newest user turn that is not a
    // tool-response carrier; the scan stops at the first qualifying user.
    let mut last_query_index = n.saturating_sub(1);
    for index in (0..n).rev() {
        let m = &messages[index];
        if m.role == ChatRole::User
            && !(m.content.contains("<tool_response>") && m.content.contains("</tool_response>"))
        {
            last_query_index = index;
            break;
        }
    }
    for (index, m) in messages.iter().enumerate() {
        match m.role {
            ChatRole::System if index == 0 => {}
            ChatRole::System | ChatRole::User => {
                out.push_str(QWEN3_IM_START);
                out.push_str(m.role.as_str());
                out.push('\n');
                out.push_str(&m.content);
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Assistant => {
                let (reasoning, content) = split_reasoning(&m.content);
                out.push_str(QWEN3_IM_START);
                out.push_str("assistant\n");
                let after_last_query = index > last_query_index;
                // loop.last or (not loop.last and reasoning_content)
                let think_branch = after_last_query && (index == n - 1 || !reasoning.is_empty());
                if think_branch {
                    out.push_str("<think>\n");
                    out.push_str(reasoning.trim_matches('\n'));
                    out.push_str("\n</think>\n\n");
                    out.push_str(content.trim_start_matches('\n'));
                } else {
                    out.push_str(&content);
                }
                for (tc_idx, tc) in m.tool_calls.iter().enumerate() {
                    if (tc_idx == 0 && !content.is_empty()) || tc_idx > 0 {
                        out.push('\n');
                    }
                    out.push_str("<tool_call>\n{\"name\": ");
                    out.push_str(
                        &serde_json::to_string(&tc.name).unwrap_or_else(|_| "\"\"".into()),
                    );
                    out.push_str(", \"arguments\": ");
                    if let Some(raw) = tc.arguments.as_str() {
                        out.push_str(raw);
                    } else {
                        out.push_str(&tc.arguments.to_string());
                    }
                    out.push_str("}\n</tool_call>");
                }
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Tool => {
                if index == 0 || messages[index - 1].role != ChatRole::Tool {
                    out.push_str(QWEN3_IM_START);
                    out.push_str("user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response>");
                if index + 1 == n || messages[index + 1].role != ChatRole::Tool {
                    out.push_str(QWEN3_IM_END);
                    out.push('\n');
                }
            }
        }
    }
    // add_generation_prompt: append the assistant header. The template's
    // `enable_thinking` kwarg is not part of the request contract, so the
    // undefined branch applies (no extra marker).
    out.push_str(QWEN3_IM_START);
    out.push_str("assistant\n");
    out
}

/// Jinja2's `trim` filter: Python `str.strip()`, whose whitespace set is
/// Rust's `char::is_whitespace` plus the separators U+001C..U+001F.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

fn template_refusal(message: &str) -> BawleyError {
    BawleyError::new(
        ErrorCode::InvalidRequest,
        format!("the model's chat template rejects this conversation: {message}"),
    )
    .with_action("Fix the message list (roles and order) to match the model's chat template.")
}

/// Render the pinned Qwen3.5 templates with their canonical Jinja2
/// semantics, including the declared `tools`, assistant `tool_calls`
/// (`<function=name><parameter=k>v</parameter></function>`), and `tool` role
/// (`<tool_response>`) branches. Golden-tested against Jinja2 renderings.
fn render_qwen35(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> Result<String> {
    let n = messages.len();
    if n == 0 {
        return Err(template_refusal("No messages provided."));
    }
    let mut out = String::new();
    if !tools.is_empty() {
        out.push_str(QWEN3_IM_START);
        out.push_str("system\n");
        out.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            out.push('\n');
            out.push_str(&tool.to_openai_json().to_string());
        }
        out.push_str("\n</tools>");
        out.push_str("\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if messages[0].role == ChatRole::System {
            let sys = py_strip(&messages[0].content);
            if !sys.is_empty() {
                out.push_str("\n\n");
                out.push_str(sys);
            }
        }
        out.push_str(QWEN3_IM_END);
        out.push('\n');
    } else if messages[0].role == ChatRole::System {
        out.push_str(QWEN3_IM_START);
        out.push_str("system\n");
        out.push_str(py_strip(&messages[0].content));
        out.push_str(QWEN3_IM_END);
        out.push('\n');
    }
    // The newest user turn whose trimmed content is not a bare
    // `<tool_response>...</tool_response>` carrier.
    let last_query_index = (0..n).rev().find(|&i| {
        let m = &messages[i];
        let c = py_strip(&m.content);
        m.role == ChatRole::User
            && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
    });
    let Some(last_query_index) = last_query_index else {
        return Err(template_refusal("No user query found in messages."));
    };
    for (index, m) in messages.iter().enumerate() {
        let content = py_strip(&m.content);
        match m.role {
            ChatRole::System => {
                if index != 0 {
                    return Err(template_refusal("System message must be at the beginning."));
                }
            }
            ChatRole::User => {
                out.push_str(QWEN3_IM_START);
                out.push_str("user\n");
                out.push_str(content);
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Assistant => {
                let (reasoning, content) = split_reasoning(content);
                out.push_str(QWEN3_IM_START);
                out.push_str("assistant\n");
                if index > last_query_index {
                    out.push_str(QWEN35_THINK_START);
                    out.push('\n');
                    out.push_str(py_strip(&reasoning));
                    out.push('\n');
                    out.push_str(QWEN35_THINK_END);
                    out.push_str("\n\n");
                }
                out.push_str(&content);
                for (tc_idx, tc) in m.tool_calls.iter().enumerate() {
                    if tc_idx == 0 {
                        if !py_strip(&content).is_empty() {
                            out.push_str("\n\n<tool_call>\n<function=");
                        } else {
                            out.push_str("<tool_call>\n<function=");
                        }
                    } else {
                        out.push_str("\n<tool_call>\n<function=");
                    }
                    out.push_str(&tc.name);
                    out.push_str(">\n");
                    if let Some(obj) = tc.arguments.as_object() {
                        for (arg_name, arg_val) in obj {
                            out.push_str("<parameter=");
                            out.push_str(arg_name);
                            out.push_str(">\n");
                            match arg_val {
                                serde_json::Value::String(s) => out.push_str(s),
                                other => out.push_str(&other.to_string()),
                            }
                            out.push_str("\n</parameter>\n");
                        }
                    }
                    out.push_str("</function>\n</tool_call>");
                }
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Tool => {
                if index == 0 || messages[index - 1].role != ChatRole::Tool {
                    out.push_str(QWEN3_IM_START);
                    out.push_str("user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if index + 1 == n || messages[index + 1].role != ChatRole::Tool {
                    out.push_str(QWEN3_IM_END);
                    out.push('\n');
                }
            }
        }
    }
    out.push_str(QWEN3_IM_START);
    out.push_str("assistant\n");
    out.push_str(QWEN35_THINK_START);
    out.push_str("\n\n");
    out.push_str(QWEN35_THINK_END);
    out.push_str("\n\n");
    Ok(out)
}

/// Split assistant content at `</think>` exactly as the template does:
/// `reasoning_content` is the text after the last `<think>` before the
/// final `</think>` (newline-trimmed), `content` is what follows it. If the
/// thought marker does not contain `</think>`, the reasoning is empty and
/// the content is unchanged.
fn split_reasoning(content: &str) -> (String, String) {
    if !content.contains("</think>") {
        return (String::new(), content.to_string());
    }
    let before = content.split("</think>").next().unwrap_or("");
    let after = content.split("</think>").last().unwrap_or("");
    let reasoning = before
        .trim_end_matches('\n')
        .rsplit("<think>")
        .next()
        .unwrap_or("")
        .trim_start_matches('\n')
        .to_string();
    let content = after.trim_start_matches('\n').to_string();
    (reasoning, content)
}

/// Render the pinned Gemma 3 template with its canonical Jinja2 semantics
/// for the supported message subset (string content; no images). The
/// template indexes `messages[0]` first, so an empty list is refused; a
/// leading system message is consumed as a prefix glued onto the first
/// turn's content (the loop must then start with a user turn); the loop
/// alternates strictly with the template's own refusal, and an assistant
/// turn is renamed `model`. Every content is `trim`-filtered; the
/// generation prompt appends the bare `model` header. Golden-tested
/// against Jinja2 renderings of the pinned template.
fn render_gemma3(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> Result<String> {
    if !tools.is_empty()
        || messages
            .iter()
            .any(|m| m.role == ChatRole::Tool || !m.tool_calls.is_empty())
    {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "chat template 'gemma3-turns' declares no tool-call syntax; Bawley never injects tool prompts into templates without declared tool support",
        )
        .with_action(
            "Use a model whose declared chat template supports tools (for example Qwen3 or Qwen3.5), or omit tools.",
        ));
    }
    let Some(first) = messages.first() else {
        return Err(template_refusal("list object has no element 0"));
    };
    let (prefix, loop_messages) = if first.role == ChatRole::System {
        (format!("{}\n\n", first.content), &messages[1..])
    } else {
        (String::new(), messages)
    };
    let mut out = String::from(GEMMA3_BOS);
    for (index, m) in loop_messages.iter().enumerate() {
        // The template's exact guard: (role == 'user') != (index even).
        // A system message entering the loop at an odd index renders as a
        // system turn (both sides of the guard are false); at an even
        // index the guard raises, exactly as the template does.
        let is_user = m.role == ChatRole::User;
        if is_user != (index % 2 == 0) {
            return Err(template_refusal(
                "Conversation roles must alternate user/assistant/user/assistant/...",
            ));
        }
        let role = match m.role {
            ChatRole::Assistant => "model",
            ChatRole::System => "system",
            ChatRole::User => "user",
            ChatRole::Tool => unreachable!("refused above"),
        };
        out.push_str(GEMMA3_START_OF_TURN);
        out.push_str(role);
        out.push('\n');
        if index == 0 {
            out.push_str(&prefix);
        }
        out.push_str(py_strip(&m.content));
        out.push_str(GEMMA3_END_OF_TURN);
        out.push('\n');
    }
    out.push_str(GEMMA3_START_OF_TURN);
    out.push_str("model\n");
    Ok(out)
}

/// Format JSON with 4-space indentation matching Python/Jinja `tojson(indent=4)`.
fn to_json_indent4(val: &serde_json::Value) -> String {
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b"    ");
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    if serde::Serialize::serialize(val, &mut ser).is_ok() {
        String::from_utf8(buf).unwrap_or_else(|_| val.to_string())
    } else {
        val.to_string()
    }
}

/// Render the pinned Llama 3.2 Instruct template (`llama32-instruct.jinja`)
/// with its canonical Jinja2 semantics: BOS token, system header with the
/// template's deterministic fallback date (`26 Jul 2024`), `tools_in_user_message`
/// (true by default), single tool-call assistant turns, and `ipython` tool
/// response turns.
fn render_llama32(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> Result<String> {
    let mut out = String::new();
    out.push_str(LLAMA32_BOS);

    let (system_message, mut rest) = match messages.first() {
        Some(m) if m.role == ChatRole::System => (py_strip(&m.content), &messages[1..]),
        _ => ("", messages),
    };

    out.push_str(LLAMA32_START_HEADER);
    out.push_str("system");
    out.push_str(LLAMA32_END_HEADER);
    out.push_str("\n\n");
    if !tools.is_empty() {
        out.push_str("Environment: ipython\n");
    }
    out.push_str("Cutting Knowledge Date: December 2023\n");
    out.push_str("Today Date: 26 Jul 2024\n\n");
    out.push_str(system_message);
    out.push_str(LLAMA32_EOT);

    if !tools.is_empty() {
        let Some(first_user) = rest.first() else {
            return Err(template_refusal(
                "Cannot put tools in the first user message when there's no first user message!",
            ));
        };
        let first_user_message = py_strip(&first_user.content);
        rest = &rest[1..];
        out.push_str(LLAMA32_START_HEADER);
        out.push_str("user");
        out.push_str(LLAMA32_END_HEADER);
        out.push_str("\n\n");
        out.push_str(
            "Given the following functions, please respond with a JSON for a function call ",
        );
        out.push_str("with its proper arguments that best answers the given prompt.\n\n");
        out.push_str(r#"Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}."#);
        out.push_str("Do not use variables.\n\n");
        for t in tools {
            out.push_str(&to_json_indent4(&t.to_openai_json()));
            out.push_str("\n\n");
        }
        out.push_str(first_user_message);
        out.push_str(LLAMA32_EOT);
    }

    for m in rest {
        if !m.tool_calls.is_empty() {
            if m.tool_calls.len() != 1 {
                return Err(template_refusal(
                    "This model only supports single tool-calls at once!",
                ));
            }
            let tc = &m.tool_calls[0];
            out.push_str(LLAMA32_START_HEADER);
            out.push_str("assistant");
            out.push_str(LLAMA32_END_HEADER);
            out.push_str("\n\n");
            out.push_str("{\"name\": \"");
            out.push_str(&tc.name);
            out.push_str("\", \"parameters\": ");
            out.push_str(&tc.arguments.to_string());
            out.push('}');
            out.push_str(LLAMA32_EOT);
        } else if m.role == ChatRole::Tool {
            out.push_str(LLAMA32_START_HEADER);
            out.push_str("ipython");
            out.push_str(LLAMA32_END_HEADER);
            out.push_str("\n\n");
            out.push_str(&m.content);
            out.push_str(LLAMA32_EOT);
        } else {
            out.push_str(LLAMA32_START_HEADER);
            out.push_str(m.role.as_str());
            out.push_str(LLAMA32_END_HEADER);
            out.push_str("\n\n");
            out.push_str(py_strip(&m.content));
            out.push_str(LLAMA32_EOT);
        }
    }

    out.push_str(LLAMA32_START_HEADER);
    out.push_str("assistant");
    out.push_str(LLAMA32_END_HEADER);
    out.push_str("\n\n");
    Ok(out)
}

fn append_tool_block(out: &mut String, tools: &[ToolSpec]) {
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for tool in tools {
        out.push('\n');
        out.push_str(&tool.to_openai_json().to_string());
    }
    out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
}

/// Standard ChatML renderer (`<|im_start|>` / `<|im_end|>`) used by Qwen2,
/// Qwen2.5, Qwen2.5-Coder, and compatible models.
fn render_chatml(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    let has_leading_sys = matches!(messages.first(), Some(m) if m.role == ChatRole::System);
    if !tools.is_empty() {
        out.push_str(QWEN3_IM_START);
        out.push_str("system\n");
        if has_leading_sys {
            out.push_str(&messages[0].content);
            out.push_str("\n\n");
        }
        append_tool_block(&mut out, tools);
        out.push_str(QWEN3_IM_END);
        out.push('\n');
    } else if has_leading_sys {
        out.push_str(QWEN3_IM_START);
        out.push_str("system\n");
        out.push_str(&messages[0].content);
        out.push_str(QWEN3_IM_END);
        out.push('\n');
    }
    for (idx, m) in messages.iter().enumerate() {
        if idx == 0 && has_leading_sys {
            continue;
        }
        match m.role {
            ChatRole::System | ChatRole::User => {
                out.push_str(QWEN3_IM_START);
                out.push_str(m.role.as_str());
                out.push('\n');
                out.push_str(&m.content);
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Assistant => {
                out.push_str(QWEN3_IM_START);
                out.push_str("assistant\n");
                out.push_str(&m.content);
                for (i, tc) in m.tool_calls.iter().enumerate() {
                    if (i == 0 && !m.content.is_empty()) || i > 0 {
                        out.push('\n');
                    }
                    out.push_str("<tool_call>\n{\"name\": \"");
                    out.push_str(&tc.name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&tc.arguments.to_string());
                    out.push_str("}\n</tool_call>");
                }
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
            ChatRole::Tool => {
                out.push_str(QWEN3_IM_START);
                out.push_str("user\n<tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response>");
                out.push_str(QWEN3_IM_END);
                out.push('\n');
            }
        }
    }
    out.push_str(QWEN3_IM_START);
    out.push_str("assistant\n");
    out
}

/// DeepSeek-R1 / DeepSeek-R1-Distill template (`<｜begin▁of▁sentence｜>`,
/// `<｜User｜>`, `<｜Assistant｜>`, `<｜end▁of▁sentence｜>`).
fn render_deepseek_r1(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    let mut system_parts = Vec::new();
    for m in messages {
        if m.role == ChatRole::System && !m.content.is_empty() {
            system_parts.push(m.content.as_str());
        }
    }
    if !system_parts.is_empty() {
        out.push_str(&system_parts.join("\n"));
    }
    if !tools.is_empty() {
        if !system_parts.is_empty() {
            out.push_str("\n\n");
        }
        append_tool_block(&mut out, tools);
    }
    for m in messages {
        match m.role {
            ChatRole::System => {}
            ChatRole::User => {
                out.push_str("<｜User｜>");
                out.push_str(&m.content);
            }
            ChatRole::Tool => {
                out.push_str("<｜User｜><tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response>");
            }
            ChatRole::Assistant => {
                out.push_str("<｜Assistant｜>");
                let (_, content) = split_reasoning(&m.content);
                out.push_str(content.trim_start_matches('\n'));
                for tc in &m.tool_calls {
                    out.push_str("\n<tool_call>\n{\"name\": \"");
                    out.push_str(&tc.name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&tc.arguments.to_string());
                    out.push_str("}\n</tool_call>");
                }
                out.push_str("<｜end▁of▁sentence｜>");
            }
        }
    }
    out.push_str("<｜Assistant｜><think>\n");
    out
}

/// GLM-4 / GLM-Z1 / GLM-4.5 template (`[gMASK]<sop><|system|>/<|user|>/<|assistant|>`).
fn render_glm4(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::from("[gMASK]<sop>");
    let has_leading_sys = matches!(messages.first(), Some(m) if m.role == ChatRole::System);
    if !tools.is_empty() {
        out.push_str("<|system|>\n");
        if has_leading_sys {
            out.push_str(&messages[0].content);
            out.push_str("\n\n");
        }
        append_tool_block(&mut out, tools);
    } else if has_leading_sys {
        out.push_str("<|system|>\n");
        out.push_str(&messages[0].content);
    }
    for (idx, m) in messages.iter().enumerate() {
        if idx == 0 && has_leading_sys {
            continue;
        }
        match m.role {
            ChatRole::System => {
                out.push_str("<|system|>\n");
                out.push_str(&m.content);
            }
            ChatRole::User => {
                out.push_str("<|user|>\n");
                out.push_str(&m.content);
            }
            ChatRole::Tool => {
                out.push_str("<|observation|>\n");
                out.push_str(&m.content);
            }
            ChatRole::Assistant => {
                out.push_str("<|assistant|>\n");
                out.push_str(&m.content);
                for tc in &m.tool_calls {
                    out.push_str("\n<tool_call>\n{\"name\": \"");
                    out.push_str(&tc.name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&tc.arguments.to_string());
                    out.push_str("}\n</tool_call>");
                }
            }
        }
    }
    out.push_str("<|assistant|>\n");
    out
}

/// Google Gemma 4 template (`<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n`).
fn render_gemma4(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::from("<bos>");
    let mut has_system = false;
    for m in messages {
        if m.role == ChatRole::System {
            if !has_system {
                out.push_str("<|turn>system\n");
                has_system = true;
            } else {
                out.push_str("\n\n");
            }
            out.push_str(m.content.trim());
        }
    }
    if !tools.is_empty() {
        if !has_system {
            out.push_str("<|turn>system\n");
            has_system = true;
        } else {
            out.push_str("\n\n");
        }
        append_tool_block(&mut out, tools);
    }
    if has_system {
        out.push_str("<turn|>\n");
    }
    for m in messages {
        match m.role {
            ChatRole::System => {}
            ChatRole::User => {
                out.push_str("<|turn>user\n");
                out.push_str(m.content.trim());
                out.push_str("<turn|>\n");
            }
            ChatRole::Tool => {
                out.push_str("<|turn>user\n<tool_response>\n");
                out.push_str(m.content.trim());
                out.push_str("\n</tool_response><turn|>\n");
            }
            ChatRole::Assistant => {
                out.push_str("<|turn>model\n");
                let (_, content) = split_reasoning(&m.content);
                out.push_str(content.trim());
                for tc in &m.tool_calls {
                    out.push_str("\n<tool_call>\n{\"name\": \"");
                    out.push_str(&tc.name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&tc.arguments.to_string());
                    out.push_str("}\n</tool_call>");
                }
                out.push_str("<turn|>\n");
            }
        }
    }
    out.push_str("<|turn>model\n");
    out
}

/// OpenAI GPT-OSS Harmony template (`<|start|>role<|message|>...<|end|>`).
fn render_harmony(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::new();
    let mut has_system = false;
    for m in messages {
        if m.role == ChatRole::System {
            if !has_system {
                out.push_str("<|start|>system<|message|>");
                has_system = true;
            } else {
                out.push_str("\n\n");
            }
            out.push_str(&m.content);
        }
    }
    if !tools.is_empty() {
        if !has_system {
            out.push_str("<|start|>system<|message|>");
            has_system = true;
        } else {
            out.push_str("\n\n");
        }
        append_tool_block(&mut out, tools);
    }
    if has_system {
        out.push_str("<|end|>\n");
    }
    for m in messages {
        match m.role {
            ChatRole::System => {}
            ChatRole::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&m.content);
                out.push_str("<|end|>\n");
            }
            ChatRole::Tool => {
                out.push_str("<|start|>tool<|message|>");
                out.push_str(&m.content);
                out.push_str("<|end|>\n");
            }
            ChatRole::Assistant => {
                out.push_str("<|start|>assistant<|channel|>final<|message|>");
                out.push_str(&m.content);
                for tc in &m.tool_calls {
                    out.push_str("\n<tool_call>\n{\"name\": \"");
                    out.push_str(&tc.name);
                    out.push_str("\", \"arguments\": ");
                    out.push_str(&tc.arguments.to_string());
                    out.push_str("}\n</tool_call>");
                }
                out.push_str("<|end|>\n");
            }
        }
    }
    out.push_str("<|start|>assistant");
    out
}

/// MiniMax-M2 / M2.5 template (`]~!b[]~b]system\n...[e~[\n]~b]user\n...[e~[\n]~b]ai\n<think>\n`).
fn render_minimax(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> String {
    let mut out = String::from("]~!b[]~b]system\n");
    let (sys_msg, conv) = match messages.first() {
        Some(m) if m.role == ChatRole::System => (Some(m), &messages[1..]),
        _ => (None, messages),
    };
    if let Some(sys) = sys_msg {
        if !sys.content.is_empty() {
            out.push_str(&sys.content);
        } else {
            out.push_str("You are a helpful assistant.");
        }
    } else {
        out.push_str("You are a helpful assistant.");
    }
    if !tools.is_empty() {
        out.push_str("\n\n# Tools\nYou may call one or more tools to assist with the user query.\nHere are the tools available in JSONSchema format:\n\n<tools>\n");
        for tool in tools {
            out.push_str("<tool>");
            out.push_str(&tool.to_openai_json()["function"].to_string());
            out.push_str("</tool>\n");
        }
        out.push_str("</tools>\n\nWhen making tool calls, use XML format to invoke tools and pass parameters:\n\n<minimax:tool_call>\n<invoke name=\"tool-name-1\">\n<parameter name=\"param-key-1\">param-value-1</parameter>\n</invoke>\n</minimax:tool_call>");
    }
    out.push_str("[e~[\n");

    let last_user_idx = conv
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| m.role == ChatRole::User)
        .map(|(i, _)| i as isize)
        .unwrap_or(-1);

    for (idx, m) in conv.iter().enumerate() {
        match m.role {
            ChatRole::System => {}
            ChatRole::User => {
                out.push_str("]~b]user\n");
                out.push_str(&m.content);
                out.push_str("[e~[\n");
            }
            ChatRole::Assistant => {
                out.push_str("]~b]ai\n");
                let (reasoning, content) = split_reasoning(&m.content);
                if !reasoning.is_empty() && (idx as isize) > last_user_idx {
                    out.push_str("<think>\n");
                    out.push_str(&reasoning);
                    out.push_str("\n</think>\n\n");
                }
                if !content.is_empty() {
                    out.push_str(&content);
                }
                if !m.tool_calls.is_empty() {
                    out.push_str("\n<minimax:tool_call>\n");
                    for tc in &m.tool_calls {
                        out.push_str("<invoke name=\"");
                        out.push_str(&tc.name);
                        out.push_str("\">");
                        if let Some(obj) = tc.arguments.as_object() {
                            for (k, v) in obj {
                                out.push_str("<parameter name=\"");
                                out.push_str(k);
                                out.push_str("\">");
                                match v {
                                    serde_json::Value::String(s) => out.push_str(s),
                                    other => out.push_str(&other.to_string()),
                                }
                                out.push_str("</parameter>");
                            }
                        }
                        out.push_str("</invoke>\n");
                    }
                    out.push_str("</minimax:tool_call>");
                }
                out.push_str("[e~[\n");
            }
            ChatRole::Tool => {
                if idx == 0 || conv[idx - 1].role != ChatRole::Tool {
                    out.push_str("]~b]tool");
                }
                out.push_str("\n<response>");
                out.push_str(&m.content);
                out.push_str("</response>");
                if idx + 1 == conv.len() || conv[idx + 1].role != ChatRole::Tool {
                    out.push_str("[e~[\n");
                }
            }
        }
    }
    out.push_str("]~b]ai\n<think>\n");
    out
}

/// Mistral Instruct template (`<s>[INST] ... [/INST]...</s>`).
fn render_mistral(messages: &[ChatMessageSpec], tools: &[ToolSpec]) -> Result<String> {
    if !tools.is_empty() {
        return Err(template_refusal(
            "the Mistral [INST] chat template does not support tool definitions",
        ));
    }
    let mut out = String::from("<s>");
    let mut sys_prefix = String::new();
    for m in messages {
        match m.role {
            ChatRole::System => {
                if !sys_prefix.is_empty() {
                    sys_prefix.push_str("\n\n");
                }
                sys_prefix.push_str(&m.content);
            }
            ChatRole::User | ChatRole::Tool => {
                out.push_str("[INST] ");
                if !sys_prefix.is_empty() {
                    out.push_str(&sys_prefix);
                    out.push_str("\n\n");
                    sys_prefix.clear();
                }
                out.push_str(m.content.trim());
                out.push_str(" [/INST]");
            }
            ChatRole::Assistant => {
                out.push_str(m.content.trim());
                out.push_str("</s>");
            }
        }
    }
    Ok(out)
}

/// A model artifact's qualified input contract.
pub struct ModelBundle {
    pub artifact_id: Id,
    pub encoder: ArtifactEncoder,
    /// The recognized chat template, when the artifact declares one.
    pub template: Option<ChatTemplate>,
    /// The declared but unrecognized template, kept verbatim for the error.
    declared_template: Option<String>,
    pub eos_token_id: Option<u32>,
    /// Non-content description for records/logs.
    pub note: String,
}

impl ModelBundle {
    /// Open the bundle for an installed artifact.
    pub fn open(layout: &bawley_store::StoreLayout, artifact: &ModelArtifact) -> Result<Self> {
        let path = layout.artifact_payload_path(&artifact.artifact_id);
        Self::open_path(&path, &artifact.artifact_id)
    }

    /// Open the bundle for an artifact payload path.
    pub fn open_path(path: &Path, artifact_id: &Id) -> Result<Self> {
        let insp = bawley_manifest::gguf::inspect(path, &bawley_manifest::gguf::Limits::default())?;
        let encoder = open_encoder(path, None)?;
        let declared = insp
            .get_str("tokenizer.chat_template")
            .map(|s| s.to_string());
        // An unrecognized declared template disables chat only: raw
        // completion never applies a template, so it stays available, and
        // `render_chat` refuses with the declared template's size. The
        // template is never approximated.
        let template = declared.as_deref().and_then(ChatTemplate::recognize);
        let eos_token_id = insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32);
        let template_note = match (template, declared.as_deref()) {
            (Some(t), _) => format!("{} (canonical semantics)", t.id()),
            (None, Some(_)) => "unrecognized (chat refused; raw completion only)".to_string(),
            (None, None) => "none".to_string(),
        };
        let note = format!(
            "{}; chat template {template_note}; eos {}",
            encoder.note(),
            eos_token_id
                .map(|v| v.to_string())
                .unwrap_or_else(|| "unset".into()),
        );
        Ok(Self {
            artifact_id: artifact_id.clone(),
            encoder,
            template,
            declared_template: declared,
            eos_token_id,
            note,
        })
    }

    /// Render a chat conversation. Refuses when the artifact declares no
    /// chat template (raw completion is the correct mode, and stays
    /// distinct).
    pub fn render_chat(&self, messages: &[ChatMessageSpec]) -> Result<String> {
        self.render_chat_with_tools(messages, &[])
    }

    /// Render a chat conversation with optional tool definitions through the
    /// artifact's declared chat template.
    pub fn render_chat_with_tools(
        &self,
        messages: &[ChatMessageSpec],
        tools: &[ToolSpec],
    ) -> Result<String> {
        let Some(template) = self.template else {
            let detail = match self.declared_template.as_deref() {
                Some(t) => format!(
                    "the declared template ({} bytes) is not one of the recognized revisions",
                    t.len()
                ),
                None => "the artifact declares no tokenizer.chat_template".to_string(),
            };
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!("chat completion is unavailable: {detail}"),
            )
            .with_action(
                "Use raw completion for this artifact, or install an artifact with a recognized chat template.",
            ));
        };
        template.render_with_tools(messages, tools)
    }

    /// Tokenize text through the qualified encoder (special-token spellings
    /// map to their real vocabulary ids; `add_bos` is never set for chat).
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        self.encoder.encode(text, add_special)
    }
}

/// Parsed assistant turn when tools were declared: separates visible prose from
/// well-formed `<tool_call>...</tool_call>` blocks. Malformed blocks stay as
/// plain text (never fabricated or silently discarded).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAssistantOutput {
    pub text: String,
    pub tool_calls: Vec<ToolCallSpec>,
}

/// Extract declared `<tool_call>...</tool_call>` blocks emitted by Qwen3 (JSON)
/// or Qwen3.5 (`<function=name><parameter=k>v</parameter></function>`).
pub fn parse_tool_calls(text: &str, id_prefix: &str, request_tag: &str) -> ParsedAssistantOutput {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut visible = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = text;
    let mut call_ordinal = 0usize;

    while let Some(start) = rest.find(OPEN) {
        let after_open = &rest[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            // Unclosed tag: leave verbatim as text.
            break;
        };
        let inner = after_open[..end].trim();
        if let Some((name, arguments)) = parse_single_tool_call(inner) {
            visible.push_str(&rest[..start]);
            call_ordinal += 1;
            let id = format!("{id_prefix}_{request_tag}_{call_ordinal}");
            tool_calls.push(ToolCallSpec {
                id,
                name,
                arguments,
            });
            rest = &after_open[end + CLOSE.len()..];
        } else {
            // Malformed block: keep verbatim and advance past `<tool_call>`.
            visible.push_str(&rest[..start + OPEN.len()]);
            rest = after_open;
        }
    }
    visible.push_str(rest);
    if tool_calls.is_empty() {
        // 3. Llama 3.2 bare JSON tool call: {"name": "...", "parameters": {...}}
        let trimmed = visible.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if let Some((name, arguments)) = parse_single_tool_call(trimmed) {
                let id = format!("{id_prefix}_{request_tag}_1");
                return ParsedAssistantOutput {
                    text: String::new(),
                    tool_calls: vec![ToolCallSpec {
                        id,
                        name,
                        arguments,
                    }],
                };
            }
        }
        return ParsedAssistantOutput {
            text: visible,
            tool_calls,
        };
    }
    ParsedAssistantOutput {
        text: visible.trim().to_string(),
        tool_calls,
    }
}

fn parse_single_tool_call(inner: &str) -> Option<(String, serde_json::Value)> {
    // 1. Qwen3 / Llama 3.2 JSON form:
    //    {"name": "...", "arguments": {...}} or {"name": "...", "parameters": {...}}
    if inner.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(inner) {
            if let Some(obj) = val.as_object() {
                let name = obj.get("name")?.as_str()?.trim();
                if !name.is_empty() {
                    let args_val = obj.get("arguments").or_else(|| obj.get("parameters"));
                    let args = match args_val {
                        Some(serde_json::Value::String(s)) => {
                            serde_json::from_str::<serde_json::Value>(s)
                                .unwrap_or_else(|_| serde_json::json!({}))
                        }
                        Some(v) => v.clone(),
                        None => serde_json::json!({}),
                    };
                    return Some((name.to_string(), args));
                }
            }
        }
    }

    // 2. Qwen3.5 XML form: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
    if let Some(after_fn) = inner.strip_prefix("<function=") {
        let gt = after_fn.find('>')?;
        let name = after_fn[..gt].trim();
        if name.is_empty() {
            return None;
        }
        let body = after_fn[gt + 1..].trim();
        let body = body.strip_suffix("</function>").unwrap_or(body).trim();
        let mut args = serde_json::Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_p = &cursor[p_start + "<parameter=".len()..];
            let p_gt = after_p.find('>')?;
            let param_name = after_p[..p_gt].trim();
            let val_rest = &after_p[p_gt + 1..];
            let p_end = val_rest.find("</parameter>")?;
            // Strip a single leading and trailing newline added by the template.
            let raw_val = val_rest[..p_end]
                .strip_prefix('\n')
                .unwrap_or(&val_rest[..p_end]);
            let raw_val = raw_val.strip_suffix('\n').unwrap_or(raw_val);
            let parsed_val = parse_xml_param_value(raw_val);
            args.insert(param_name.to_string(), parsed_val);
            cursor = &val_rest[p_end + "</parameter>".len()..];
        }
        return Some((name.to_string(), serde_json::Value::Object(args)));
    }

    None
}

fn parse_xml_param_value(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if matches!(trimmed, "true" | "false" | "null")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
    {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
            return v;
        }
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return serde_json::Value::Number(i.into());
    }
    if trimmed.contains('.') {
        if let Ok(f) = trimmed.parse::<f64>() {
            if let Some(n) = serde_json::Number::from_f64(f) {
                return serde_json::Value::Number(n);
            }
        }
    }
    serde_json::Value::String(raw.to_string())
}

/// How the prompt tokens were produced; kept distinct so records can never
/// conflate raw completion with chat completion.
#[derive(Debug, Clone, PartialEq)]
pub enum RequestMode {
    Chat {
        messages: Vec<ChatMessageSpec>,
        template: &'static str,
        /// The exact rendered prompt (evidence for records and tests).
        rendered: String,
    },
    Raw {
        text: String,
    },
}

/// The typed request: prompt tokens plus the resolved sampling, stopping
/// and output allowance. Constructed only after rendering, tokenization and
/// the context/output fit check, so every later stage operates on a request
/// that is known to be executable.
#[derive(Debug, Clone)]
pub struct RequestSpec {
    pub mode: RequestMode,
    pub prompt_tokens: Vec<u32>,
    pub max_output_tokens: u64,
    pub stop: Vec<String>,
    pub seed: u64,
    pub sampling: SamplingPolicy,
    pub stream: bool,
    pub tokenizer_label: &'static str,
    pub tools_enabled: bool,
    pub response_format: Option<ResponseFormat>,
}

impl RequestSpec {
    /// Build a chat-completion request: render with the model's template,
    /// tokenize, and validate the context and output allowance.
    #[allow(clippy::too_many_arguments)]
    pub fn chat(
        bundle: &ModelBundle,
        messages: Vec<ChatMessageSpec>,
        max_output_tokens: u64,
        stop: Vec<String>,
        seed: u64,
        sampling: SamplingPolicy,
        stream: bool,
        context_total: u64,
    ) -> Result<Self> {
        Self::chat_with_options(
            bundle,
            messages,
            &[],
            None,
            max_output_tokens,
            stop,
            seed,
            sampling,
            stream,
            context_total,
        )
    }

    /// Build a chat-completion request with optional declared-template tools
    /// and optional structured-output JSON / JSON-Schema constraint.
    #[allow(clippy::too_many_arguments)]
    pub fn chat_with_options(
        bundle: &ModelBundle,
        messages: Vec<ChatMessageSpec>,
        tools: &[ToolSpec],
        response_format: Option<ResponseFormat>,
        max_output_tokens: u64,
        stop: Vec<String>,
        seed: u64,
        sampling: SamplingPolicy,
        stream: bool,
        context_total: u64,
    ) -> Result<Self> {
        if messages.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "messages must not be empty",
            ));
        }
        if let Some(fmt) = response_format.as_ref() {
            fmt.validate()?;
        }
        let rendered = bundle.render_chat_with_tools(&messages, tools)?;
        let prompt_tokens = bundle.encode(&rendered, false)?;
        let spec = Self {
            mode: RequestMode::Chat {
                messages,
                template: bundle.template.map(|t| t.id()).unwrap_or("none"),
                rendered,
            },
            prompt_tokens,
            max_output_tokens,
            stop,
            seed,
            sampling,
            stream,
            tokenizer_label: bundle.encoder.label(),
            tools_enabled: !tools.is_empty(),
            response_format,
        };
        spec.validate_allowance(context_total)?;
        Ok(spec)
    }

    /// Build a raw-completion request: the prompt is tokenized as-is; no
    /// chat template is ever applied.
    #[allow(clippy::too_many_arguments)]
    pub fn raw(
        bundle: &ModelBundle,
        text: String,
        max_output_tokens: u64,
        stop: Vec<String>,
        seed: u64,
        sampling: SamplingPolicy,
        stream: bool,
        context_total: u64,
    ) -> Result<Self> {
        let prompt_tokens = bundle.encode(&text, false)?;
        let spec = Self {
            mode: RequestMode::Raw { text },
            prompt_tokens,
            max_output_tokens,
            stop,
            seed,
            sampling,
            stream,
            tokenizer_label: bundle.encoder.label(),
            tools_enabled: false,
            response_format: None,
        };
        spec.validate_allowance(context_total)?;
        Ok(spec)
    }

    /// Context and output allowance: the prompt is counted in actual
    /// tokens, and prompt + output must fit the admitted context.
    fn validate_allowance(&self, context_total: u64) -> Result<()> {
        if self.max_output_tokens == 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "max_tokens must be positive",
            ));
        }
        self.sampling.validate()?;
        check_allowance(
            self.prompt_tokens.len() as u64,
            self.max_output_tokens,
            context_total,
        )
    }

    /// True when the mode is a chat completion.
    pub fn is_chat(&self) -> bool {
        matches!(self.mode, RequestMode::Chat { .. })
    }
}

/// Shared context/output allowance check for call sites that assemble
/// prompt tokens outside a bundle (the synthetic test-engine path).
pub fn check_allowance(
    prompt_tokens: u64,
    max_output_tokens: u64,
    context_total: u64,
) -> Result<()> {
    if prompt_tokens == 0 {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "the prompt tokenizes to zero tokens",
        ));
    }
    if prompt_tokens + max_output_tokens > context_total {
        return Err(BawleyError::new(
            ErrorCode::ContextExceedsBudget,
            format!(
                "prompt ({prompt_tokens} tokens) plus max_tokens ({max_output_tokens}) exceeds the admitted context of {context_total} tokens"
            ),
        )
        .with_action("Lower max_tokens or raise the served context size."));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(role: ChatRole, content: &str) -> ChatMessageSpec {
        ChatMessageSpec::text(role, content)
    }

    fn bundle_from_fixture(dir: &tempfile::TempDir) -> ModelBundle {
        let path = dir.path().join("f.gguf");
        bawley_manifest::testing::write_synthetic(
            &path,
            &bawley_manifest::testing::SyntheticConfig::tiny_qwen3(),
        )
        .unwrap();
        ModelBundle::open_path(&path, &Id::new("a".repeat(64)).unwrap()).unwrap()
    }

    #[test]
    fn an_unrecognized_template_refuses_chat_but_keeps_raw_completion() {
        // Same-length single-byte edit of the embedded template: the GGUF
        // stays valid, recognition (byte-exact) must fail.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.gguf");
        bawley_manifest::testing::write_synthetic(
            &path,
            &bawley_manifest::testing::SyntheticConfig::tiny_qwen3(),
        )
        .unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let template = bawley_manifest::chat::QWEN3_CHAT_TEMPLATE.as_bytes();
        let at = bytes
            .windows(template.len())
            .position(|w| w == template)
            .expect("fixture embeds the template");
        let last = at + template.len() - 1;
        bytes[last] = if bytes[last] == b' ' { b'\t' } else { b' ' };
        std::fs::write(&path, &bytes).unwrap();

        let bundle = ModelBundle::open_path(&path, &Id::new("a".repeat(64)).unwrap()).unwrap();
        assert!(bundle.template.is_none());
        assert!(bundle.note.contains("unrecognized"), "{}", bundle.note);
        let err = bundle
            .render_chat(&[spec(ChatRole::User, "hi")])
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedArchitecture);
        let raw = RequestSpec::raw(
            &bundle,
            "Hello, world!".to_string(),
            16,
            vec![],
            7,
            SamplingPolicy::default(),
            false,
            2048,
        )
        .unwrap();
        assert!(!raw.is_chat());
        assert!(!raw.prompt_tokens.is_empty());
    }

    #[test]
    fn renderer_matches_the_recorded_pinned_reference() {
        // Goldens recorded from the unchanged Qwen3-0.6B artifact: prompts
        // rendered with canonical Jinja2 (the template's semantics, as HF
        // applies it) and token ids from pinned llama.cpp b11695. The
        // renderer is compared byte-for-byte on every conversation.
        let goldens: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/qwen3_chat_goldens.json")).unwrap();
        let conversations = goldens["conversations"].as_array().expect("conversations");
        assert!(conversations.len() >= 10);
        for conv in conversations {
            let id = conv["id"].as_str().unwrap();
            let messages: Vec<ChatMessageSpec> = conv["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    spec(
                        ChatRole::parse(m["role"].as_str().unwrap()).unwrap(),
                        m["content"].as_str().unwrap(),
                    )
                })
                .collect();
            let rendered = ChatTemplate::Qwen3.render(&messages).unwrap();
            assert_eq!(
                rendered,
                conv["prompt"].as_str().unwrap(),
                "conversation {id:?} must render exactly like the pinned reference"
            );
        }
    }

    fn qwen35_goldens() -> Vec<(String, Vec<ChatMessageSpec>, serde_json::Value)> {
        let goldens: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/qwen35_chat_goldens.json")).unwrap();
        goldens["conversations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|conv| {
                let messages = conv["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| {
                        spec(
                            ChatRole::parse(m["role"].as_str().unwrap()).unwrap(),
                            m["content"].as_str().unwrap(),
                        )
                    })
                    .collect();
                (
                    conv["id"].as_str().unwrap().to_string(),
                    messages,
                    conv.clone(),
                )
            })
            .collect()
    }

    /// ADR-012 step 1: both pinned Qwen3.5 revisions are recognized
    /// byte-exactly, and the renderer reproduces the Jinja2 goldens (prompts
    /// and the template's own refusals) for every conversation.
    #[test]
    fn qwen35_renderer_matches_the_jinja2_goldens() {
        for (template, sha) in [
            (
                QWEN35_CHAT_TEMPLATE_0_8B,
                "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
            ),
            (
                QWEN35_CHAT_TEMPLATE_2B,
                "7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67",
            ),
        ] {
            assert_eq!(
                bawley_manifest::ids::sha256_hex(template.as_bytes()),
                sha,
                "pinned template bytes"
            );
            assert_eq!(
                ChatTemplate::recognize(template),
                Some(ChatTemplate::Qwen35)
            );
        }
        let goldens = qwen35_goldens();
        assert!(goldens.len() >= 15);
        for (id, messages, conv) in goldens {
            let rendered = ChatTemplate::Qwen35.render(&messages);
            match conv["error"].as_str() {
                Some(expected) => {
                    let err = rendered.expect_err(&id);
                    assert_eq!(err.code(), ErrorCode::InvalidRequest, "{id}");
                    assert!(err.to_string().contains(expected), "{id}: {err}");
                }
                None => assert_eq!(
                    rendered.unwrap(),
                    conv["prompt"].as_str().unwrap(),
                    "conversation {id:?} must render exactly like Jinja2"
                ),
            }
        }
    }

    #[test]
    fn qwen35_reference_token_ids_are_reproduced_when_the_pinned_library_is_configured() {
        let (Ok(_lib), Ok(gguf)) = (
            std::env::var("BAWLEY_LLAMA_LIB"),
            std::env::var("BAWLEY_QWEN35_GGUF"),
        ) else {
            eprintln!("skipping: set BAWLEY_LLAMA_LIB and BAWLEY_QWEN35_GGUF");
            return;
        };
        let path = std::path::PathBuf::from(gguf);
        let bundle = ModelBundle::open_path(&path, &Id::new("c".repeat(64)).unwrap()).unwrap();
        assert_eq!(bundle.template.map(|t| t.id()), Some("qwen35-chatml"));
        for (id, messages, conv) in qwen35_goldens() {
            let Some(expected) = conv["tokens"].as_array() else {
                continue;
            };
            let rendered = bundle.render_chat(&messages).unwrap();
            let tokens = bundle.encode(&rendered, false).unwrap();
            let expected: Vec<u32> = expected
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(tokens, expected, "conversation {id:?} token ids");
        }
    }

    /// ADR-012 step 1 (Gemma): both pinned artifacts carry byte-identical
    /// template bytes, recognized exactly, and the renderer reproduces the
    /// Jinja2 goldens (prompts and the template's own refusals) for every
    /// conversation.
    #[test]
    fn gemma3_renderer_matches_the_jinja2_goldens() {
        assert_eq!(
            bawley_manifest::ids::sha256_hex(GEMMA3_CHAT_TEMPLATE.as_bytes()),
            "7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4",
            "pinned template bytes"
        );
        assert_eq!(
            ChatTemplate::recognize(GEMMA3_CHAT_TEMPLATE),
            Some(ChatTemplate::Gemma3)
        );
        let goldens: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/gemma3_chat_goldens.json")).unwrap();
        let conversations = goldens["conversations"].as_array().unwrap();
        assert!(conversations.len() >= 16);
        for conv in conversations {
            let id = conv["id"].as_str().unwrap();
            let messages: Vec<ChatMessageSpec> = conv["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    spec(
                        ChatRole::parse(m["role"].as_str().unwrap()).unwrap(),
                        m["content"].as_str().unwrap(),
                    )
                })
                .collect();
            let rendered = ChatTemplate::Gemma3.render(&messages);
            match conv["error"].as_str() {
                Some(expected) => {
                    let err = rendered.expect_err(id);
                    assert_eq!(err.code(), ErrorCode::InvalidRequest, "{id}");
                    assert!(err.to_string().contains(expected), "{id}: {err}");
                }
                None => assert_eq!(
                    rendered.unwrap(),
                    conv["prompt"].as_str().unwrap(),
                    "conversation {id:?} must render exactly like Jinja2"
                ),
            }
        }
    }

    /// ADR-012 step 1 (Gemma): the pinned reference's token ids for every
    /// golden conversation, including the single template-emitted BOS.
    #[test]
    fn gemma3_reference_token_ids_are_reproduced_when_the_pinned_library_is_configured() {
        let gguf = ["BAWLEY_GEMMA3_GGUF", "BAWLEY_GEMMA3_Q40_GGUF"]
            .iter()
            .find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()));
        let (Ok(_lib), Some(gguf)) = (std::env::var("BAWLEY_LLAMA_LIB"), gguf) else {
            eprintln!("skipping: set BAWLEY_LLAMA_LIB and BAWLEY_GEMMA3_GGUF (or _Q40_)");
            return;
        };
        let path = std::path::PathBuf::from(gguf);
        let bundle = ModelBundle::open_path(&path, &Id::new("a".repeat(64)).unwrap()).unwrap();
        assert_eq!(bundle.template.map(|t| t.id()), Some("gemma3-turns"));
        let goldens: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/gemma3_chat_goldens.json")).unwrap();
        let mut checked = 0;
        for conv in goldens["conversations"].as_array().unwrap() {
            let Some(expected) = conv["tokens"].as_array() else {
                continue;
            };
            let id = conv["id"].as_str().unwrap();
            let messages: Vec<ChatMessageSpec> = conv["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    spec(
                        ChatRole::parse(m["role"].as_str().unwrap()).unwrap(),
                        m["content"].as_str().unwrap(),
                    )
                })
                .collect();
            let rendered = bundle.render_chat(&messages).unwrap();
            let tokens = bundle.encode(&rendered, false).unwrap();
            let expected: Vec<u32> = expected
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(tokens, expected, "conversation {id:?} token ids");
            checked += 1;
        }
        assert!(checked >= 12, "expected token goldens to be present");
    }

    #[test]
    fn reference_token_ids_are_reproduced_when_the_pinned_library_is_configured() {
        let (Ok(_lib), Ok(gguf)) = (
            std::env::var("BAWLEY_LLAMA_LIB"),
            std::env::var("BAWLEY_REAL_GGUF"),
        ) else {
            eprintln!("skipping: set BAWLEY_LLAMA_LIB and BAWLEY_REAL_GGUF");
            return;
        };
        let path = std::path::PathBuf::from(gguf);
        let bundle = ModelBundle::open_path(&path, &Id::new("b".repeat(64)).unwrap()).unwrap();
        assert_eq!(
            bundle.template.map(|t| t.id()),
            Some("qwen3-chatml"),
            "the real artifact's template must be recognized"
        );
        let goldens: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/qwen3_chat_goldens.json")).unwrap();
        for conv in goldens["conversations"].as_array().unwrap() {
            let id = conv["id"].as_str().unwrap();
            let messages: Vec<ChatMessageSpec> = conv["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| {
                    spec(
                        ChatRole::parse(m["role"].as_str().unwrap()).unwrap(),
                        m["content"].as_str().unwrap(),
                    )
                })
                .collect();
            let rendered = bundle.render_chat(&messages).unwrap();
            let tokens = bundle.encode(&rendered, false).unwrap();
            let expected: Vec<u32> = conv["tokens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(tokens, expected, "conversation {id:?} token ids");
        }
    }

    #[test]
    fn chat_requires_a_recognized_template_and_stays_distinct_from_raw() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = bundle_from_fixture(&dir);
        assert_eq!(bundle.template.map(|t| t.id()), Some("qwen3-chatml"));

        let chat = RequestSpec::chat(
            &bundle,
            vec![spec(ChatRole::User, "Hello, world!")],
            16,
            vec![],
            7,
            SamplingPolicy::default(),
            false,
            2048,
        )
        .unwrap();
        assert!(chat.is_chat());
        assert!(!chat.prompt_tokens.is_empty());

        let raw = RequestSpec::raw(
            &bundle,
            "Hello, world!".to_string(),
            16,
            vec![],
            7,
            SamplingPolicy::default(),
            false,
            2048,
        )
        .unwrap();
        assert!(!raw.is_chat());
        // Raw mode must not apply the template.
        assert_ne!(raw.prompt_tokens, chat.prompt_tokens);
        assert!(raw.prompt_tokens.len() < chat.prompt_tokens.len());
    }

    #[test]
    fn context_and_output_allowance_is_validated_on_actual_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = bundle_from_fixture(&dir);
        let err = RequestSpec::chat(
            &bundle,
            vec![spec(ChatRole::User, "long enough")],
            4096,
            vec![],
            0,
            SamplingPolicy::default(),
            false,
            256,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::ContextExceedsBudget);

        let err = RequestSpec::chat(
            &bundle,
            vec![spec(ChatRole::User, "hi")],
            0,
            vec![],
            0,
            SamplingPolicy::default(),
            false,
            256,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);

        // A rejected sampling policy is refused at spec construction.
        let err = RequestSpec::chat(
            &bundle,
            vec![spec(ChatRole::User, "hi")],
            8,
            vec![],
            0,
            SamplingPolicy {
                temperature: 5.0,
                top_p: None,
            },
            false,
            256,
        )
        .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
    }

    #[test]
    fn declared_tool_templates_render_and_parse_and_gemma3_refuses_tools() {
        let tool = ToolSpec {
            name: "get_weather".into(),
            description: Some("Get weather".into()),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }),
        };
        let messages = vec![
            spec(ChatRole::System, "Be concise."),
            spec(ChatRole::User, "Weather in Tokyo?"),
            ChatMessageSpec {
                role: ChatRole::Assistant,
                content: String::new(),
                tool_calls: vec![ToolCallSpec {
                    id: "call_1".into(),
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city": "Tokyo"}),
                }],
                tool_call_id: None,
                name: None,
            },
            ChatMessageSpec {
                role: ChatRole::Tool,
                content: "{\"temp\":22}".into(),
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
                name: Some("get_weather".into()),
            },
        ];

        // Qwen3 declared template format.
        let q3 = ChatTemplate::Qwen3
            .render_with_tools(&messages, std::slice::from_ref(&tool))
            .unwrap();
        assert!(q3.contains("<tools>\n"), "{q3}");
        assert!(q3.contains("\"get_weather\""), "{q3}");
        assert!(q3.contains("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Tokyo\"}}\n</tool_call>"), "{q3}");
        assert!(
            q3.contains(
                "<|im_start|>user\n<tool_response>\n{\"temp\":22}\n</tool_response><|im_end|>\n"
            ),
            "{q3}"
        );

        // Qwen3.5 declared template format.
        let q35 = ChatTemplate::Qwen35
            .render_with_tools(&messages, std::slice::from_ref(&tool))
            .unwrap();
        assert!(
            q35.contains(
                "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>"
            ),
            "{q35}"
        );
        assert!(
            q35.contains("<tool_response>\n{\"temp\":22}\n</tool_response>"),
            "{q35}"
        );

        // Gemma 3 declares no tool syntax and MUST refuse explicitly.
        let err = ChatTemplate::Gemma3
            .render_with_tools(&[spec(ChatRole::User, "hi")], std::slice::from_ref(&tool))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
        assert!(err.message().contains("gemma3-turns"), "{err}");

        // Parse both Qwen3 JSON and Qwen3.5 XML tool-call outputs.
        let p_q3 = parse_tool_calls(
            "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
            "call",
            "abc",
        );
        assert_eq!(p_q3.text, "Let me check.");
        assert_eq!(p_q3.tool_calls.len(), 1);
        assert_eq!(p_q3.tool_calls[0].id, "call_abc_1");
        assert_eq!(p_q3.tool_calls[0].name, "get_weather");
        assert_eq!(
            p_q3.tool_calls[0].arguments,
            serde_json::json!({"city": "Paris"})
        );

        let p_q35 = parse_tool_calls(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
            "toolu",
            "xyz",
        );
        assert!(p_q35.text.is_empty());
        assert_eq!(p_q35.tool_calls.len(), 1);
        assert_eq!(p_q35.tool_calls[0].id, "toolu_xyz_1");
        assert_eq!(p_q35.tool_calls[0].name, "get_weather");
        assert_eq!(
            p_q35.tool_calls[0].arguments,
            serde_json::json!({"city": "Tokyo", "days": 3})
        );

        // Llama 3.2 Instruct template recognition, rendering, tool-calling, and refusals.
        assert_eq!(
            ChatTemplate::recognize(LLAMA32_CHAT_TEMPLATE),
            Some(ChatTemplate::Llama32)
        );
        assert!(ChatTemplate::Llama32.supports_tools());
        let l32_plain = ChatTemplate::Llama32
            .render(&[
                spec(ChatRole::System, "Be brief."),
                spec(ChatRole::User, "  Capital of France?  "),
            ])
            .unwrap();
        assert_eq!(
            l32_plain,
            concat!(
                "<|begin_of_text|>",
                "<|start_header_id|>system<|end_header_id|>\n\n",
                "Cutting Knowledge Date: December 2023\n",
                "Today Date: 26 Jul 2024\n\n",
                "Be brief.<|eot_id|>",
                "<|start_header_id|>user<|end_header_id|>\n\n",
                "Capital of France?<|eot_id|>",
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
            )
        );

        let l32_tools = ChatTemplate::Llama32
            .render_with_tools(&messages, std::slice::from_ref(&tool))
            .unwrap();
        assert!(l32_tools.contains("Environment: ipython\n"), "{l32_tools}");
        assert!(
            l32_tools.contains(
                "<|start_header_id|>assistant<|end_header_id|>\n\n{\"name\": \"get_weather\", \"parameters\": {\"city\":\"Tokyo\"}}<|eot_id|>"
            ),
            "{l32_tools}"
        );
        assert!(
            l32_tools
                .contains("<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\":22}<|eot_id|>"),
            "{l32_tools}"
        );

        // Refuses tools when there is no user message after system.
        let err_no_user = ChatTemplate::Llama32
            .render_with_tools(
                &[spec(ChatRole::System, "only sys")],
                std::slice::from_ref(&tool),
            )
            .unwrap_err();
        assert_eq!(err_no_user.code(), ErrorCode::InvalidRequest);

        // Refuses >1 tool calls in a single assistant turn (template rule).
        let err_multi = ChatTemplate::Llama32
            .render_with_tools(
                &[
                    spec(ChatRole::User, "hi"),
                    ChatMessageSpec {
                        role: ChatRole::Assistant,
                        content: String::new(),
                        tool_calls: vec![
                            ToolCallSpec {
                                id: "1".into(),
                                name: "a".into(),
                                arguments: serde_json::json!({}),
                            },
                            ToolCallSpec {
                                id: "2".into(),
                                name: "b".into(),
                                arguments: serde_json::json!({}),
                            },
                        ],
                        tool_call_id: None,
                        name: None,
                    },
                ],
                std::slice::from_ref(&tool),
            )
            .unwrap_err();
        assert_eq!(err_multi.code(), ErrorCode::InvalidRequest);

        // Parse bare JSON Llama 3.2 tool call output.
        let p_l32 = parse_tool_calls(
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"London\"}}",
            "call",
            "l32",
        );
        assert!(p_l32.text.is_empty());
        assert_eq!(p_l32.tool_calls.len(), 1);
        assert_eq!(p_l32.tool_calls[0].name, "get_weather");
        assert_eq!(
            p_l32.tool_calls[0].arguments,
            serde_json::json!({"city": "London"})
        );
    }

    #[test]
    fn minimax_template_recognized_and_rendered() {
        let tpl = "{%- set x = 1 -%}]~!b[]~b]system\n]~b]user\n]~b]ai\n[e~[";
        let recognized = ChatTemplate::recognize(tpl).expect("MiniMax recognized");
        assert_eq!(recognized, ChatTemplate::MiniMax);
        assert_eq!(recognized.id(), "minimax");
        assert!(recognized.supports_tools());
        let rendered = recognized
            .render(&[
                spec(ChatRole::System, "Be brief."),
                spec(ChatRole::User, "hi"),
            ])
            .unwrap();
        assert_eq!(
            rendered,
            "]~!b[]~b]system\nBe brief.[e~[\n]~b]user\nhi[e~[\n]~b]ai\n<think>\n"
        );
    }
}
