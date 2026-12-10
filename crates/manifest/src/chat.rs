//! Canonical chat templates for supported architectures.
//!
//! Bawley renders chat prompts with a *restricted* renderer: only these
//! exact, pinned template revisions are recognized (byte-for-byte), and any
//! other declared template is refused rather than approximated. The constant
//! below was extracted from the unchanged Qwen3-0.6B GGUF artifact used by
//! the numerical baseline (Gate A) and independently verified against the
//! pinned llama.cpp reference (`llama-server --jinja` applying the model's
//! own template).
//!
//! Template fingerprint (SHA-256 of the exact bytes):
//! `57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361`

/// Special-token spellings the Qwen3 ChatML template emits; tokenization
/// must map these to their real vocabulary ids, never BPE-encode them.
pub const QWEN3_IM_START: &str = "<|im_start|>";
pub const QWEN3_IM_END: &str = "<|im_end|>";

/// The exact `tokenizer.chat_template` carried by the pinned Qwen3-0.6B
/// artifact (4100 bytes). Recognition is byte-exact: the renderer in the
/// supervisor implements this template's semantics for the supported
/// message subset (system/user/assistant, no tools), and refuses anything
/// that does not match this revision.
pub const QWEN3_CHAT_TEMPLATE: &str = r##"{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {{- messages[0].content + '\n\n' }}
    {%- endif %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for index in range(ns.last_query_index, -1, -1) %}
    {%- set message = messages[index] %}
    {%- if ns.multi_step_tool and message.role == "user" and not('<tool_response>' in message.content and '</tool_response>' in message.content) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set content = message.content %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is defined and message.reasoning_content is not none %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in message.content %}
                {%- set content = message.content.split('</think>')[-1].lstrip('\n') %}
                {%- set reasoning_content = message.content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if loop.index0 > ns.last_query_index %}
            {%- if loop.last or (not loop.last and reasoning_content) %}
                {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
            {%- else %}
                {{- '<|im_start|>' + message.role + '\n' + content }}
            {%- endif %}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {%- if tool_call.arguments is string %}
                    {{- tool_call.arguments }}
                {%- else %}
                    {{- tool_call.arguments | tojson }}
                {%- endif %}
                {{- '}\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}"##;

/// Special-token spellings of the Qwen3.5 template's thinking block.
pub const QWEN35_THINK_START: &str = "<think>";
pub const QWEN35_THINK_END: &str = "</think>";

/// The exact `tokenizer.chat_template` of the pinned Qwen3.5-0.8B artifact
/// (7755 bytes, SHA-256
/// `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80`).
pub const QWEN35_CHAT_TEMPLATE_0_8B: &str = include_str!("templates/qwen35-0.8b.jinja");

/// The exact `tokenizer.chat_template` of the pinned Qwen3.5-2B artifact
/// (7816 bytes, SHA-256
/// `7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67`). It
/// differs from the 0.8B revision only inside the tool-call branch, which
/// is outside the supported request subset, so both share one renderer.
pub const QWEN35_CHAT_TEMPLATE_2B: &str = include_str!("templates/qwen35-2b.jinja");

/// Special-token spellings the Gemma 3 turns template emits; tokenization
/// must map these to their real vocabulary ids, never SentencePiece-split
/// them. The template emits the BOS spelling itself (`{{ bos_token }}`), so
/// chat encoding never adds a second one (the reference encoder's
/// add-special path is off for chat in `RequestSpec::chat`).
pub const GEMMA3_BOS: &str = "<bos>";
pub const GEMMA3_START_OF_TURN: &str = "<start_of_turn>";
pub const GEMMA3_END_OF_TURN: &str = "<end_of_turn>";

/// The exact `tokenizer.chat_template` carried by both pinned Gemma 3 1B
/// artifacts (Q8_0 and Q4_0 carry byte-identical templates, 1532 bytes,
/// SHA-256
/// `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`).
/// Recognition is byte-exact: the renderer in the supervisor implements
/// this template's semantics for the supported message subset (string
/// content; system consumed as a prefix on the first user turn; strict
/// user/assistant alternation with the template's own refusal; no images),
/// and refuses anything that does not match this revision.
pub const GEMMA3_CHAT_TEMPLATE: &str = include_str!("templates/gemma3.jinja");

/// Special-token spellings emitted by the Llama 3.2 Instruct chat template.
/// Tokenization maps these directly to their vocabulary ids (`128000`,
/// `128006`, `128007`, `128009`); `add_special` stays false for chat so BOS
/// is never duplicated.
pub const LLAMA32_BOS: &str = "<|begin_of_text|>";
pub const LLAMA32_START_HEADER: &str = "<|start_header_id|>";
pub const LLAMA32_END_HEADER: &str = "<|end_header_id|>";
pub const LLAMA32_EOT: &str = "<|eot_id|>";

/// The exact `tokenizer.chat_template` carried by the pinned
/// `Llama-3.2-1B-Instruct-Q4_K_M` artifact (3827 bytes, SHA-256
/// `5816fce10444e03c2e9ee1ef8a4a1ea61ae7e69e438613f3b17b69d0426223a4`).
pub const LLAMA32_CHAT_TEMPLATE: &str = include_str!("templates/llama32-instruct.jinja");
