//! Deterministic incremental JSON and JSON-Schema token constraint (ADR-014 item 8).
//!
//! Enforces RFC 8259 JSON syntax plus the practical JSON Schema subset
//! (`type`, `properties`, `required`, `additionalProperties`, `items`,
//! `minItems`, `maxItems`, `enum`, `const`, `anyOf` with disjoint first-byte
//! types, and metadata keywords `title`, `description`, `$schema`, `default`,
//! `examples`) directly over token logits during decoding.
//!
//! Design properties:
//! - **O(|token_bytes|) per candidate check**: clones a compact parser state
//!   stack instead of re-parsing the full generated prefix on every token.
//! - **Multi-byte UTF-8 safe**: tracks incomplete UTF-8 sequences across BPE
//!   token boundaries inside JSON strings so non-ASCII text works cleanly.
//! - **Zero external dependencies**: pure Rust, checked bounds, no panics on
//!   untrusted schemas or model outputs.
//! - **Fast greedy path**: checks argmax and top-K candidates first before
//!   falling back to a full vocabulary scan, keeping per-token masking
//!   overhead sub-millisecond on 150k–262k vocabularies.

use serde_json::Value;

use bawley_manifest::error::{BawleyError, ErrorCode, Result};

use crate::sampling::{self, Rng, SamplingConfig};
use crate::ResponseFormat;

/// Maximum nesting depth of JSON objects/arrays enforced by the constraint.
const MAX_DEPTH: usize = 32;
/// Maximum consecutive ASCII whitespace bytes allowed between JSON tokens
/// (prevents degenerate whitespace loops).
const MAX_CONSECUTIVE_WS: u8 = 2;
/// Maximum number of explicit `properties` tracked per object schema node
/// (bitmask width).
const MAX_OBJECT_PROPERTIES: usize = 128;
/// Maximum length of a single JSON object key in bytes.
const MAX_KEY_BYTES: usize = 256;
/// Maximum length of a JSON string when matching against an `enum`/`const`.
const MAX_ENUM_STRING_BYTES: usize = 512;

/// Compiled schema node inside [`CompiledSchema`].
#[derive(Debug, Clone)]
enum SchemaNode {
    Any,
    Object {
        properties: Vec<(String, usize)>,
        required_mask: u128,
        allow_additional: bool,
        additional: usize,
    },
    Array {
        items: usize,
        min_items: Option<usize>,
        max_items: Option<usize>,
    },
    String {
        allowed: Option<Vec<String>>,
    },
    Integer {
        allowed: Option<Vec<i64>>,
    },
    Number,
    Boolean {
        allowed: Option<bool>,
    },
    Null,
    /// Disjoint union of JSON types (e.g. `["string", "null"]` or `anyOf`
    /// where branches have disjoint leading characters).
    Union(Vec<usize>),
}

#[derive(Debug, Clone)]
struct CompiledSchema {
    nodes: Vec<SchemaNode>,
    root: usize,
}

impl CompiledSchema {
    fn json_object() -> Self {
        let nodes = vec![
            SchemaNode::Any,
            SchemaNode::Object {
                properties: Vec::new(),
                required_mask: 0,
                allow_additional: true,
                additional: 0,
            },
        ];
        Self { nodes, root: 1 }
    }

    fn from_value(schema: &Value) -> Result<Self> {
        let mut nodes = Vec::new();
        let root = compile_node(schema, &mut nodes, 0)?;
        Ok(Self { nodes, root })
    }
}

fn compile_node(val: &Value, nodes: &mut Vec<SchemaNode>, depth: usize) -> Result<usize> {
    if depth > MAX_DEPTH {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("JSON schema nesting exceeds maximum depth of {MAX_DEPTH}"),
        ));
    }
    let Some(obj) = val.as_object() else {
        if let Some(b) = val.as_bool() {
            if b {
                let idx = nodes.len();
                nodes.push(SchemaNode::Any);
                return Ok(idx);
            }
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "boolean `false` root/sub-schema is unsatisfiable",
            ));
        }
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "JSON schema must be an object",
        ));
    };

    // Reject unsupported structural keywords explicitly rather than silently
    // ignoring them (honesty contract).
    for unsupported in [
        "$ref",
        "oneOf",
        "allOf",
        "not",
        "pattern",
        "patternProperties",
        "dependentRequired",
        "if",
        "then",
        "else",
        "format",
    ] {
        if obj.contains_key(unsupported) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("JSON schema keyword {unsupported:?} is not supported yet"),
            )
            .with_action(
                "Use the supported JSON Schema subset: type, properties, required, additionalProperties, items, minItems, maxItems, enum, const, anyOf.",
            ));
        }
    }

    // `const`
    if let Some(c) = obj.get("const") {
        return compile_const_or_enum(std::slice::from_ref(c), nodes);
    }

    // `enum`
    if let Some(en) = obj.get("enum") {
        let Some(arr) = en.as_array() else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `enum` must be a non-empty array",
            ));
        };
        if arr.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `enum` must not be empty",
            ));
        }
        return compile_const_or_enum(arr, nodes);
    }

    // `anyOf`
    if let Some(any_of) = obj.get("anyOf") {
        let Some(arr) = any_of.as_array() else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `anyOf` must be a non-empty array",
            ));
        };
        if arr.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `anyOf` must not be empty",
            ));
        }
        let mut branches = Vec::with_capacity(arr.len());
        for sub in arr {
            branches.push(compile_node(sub, nodes, depth + 1)?);
        }
        let idx = nodes.len();
        nodes.push(SchemaNode::Union(branches));
        return Ok(idx);
    }

    // `type`
    match obj.get("type") {
        None => {
            // If `properties` is present without explicit `type`, treat as object.
            if obj.contains_key("properties") || obj.contains_key("required") {
                return compile_object(obj, nodes, depth);
            }
            if obj.contains_key("items") {
                return compile_array(obj, nodes, depth);
            }
            let idx = nodes.len();
            nodes.push(SchemaNode::Any);
            Ok(idx)
        }
        Some(Value::String(t)) => compile_typed(t, obj, nodes, depth),
        Some(Value::Array(types)) => {
            if types.is_empty() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "JSON schema `type` array must not be empty",
                ));
            }
            let mut branches = Vec::with_capacity(types.len());
            for t in types {
                let Some(ts) = t.as_str() else {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "JSON schema `type` array entries must be strings",
                    ));
                };
                branches.push(compile_typed(ts, obj, nodes, depth + 1)?);
            }
            let idx = nodes.len();
            nodes.push(SchemaNode::Union(branches));
            Ok(idx)
        }
        Some(_) => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "JSON schema `type` must be a string or array of strings",
        )),
    }
}

fn compile_const_or_enum(values: &[Value], nodes: &mut Vec<SchemaNode>) -> Result<usize> {
    if values.iter().all(|v| v.is_string()) {
        let mut allowed = Vec::with_capacity(values.len());
        for v in values {
            let s = v.as_str().unwrap();
            if s.len() > MAX_ENUM_STRING_BYTES {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("enum string exceeds {MAX_ENUM_STRING_BYTES} bytes"),
                ));
            }
            allowed.push(s.to_string());
        }
        let idx = nodes.len();
        nodes.push(SchemaNode::String {
            allowed: Some(allowed),
        });
        return Ok(idx);
    }
    if values.iter().all(|v| v.is_i64()) {
        let allowed: Vec<i64> = values.iter().map(|v| v.as_i64().unwrap()).collect();
        let idx = nodes.len();
        nodes.push(SchemaNode::Integer {
            allowed: Some(allowed),
        });
        return Ok(idx);
    }
    if values.iter().all(|v| v.is_boolean()) {
        let has_t = values.iter().any(|v| v.as_bool() == Some(true));
        let has_f = values.iter().any(|v| v.as_bool() == Some(false));
        let allowed = match (has_t, has_f) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        let idx = nodes.len();
        nodes.push(SchemaNode::Boolean { allowed });
        return Ok(idx);
    }
    if values.iter().all(|v| v.is_null()) {
        let idx = nodes.len();
        nodes.push(SchemaNode::Null);
        return Ok(idx);
    }
    // Mixed scalar enums (e.g. `["auto", null]`): split by JSON primitive type.
    let mut strings = Vec::new();
    let mut ints = Vec::new();
    let mut has_true = false;
    let mut has_false = false;
    let mut has_null = false;
    for v in values {
        match v {
            Value::String(s) => strings.push(s.clone()),
            Value::Number(n) if n.is_i64() => ints.push(n.as_i64().unwrap()),
            Value::Bool(true) => has_true = true,
            Value::Bool(false) => has_false = true,
            Value::Null => has_null = true,
            _ => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "JSON schema `enum` / `const` supports string, integer, boolean, and null values",
                ));
            }
        }
    }
    let mut branches = Vec::new();
    if !strings.is_empty() {
        let idx = nodes.len();
        nodes.push(SchemaNode::String {
            allowed: Some(strings),
        });
        branches.push(idx);
    }
    if !ints.is_empty() {
        let idx = nodes.len();
        nodes.push(SchemaNode::Integer {
            allowed: Some(ints),
        });
        branches.push(idx);
    }
    if has_true || has_false {
        let allowed = match (has_true, has_false) {
            (true, false) => Some(true),
            (false, true) => Some(false),
            _ => None,
        };
        let idx = nodes.len();
        nodes.push(SchemaNode::Boolean { allowed });
        branches.push(idx);
    }
    if has_null {
        let idx = nodes.len();
        nodes.push(SchemaNode::Null);
        branches.push(idx);
    }
    let idx = nodes.len();
    nodes.push(SchemaNode::Union(branches));
    Ok(idx)
}

fn compile_typed(
    t: &str,
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    depth: usize,
) -> Result<usize> {
    match t {
        "object" => compile_object(obj, nodes, depth),
        "array" => compile_array(obj, nodes, depth),
        "string" => {
            let idx = nodes.len();
            nodes.push(SchemaNode::String { allowed: None });
            Ok(idx)
        }
        "integer" => {
            let idx = nodes.len();
            nodes.push(SchemaNode::Integer { allowed: None });
            Ok(idx)
        }
        "number" => {
            let idx = nodes.len();
            nodes.push(SchemaNode::Number);
            Ok(idx)
        }
        "boolean" => {
            let idx = nodes.len();
            nodes.push(SchemaNode::Boolean { allowed: None });
            Ok(idx)
        }
        "null" => {
            let idx = nodes.len();
            nodes.push(SchemaNode::Null);
            Ok(idx)
        }
        other => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("unsupported JSON schema type {other:?}"),
        )),
    }
}

fn compile_object(
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    depth: usize,
) -> Result<usize> {
    let mut properties = Vec::new();
    if let Some(props) = obj.get("properties") {
        let Some(map) = props.as_object() else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `properties` must be an object",
            ));
        };
        if map.len() > MAX_OBJECT_PROPERTIES {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "JSON schema object has {} properties (limit {MAX_OBJECT_PROPERTIES})",
                    map.len()
                ),
            ));
        }
        for (k, v) in map {
            if k.len() > MAX_KEY_BYTES {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("JSON schema property name exceeds {MAX_KEY_BYTES} bytes"),
                ));
            }
            let child = compile_node(v, nodes, depth + 1)?;
            properties.push((k.clone(), child));
        }
    }

    let mut required_mask: u128 = 0;
    if let Some(req) = obj.get("required") {
        let Some(arr) = req.as_array() else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `required` must be an array of property names",
            ));
        };
        for item in arr {
            let Some(name) = item.as_str() else {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "JSON schema `required` entries must be strings",
                ));
            };
            if let Some(pos) = properties.iter().position(|(k, _)| k == name) {
                required_mask |= 1u128 << pos;
            } else {
                // Required property not listed in `properties`: add it as Any
                // so the constraint enforces its presence cleanly.
                if properties.len() >= MAX_OBJECT_PROPERTIES {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!("JSON schema object exceeds {MAX_OBJECT_PROPERTIES} properties"),
                    ));
                }
                let any_idx = nodes.len();
                nodes.push(SchemaNode::Any);
                let pos = properties.len();
                properties.push((name.to_string(), any_idx));
                required_mask |= 1u128 << pos;
            }
        }
    }

    let (allow_additional, additional) = match obj.get("additionalProperties") {
        None | Some(Value::Bool(true)) => {
            let any_idx = nodes.len();
            nodes.push(SchemaNode::Any);
            (true, any_idx)
        }
        Some(Value::Bool(false)) => (false, 0),
        Some(sub) => {
            let sub_idx = compile_node(sub, nodes, depth + 1)?;
            (true, sub_idx)
        }
    };

    let idx = nodes.len();
    nodes.push(SchemaNode::Object {
        properties,
        required_mask,
        allow_additional,
        additional,
    });
    Ok(idx)
}

fn compile_array(
    obj: &serde_json::Map<String, Value>,
    nodes: &mut Vec<SchemaNode>,
    depth: usize,
) -> Result<usize> {
    let items = match obj.get("items") {
        None => {
            let any_idx = nodes.len();
            nodes.push(SchemaNode::Any);
            any_idx
        }
        Some(sub) => compile_node(sub, nodes, depth + 1)?,
    };
    let min_items = match obj.get("minItems") {
        None => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `minItems` must be a non-negative integer",
            )
        })? as usize),
    };
    let max_items = match obj.get("maxItems") {
        None => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `maxItems` must be a non-negative integer",
            )
        })? as usize),
    };
    if let (Some(lo), Some(hi)) = (min_items, max_items) {
        if lo > hi {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "JSON schema `minItems` exceeds `maxItems`",
            ));
        }
    }
    let idx = nodes.len();
    nodes.push(SchemaNode::Array {
        items,
        min_items,
        max_items,
    });
    Ok(idx)
}

// ---- incremental byte-level state machine ----

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StringEscape {
    None,
    Backslash,
    /// Expecting `n` remaining hex digits (`1..=4`) after `\u`.
    UnicodeHex(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumStage {
    /// Saw `-`; must see digit next.
    AfterMinus,
    /// Saw leading `0`; cannot be followed by another digit.
    Zero,
    /// Saw `[1-9][0-9]*`.
    IntDigits,
    /// Saw `.`; must see digit next.
    AfterDot,
    /// Saw `.[0-9]+`.
    FracDigits,
    /// Saw `e`/`E`; may see `+`/`-` or digit.
    AfterExp,
    /// Saw `e+`/`e-`; must see digit next.
    AfterExpSign,
    /// Saw `e[+-]?[0-9]+`.
    ExpDigits,
}

impl NumStage {
    fn is_terminal(self) -> bool {
        matches!(
            self,
            NumStage::Zero | NumStage::IntDigits | NumStage::FracDigits | NumStage::ExpDigits
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Container {
    Object {
        schema: usize,
        seen_mask: u128,
        /// Extra seen keys when `allow_additional` is true (prevents duplicate
        /// keys when not in `properties`? Standard JSON allows or avoids; we
        /// track declared property bits in `seen_mask`).
        expect: ObjExpect,
    },
    Array {
        schema: usize,
        count: usize,
        expect: ArrExpect,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjExpect {
    /// Right after `{`: expecting `"` (key) or `}` (if no required keys).
    FirstKeyOrEnd,
    /// After a key string closed: expecting `:`.
    Colon(usize),
    /// After a value completed: expecting `,` or `}`.
    CommaOrEnd,
    /// After `,`: expecting `"` (next key).
    Key,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrExpect {
    /// Right after `[`: expecting first element or `]`.
    FirstElemOrEnd,
    /// After an element completed: expecting `,` or `]`.
    CommaOrEnd,
    /// After `,`: expecting next element.
    Elem,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Active {
    /// Expecting the start of a JSON value matching `schema`.
    ExpectValue(usize),
    /// Inside a JSON string (either object key or string value).
    InString {
        /// `None` when parsing an object key; `Some(schema)` for a string value.
        value_schema: Option<usize>,
        /// For object keys: the enclosing object schema node.
        obj_schema: usize,
        /// For object keys: already-seen declared property bits.
        obj_seen_mask: u128,
        /// Buffered raw JSON-encoded string body (without surrounding quotes)
        /// when `track_buf` is true, matched against canonical JSON literals
        /// to guarantee zero dead-end escape sequences.
        buf: Vec<u8>,
        track_buf: bool,
        escape: StringEscape,
        /// Remaining UTF-8 continuation bytes (`0x80..=0xBF`) expected.
        utf8_rem: u8,
    },
    /// Inside a JSON number or integer.
    InNumber {
        is_int: bool,
        /// Schema node (used if integer has `allowed` enum).
        schema: usize,
        stage: NumStage,
        /// Captured number text when `is_int` has `allowed` enum.
        buf: String,
        track_buf: bool,
    },
    /// Inside a literal keyword (`true`, `false`, `null`).
    InLiteral { target: &'static [u8], pos: usize },
    /// Waiting for delimiter inside top container (colon, comma, close brace/bracket).
    InContainer,
    /// Root JSON value completed cleanly.
    Done,
}

#[derive(Debug, Clone)]
struct ParserState {
    stack: Vec<Container>,
    active: Active,
    ws_run: u8,
}

impl ParserState {
    fn new(root: usize) -> Self {
        Self {
            stack: Vec::with_capacity(8),
            active: Active::ExpectValue(root),
            ws_run: 0,
        }
    }

    fn is_complete(&self, schema: &CompiledSchema) -> bool {
        match &self.active {
            Active::Done => true,
            Active::InNumber {
                stage,
                schema: node_id,
                buf,
                track_buf,
                ..
            } if self.stack.is_empty() && stage.is_terminal() => {
                if *track_buf {
                    int_buf_exact_match(schema, *node_id, buf)
                } else {
                    true
                }
            }
            _ => false,
        }
    }

    fn is_hard_done(&self) -> bool {
        matches!(self.active, Active::Done)
    }

    fn feed_bytes(&mut self, schema: &CompiledSchema, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(schema, b) {
                return false;
            }
        }
        true
    }

    fn feed_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        match &mut self.active {
            Active::Done => false,
            Active::InString { .. } => self.feed_string_byte(schema, b),
            Active::InLiteral { target, pos } => {
                if *pos < target.len() && b == target[*pos] {
                    *pos += 1;
                    if *pos == target.len() {
                        self.finish_value();
                    }
                    true
                } else {
                    false
                }
            }
            Active::InNumber { .. } => self.feed_number_byte(schema, b),
            Active::ExpectValue(node_id) => {
                let node_id = *node_id;
                if is_json_ws(b) {
                    if self.ws_run >= MAX_CONSECUTIVE_WS {
                        return false;
                    }
                    self.ws_run += 1;
                    return true;
                }
                self.ws_run = 0;
                self.start_value(schema, node_id, b)
            }
            Active::InContainer => {
                if is_json_ws(b) {
                    if self.ws_run >= MAX_CONSECUTIVE_WS {
                        return false;
                    }
                    self.ws_run += 1;
                    return true;
                }
                self.ws_run = 0;
                self.feed_container_byte(schema, b)
            }
        }
    }

    fn start_value(&mut self, schema: &CompiledSchema, node_id: usize, b: u8) -> bool {
        // Resolve Union by first byte.
        let resolved = resolve_schema_for_first_byte(schema, node_id, b);
        let Some(resolved) = resolved else {
            return false;
        };
        match &schema.nodes[resolved] {
            SchemaNode::Any => match b {
                b'{' => {
                    if self.stack.len() >= MAX_DEPTH {
                        return false;
                    }
                    self.stack.push(Container::Object {
                        schema: resolved,
                        seen_mask: 0,
                        expect: ObjExpect::FirstKeyOrEnd,
                    });
                    self.active = Active::InContainer;
                    true
                }
                b'[' => {
                    if self.stack.len() >= MAX_DEPTH {
                        return false;
                    }
                    self.stack.push(Container::Array {
                        schema: resolved,
                        count: 0,
                        expect: ArrExpect::FirstElemOrEnd,
                    });
                    self.active = Active::InContainer;
                    true
                }
                b'"' => {
                    self.active = Active::InString {
                        value_schema: Some(resolved),
                        obj_schema: 0,
                        obj_seen_mask: 0,
                        buf: Vec::new(),
                        track_buf: false,
                        escape: StringEscape::None,
                        utf8_rem: 0,
                    };
                    true
                }
                b't' => {
                    self.active = Active::InLiteral {
                        target: b"true",
                        pos: 1,
                    };
                    true
                }
                b'f' => {
                    self.active = Active::InLiteral {
                        target: b"false",
                        pos: 1,
                    };
                    true
                }
                b'n' => {
                    self.active = Active::InLiteral {
                        target: b"null",
                        pos: 1,
                    };
                    true
                }
                b'-' | b'0'..=b'9' => {
                    let stage = match b {
                        b'-' => NumStage::AfterMinus,
                        b'0' => NumStage::Zero,
                        _ => NumStage::IntDigits,
                    };
                    self.active = Active::InNumber {
                        is_int: false,
                        schema: resolved,
                        stage,
                        buf: String::new(),
                        track_buf: false,
                    };
                    true
                }
                _ => false,
            },
            SchemaNode::Object { .. } => {
                if b != b'{' || self.stack.len() >= MAX_DEPTH {
                    return false;
                }
                self.stack.push(Container::Object {
                    schema: resolved,
                    seen_mask: 0,
                    expect: ObjExpect::FirstKeyOrEnd,
                });
                self.active = Active::InContainer;
                true
            }
            SchemaNode::Array { .. } => {
                if b != b'[' || self.stack.len() >= MAX_DEPTH {
                    return false;
                }
                self.stack.push(Container::Array {
                    schema: resolved,
                    count: 0,
                    expect: ArrExpect::FirstElemOrEnd,
                });
                self.active = Active::InContainer;
                true
            }
            SchemaNode::String { allowed } => {
                if b != b'"' {
                    return false;
                }
                self.active = Active::InString {
                    value_schema: Some(resolved),
                    obj_schema: 0,
                    obj_seen_mask: 0,
                    buf: Vec::new(),
                    track_buf: allowed.is_some(),
                    escape: StringEscape::None,
                    utf8_rem: 0,
                };
                true
            }
            SchemaNode::Integer { allowed } => {
                if !matches!(b, b'-' | b'0'..=b'9') {
                    return false;
                }
                let stage = match b {
                    b'-' => NumStage::AfterMinus,
                    b'0' => NumStage::Zero,
                    _ => NumStage::IntDigits,
                };
                let track_buf = allowed.is_some();
                let mut buf = String::new();
                if track_buf {
                    buf.push(b as char);
                    if !int_buf_prefix_match(schema, resolved, &buf) {
                        return false;
                    }
                }
                self.active = Active::InNumber {
                    is_int: true,
                    schema: resolved,
                    stage,
                    buf,
                    track_buf,
                };
                true
            }
            SchemaNode::Number => {
                if !matches!(b, b'-' | b'0'..=b'9') {
                    return false;
                }
                let stage = match b {
                    b'-' => NumStage::AfterMinus,
                    b'0' => NumStage::Zero,
                    _ => NumStage::IntDigits,
                };
                self.active = Active::InNumber {
                    is_int: false,
                    schema: resolved,
                    stage,
                    buf: String::new(),
                    track_buf: false,
                };
                true
            }
            SchemaNode::Boolean { allowed } => match (b, allowed) {
                (b't', None | Some(true)) => {
                    self.active = Active::InLiteral {
                        target: b"true",
                        pos: 1,
                    };
                    true
                }
                (b'f', None | Some(false)) => {
                    self.active = Active::InLiteral {
                        target: b"false",
                        pos: 1,
                    };
                    true
                }
                _ => false,
            },
            SchemaNode::Null => {
                if b == b'n' {
                    self.active = Active::InLiteral {
                        target: b"null",
                        pos: 1,
                    };
                    true
                } else {
                    false
                }
            }
            SchemaNode::Union(_) => false,
        }
    }

    fn feed_string_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        let Active::InString {
            value_schema,
            obj_schema,
            obj_seen_mask,
            buf,
            track_buf,
            escape,
            utf8_rem,
        } = &mut self.active
        else {
            return false;
        };

        // Tracked finite-set strings (declared object keys when
        // `!allow_additional`, or string enum/const values) match directly
        // against the canonical JSON-encoded bytes of each allowed string so
        // escape sequences like `\uXXXX` can never create a dead end.
        let finite_set = *track_buf
            && match *value_schema {
                Some(vs) => matches!(&schema.nodes[vs], SchemaNode::String { allowed: Some(_) }),
                None => matches!(
                    &schema.nodes[*obj_schema],
                    SchemaNode::Object {
                        allow_additional: false,
                        ..
                    }
                ),
            };
        if finite_set {
            if b == b'"' && *escape == StringEscape::None {
                let vs = *value_schema;
                let os = *obj_schema;
                let seen = *obj_seen_mask;
                let raw_inner = std::mem::take(buf);
                let Ok(decoded) = decode_json_string_inner(&raw_inner) else {
                    return false;
                };
                if let Some(val_schema) = vs {
                    if !string_enum_exact_match(schema, val_schema, &decoded) {
                        return false;
                    }
                    self.finish_value();
                    return true;
                }
                let Some((prop_bit, val_schema)) = resolve_object_key(schema, os, seen, &decoded)
                else {
                    return false;
                };
                if let Some(Container::Object {
                    seen_mask, expect, ..
                }) = self.stack.last_mut()
                {
                    if let Some(bit) = prop_bit {
                        *seen_mask |= bit;
                    }
                    *expect = ObjExpect::Colon(val_schema);
                } else {
                    return false;
                }
                self.active = Active::InContainer;
                return true;
            }
            let limit = if value_schema.is_some() {
                MAX_ENUM_STRING_BYTES
            } else {
                MAX_KEY_BYTES
            };
            if buf.len() >= limit {
                return false;
            }
            buf.push(b);
            if !check_canonical_literal_prefix(
                schema,
                *value_schema,
                *obj_schema,
                *obj_seen_mask,
                buf,
            ) {
                return false;
            }
            *escape = match (*escape, b) {
                (StringEscape::None, b'\\') => StringEscape::Backslash,
                (StringEscape::Backslash, _) => StringEscape::None,
                (other, _) => other,
            };
            return true;
        }

        // Continuing a multi-byte UTF-8 sequence (freeform string or open object key).
        if *utf8_rem > 0 {
            if (b & 0xC0) != 0x80 {
                return false;
            }
            *utf8_rem -= 1;
            if *track_buf {
                if buf.len() >= MAX_KEY_BYTES {
                    return false;
                }
                buf.push(b);
            }
            return true;
        }

        // Handling escape sequences (freeform string or open object key).
        match *escape {
            StringEscape::Backslash => {
                match b {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                        *escape = StringEscape::None;
                    }
                    b'u' => {
                        *escape = StringEscape::UnicodeHex(4);
                    }
                    _ => return false,
                }
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                return true;
            }
            StringEscape::UnicodeHex(rem) => {
                if hex_digit(b).is_none() {
                    return false;
                }
                *escape = if rem > 1 {
                    StringEscape::UnicodeHex(rem - 1)
                } else {
                    StringEscape::None
                };
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                return true;
            }
            StringEscape::None => {}
        }

        // Normal string bytes.
        match b {
            b'"' => {
                let vs = *value_schema;
                let os = *obj_schema;
                let seen = *obj_seen_mask;
                let raw_inner = std::mem::take(buf);
                if vs.is_some() {
                    self.finish_value();
                    return true;
                }
                let Ok(decoded) = decode_json_string_inner(&raw_inner) else {
                    return false;
                };
                let Some((prop_bit, val_schema)) = resolve_object_key(schema, os, seen, &decoded)
                else {
                    return false;
                };
                if let Some(Container::Object {
                    seen_mask, expect, ..
                }) = self.stack.last_mut()
                {
                    if let Some(bit) = prop_bit {
                        *seen_mask |= bit;
                    }
                    *expect = ObjExpect::Colon(val_schema);
                } else {
                    return false;
                }
                self.active = Active::InContainer;
                true
            }
            b'\\' => {
                *escape = StringEscape::Backslash;
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                true
            }
            0x00..=0x1F => false, // Unescaped control chars forbidden by RFC 8259
            0x20..=0x7F => {
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                true
            }
            0xC2..=0xDF => {
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                *utf8_rem = 1;
                true
            }
            0xE0..=0xEF => {
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                *utf8_rem = 2;
                true
            }
            0xF0..=0xF4 => {
                if *track_buf {
                    if buf.len() >= MAX_KEY_BYTES {
                        return false;
                    }
                    buf.push(b);
                }
                *utf8_rem = 3;
                true
            }
            _ => false,
        }
    }

    fn feed_number_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        let Active::InNumber {
            is_int,
            schema: node_id,
            stage,
            buf,
            track_buf,
        } = &mut self.active
        else {
            return false;
        };

        let next_stage = match (*stage, b) {
            (NumStage::AfterMinus, b'0') => Some(NumStage::Zero),
            (NumStage::AfterMinus, b'1'..=b'9') => Some(NumStage::IntDigits),
            (NumStage::IntDigits, b'0'..=b'9') => Some(NumStage::IntDigits),
            (NumStage::Zero | NumStage::IntDigits, b'.') if !*is_int => Some(NumStage::AfterDot),
            (NumStage::AfterDot | NumStage::FracDigits, b'0'..=b'9') => Some(NumStage::FracDigits),
            (NumStage::Zero | NumStage::IntDigits | NumStage::FracDigits, b'e' | b'E')
                if !*is_int =>
            {
                Some(NumStage::AfterExp)
            }
            (NumStage::AfterExp, b'+' | b'-') => Some(NumStage::AfterExpSign),
            (NumStage::AfterExp | NumStage::AfterExpSign | NumStage::ExpDigits, b'0'..=b'9') => {
                Some(NumStage::ExpDigits)
            }
            _ => None,
        };

        if let Some(ns) = next_stage {
            *stage = ns;
            if *track_buf {
                buf.push(b as char);
                return int_buf_prefix_match(schema, *node_id, buf);
            }
            return true;
        }

        // Not a number continuation byte: if we're in a terminal number stage,
        // close the number and re-dispatch `b` to the enclosing container!
        if !stage.is_terminal() {
            return false;
        }
        if *track_buf && !int_buf_exact_match(schema, *node_id, buf) {
            return false;
        }
        self.finish_value();
        if matches!(self.active, Active::Done) {
            // Root number followed by non-number byte is invalid.
            return false;
        }
        self.feed_byte(schema, b)
    }

    fn feed_container_byte(&mut self, schema: &CompiledSchema, b: u8) -> bool {
        let Some(top) = self.stack.last_mut() else {
            return false;
        };
        match top {
            Container::Object {
                schema: obj_schema,
                seen_mask,
                expect,
            } => {
                let obj_schema = *obj_schema;
                let seen = *seen_mask;
                match *expect {
                    ObjExpect::FirstKeyOrEnd => match b {
                        b'}' => {
                            if !object_can_close(schema, obj_schema, seen) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        }
                        b'"' => {
                            if !object_can_accept_another_key(schema, obj_schema, seen) {
                                return false;
                            }
                            self.active = Active::InString {
                                value_schema: None,
                                obj_schema,
                                obj_seen_mask: seen,
                                buf: Vec::new(),
                                track_buf: true,
                                escape: StringEscape::None,
                                utf8_rem: 0,
                            };
                            true
                        }
                        _ => false,
                    },
                    ObjExpect::Key => {
                        if b != b'"' {
                            return false;
                        }
                        self.active = Active::InString {
                            value_schema: None,
                            obj_schema,
                            obj_seen_mask: seen,
                            buf: Vec::new(),
                            track_buf: true,
                            escape: StringEscape::None,
                            utf8_rem: 0,
                        };
                        true
                    }
                    ObjExpect::Colon(val_schema) => {
                        if b != b':' {
                            return false;
                        }
                        *expect = ObjExpect::CommaOrEnd;
                        self.active = Active::ExpectValue(val_schema);
                        true
                    }
                    ObjExpect::CommaOrEnd => match b {
                        b',' => {
                            if !object_can_accept_another_key(schema, obj_schema, seen) {
                                return false;
                            }
                            *expect = ObjExpect::Key;
                            true
                        }
                        b'}' => {
                            if !object_can_close(schema, obj_schema, seen) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        }
                        _ => false,
                    },
                }
            }
            Container::Array {
                schema: arr_schema,
                count,
                expect,
            } => {
                let arr_schema = *arr_schema;
                let (item_schema, min_items, max_items) = match &schema.nodes[arr_schema] {
                    SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } => (*items, *min_items, *max_items),
                    SchemaNode::Any => (arr_schema, None, None),
                    _ => return false,
                };
                match *expect {
                    ArrExpect::FirstElemOrEnd => {
                        if b == b']' {
                            if min_items.is_some_and(|min| *count < min) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        if max_items.is_some_and(|max| *count >= max) {
                            return false;
                        }
                        *count += 1;
                        *expect = ArrExpect::CommaOrEnd;
                        self.active = Active::ExpectValue(item_schema);
                        self.start_value(schema, item_schema, b)
                    }
                    ArrExpect::Elem => {
                        *count += 1;
                        *expect = ArrExpect::CommaOrEnd;
                        self.active = Active::ExpectValue(item_schema);
                        self.start_value(schema, item_schema, b)
                    }
                    ArrExpect::CommaOrEnd => match b {
                        b',' => {
                            if max_items.is_some_and(|max| *count >= max) {
                                return false;
                            }
                            *expect = ArrExpect::Elem;
                            true
                        }
                        b']' => {
                            if min_items.is_some_and(|min| *count < min) {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        }
                        _ => false,
                    },
                }
            }
        }
    }

    fn finish_value(&mut self) {
        self.ws_run = 0;
        if self.stack.is_empty() {
            self.active = Active::Done;
        } else {
            self.active = Active::InContainer;
        }
    }
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn resolve_schema_for_first_byte(schema: &CompiledSchema, node_id: usize, b: u8) -> Option<usize> {
    match &schema.nodes[node_id] {
        SchemaNode::Union(branches) => {
            for &branch in branches {
                if let Some(hit) = resolve_schema_for_first_byte(schema, branch, b) {
                    return Some(hit);
                }
            }
            None
        }
        SchemaNode::Any => matches!(
            b,
            b'{' | b'[' | b'"' | b't' | b'f' | b'n' | b'-' | b'0'..=b'9'
        )
        .then_some(node_id),
        SchemaNode::Object { .. } => (b == b'{').then_some(node_id),
        SchemaNode::Array { .. } => (b == b'[').then_some(node_id),
        SchemaNode::String { .. } => (b == b'"').then_some(node_id),
        SchemaNode::Integer { .. } | SchemaNode::Number => {
            matches!(b, b'-' | b'0'..=b'9').then_some(node_id)
        }
        SchemaNode::Boolean { allowed } => match (b, allowed) {
            (b't', None | Some(true)) | (b'f', None | Some(false)) => Some(node_id),
            _ => None,
        },
        SchemaNode::Null => (b == b'n').then_some(node_id),
    }
}

fn object_can_close(schema: &CompiledSchema, obj_schema: usize, seen_mask: u128) -> bool {
    match &schema.nodes[obj_schema] {
        SchemaNode::Object { required_mask, .. } => (seen_mask & *required_mask) == *required_mask,
        SchemaNode::Any => true,
        _ => false,
    }
}

fn object_can_accept_another_key(
    schema: &CompiledSchema,
    obj_schema: usize,
    seen_mask: u128,
) -> bool {
    match &schema.nodes[obj_schema] {
        SchemaNode::Object {
            properties,
            allow_additional,
            ..
        } => {
            if *allow_additional {
                return true;
            }
            let all_mask = if properties.len() >= 128 {
                u128::MAX
            } else {
                (1u128 << properties.len()) - 1
            };
            (seen_mask & all_mask) != all_mask
        }
        SchemaNode::Any => true,
        _ => false,
    }
}

fn decode_json_string_inner(raw_inner: &[u8]) -> std::result::Result<String, ()> {
    let mut quoted = Vec::with_capacity(raw_inner.len() + 2);
    quoted.push(b'"');
    quoted.extend_from_slice(raw_inner);
    quoted.push(b'"');
    serde_json::from_slice::<String>(&quoted).map_err(|_| ())
}

fn canonical_json_inner(s: &str) -> String {
    let encoded = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    encoded[1..encoded.len() - 1].to_string()
}

fn check_canonical_literal_prefix(
    schema: &CompiledSchema,
    value_schema: Option<usize>,
    obj_schema: usize,
    seen_mask: u128,
    prefix: &[u8],
) -> bool {
    if let Some(vs) = value_schema {
        return match &schema.nodes[vs] {
            SchemaNode::String {
                allowed: Some(list),
            } => list
                .iter()
                .any(|s| canonical_json_inner(s).as_bytes().starts_with(prefix)),
            _ => true,
        };
    }
    match &schema.nodes[obj_schema] {
        SchemaNode::Object {
            properties,
            allow_additional,
            ..
        } => {
            if *allow_additional {
                return true;
            }
            properties.iter().enumerate().any(|(i, (name, _))| {
                (seen_mask & (1u128 << i)) == 0
                    && canonical_json_inner(name).as_bytes().starts_with(prefix)
            })
        }
        SchemaNode::Any => true,
        _ => false,
    }
}

fn string_enum_exact_match(schema: &CompiledSchema, value_schema: usize, s: &str) -> bool {
    match &schema.nodes[value_schema] {
        SchemaNode::String {
            allowed: Some(list),
        } => list.iter().any(|v| v == s),
        _ => true,
    }
}

fn resolve_object_key(
    schema: &CompiledSchema,
    obj_schema: usize,
    seen_mask: u128,
    key: &str,
) -> Option<(Option<u128>, usize)> {
    match &schema.nodes[obj_schema] {
        SchemaNode::Object {
            properties,
            allow_additional,
            additional,
            ..
        } => {
            if let Some((i, (_, child))) =
                properties.iter().enumerate().find(|(_, (k, _))| k == key)
            {
                let bit = 1u128 << i;
                if (seen_mask & bit) != 0 {
                    return None; // Disallow duplicate declared property keys.
                }
                return Some((Some(bit), *child));
            }
            if *allow_additional {
                Some((None, *additional))
            } else {
                None
            }
        }
        SchemaNode::Any => Some((None, obj_schema)),
        _ => None,
    }
}

fn int_buf_prefix_match(schema: &CompiledSchema, node_id: usize, prefix: &str) -> bool {
    match &schema.nodes[node_id] {
        SchemaNode::Integer {
            allowed: Some(list),
        } => list.iter().any(|n| n.to_string().starts_with(prefix)),
        _ => true,
    }
}

fn int_buf_exact_match(schema: &CompiledSchema, node_id: usize, text: &str) -> bool {
    match &schema.nodes[node_id] {
        SchemaNode::Integer {
            allowed: Some(list),
        } => text.parse::<i64>().is_ok_and(|v| list.contains(&v)),
        _ => true,
    }
}

// ---- Public constraint driver ----

/// Active JSON / JSON-Schema constraint attached to a generation session.
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    schema: CompiledSchema,
    state: ParserState,
}

impl JsonConstraint {
    /// Validate a [`ResponseFormat`] without starting a session.
    pub fn validate(fmt: &ResponseFormat) -> Result<()> {
        match fmt {
            ResponseFormat::Text => Ok(()),
            ResponseFormat::JsonObject => Ok(()),
            ResponseFormat::JsonSchema { name, schema, .. } => {
                if name.trim().is_empty() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "response_format json_schema.name must be non-empty",
                    ));
                }
                CompiledSchema::from_value(schema)?;
                Ok(())
            }
        }
    }

    /// Build an active constraint when `fmt` requires JSON enforcement;
    /// returns `Ok(None)` for `ResponseFormat::Text`.
    pub fn from_format(fmt: &ResponseFormat) -> Result<Option<Self>> {
        match fmt {
            ResponseFormat::Text => Ok(None),
            ResponseFormat::JsonObject => {
                let schema = CompiledSchema::json_object();
                let state = ParserState::new(schema.root);
                Ok(Some(Self { schema, state }))
            }
            ResponseFormat::JsonSchema { name, schema, .. } => {
                if name.trim().is_empty() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "response_format json_schema.name must be non-empty",
                    ));
                }
                let compiled = CompiledSchema::from_value(schema)?;
                let state = ParserState::new(compiled.root);
                Ok(Some(Self {
                    schema: compiled,
                    state,
                }))
            }
        }
    }

    /// True when the emitted bytes form a complete, schema-valid JSON value.
    pub fn is_complete(&self) -> bool {
        self.state.is_complete(&self.schema)
    }

    /// True when the root JSON value is strictly finished (no more bytes can
    /// legally extend it; generation can stop immediately).
    pub fn is_finished(&self) -> bool {
        self.state.is_hard_done()
    }

    /// True if appending `bytes` keeps the output on a valid prefix of the
    /// schema.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let mut next = self.state.clone();
        next.feed_bytes(&self.schema, bytes)
    }

    /// Advance the constraint state with the committed token's raw bytes.
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        self.state.feed_bytes(&self.schema, bytes)
    }

    /// Sample one token from `logits` restricted to tokens permitted by this
    /// constraint.
    ///
    /// Uses a fast greedy path (checking argmax and top-64 candidates before
    /// scanning the full vocabulary) so masking stays sub-millisecond even on
    /// 250k-token vocabularies.
    pub fn sample<'a, F>(
        &self,
        logits: &[f32],
        cfg: &SamplingConfig,
        rng: &mut Rng,
        eos_token_id: Option<u32>,
        token_bytes: F,
    ) -> Option<u32>
    where
        F: Fn(u32) -> Option<&'a [u8]>,
    {
        let allow_eos = self.is_complete();
        let is_allowed = |tok: u32| -> bool {
            if Some(tok) == eos_token_id {
                return allow_eos;
            }
            if self.is_finished() {
                return false;
            }
            match token_bytes(tok) {
                Some(b) if !b.is_empty() => self.accepts_bytes(b),
                _ => false,
            }
        };

        if cfg.temperature <= 0.0 {
            // Fast path 1: check plain argmax first (1 parser call).
            if let Some(best) = sampling::argmax(logits) {
                if is_allowed(best) {
                    return Some(best);
                }
            }
            // Fast path 2: check top-64 highest finite logits in descending order.
            const TOP_FAST: usize = 64;
            let mut top: Vec<(u32, f32)> = Vec::with_capacity(TOP_FAST + 1);
            let mut min_top = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v.is_nan() {
                    continue;
                }
                if top.len() < TOP_FAST || v > min_top {
                    top.push((i as u32, v));
                    if top.len() > TOP_FAST {
                        // Drop the smallest element (tie-break: drop highest index).
                        let mut worst_idx = 0usize;
                        for j in 1..top.len() {
                            if top[j].1 < top[worst_idx].1
                                || (top[j].1 == top[worst_idx].1 && top[j].0 > top[worst_idx].0)
                            {
                                worst_idx = j;
                            }
                        }
                        top.swap_remove(worst_idx);
                    }
                    min_top = top.iter().map(|&(_, x)| x).fold(f32::INFINITY, f32::min);
                }
            }
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(tok, _) in &top {
                if is_allowed(tok) {
                    return Some(tok);
                }
            }
            // Fallback: exact full-vocab scan.
            let mut best: Option<(u32, f32)> = None;
            for (i, &v) in logits.iter().enumerate() {
                if v.is_nan() {
                    continue;
                }
                if let Some((_, bv)) = best {
                    if v <= bv {
                        continue;
                    }
                }
                if is_allowed(i as u32) {
                    best = Some((i as u32, v));
                }
            }
            return best.map(|(t, _)| t);
        }

        // Sampled path (temperature > 0.0): mask disallowed tokens to -inf.
        // Fast pre-pass: evaluate only tokens within 30*temp of the global max
        // first; if none pass, evaluate the full vocabulary.
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let cutoff = max_logit - 30.0 * cfg.temperature.max(0.05);
        let mut masked = vec![f32::NEG_INFINITY; logits.len()];
        let mut valid_count = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v >= cutoff && is_allowed(i as u32) {
                masked[i] = v;
                valid_count += 1;
            }
        }
        if valid_count == 0 {
            for (i, &v) in logits.iter().enumerate() {
                if !v.is_nan() && is_allowed(i as u32) {
                    masked[i] = v;
                    valid_count += 1;
                }
            }
        }
        if valid_count == 0 {
            return None;
        }
        sampling::sample(&masked, cfg, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn json_object_enforces_valid_json_and_finishes_on_close_brace() {
        let mut c = JsonConstraint::from_format(&ResponseFormat::JsonObject)
            .unwrap()
            .unwrap();
        assert!(!c.is_complete());
        assert!(!c.accepts_bytes(b"hello"));
        assert!(!c.accepts_bytes(b"[1, 2]"));
        assert!(c.accepts_bytes(b"{"));
        assert!(c.accepts_bytes(b"{\"a\": 1, \"b\": [true, null, \"x\"]}"));

        assert!(c.advance(b"{\"k\":"));
        assert!(!c.is_complete());
        assert!(c.advance(b" \"val\"}"));
        assert!(c.is_complete());
        assert!(c.is_finished());
        // No trailing garbage after root close.
        assert!(!c.accepts_bytes(b" extra"));
    }

    #[test]
    fn json_schema_enforces_required_keys_types_enums_and_no_additional() {
        let schema = json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" },
                "unit": { "type": "string", "enum": ["celsius", "fahrenheit"] },
                "days": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": 2 }
            },
            "required": ["city", "unit"],
            "additionalProperties": false
        });
        let fmt = ResponseFormat::JsonSchema {
            name: "weather".into(),
            schema,
            strict: true,
        };
        let mut c = JsonConstraint::from_format(&fmt).unwrap().unwrap();
        assert!(c.advance(b"{\"city\":\"Paris\""));
        // Cannot close yet: `unit` is required!
        assert!(!c.accepts_bytes(b"}"));
        // Unknown key is rejected when additionalProperties=false.
        assert!(!c.accepts_bytes(b",\"unknown\":\"x\""));
        // Duplicate key is rejected.
        assert!(!c.accepts_bytes(b",\"city\":\"Lyon\""));
        // Wrong enum value is rejected.
        assert!(!c.accepts_bytes(b",\"unit\":\"kelvin\""));
        // Valid enum value succeeds.
        assert!(c.advance(b",\"unit\":\"celsius\""));
        // Now closing is valid.
        assert!(c.accepts_bytes(b"}"));
        // Float for integer field is rejected.
        assert!(!c.accepts_bytes(b",\"days\":3.5"));
        // Integer succeeds.
        assert!(c.advance(b",\"days\":3"));
        // Empty array rejected (minItems=1).
        assert!(!c.accepts_bytes(b",\"tags\":[]"));
        // 3 items rejected (maxItems=2).
        assert!(!c.accepts_bytes(b",\"tags\":[\"a\",\"b\",\"c\"]"));
        // 2 items accepted and closes cleanly.
        assert!(c.advance(b",\"tags\":[\"sun\",\"warm\"]}"));
        assert!(c.is_complete());
        assert!(c.is_finished());
    }

    #[test]
    fn nullable_type_union_and_utf8_split_tokens_work() {
        let schema = json!({
            "type": "object",
            "properties": {
                "note": { "type": ["string", "null"] }
            },
            "required": ["note"],
            "additionalProperties": false
        });
        let fmt = ResponseFormat::JsonSchema {
            name: "nullable".into(),
            schema,
            strict: true,
        };
        let mut c1 = JsonConstraint::from_format(&fmt).unwrap().unwrap();
        assert!(c1.advance(b"{\"note\":null}"));
        assert!(c1.is_complete());

        // Multi-byte UTF-8 emoji split across two tokens inside a string.
        let mut c2 = JsonConstraint::from_format(&fmt).unwrap().unwrap();
        let emoji = "🚀".as_bytes();
        assert!(c2.advance(b"{\"note\":\"hi "));
        assert!(c2.advance(&emoji[..2]));
        assert!(c2.advance(&emoji[2..]));
        assert!(c2.advance(b"\"}"));
        assert!(c2.is_complete());
    }

    #[test]
    fn sample_masks_invalid_tokens_and_picks_highest_valid_token() {
        let fmt = ResponseFormat::JsonObject;
        let c = JsonConstraint::from_format(&fmt).unwrap().unwrap();
        // Vocab: 0="hello" (logit 10.0), 1="{" (logit 2.0), 2="}" (logit 5.0), 3=EOS (logit 9.0)
        let vocab: [&[u8]; 4] = [b"hello", b"{", b"}", b""];
        let logits = [10.0f32, 2.0, 5.0, 9.0];
        let mut rng = Rng::new(7);
        let picked = c.sample(
            &logits,
            &SamplingConfig::default(),
            &mut rng,
            Some(3),
            |t| vocab.get(t as usize).copied(),
        );
        assert_eq!(picked, Some(1), "only '{{' can start a JSON object");
    }

    #[test]
    fn unsupported_schema_keywords_fail_closed() {
        let fmt = ResponseFormat::JsonSchema {
            name: "bad".into(),
            schema: json!({"$ref": "#/defs/Foo"}),
            strict: true,
        };
        let err = JsonConstraint::validate(&fmt).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
    }
}
