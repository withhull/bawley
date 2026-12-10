//! Native GGUF tokenizers for Bawley:
//! - Byte-level BPE (`tokenizer.ggml.model = "gpt2"`): verified exact for
//!   `gpt2`, `gpt-2`, `qwen2`, and `qwen35` pre-tokenizers (byte→unicode
//!   alphabet, merge-rank BPE, byte-coverage fallback).
//! - SentencePiece BPE (`tokenizer.ggml.model = "llama"`): verified exact for
//!   Gemma 3 (`▁` space escaping, max-score BPE merges with leftmost
//!   tie-breaking, `<0xHH>` byte fallback).
//!
//! Honest scope (claims ledger): every verified pre-tokenizer and SentencePiece
//! encoder is regression-tested token-for-token against pinned `llama.cpp`.
//! When an artifact declares an unverified pre-tokenizer (e.g. `llama-bpe`
//! before qualification), `encode_is_exact()` returns `false` and callers refuse
//! to approximate it unless `BAWLEY_LLAMA_LIB` is configured.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use bawley_manifest::bytes_alphabet::bytes_to_unicode;
use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::gguf::{GgufInspection, GgufValue};

/// GGUF `tokenizer.ggml.token_type` values (llama.cpp convention).
pub const TOKEN_TYPE_NORMAL: u8 = 1;
pub const TOKEN_TYPE_UNKNOWN: u8 = 2;
pub const TOKEN_TYPE_CONTROL: u8 = 3;
pub const TOKEN_TYPE_USER_DEFINED: u8 = 4;
pub const TOKEN_TYPE_UNUSED: u8 = 5;
pub const TOKEN_TYPE_BYTE: u8 = 6;

const MAX_VOCAB: usize = 1_048_576;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
    pub unk: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModel {
    /// Byte-level BPE (`tokenizer.ggml.model = "gpt2"`): GPT-2, Qwen3 (`qwen2`),
    /// Qwen3.5/3.6 (`qwen35`), Qwen4 (`qwen4`), DeepSeek-R1 (`deepseek-r1-qwen`),
    /// GLM-4/5 (`glm4`, `glm5`), GPT-OSS / MiniMax-M2 (`gpt-4o`, `minimax-m2`).
    Gpt2,
    /// SentencePiece BPE (`tokenizer.ggml.model = "llama"`): Gemma 3, Llama 2.
    SentencePiece,
    /// Gemma 4 BPE (`tokenizer.ggml.model = "gemma4"`): raw UTF-8 BPE with
    /// `▁` space escaping, newline-only pre-splitting, merge ranks, and
    /// `<0xHH>` byte fallback (`llama.cpp` `LLAMA_VOCAB_PRE_TYPE_GEMMA4`).
    Gemma4Bpe,
    /// WordPiece (`tokenizer.ggml.model = "bert"`): BERT, BGE, E5, MiniLM,
    /// Nomic-BERT embedding encoders (greedy longest-prefix with `##`
    /// continuation subwords and `[CLS]`/`[SEP]`/`[UNK]` special tokens).
    WordPiece,
}

impl TokenizerModel {
    pub fn as_str(self) -> &'static str {
        match self {
            TokenizerModel::Gpt2 => "gpt2",
            TokenizerModel::SentencePiece => "llama",
            TokenizerModel::Gemma4Bpe => "gemma4",
            TokenizerModel::WordPiece => "bert",
        }
    }
}

#[derive(Debug)]
pub struct Tokenizer {
    pub model: TokenizerModel,
    tokens: Vec<String>,
    token_types: Vec<u8>,
    /// Token string -> vocabulary id (built once for fast exact encoding).
    piece_ids: HashMap<String, u32>,
    /// (left, right) -> rank; lower rank merges first (`Gpt2`).
    merges: HashMap<(String, String), u32>,
    /// Per-token SentencePiece scores (`SentencePiece`).
    scores: Vec<f32>,
    /// SentencePiece `<0xHH>` byte-fallback token ids (`SentencePiece`).
    byte_tokens: [Option<u32>; 256],
    /// Whether SentencePiece/Gemma4 prepends `▁` to plain input (`tokenizer.ggml.add_space_prefix`).
    add_space_prefix: bool,
    /// Whether exact whole-segment vocabulary hits bypass BPE merges
    /// (`llama3`, `glm4`, `glm5`, `qwen4`, `inkling2` per `llama-vocab.cpp`).
    ignore_merges: bool,
    /// Declared `tokenizer.ggml.add_bos_token` (defaults to `true` when absent
    /// so fixtures without the key preserve existing behavior; Qwen3/Qwen3.5
    /// declare `false`, Gemma 3 declares `true`).
    add_bos_default: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub special: SpecialTokens,
    /// `tokenizer.ggml.pre` as declared ("gpt2" when absent).
    pub pretokenizer: String,
    /// True when all 256 byte pieces exist (encoding can never fail).
    pub byte_coverage: bool,
    /// Control/user-defined token spellings (e.g. `<|im_start|>`), sorted
    /// longest-first for longest-match scanning. Encoding recognizes these
    /// exactly as llama.cpp does with `parse_special`: a special spelling in
    /// the input maps to its vocabulary id and is never BPE-split, so both
    /// engines select the identical token ids for identical text.
    specials: Vec<(String, u32)>,
}

impl Tokenizer {
    /// Build from a GGUF inspection. Supports byte-level BPE (`model = "gpt2"`,
    /// pre-tokenizers `gpt2`, `qwen2`, `qwen35`) and SentencePiece BPE
    /// (`model = "llama"`, e.g. Gemma 3); anything else is a typed refusal.
    pub fn from_gguf(inspection: &GgufInspection) -> Result<Self> {
        Self::from_gguf_with(inspection, true)
    }

    /// `with_merges: false` validates the vocabulary tables exactly as encoding
    /// would but skips building merge/lookup maps (decode-only consumers never
    /// use them; on a 250k-merge vocabulary they are the largest allocation).
    fn from_gguf_with(inspection: &GgufInspection, with_merges: bool) -> Result<Self> {
        let model_str = inspection
            .get_str("tokenizer.ggml.model")
            .unwrap_or("")
            .to_string();
        let model = match model_str.as_str() {
            "gpt2" => TokenizerModel::Gpt2,
            "llama" => TokenizerModel::SentencePiece,
            "gemma4" => TokenizerModel::Gemma4Bpe,
            "bert" => TokenizerModel::WordPiece,
            _ => {
                return Err(BawleyError::new(
                    ErrorCode::UnsupportedArchitecture,
                    format!(
                        "tokenizer model {model_str:?} is not supported in this build (\"gpt2\" byte-level BPE, \"llama\" SentencePiece BPE, \"gemma4\" BPE, and \"bert\" WordPiece only); no text was tokenized"
                    ),
                )
                .with_action("Use an artifact with a supported tokenizer, or configure BAWLEY_LLAMA_LIB."));
            }
        };

        let tokens_value = inspection.get("tokenizer.ggml.tokens").ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidArtifact,
                "artifact embeds no tokenizer.ggml.tokens",
            )
        })?;
        let items = tokens_value.as_array().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidArtifact,
                "tokenizer.ggml.tokens is not an array",
            )
        })?;
        if items.is_empty() || items.len() > MAX_VOCAB {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("vocabulary size {} is outside 1..={MAX_VOCAB}", items.len()),
            ));
        }
        let mut tokens = Vec::with_capacity(items.len());
        for item in items {
            let s = item.as_str().ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "tokenizer.ggml.tokens contains a non-string entry",
                )
            })?;
            tokens.push(s.to_string());
        }

        let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len()];
        if let Some(types) = inspection
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
        {
            if types.len() != tokens.len() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "tokenizer.ggml.token_type has {} entries for {} tokens",
                        types.len(),
                        tokens.len()
                    ),
                ));
            }
            for (i, t) in types.iter().enumerate() {
                if let Some(v) = t.as_u64() {
                    token_types[i] = v as u8;
                }
            }
        }
        for (i, text) in tokens.iter().enumerate() {
            token_types[i] = effective_token_type(text, token_types[i]);
        }

        let mut merges = HashMap::new();
        if let Some(list) = inspection
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            if with_merges {
                merges.reserve(list.len());
            }
            for (rank, item) in list.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        "tokenizer.ggml.merges contains a non-string entry",
                    ));
                };
                if !with_merges {
                    continue;
                }
                if let Some((left, right)) = s.split_once(' ') {
                    merges
                        .entry((left.to_string(), right.to_string()))
                        .or_insert(rank as u32);
                }
            }
        }

        let mut scores = Vec::new();
        if model == TokenizerModel::SentencePiece {
            if let Some(score_vals) = inspection
                .get("tokenizer.ggml.scores")
                .and_then(|v| v.as_array())
            {
                if score_vals.len() != tokens.len() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        format!(
                            "tokenizer.ggml.scores has {} entries for {} tokens",
                            score_vals.len(),
                            tokens.len()
                        ),
                    ));
                }
                if with_merges {
                    scores.reserve(score_vals.len());
                    for s in score_vals {
                        scores.push(s.as_f64().unwrap_or(0.0) as f32);
                    }
                }
            }
        }

        let mut piece_ids = HashMap::new();
        let mut byte_tokens = [None; 256];
        if with_merges {
            piece_ids.reserve(tokens.len());
            for (i, t) in tokens.iter().enumerate() {
                let ty = token_types[i];
                if matches!(
                    model,
                    TokenizerModel::SentencePiece | TokenizerModel::Gemma4Bpe
                ) && ty == TOKEN_TYPE_BYTE
                {
                    if let Some(b) = parse_spm_byte_token(t) {
                        byte_tokens[b as usize] = Some(i as u32);
                    }
                    continue;
                }
                if ty != TOKEN_TYPE_UNUSED {
                    piece_ids.entry(t.clone()).or_insert(i as u32);
                }
            }
        }

        let byte_to_char = bytes_to_unicode();
        let char_to_byte: HashMap<char, u8> = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        let byte_coverage = match model {
            TokenizerModel::Gpt2 => {
                if with_merges {
                    byte_to_char.iter().all(|c| {
                        let mut buf = [0u8; 4];
                        piece_ids.contains_key(c.encode_utf8(&mut buf))
                    })
                } else {
                    let present: std::collections::HashSet<&str> =
                        tokens.iter().map(|s| s.as_str()).collect();
                    byte_to_char.iter().all(|c| {
                        let mut buf = [0u8; 4];
                        present.contains(c.encode_utf8(&mut buf))
                    })
                }
            }
            TokenizerModel::SentencePiece | TokenizerModel::Gemma4Bpe => {
                if with_merges {
                    byte_tokens.iter().all(Option::is_some)
                } else {
                    let mut seen = [false; 256];
                    for (t, &ty) in tokens.iter().zip(&token_types) {
                        if ty == TOKEN_TYPE_BYTE {
                            if let Some(b) = parse_spm_byte_token(t) {
                                seen[b as usize] = true;
                            }
                        }
                    }
                    seen.iter().all(|&x| x)
                }
            }
            TokenizerModel::WordPiece => true,
        };

        let special = SpecialTokens {
            bos: meta_u32(inspection, "tokenizer.ggml.bos_token_id")
                .or_else(|| meta_u32(inspection, "tokenizer.ggml.cls_token_id"))
                .or_else(|| {
                    (model == TokenizerModel::WordPiece)
                        .then(|| piece_ids.get("[CLS]").copied())
                        .flatten()
                }),
            eos: meta_u32(inspection, "tokenizer.ggml.eos_token_id")
                .or_else(|| meta_u32(inspection, "tokenizer.ggml.sep_token_id"))
                .or_else(|| {
                    (model == TokenizerModel::WordPiece)
                        .then(|| piece_ids.get("[SEP]").copied())
                        .flatten()
                }),
            pad: meta_u32(inspection, "tokenizer.ggml.padding_token_id"),
            unk: meta_u32(inspection, "tokenizer.ggml.unknown_token_id").or_else(|| {
                (model == TokenizerModel::WordPiece)
                    .then(|| piece_ids.get("[UNK]").copied())
                    .flatten()
            }),
        };
        let pretokenizer = inspection
            .get_str("tokenizer.ggml.pre")
            .unwrap_or(match model {
                TokenizerModel::Gemma4Bpe => "gemma4",
                TokenizerModel::WordPiece => "bert",
                _ => "gpt2",
            })
            .to_string();
        let add_bos_default = match model {
            // llama.cpp PR #21500: override add_bos_token=false to true for Gemma 4.
            TokenizerModel::Gemma4Bpe => true,
            _ => meta_bool(inspection, "tokenizer.ggml.add_bos_token").unwrap_or(true),
        };
        let add_space_prefix = match model {
            TokenizerModel::Gemma4Bpe => {
                meta_bool(inspection, "tokenizer.ggml.add_space_prefix").unwrap_or(false)
            }
            _ => meta_bool(inspection, "tokenizer.ggml.add_space_prefix").unwrap_or(true),
        };
        let ignore_merges = model == TokenizerModel::Gpt2
            && matches!(
                pretokenizer.as_str(),
                "llama3" | "llama-v3" | "llama-bpe" | "qwen4" | "glm4" | "glm5" | "inkling2"
            );

        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                !t.is_empty()
                    && matches!(
                        token_types[*i],
                        TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED
                    )
            })
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        // Longest-match first so `<|im_start|>` is preferred over any
        // shorter control piece that is its prefix.
        specials.sort_by_key(|b| Reverse(b.0.len()));

        Ok(Self {
            model,
            tokens,
            token_types,
            piece_ids,
            merges,
            scores,
            byte_tokens,
            add_space_prefix,
            ignore_merges,
            add_bos_default,
            byte_to_char,
            char_to_byte,
            special,
            pretokenizer,
            byte_coverage,
            specials,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_type(&self, id: u32) -> Option<u8> {
        self.token_types.get(id as usize).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.token_type(id) == Some(TOKEN_TYPE_CONTROL)
    }

    /// True when this tokenizer's own encoding is exact for the artifact's
    /// declared model and pre-tokenizer.
    pub fn encode_is_exact(&self) -> bool {
        match self.model {
            TokenizerModel::Gpt2 => {
                matches!(
                    self.pretokenizer.as_str(),
                    "gpt2"
                        | "gpt-2"
                        | "qwen2"
                        | "qwen35"
                        | "qwen4"
                        | "deepseek-r1-qwen"
                        | "llama-bpe"
                        | "llama3"
                        | "llama-v3"
                        | "glm4"
                        | "glm5"
                        | "chatglm-bpe"
                        | "gpt-4o"
                        | "minimax-m2"
                        | "inkling2"
                        | "llama4"
                )
            }
            TokenizerModel::SentencePiece | TokenizerModel::Gemma4Bpe => self.byte_coverage,
            TokenizerModel::WordPiece => true,
        }
    }

    /// Disclosed limitation when encoding would not be exact: callers must
    /// use the llama.cpp reference tokenizer (BAWLEY_LLAMA_LIB) instead.
    pub fn pretokenizer_note(&self) -> Option<String> {
        if self.encode_is_exact() {
            None
        } else {
            Some(format!(
                "artifact declares pre-tokenizer {:?}; exact encoding requires the llama.cpp reference tokenizer (BAWLEY_LLAMA_LIB), which this build will use in preference",
                self.pretokenizer
            ))
        }
    }

    /// Encode text. `add_bos` prepends the BOS piece when both requested and
    /// enabled by `tokenizer.ggml.add_bos_token` (default true when absent).
    /// Control/user-defined token spellings in the input (e.g. `<|im_start|>`,
    /// `<start_of_turn>`) are recognized and mapped to their vocabulary ids
    /// exactly as llama.cpp does with `parse_special`.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>> {
        if !self.encode_is_exact() {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "artifact declares pre-tokenizer {:?}; bawley's built-in tokenizer only reproduces verified pre-tokenizers (gpt2, qwen2, qwen35, SentencePiece) exactly and will not approximate this one",
                    self.pretokenizer
                ),
            )
            .with_action(
                "Set BAWLEY_LLAMA_LIB (scripts/fetch-llama.sh) so encoding uses the pinned llama.cpp reference tokenizer.",
            ));
        }
        if !self.byte_coverage {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "artifact tokenizer lacks full byte coverage; encoding would require substitutions, which are never silent",
            )
            .with_action("Use an artifact with a complete byte-level vocabulary."));
        }
        let mut ids = Vec::new();
        if add_bos && self.add_bos_default {
            if let Some(bos) = self.special.bos {
                let already_starts_with_bos = self.model == TokenizerModel::Gemma4Bpe
                    && self
                        .tokens
                        .get(bos as usize)
                        .is_some_and(|s| !s.is_empty() && text.starts_with(s.as_str()));
                if !already_starts_with_bos {
                    ids.push(bos);
                }
            }
        }
        // Special-token recognition: exact spellings map to their ids; the
        // spans between them are encoded by the model's BPE/SPM algorithm.
        let mut plain_start = 0usize;
        let mut first_span = true;
        let mut i = 0usize;
        while i < text.len() {
            if let Some((spelling, id)) = self.match_special(&text[i..]) {
                if plain_start < i {
                    self.encode_span(&text[plain_start..i], first_span, &mut ids)?;
                }
                ids.push(id);
                first_span = false;
                i += spelling.len();
                plain_start = i;
            } else {
                i += text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            }
        }
        if plain_start < text.len() {
            self.encode_span(&text[plain_start..], first_span, &mut ids)?;
        }
        if self.model == TokenizerModel::WordPiece && add_bos {
            if let Some(sep) = self.special.eos {
                if ids.last() != Some(&sep) {
                    ids.push(sep);
                }
            }
        }
        Ok(ids)
    }

    /// Encode one plain (non-special) span into `ids`.
    fn encode_span(&self, span: &str, first_span: bool, ids: &mut Vec<u32>) -> Result<()> {
        match self.model {
            TokenizerModel::Gpt2 => {
                let segments = match self.pretokenizer.as_str() {
                    "qwen2" | "qwen35" | "qwen4" | "deepseek-r1-qwen" => pretokenize_qwen2(span),
                    "llama-bpe" | "llama3" | "llama-v3" | "glm4" | "glm5" | "chatglm-bpe" => {
                        pretokenize_llama3(span)
                    }
                    "gpt-4o" | "minimax-m2" | "inkling2" | "llama4" => pretokenize_gpt4o(span),
                    _ => pretokenize(span),
                };
                for segment in segments {
                    let mapped: String = segment
                        .bytes()
                        .map(|b| self.byte_to_char[b as usize])
                        .collect();
                    if self.ignore_merges {
                        if let Some(&id) = self.piece_ids.get(mapped.as_str()) {
                            ids.push(id);
                            continue;
                        }
                    }
                    for piece in self.bpe(&mapped) {
                        let id = self.piece_ids.get(piece.as_str()).ok_or_else(|| {
                            BawleyError::new(
                                ErrorCode::IntegrityFailure,
                                format!(
                                    "BPE produced piece {piece:?} that is absent from the vocabulary; the tokenizer tables are inconsistent"
                                ),
                            )
                        })?;
                        ids.push(*id);
                    }
                }
                Ok(())
            }
            TokenizerModel::SentencePiece => self.encode_spm_span(span, first_span, ids),
            TokenizerModel::Gemma4Bpe => self.encode_gemma4_span(span, first_span, ids),
            TokenizerModel::WordPiece => self.encode_wordpiece_span(span, ids),
        }
    }

    /// BERT / Nomic-BERT / BGE WordPiece tokenization: lowercases when the
    /// vocabulary is uncased, splits on whitespace and punctuation, and
    /// applies greedy longest-match subword splitting with `##` continuation
    /// prefixes (falling back to `[UNK]` for unknown words).
    fn encode_wordpiece_span(&self, span: &str, ids: &mut Vec<u32>) -> Result<()> {
        let is_cased = self
            .tokens
            .iter()
            .any(|t| !t.starts_with('[') && t.chars().any(|c| c.is_ascii_uppercase()));
        let normalized = if is_cased {
            span.to_string()
        } else {
            span.to_lowercase()
        };
        let unk = self
            .special
            .unk
            .or_else(|| self.piece_ids.get("[UNK]").copied())
            .unwrap_or(0);

        // Basic tokenization: split on whitespace and isolate ASCII punctuation / CJK chars.
        let mut words: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in normalized.chars() {
            if ch.is_whitespace() || ch.is_control() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            } else if ch.is_ascii_punctuation() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }

        // Greedy longest-match WordPiece per basic token.
        for word in words {
            if let Some(&id) = self.piece_ids.get(word.as_str()) {
                ids.push(id);
                continue;
            }
            let chars: Vec<(usize, char)> = word.char_indices().collect();
            let mut start_idx = 0usize;
            let mut sub_ids = Vec::new();
            let mut failed = false;
            while start_idx < chars.len() {
                let start_byte = chars[start_idx].0;
                let mut found: Option<(usize, u32)> = None;
                for end_idx in (start_idx + 1..=chars.len()).rev() {
                    let end_byte = if end_idx == chars.len() {
                        word.len()
                    } else {
                        chars[end_idx].0
                    };
                    let slice = &word[start_byte..end_byte];
                    let cand = if start_idx == 0 {
                        std::borrow::Cow::Borrowed(slice)
                    } else {
                        std::borrow::Cow::Owned(format!("##{slice}"))
                    };
                    if let Some(&id) = self.piece_ids.get(cand.as_ref()) {
                        found = Some((end_idx, id));
                        break;
                    }
                }
                if let Some((next_idx, id)) = found {
                    sub_ids.push(id);
                    start_idx = next_idx;
                } else {
                    failed = true;
                    break;
                }
            }
            if failed || sub_ids.is_empty() {
                ids.push(unk);
            } else {
                ids.extend(sub_ids);
            }
        }
        Ok(())
    }

    /// Gemma 4 BPE (`llama.cpp` `LLAMA_VOCAB_PRE_TYPE_GEMMA4`): replaces `' '`
    /// with `'▁'` (`U+2581`), splits only on newline runs (`[^\n]+|[\n]+`),
    /// emits whole newline-run tokens directly when present (PR #21343), runs
    /// merge-rank BPE on raw UTF-8 chars, and falls back to `<0xHH>` byte
    /// tokens for any unmerged unknown characters.
    fn encode_gemma4_span(&self, span: &str, first_span: bool, ids: &mut Vec<u32>) -> Result<()> {
        if span.is_empty() {
            return Ok(());
        }
        let mut escaped = String::with_capacity(span.len() + 8);
        if self.add_space_prefix && first_span {
            escaped.push('\u{2581}');
        }
        for c in span.chars() {
            if c == ' ' {
                escaped.push('\u{2581}');
            } else {
                escaped.push(c);
            }
        }
        let bytes = escaped.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let is_nl = bytes[pos] == b'\n';
            let mut end = pos + 1;
            while end < bytes.len() && (bytes[end] == b'\n') == is_nl {
                end += 1;
            }
            let seg = &escaped[pos..end];
            pos = end;
            if is_nl {
                if let Some(&id) = self.piece_ids.get(seg) {
                    ids.push(id);
                    continue;
                }
            }
            for piece in self.bpe(seg) {
                if let Some(&id) = self.piece_ids.get(piece.as_str()) {
                    ids.push(id);
                } else {
                    for byte in piece.as_bytes() {
                        if let Some(bid) = self.byte_tokens[*byte as usize] {
                            ids.push(bid);
                        } else if let Some(unk) = self.special.unk {
                            ids.push(unk);
                        } else {
                            return Err(BawleyError::new(
                                ErrorCode::IntegrityFailure,
                                format!("Gemma4 BPE missing byte fallback for 0x{byte:02X}"),
                            ));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// SentencePiece BPE (`llama.cpp` `llm_tokenizer_spm_session`): replaces
    /// `' '` with `'▁'`, merges adjacent symbols in max-score order (leftmost
    /// tie-break), and falls back to `<0xHH>` byte tokens for unknown chars.
    fn encode_spm_span(&self, span: &str, first_span: bool, ids: &mut Vec<u32>) -> Result<()> {
        if span.is_empty() {
            return Ok(());
        }
        let mut escaped = String::with_capacity(span.len() + 8);
        if self.add_space_prefix && first_span {
            escaped.push('\u{2581}');
        }
        for c in span.chars() {
            if c == ' ' {
                escaped.push('\u{2581}');
            } else {
                escaped.push(c);
            }
        }

        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            end: usize,
            prev: isize,
            next: isize,
        }

        #[derive(Clone, Copy, PartialEq)]
        struct Bigram {
            score: f32,
            left: usize,
            right: usize,
            size: usize,
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }

        let mut syms: Vec<Sym> = Vec::new();
        for (byte_idx, c) in escaped.char_indices() {
            let idx = syms.len() as isize;
            syms.push(Sym {
                start: byte_idx,
                end: byte_idx + c.len_utf8(),
                prev: idx - 1,
                next: idx + 1,
            });
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        let try_add = |left: isize, right: isize, syms: &[Sym], heap: &mut BinaryHeap<Bigram>| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (left as usize, right as usize);
            let s = &escaped[syms[l].start..syms[r].end];
            if let Some(&id) = self.piece_ids.get(s) {
                let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                heap.push(Bigram {
                    score,
                    left: l,
                    right: r,
                    size: s.len(),
                });
            }
        };

        for i in 0..syms.len().saturating_sub(1) {
            try_add(i as isize, (i + 1) as isize, &syms, &mut heap);
        }

        while let Some(b) = heap.pop() {
            let (l, r) = (b.left, b.right);
            if syms[l].start == syms[l].end
                || syms[r].start == syms[r].end
                || syms[l].next != r as isize
                || (syms[r].end - syms[l].start) != b.size
            {
                continue;
            }
            syms[l].end = syms[r].end;
            syms[l].next = syms[r].next;
            syms[r].start = 0;
            syms[r].end = 0;
            let next = syms[l].next;
            if next >= 0 {
                syms[next as usize].prev = l as isize;
            }
            try_add(syms[l].prev, l as isize, &syms, &mut heap);
            try_add(l as isize, syms[l].next, &syms, &mut heap);
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let sym = syms[cur as usize];
            let piece = &escaped[sym.start..sym.end];
            if let Some(&id) = self.piece_ids.get(piece) {
                ids.push(id);
            } else {
                for byte in piece.as_bytes() {
                    if let Some(bid) = self.byte_tokens[*byte as usize] {
                        ids.push(bid);
                    } else if let Some(unk) = self.special.unk {
                        ids.push(unk);
                    } else {
                        return Err(BawleyError::new(
                            ErrorCode::IntegrityFailure,
                            format!("SentencePiece missing byte fallback for 0x{byte:02X}"),
                        ));
                    }
                }
            }
            cur = sym.next;
        }
        Ok(())
    }

    /// Longest special spelling matching at the start of `rest`.
    fn match_special<'s>(&'s self, rest: &str) -> Option<(&'s str, u32)> {
        self.specials
            .iter()
            .find(|(s, _)| rest.starts_with(s.as_str()))
            .map(|(s, id)| (s.as_str(), *id))
    }

    /// Vocabulary id of a control/user-defined token spelling, when present.
    pub fn special_piece_id(&self, spelling: &str) -> Option<u32> {
        self.specials
            .iter()
            .find(|(s, _)| s == spelling)
            .map(|(_, id)| *id)
    }

    /// Greedy merge-rank BPE over one pre-tokenized segment (`llama.cpp`
    /// `llm_bigram_bpe`): repeatedly merges the lowest-rank adjacent pair
    /// (leftmost tie-break) in O(N log N) time using a min-heap over a linked
    /// symbol array so long newline-delimited Gemma 4 spans stay fast.
    fn bpe(&self, piece: &str) -> Vec<String> {
        if self.merges.is_empty() {
            return piece.chars().map(|c| c.to_string()).collect();
        }
        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            end: usize,
            prev: isize,
            next: isize,
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Bigram {
            rank: u32,
            left: usize,
            right: usize,
            size: usize,
        }
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                // BinaryHeap is a max-heap; reverse rank then left so lowest
                // rank (and leftmost position on ties) pops first.
                other
                    .rank
                    .cmp(&self.rank)
                    .then_with(|| other.left.cmp(&self.left))
            }
        }

        let mut syms: Vec<Sym> = Vec::new();
        for (byte_idx, c) in piece.char_indices() {
            let idx = syms.len() as isize;
            syms.push(Sym {
                start: byte_idx,
                end: byte_idx + c.len_utf8(),
                prev: idx - 1,
                next: idx + 1,
            });
        }
        if syms.is_empty() {
            return Vec::new();
        }
        if let Some(last) = syms.last_mut() {
            last.next = -1;
        }

        let mut heap: BinaryHeap<Bigram> = BinaryHeap::new();
        let try_add = |left: isize, right: isize, syms: &[Sym], heap: &mut BinaryHeap<Bigram>| {
            if left < 0 || right < 0 {
                return;
            }
            let (l, r) = (left as usize, right as usize);
            let ls = &piece[syms[l].start..syms[l].end];
            let rs = &piece[syms[r].start..syms[r].end];
            if let Some(&rank) = self.merges.get(&(ls.to_string(), rs.to_string())) {
                heap.push(Bigram {
                    rank,
                    left: l,
                    right: r,
                    size: (syms[l].end - syms[l].start) + (syms[r].end - syms[r].start),
                });
            }
        };

        for i in 0..syms.len().saturating_sub(1) {
            try_add(i as isize, (i + 1) as isize, &syms, &mut heap);
        }

        while let Some(b) = heap.pop() {
            let (l, r) = (b.left, b.right);
            if syms[l].start == syms[l].end
                || syms[r].start == syms[r].end
                || syms[l].next != r as isize
                || (syms[r].end - syms[l].start) != b.size
            {
                continue;
            }
            syms[l].end = syms[r].end;
            syms[l].next = syms[r].next;
            syms[r].start = 0;
            syms[r].end = 0;
            let next = syms[l].next;
            if next >= 0 {
                syms[next as usize].prev = l as isize;
            }
            try_add(syms[l].prev, l as isize, &syms, &mut heap);
            try_add(l as isize, syms[l].next, &syms, &mut heap);
        }

        let mut out = Vec::new();
        let mut cur = 0isize;
        while cur >= 0 {
            let sym = syms[cur as usize];
            if sym.end > sym.start {
                out.push(piece[sym.start..sym.end].to_string());
            }
            cur = sym.next;
        }
        out
    }

    /// Decode committed tokens to text. Control tokens are skipped; bytes are
    /// re-assembled exactly and invalid UTF-8 boundaries become U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 2);
        for id in ids {
            bytes.extend_from_slice(&self.token_bytes(*id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single committed token (streaming path).
    pub fn decode_token(&self, id: u32) -> String {
        self.decode(&[id])
    }

    /// Exact bytes for one token id (control tokens yield empty bytes); feed
    /// to [`Utf8StreamDecoder`] for streaming text assembly.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        let Some(token) = self.tokens.get(id as usize) else {
            return bytes;
        };
        if self.is_control(id) {
            return bytes;
        }
        if matches!(
            self.model,
            TokenizerModel::SentencePiece | TokenizerModel::Gemma4Bpe
        ) {
            match self.token_type(id).unwrap_or(TOKEN_TYPE_NORMAL) {
                TOKEN_TYPE_UNKNOWN => bytes.extend_from_slice("\u{2585}".as_bytes()),
                TOKEN_TYPE_BYTE => {
                    if let Some(b) = parse_spm_byte_token(token) {
                        bytes.push(b);
                    }
                }
                _ => bytes.extend_from_slice(token.replace('\u{2581}', " ").as_bytes()),
            }
            return bytes;
        }
        for c in token.chars() {
            if let Some(b) = self.char_to_byte.get(&c) {
                bytes.push(*b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    /// Raw stored string for a token id (diagnostics, "unused" checks).
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }
}

/// Decode-only view of a vocabulary for the worker: every token's output
/// bytes in one blob plus offsets. The worker never encodes (requests carry
/// token ids), so it keeps this instead of the full encoder; on a 248,320
/// entry vocabulary that is ~3 MB instead of ~55 MB of per-token strings
/// and merge tables. Bytes are exactly [`Tokenizer::token_bytes`].
pub struct DecodeVocab {
    bytes: Vec<u8>,
    /// `offsets[id]..offsets[id + 1]` is token `id`'s byte range.
    offsets: Vec<u32>,
    pretokenizer_note: Option<String>,
}

impl DecodeVocab {
    /// Build straight from the artifact without the encoder's merge table
    /// (the same refusals as [`Tokenizer::from_gguf`]).
    pub fn from_gguf(inspection: &GgufInspection) -> Result<Self> {
        if matches!(
            inspection.get_str("tokenizer.ggml.model"),
            Some("llama" | "gemma4")
        ) {
            return Self::from_sentencepiece(inspection);
        }
        Self::from_tokenizer(&Tokenizer::from_gguf_with(inspection, false)?)
    }

    /// A SentencePiece (`tokenizer.ggml.model = "llama"`) decode vocabulary,
    /// with llama.cpp's piece rules: `▁` is a space, `<0xHH>` byte tokens are
    /// that byte, unknown tokens are `▅`, control tokens are invisible.
    fn from_sentencepiece(inspection: &GgufInspection) -> Result<Self> {
        let bad = |what: &str| BawleyError::new(ErrorCode::InvalidArtifact, what.to_string());
        let items = inspection
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| bad("artifact embeds no tokenizer.ggml.tokens array"))?;
        if items.is_empty() || items.len() > MAX_VOCAB {
            return Err(bad(&format!(
                "vocabulary size {} is outside 1..={MAX_VOCAB}",
                items.len()
            )));
        }
        let types: Vec<u8> = match inspection
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
        {
            Some(t) if t.len() == items.len() => t
                .iter()
                .map(|v| v.as_u64().map(|x| x as u8).unwrap_or(TOKEN_TYPE_NORMAL))
                .collect(),
            Some(_) => {
                return Err(bad(
                    "tokenizer.ggml.token_type length differs from the vocabulary",
                ))
            }
            None => vec![TOKEN_TYPE_NORMAL; items.len()],
        };
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(items.len() + 1);
        offsets.push(0u32);
        for (item, ty) in items.iter().zip(&types) {
            let text = item
                .as_str()
                .ok_or_else(|| bad("tokenizer.ggml.tokens contains a non-string entry"))?;
            match effective_token_type(text, *ty) {
                TOKEN_TYPE_CONTROL => {}
                TOKEN_TYPE_UNKNOWN => bytes.extend_from_slice("\u{2585}".as_bytes()),
                TOKEN_TYPE_BYTE => {
                    let byte = text
                        .strip_prefix("<0x")
                        .and_then(|h| h.strip_suffix('>'))
                        .and_then(|h| u8::from_str_radix(h, 16).ok())
                        .ok_or_else(|| bad(&format!("byte token {text:?} is not <0xHH>")))?;
                    bytes.push(byte);
                }
                _ => bytes.extend_from_slice(text.replace('\u{2581}', " ").as_bytes()),
            }
            let end = u32::try_from(bytes.len())
                .map_err(|_| bad("vocabulary bytes exceed the decode table's u32 offsets"))?;
            offsets.push(end);
        }
        bytes.shrink_to_fit();
        Ok(Self {
            bytes,
            offsets,
            pretokenizer_note: None,
        })
    }

    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Result<Self> {
        let count = tokenizer.tokens.len();
        let mut bytes = Vec::new();
        let mut offsets = Vec::with_capacity(count + 1);
        offsets.push(0u32);
        for id in 0..count as u32 {
            bytes.extend_from_slice(&tokenizer.token_bytes(id));
            let end = u32::try_from(bytes.len()).map_err(|_| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "vocabulary bytes exceed the decode table's u32 offsets",
                )
            })?;
            offsets.push(end);
        }
        bytes.shrink_to_fit();
        Ok(Self {
            bytes,
            offsets,
            pretokenizer_note: tokenizer.pretokenizer_note(),
        })
    }

    /// Whether `id` names a vocabulary entry.
    pub fn contains(&self, id: u32) -> bool {
        (id as usize) + 1 < self.offsets.len()
    }

    /// Exact output bytes of `id` (empty for control tokens and unknown
    /// ids), identical to [`Tokenizer::token_bytes`].
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let id = id as usize;
        match (self.offsets.get(id), self.offsets.get(id + 1)) {
            (Some(start), Some(end)) => &self.bytes[*start as usize..*end as usize],
            _ => &[],
        }
    }

    pub fn pretokenizer_note(&self) -> Option<String> {
        self.pretokenizer_note.clone()
    }

    /// Heap bytes held by the table.
    pub fn heap_bytes(&self) -> usize {
        self.bytes.capacity() + self.offsets.capacity() * 4
    }
}

fn meta_u32(inspection: &GgufInspection, key: &str) -> Option<u32> {
    match inspection.get(key) {
        Some(GgufValue::U32(v)) => Some(*v),
        Some(v) => v.as_u64().map(|v| v as u32),
        None => None,
    }
}

fn meta_bool(inspection: &GgufInspection, key: &str) -> Option<bool> {
    match inspection.get(key) {
        Some(GgufValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn parse_spm_byte_token(text: &str) -> Option<u8> {
    text.strip_prefix("<0x")
        .and_then(|h| h.strip_suffix('>'))
        .and_then(|h| u8::from_str_radix(h, 16).ok())
}

/// Match llama.cpp's `control-looking token` loader override: some converted
/// GGUFs (notably Qwen3 and Gemma 3) store `<s>` or `</s>` with `NORMAL`
/// type instead of `CONTROL`.
fn effective_token_type(text: &str, raw: u8) -> u8 {
    if matches!(raw, TOKEN_TYPE_NORMAL | TOKEN_TYPE_USER_DEFINED) && matches!(text, "<s>" | "</s>")
    {
        TOKEN_TYPE_CONTROL
    } else {
        raw
    }
}

/// Qwen2 / Qwen3.5 (`tokenizer.ggml.pre = "qwen2" | "qwen35"`) pre-tokenization.
/// Implements the exact cl100k/qwen2 pattern pinned in llama.cpp b11695:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize_qwen2(text: &str) -> Vec<String> {
    pretokenize_cl100k(text, 1)
}

/// Llama 3 (`tokenizer.ggml.pre = "llama-bpe" | "llama3"`) pre-tokenization.
/// Implements the exact llama3/cl100k pattern pinned in llama.cpp b11695:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize_llama3(text: &str) -> Vec<String> {
    pretokenize_cl100k(text, 3)
}

/// GPT-4o / o200k / MiniMax-M2 / Inkling2 (`tokenizer.ggml.pre = "gpt-4o" |
/// "minimax-m2" | "inkling2" | "llama4"`) pre-tokenization. Implements the
/// exact o200k pattern pinned in `llama.cpp b13122`:
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pretokenize_gpt4o(text: &str) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"];
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let is_letter = |c: char| c.is_alphabetic() && !c.is_numeric();
    let is_number = |c: char| c.is_numeric();
    let is_newline = |c: char| c == '\r' || c == '\n';
    let is_other = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
    // Upper/title/modifier/other letters (`not_lower`) vs lower/modifier/other (`not_upper`).
    let is_not_lower = |c: char| is_letter(c) && !c.is_lowercase();
    let is_not_upper = |c: char| is_letter(c) && !c.is_uppercase();

    let match_contraction = |pos: usize| -> usize {
        if pos < n && chars[pos] == '\'' {
            let rest: String = chars[pos..]
                .iter()
                .take(3)
                .collect::<String>()
                .to_lowercase();
            for cont in CONTRACTIONS {
                if rest.starts_with(cont) {
                    return cont.len();
                }
            }
        }
        0
    };

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        // Alt 1 & 2: [^\r\n\p{L}\p{N}]? + word + optional contraction
        let word_start = if is_letter(c) {
            Some(i)
        } else if !is_newline(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1]) {
            Some(i + 1)
        } else {
            None
        };
        if let Some(ws) = word_start {
            // Try Alt 1: not_lower* not_upper+
            let mut u_end = ws;
            while u_end < n && is_not_lower(chars[u_end]) {
                u_end += 1;
            }
            let alt1_end = if u_end < n && is_not_upper(chars[u_end]) {
                let mut l_end = u_end + 1;
                while l_end < n && is_not_upper(chars[l_end]) {
                    l_end += 1;
                }
                Some(l_end)
            } else if u_end > ws && is_not_upper(chars[u_end - 1]) {
                // Backtrack one char that belongs to both sets (e.g. CJK Lo)
                Some(u_end)
            } else {
                None
            };
            let end = if let Some(e) = alt1_end {
                e
            } else {
                // Alt 2: not_lower+ not_upper*
                let mut e = u_end;
                while e < n && is_not_upper(chars[e]) {
                    e += 1;
                }
                e
            };
            if end > ws {
                let end = end + match_contraction(end);
                out.push(chars[i..end].iter().collect());
                i = end;
                continue;
            }
        }
        // Alt 3: \p{N}{1,3}
        if is_number(c) {
            let mut end = i + 1;
            while end < n && end - i < 3 && is_number(chars[end]) {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        if is_other(c) || (c == ' ' && i + 1 < n && is_other(chars[i + 1])) {
            let mut end = if c == ' ' { i + 2 } else { i + 1 };
            while end < n && is_other(chars[end]) {
                end += 1;
            }
            while end < n && (is_newline(chars[end]) || chars[end] == '/') {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // Alt 5-7: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl = None;
            while ws_end < n && chars[ws_end].is_whitespace() {
                if is_newline(chars[ws_end]) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl) = last_nl {
                let end = nl + 1;
                out.push(chars[i..end].iter().collect());
                i = end;
            } else if ws_end == n {
                out.push(chars[i..ws_end].iter().collect());
                i = ws_end;
            } else if ws_end - i >= 2 {
                let end = ws_end - 1;
                out.push(chars[i..end].iter().collect());
                i = end;
            } else {
                out.push(chars[i..ws_end].iter().collect());
                i = ws_end;
            }
            continue;
        }
        out.push(c.to_string());
        i += 1;
    }
    out
}

fn pretokenize_cl100k(text: &str, max_digits: usize) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"];
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    // Unicode General Category `\p{L}` excludes `Nl` (Letter_Number like `Ⅻ`),
    // which belongs to `\p{N}` (`char::is_numeric()`).
    let is_letter = |c: char| c.is_alphabetic() && !c.is_numeric();
    let is_number = |c: char| c.is_numeric();
    let is_newline = |c: char| c == '\r' || c == '\n';
    let is_other = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' {
            let rest: String = chars[i..].iter().take(3).collect::<String>().to_lowercase();
            let mut matched = None;
            for cont in CONTRACTIONS {
                if rest.starts_with(cont) {
                    matched = Some(cont.len());
                    break;
                }
            }
            if let Some(len) = matched {
                out.push(chars[i..i + len].iter().collect());
                i += len;
                continue;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c) {
            let mut end = i + 1;
            while end < n && is_letter(chars[end]) {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        if !is_newline(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1]) {
            let mut end = i + 2;
            while end < n && is_letter(chars[end]) {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // 3. \p{N}{1,max_digits}
        if is_number(c) {
            let mut end = i + 1;
            while end < n && end - i < max_digits && is_number(chars[end]) {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if is_other(c) || (c == ' ' && i + 1 < n && is_other(chars[i + 1])) {
            let mut end = if c == ' ' { i + 2 } else { i + 1 };
            while end < n && is_other(chars[end]) {
                end += 1;
            }
            while end < n && is_newline(chars[end]) {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // 5-7. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl = None;
            while ws_end < n && chars[ws_end].is_whitespace() {
                if is_newline(chars[ws_end]) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl) = last_nl {
                // \s*[\r\n]+ consumes up through the last \r or \n in the whitespace run.
                let end = nl + 1;
                out.push(chars[i..end].iter().collect());
                i = end;
            } else if ws_end == n {
                // \s+(?!\S) at end of string consumes the entire run.
                out.push(chars[i..ws_end].iter().collect());
                i = ws_end;
            } else if ws_end - i >= 2 {
                // \s+(?!\S) before non-whitespace leaves the last whitespace char.
                let end = ws_end - 1;
                out.push(chars[i..end].iter().collect());
                i = end;
            } else {
                // \s+ single whitespace before digit/etc.
                out.push(chars[i..ws_end].iter().collect());
                i = ws_end;
            }
            continue;
        }
        // Unreachable fallback (every char is letter, number, other, or whitespace).
        out.push(c.to_string());
        i += 1;
    }
    out
}

/// Stateful incremental UTF-8 decoder (shared implementation).
pub use bawley_manifest::utf8::Utf8StreamDecoder;

/// GPT-2 pre-tokenization. Implemented manually (no regex dependency) to the
/// canonical pattern:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
/// with case-insensitive contractions. The whitespace rule is implemented
/// exactly: a whitespace run followed by a non-space yields run-minus-last as
/// one segment, with the final space attaching to the next segment.
pub fn pretokenize(text: &str) -> Vec<String> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        // Contractions (case-insensitive).
        if c == '\'' {
            let rest: String = chars[i..].iter().take(3).collect::<String>().to_lowercase();
            let mut matched = None;
            for cont in CONTRACTIONS.iter().rev() {
                if rest.starts_with(cont) {
                    matched = Some(cont.chars().count());
                    break;
                }
            }
            if let Some(len) = matched {
                out.push(chars[i..i + len].iter().collect());
                i += len;
                continue;
            }
        }
        let classify = |c: char| -> u8 {
            if c.is_alphabetic() {
                0
            } else if c.is_numeric() {
                1
            } else if !c.is_whitespace() {
                2
            } else {
                255
            }
        };
        if c.is_whitespace() {
            // `\s+(?!\S)|\s+` with the ` ?` prefix of the following class:
            // a run followed by a non-space yields run-minus-last as one
            // segment, and the final space then attaches to the next segment.
            let mut end = i;
            while end < chars.len() && chars[end].is_whitespace() {
                end += 1;
            }
            if end == chars.len() {
                out.push(chars[i..end].iter().collect());
                i = end;
            } else if end - i >= 2 {
                out.push(chars[i..end - 1].iter().collect());
                i = end - 1; // last space is handled by the ` ?` case below
            } else {
                // Exactly one space before a non-space: ` ?<class>+`.
                let class = classify(chars[end]);
                let mut run_end = end;
                if class != 255 {
                    while run_end < chars.len() && classify(chars[run_end]) == class {
                        run_end += 1;
                    }
                } else {
                    run_end = end + 1;
                }
                out.push(chars[i..run_end].iter().collect());
                i = run_end;
            }
            continue;
        }
        // Letters / numbers / other runs.
        let class = classify(c);
        if class != 255 {
            let mut end = i;
            while end < chars.len() && classify(chars[end]) == class {
                end += 1;
            }
            out.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }
        // Fallback: single character.
        out.push(chars[i..i + 1].iter().collect());
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use bawley_manifest::testing::{synthetic_qwen3_bytes, SyntheticConfig};

    #[test]
    fn decode_vocab_matches_the_tokenizer_for_every_id() {
        let tok = fixture_tokenizer();
        let vocab = DecodeVocab::from_tokenizer(&tok).unwrap();
        let count = tok.tokens.len() as u32;
        for id in 0..count + 3 {
            assert_eq!(vocab.contains(id), tok.token_text(id).is_some(), "id {id}");
            assert_eq!(
                vocab.token_bytes(id),
                tok.token_bytes(id).as_slice(),
                "id {id}"
            );
        }
        assert_eq!(vocab.pretokenizer_note(), tok.pretokenizer_note());
        let insp = fixture_inspection();
        let direct = DecodeVocab::from_gguf(&insp).unwrap();
        assert_eq!(direct.bytes, vocab.bytes);
        assert_eq!(direct.offsets, vocab.offsets);
    }

    /// Machine-local: the same equality over the pinned Qwen3.5 vocabulary
    /// (248,320 entries), with the heap it saves.
    #[test]
    fn decode_vocab_matches_the_pinned_vocabulary_when_available() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let tok = Tokenizer::from_gguf(&insp).unwrap();
        let vocab = DecodeVocab::from_tokenizer(&tok).unwrap();
        let count = tok.tokens.len() as u32;
        for id in 0..count {
            assert_eq!(
                vocab.token_bytes(id),
                tok.token_bytes(id).as_slice(),
                "id {id}"
            );
            assert!(vocab.contains(id));
        }
        assert!(!vocab.contains(count));
        let direct = DecodeVocab::from_gguf(&insp).unwrap();
        assert_eq!(
            direct.bytes, vocab.bytes,
            "decode-only build is byte-identical"
        );
        assert_eq!(direct.offsets, vocab.offsets);
        eprintln!(
            "decode vocab: {count} entries in {} heap bytes",
            vocab.heap_bytes()
        );
    }

    fn fixture_inspection() -> GgufInspection {
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen3());
        let mut cursor = std::io::Cursor::new(bytes.clone());
        bawley_manifest::gguf::inspect_reader(
            &mut cursor,
            bytes.len() as u64,
            &bawley_manifest::gguf::Limits::default(),
            None,
        )
        .unwrap()
    }

    fn fixture_tokenizer() -> Tokenizer {
        Tokenizer::from_gguf(&fixture_inspection()).unwrap()
    }

    #[test]
    fn fixture_vocab_has_byte_coverage() {
        let t = fixture_tokenizer();
        assert!(t.byte_coverage);
        assert_eq!(t.vocab_len(), 512);
        assert!(t.pretokenizer_note().is_none());
        assert_eq!(t.special.eos, Some(510));
        assert_eq!(t.token_type(0), Some(TOKEN_TYPE_NORMAL));
        assert_eq!(t.token_type(510), Some(TOKEN_TYPE_CONTROL));
    }

    #[test]
    fn encode_decode_roundtrip_is_exact() {
        let t = fixture_tokenizer();
        for text in [
            "hello world",
            "Hello, World! 123",
            "don't stop",
            "multi   spaces\nand\tnewlines",
            "unicode: héllo wörld 日本語",
        ] {
            let ids = t.encode(text, false).unwrap();
            assert!(!ids.is_empty(), "{text:?}");
            let back = t.decode(&ids);
            assert_eq!(back, text, "roundtrip for {text:?}");
        }
    }

    #[test]
    fn merges_are_applied_when_present() {
        let t = fixture_tokenizer();
        let merged = t.encode("hello", false).unwrap();
        let split: usize = "hello".chars().count();
        assert!(
            merged.len() < split,
            "fixture merges should shorten 'hello': {merged:?}"
        );
        assert_eq!(t.decode(&merged), "hello");
    }

    #[test]
    fn pretokenizer_splits_follow_the_gpt2_rules() {
        assert_eq!(pretokenize("hello world"), vec!["hello", " world"]);
        assert_eq!(pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(pretokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(pretokenize("123 456"), vec!["123", " 456"]);
        assert_eq!(pretokenize("!!!"), vec!["!!!"]);
        assert_eq!(pretokenize("trailing  "), vec!["trailing", "  "]);
        assert_eq!(pretokenize("Don't"), vec!["Don", "'t"]);
    }

    #[test]
    fn bos_is_prepended_on_request() {
        let t = fixture_tokenizer();
        let ids = t.encode("hi", true).unwrap();
        assert_eq!(ids[0], t.special.bos.unwrap());
        let ids = t.encode("hi", false).unwrap();
        assert_ne!(ids[0], t.special.bos.unwrap());
    }

    #[test]
    fn special_spellings_map_to_their_token_ids() {
        let t = fixture_tokenizer();
        let im_start = t.special_piece_id("<|im_start|>").expect("fixture special");
        let im_end = t.special_piece_id("<|im_end|>").expect("fixture special");
        assert_eq!(t.token_type(im_start), Some(TOKEN_TYPE_CONTROL));
        // parse_special semantics: the spelling maps to one id, anywhere.
        assert_eq!(t.encode("<|im_start|>", false).unwrap(), vec![im_start]);
        let ids = t.encode("a<|im_start|>b<|im_end|>", false).unwrap();
        assert!(ids.contains(&im_start));
        assert!(ids.contains(&im_end));
        // Splitting by eyes: the plain spans around specials are BPE'd.
        let plain = t.encode("ab", false).unwrap();
        assert_eq!(ids.len(), plain.len() + 2);
        // A spelling that is not in the vocabulary stays literal text.
        let literal = t.encode("<|not_a_token|>", false).unwrap();
        assert!(literal.len() > 1, "unknown spellings are not special");
    }

    #[test]
    fn control_tokens_are_skipped_in_decode() {
        let t = fixture_tokenizer();
        let text_id = t.encode("x", false).unwrap()[0];
        let decoded = t.decode(&[t.special.bos.unwrap(), text_id, t.special.eos.unwrap()]);
        assert_eq!(decoded, "x");
    }

    #[test]
    fn token_bytes_match_decode_for_byte_tokens() {
        let t = fixture_tokenizer();
        let ids = t.encode("héllo", false).unwrap();
        let mut bytes = Vec::new();
        for id in &ids {
            bytes.extend_from_slice(&t.token_bytes(*id));
        }
        assert_eq!(String::from_utf8(bytes).unwrap(), "héllo");
    }

    #[test]
    fn non_gpt2_tokenizer_models_are_refused() {
        // Handcraft an inspection-like check via the fixture then mutate is
        // not possible; instead verify the error path with a fresh header.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        let kv = |out: &mut Vec<u8>, key: &str, value: &str| {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
        };
        kv(&mut bytes, "tokenizer.ggml.model", "sentencepiece");
        kv(&mut bytes, "general.architecture", "llama");
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let len = bytes.len() as u64;
        let mut cursor = std::io::Cursor::new(bytes);
        let insp = bawley_manifest::gguf::inspect_reader(
            &mut cursor,
            len,
            &bawley_manifest::gguf::Limits::default(),
            None,
        )
        .unwrap();
        let err = Tokenizer::from_gguf(&insp).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedArchitecture);
    }

    #[test]
    fn pretokenize_qwen2_splits_match_cl100k_rules() {
        assert_eq!(
            pretokenize_qwen2("123 4567"),
            vec!["1", "2", "3", " ", "4", "5", "6", "7"]
        );
        assert_eq!(
            pretokenize_qwen2("Don'T I'M you'Re we'Ve they'Ll"),
            vec!["Don", "'T", " I", "'M", " you", "'Re", " we", "'Ve", " they", "'Ll"]
        );
        assert_eq!(
            pretokenize_qwen2("a   b\r\n  c  "),
            vec!["a", "  ", " b", "\r\n", " ", " c", "  "]
        );
        // Unicode Letter_Number (`Ⅻ`, General Category Nl) is `\p{N}`, not `\p{L}`.
        assert_eq!(pretokenize_qwen2(" Ⅻ"), vec![" ", "Ⅻ"]);
        assert_eq!(
            pretokenize_qwen2("hello, world!"),
            vec!["hello", ",", " world", "!"]
        );
    }

    #[test]
    fn pretokenize_llama3_groups_up_to_three_digits() {
        assert_eq!(
            pretokenize_llama3("123456 78 9"),
            vec!["123", "456", " ", "78", " ", "9"]
        );
        assert_eq!(
            pretokenize_llama3("Don'T 2026-12-09\r\n  hi  "),
            vec!["Don", "'T", " ", "202", "6", "-", "12", "-", "09", "\r\n", " ", " hi", "  "]
        );
        assert_eq!(pretokenize_llama3(" Ⅻ"), vec![" ", "Ⅻ"]);
    }

    fn build_synthetic_spm_gguf(add_space_prefix: bool, add_bos_token: bool) -> GgufInspection {
        let mut tokens: Vec<String> = vec![
            "<bos>".into(),
            "<eos>".into(),
            "<unk>".into(),
            "<start_of_turn>".into(),
            "</s>".into(), // NORMAL in GGUF; promoted to CONTROL like llama.cpp
        ];
        let mut types: Vec<u32> = vec![
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_UNKNOWN as u32,
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_NORMAL as u32,
        ];
        let mut scores: Vec<f32> = vec![0.0; 5];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(TOKEN_TYPE_BYTE as u32);
            scores.push(0.0);
        }
        // Single characters and merged pieces with explicit scores.
        let extras = [
            ("\u{2581}", -10.0f32),
            ("h", -10.0),
            ("i", -10.0),
            ("a", -10.0),
            ("b", -10.0),
            ("c", -10.0),
            ("\u{2581}h", -5.0),
            ("\u{2581}hi", -1.0),
            ("hi", -2.0),
            ("ab", -3.0),
            ("bc", -3.0), // same score as "ab" -> leftmost tie-break picks "ab"
            ("abc", -4.0),
        ];
        for (piece, score) in extras {
            tokens.push(piece.to_string());
            types.push(TOKEN_TYPE_NORMAL as u32);
            scores.push(score);
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&10u64.to_le_bytes());
        let push_key = |out: &mut Vec<u8>, key: &str| {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
        };
        let push_str = |out: &mut Vec<u8>, key: &str, val: &str| {
            push_key(out, key);
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(val.len() as u64).to_le_bytes());
            out.extend_from_slice(val.as_bytes());
        };
        let push_u32 = |out: &mut Vec<u8>, key: &str, val: u32| {
            push_key(out, key);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        };
        let push_bool = |out: &mut Vec<u8>, key: &str, val: bool| {
            push_key(out, key);
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(val as u8);
        };
        push_str(&mut bytes, "general.architecture", "gemma3");
        push_str(&mut bytes, "tokenizer.ggml.model", "llama");
        push_u32(&mut bytes, "tokenizer.ggml.bos_token_id", 0);
        push_u32(&mut bytes, "tokenizer.ggml.eos_token_id", 1);
        push_u32(&mut bytes, "tokenizer.ggml.unknown_token_id", 2);
        push_bool(&mut bytes, "tokenizer.ggml.add_bos_token", add_bos_token);
        push_bool(
            &mut bytes,
            "tokenizer.ggml.add_space_prefix",
            add_space_prefix,
        );
        // tokens array (type 9, elem type 8 = string)
        push_key(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            bytes.extend_from_slice(&(t.len() as u64).to_le_bytes());
            bytes.extend_from_slice(t.as_bytes());
        }
        // token_type array (type 9, elem type 4 = u32)
        push_key(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for ty in &types {
            bytes.extend_from_slice(&ty.to_le_bytes());
        }
        // scores array (type 9, elem type 6 = f32)
        push_key(&mut bytes, "tokenizer.ggml.scores");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&6u32.to_le_bytes());
        bytes.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for s in &scores {
            bytes.extend_from_slice(&s.to_le_bytes());
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let len = bytes.len() as u64;
        let mut cursor = std::io::Cursor::new(bytes);
        bawley_manifest::gguf::inspect_reader(
            &mut cursor,
            len,
            &bawley_manifest::gguf::Limits::default(),
            None,
        )
        .unwrap()
    }

    #[test]
    fn sentencepiece_bpe_encode_decode_scores_and_byte_fallback() {
        let insp = build_synthetic_spm_gguf(false, true);
        let tok = Tokenizer::from_gguf(&insp).unwrap();
        assert!(tok.encode_is_exact());
        assert!(tok.pretokenizer_note().is_none());
        // Control-looking `</s>` promoted to control (empty decode bytes).
        assert!(tok.is_control(4));
        assert!(tok.token_bytes(4).is_empty());

        // ` hi` merges `▁` + `h` -> `▁h` (-5) then + `i` -> `▁hi` (-1), with BOS prepended.
        let ids = tok.encode(" hi", true).unwrap();
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0], 0);
        assert_eq!(tok.decode(&ids), " hi");

        // Equal-score tie-break: `abc` has `ab` (-3) and `bc` (-3); leftmost `ab` wins,
        // then `ab` + `c` -> `abc` (-4).
        let abc = tok.encode("abc", false).unwrap();
        assert_eq!(abc.len(), 1);
        assert_eq!(tok.decode(&abc), "abc");

        // Unseen UTF-8 (`🚀`) falls back to `<0xHH>` byte tokens and roundtrips cleanly.
        let rocket = tok.encode("<start_of_turn>hi 🚀", false).unwrap();
        assert_eq!(rocket[0], 3);
        assert_eq!(tok.decode(&rocket), "hi 🚀");

        // DecodeVocab::from_gguf matches Tokenizer::token_bytes for every single ID.
        let vocab = DecodeVocab::from_gguf(&insp).unwrap();
        for id in 0..tok.vocab_len() as u32 {
            assert_eq!(
                vocab.token_bytes(id),
                tok.token_bytes(id).as_slice(),
                "id {id}"
            );
        }

        // add_bos_token = false suppresses BOS even when add_bos = true.
        let no_bos = Tokenizer::from_gguf(&build_synthetic_spm_gguf(true, false)).unwrap();
        let prefixed = no_bos.encode("hi", true).unwrap();
        assert_eq!(prefixed.len(), 1); // `▁hi` (add_space_prefix=true), no BOS
        assert_eq!(no_bos.decode(&prefixed), " hi");
    }

    #[test]
    fn unverified_pretokenizer_refuses_to_approximate() {
        let mut insp = fixture_inspection();
        insp.metadata.retain(|kv| kv.key != "tokenizer.ggml.pre");
        insp.metadata.push(bawley_manifest::gguf::GgufKv {
            key: "tokenizer.ggml.pre".to_string(),
            value: GgufValue::String("unverified-pre".to_string()),
        });
        let tok = Tokenizer::from_gguf(&insp).unwrap();
        assert!(!tok.encode_is_exact());
        assert!(tok.pretokenizer_note().is_some());
        let err = tok.encode("hello", false).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedArchitecture);
    }

    #[test]
    fn gpt4o_pretokenizer_rules() {
        assert_eq!(
            pretokenize_gpt4o("HelloWorld HTTPServer 12345"),
            vec!["Hello", "World", " HTTPServer", " ", "123", "45"]
        );
        assert_eq!(
            pretokenize_gpt4o("don't stop\n\nfoo/bar///\nbaz"),
            vec!["don't", " stop", "\n\n", "foo", "/bar", "///\n", "baz"]
        );
        assert_eq!(pretokenize_gpt4o("你好世界"), vec!["你好世界"]);
    }

    #[test]
    fn gemma4_bpe_encode_decode_merges_newlines_and_byte_fallback() {
        let mut tokens: Vec<String> = vec![
            "<bos>".into(),      // 0
            "<eos>".into(),      // 1
            "<unk>".into(),      // 2
            "<|turn>".into(),    // 3
            "\u{2581}".into(),   // 4
            "h".into(),          // 5
            "i".into(),          // 6
            "\u{2581}h".into(),  // 7
            "\u{2581}hi".into(), // 8
            "\n".into(),         // 9
            "\n\n".into(),       // 10
        ];
        let mut types: Vec<u32> = vec![
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_UNKNOWN as u32,
            TOKEN_TYPE_CONTROL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
            TOKEN_TYPE_NORMAL as u32,
        ];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(TOKEN_TYPE_BYTE as u32);
        }
        let merges: Vec<String> = vec!["\u{2581} h".into(), "\u{2581}h i".into()];

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&8u64.to_le_bytes());
        let push_key = |buf: &mut Vec<u8>, k: &str| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
        };
        let push_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_key(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        };
        let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_key(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_bool = |buf: &mut Vec<u8>, k: &str, v: bool| {
            push_key(buf, k);
            buf.extend_from_slice(&7u32.to_le_bytes());
            buf.push(u8::from(v));
        };
        push_str(&mut bytes, "tokenizer.ggml.model", "gemma4");
        push_u32(&mut bytes, "tokenizer.ggml.bos_token_id", 0);
        push_u32(&mut bytes, "tokenizer.ggml.eos_token_id", 1);
        push_u32(&mut bytes, "tokenizer.ggml.unknown_token_id", 2);
        // Intentionally false to test PR #21500 Gemma 4 BOS override
        push_bool(&mut bytes, "tokenizer.ggml.add_bos_token", false);
        push_key(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            bytes.extend_from_slice(&(t.len() as u64).to_le_bytes());
            bytes.extend_from_slice(t.as_bytes());
        }
        push_key(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&(types.len() as u64).to_le_bytes());
        for ty in &types {
            bytes.extend_from_slice(&ty.to_le_bytes());
        }
        push_key(&mut bytes, "tokenizer.ggml.merges");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&(merges.len() as u64).to_le_bytes());
        for m in &merges {
            bytes.extend_from_slice(&(m.len() as u64).to_le_bytes());
            bytes.extend_from_slice(m.as_bytes());
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        let len = bytes.len() as u64;
        let mut cursor = std::io::Cursor::new(bytes);
        let insp = bawley_manifest::gguf::inspect_reader(
            &mut cursor,
            len,
            &bawley_manifest::gguf::Limits::default(),
            None,
        )
        .unwrap();

        let tok = Tokenizer::from_gguf(&insp).unwrap();
        assert_eq!(tok.model, TokenizerModel::Gemma4Bpe);
        assert!(tok.encode_is_exact());
        assert!(tok.pretokenizer_note().is_none());

        // BOS prepended via PR #21500 override; ` hi\n\n` -> [0, 8, 10]
        let ids = tok.encode(" hi\n\n", true).unwrap();
        assert_eq!(ids, vec![0, 8, 10]);
        assert_eq!(tok.decode(&ids), " hi\n\n");

        // Leading `<bos>` does not double-prepend BOS
        let ids2 = tok.encode("<bos><|turn> hi", true).unwrap();
        assert_eq!(ids2, vec![0, 3, 8]);

        // Unseen UTF-8 (`🚀`) falls back to `<0xHH>` and roundtrips
        let rocket = tok.encode(" hi 🚀", false).unwrap();
        assert_eq!(tok.decode(&rocket), " hi 🚀");

        // DecodeVocab::from_gguf matches Tokenizer::token_bytes for every ID
        let vocab = DecodeVocab::from_gguf(&insp).unwrap();
        for id in 0..tok.vocab_len() as u32 {
            assert_eq!(
                vocab.token_bytes(id),
                tok.token_bytes(id).as_slice(),
                "id {id}"
            );
        }
    }

    #[test]
    fn glm4_and_deepseek_r1_qwen_pretokenizers_are_exact() {
        for pre in [
            "glm4",
            "glm5",
            "deepseek-r1-qwen",
            "gpt-4o",
            "minimax-m2",
            "qwen4",
        ] {
            let mut insp = fixture_inspection();
            insp.metadata.retain(|kv| kv.key != "tokenizer.ggml.pre");
            insp.metadata.push(bawley_manifest::gguf::GgufKv {
                key: "tokenizer.ggml.pre".to_string(),
                value: GgufValue::String(pre.to_string()),
            });
            let tok = Tokenizer::from_gguf(&insp).unwrap();
            assert!(tok.encode_is_exact(), "pre={pre} should be exact");
            let ids = tok.encode("Hello, world! 123", false).unwrap();
            assert_eq!(tok.decode(&ids), "Hello, world! 123", "pre={pre} roundtrip");
        }
    }
}
