//! Adapters: resolved family contracts → [`ModelGraph`] (ADR-011). An
//! adapter only describes; it never executes.

use super::graph::{
    AttentionSpec, FfnSpec, GatedDeltaNetSpec, LayerSpec, MixerSpec, ModelGraph, MoeGateUpSpec,
    MtpSpec, SharedExpertSpec, Tensor,
};
use crate::model::{Qwen3Config, TensorNames};
use crate::qwen35::{Qwen35AttentionTensors, Qwen35Config, Qwen35Layout};
use chine_manifest::error::{ChineError, ErrorCode, Result};
use chine_manifest::gguf::GgufInspection;

fn t(r: &crate::qwen35::TensorRef) -> Tensor {
    Tensor { index: r.index }
}

/// Qwen3.5 hybrid (`qwen35`): Gated DeltaNet and gated full-attention
/// layers, SwiGLU FFNs, tied head unless the artifact carries `output`.
pub fn qwen35(cfg: &Qwen35Config, layout: &Qwen35Layout) -> ModelGraph {
    let layers = layout
        .layers
        .iter()
        .map(|layer| qwen35_layer(cfg, layer))
        .collect();
    let mtp = layout.mtp.as_ref().map(|m| MtpSpec {
        enorm: t(&m.enorm),
        hnorm: t(&m.hnorm),
        eh_proj: t(&m.eh_proj),
        layer: qwen35_layer(cfg, &m.layer),
        final_norm: t(&m.shared_head_norm),
    });
    qwen35_graph(cfg, layout, layers, mtp)
}

fn qwen35_layer(cfg: &Qwen35Config, layer: &crate::qwen35::Qwen35Layer) -> LayerSpec {
    let mixer = match &layer.attention {
        Qwen35AttentionTensors::Linear {
            qkv,
            gate,
            a,
            dt,
            alpha,
            beta,
            conv1d,
            norm,
            out,
        } => MixerSpec::GatedDeltaNet(GatedDeltaNetSpec {
            qkv: t(qkv),
            z: t(gate),
            alpha: t(alpha),
            beta: t(beta),
            out: t(out),
            ssm_a: t(a),
            ssm_dt: t(dt),
            ssm_norm: t(norm),
            conv1d: t(conv1d),
            channels: cfg.conv_channels() as usize,
            groups: cfg.gdn.groups as usize,
            state_size: cfg.gdn.state_size as usize,
            head_v: cfg.gdn.head_v as usize,
            dt_rank: cfg.gdn.dt_rank as usize,
            conv_kernel: cfg.gdn.conv_kernel as usize,
        }),
        Qwen35AttentionTensors::Full {
            q,
            k,
            v,
            output,
            q_norm,
            k_norm,
        } => MixerSpec::Attention(AttentionSpec {
            q: t(q),
            k: t(k),
            v: t(v),
            o: t(output),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: Some(t(q_norm)),
            k_norm: Some(t(k_norm)),
            heads: cfg.heads as usize,
            kv_heads: cfg.kv_heads as usize,
            head_dim: cfg.head_dim as usize,
            rope_dims: cfg.rope_dims as usize,
            rope_base: cfg.rope_base,
            rope_interleaved: false,
            rope_freqs: None,
            output_gate: true,
            window: None,
        }),
    };
    LayerSpec {
        pre_norm: t(&layer.attn_norm),
        mixer,
        mixer_out_norm: None,
        post_norm: t(&layer.post_attn_norm),
        ffn: FfnSpec::SwiGlu {
            gate: t(&layer.ffn_gate),
            up: t(&layer.ffn_up),
            down: t(&layer.ffn_down),
            width: cfg.ffn as usize,
        },
        ffn_out_norm: None,
    }
}

fn qwen35_graph(
    cfg: &Qwen35Config,
    layout: &Qwen35Layout,
    layers: Vec<LayerSpec>,
    mtp: Option<MtpSpec>,
) -> ModelGraph {
    ModelGraph {
        architecture: "qwen35".to_string(),
        hidden: cfg.hidden as usize,
        vocab: cfg.vocab as usize,
        eps: cfg.rms_eps,
        embedding: t(&layout.token_embd),
        embedding_scale: None,
        layers,
        final_norm: t(&layout.output_norm),
        head: layout
            .output
            .as_ref()
            .map(t)
            .unwrap_or(t(&layout.token_embd)),
        mtp,
        eos_token_id: cfg.eos_token_id,
    }
}

/// Dense Qwen3 (`qwen3`): grouped-query attention with per-head Q/K RMS
/// norms and full NeoX RoPE, no output gate, SwiGLU FFNs; tied head unless
/// the artifact carries `output`. `names` must already be resolved against
/// `insp` (every tensor present).
pub fn qwen3(cfg: &Qwen3Config, names: &TensorNames, insp: &GgufInspection) -> Result<ModelGraph> {
    if cfg.key_length != cfg.value_length {
        return Err(ChineError::new(
            ErrorCode::UnsupportedArchitecture,
            format!(
                "dense Qwen3 with key length {} != value length {} has no engine block; attention heads are square",
                cfg.key_length, cfg.value_length
            ),
        )
        .with_action("Use an artifact with equal key and value head sizes; shapes are never approximated."));
    }
    let index = |name: &str| -> Result<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
            .ok_or_else(|| {
                ChineError::new(
                    ErrorCode::UnsupportedArchitecture,
                    format!("artifact is missing required tensor {name:?} for dense Qwen3"),
                )
            })
    };
    let mut layers = Vec::with_capacity(cfg.layers as usize);
    for l in 0..cfg.layers as usize {
        layers.push(LayerSpec {
            pre_norm: index(&names.attn_norm[l])?,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&names.attn_q[l])?,
                k: index(&names.attn_k[l])?,
                v: index(&names.attn_v[l])?,
                o: index(&names.attn_output[l])?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(index(&names.attn_q_norm[l])?),
                k_norm: Some(index(&names.attn_k_norm[l])?),
                heads: cfg.heads as usize,
                kv_heads: cfg.kv_heads as usize,
                head_dim: cfg.key_length as usize,
                rope_dims: cfg.key_length as usize,
                rope_base: cfg.rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: None,
            }),
            mixer_out_norm: None,
            post_norm: index(&names.ffn_norm[l])?,
            ffn: FfnSpec::SwiGlu {
                gate: index(&names.ffn_gate[l])?,
                up: index(&names.ffn_up[l])?,
                down: index(&names.ffn_down[l])?,
                width: cfg.ffn as usize,
            },
            ffn_out_norm: None,
        });
    }
    let embedding = index(&names.token_embd)?;
    Ok(ModelGraph {
        architecture: "qwen3".to_string(),
        hidden: cfg.hidden as usize,
        vocab: cfg.vocab as usize,
        eps: cfg.rms_eps,
        embedding,
        embedding_scale: None,
        layers,
        final_norm: index(&names.output_norm)?,
        head: match &names.output {
            Some(output) => index(output)?,
            None => embedding,
        },
        mtp: None,
        eos_token_id: cfg.eos_token_id,
    })
}

/// Every `GEMMA3_SWA_PATTERN`-th layer (1-based) is a global-attention
/// layer; the others use the sliding window (llama.cpp's gemma3 pattern).
const GEMMA3_SWA_PATTERN: usize = 6;
/// RoPE base of the sliding-window layers (fixed by the architecture; the
/// artifact's `rope.freq_base` is the global layers').
const GEMMA3_SWA_ROPE_BASE: f32 = 10_000.0;

/// Gemma 3 text (`gemma3`, ADR-013): per-head Q/K RMS norms and full NeoX
/// RoPE, sliding-window layers with a global layer every sixth, sandwich
/// norms around attention and the FFN, GeGLU FFNs, embeddings scaled by
/// `sqrt(hidden)`, tied head. Variants this graph does not express exactly
/// (RoPE scaling, logit soft-capping, another layer pattern) are refused.
pub fn gemma3(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        ChineError::new(ErrorCode::UnsupportedArchitecture, what)
            .with_action("Use a Gemma 3 text artifact this graph expresses exactly; variants are never approximated.")
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("gemma3.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("gemma3 artifact lacks gemma3.{key}")))
    };
    for key in [
        "gemma3.rope.scaling.factor",
        "gemma3.final_logit_softcapping",
        "gemma3.attn_logit_softcapping",
    ] {
        if insp.get(key).is_some() {
            return Err(refuse(format!(
                "gemma3 artifact declares {key}, which this graph does not implement"
            )));
        }
    }
    if let Some(p) = insp.get("gemma3.attention.sliding_window_pattern") {
        if p.as_u64() != Some(GEMMA3_SWA_PATTERN as u64) {
            return Err(refuse(format!(
                "gemma3 sliding-window pattern {p:?} is not every {GEMMA3_SWA_PATTERN}th layer"
            )));
        }
    }
    let (layers_n, hidden, ffn) = (
        num("block_count")?,
        num("embedding_length")?,
        num("feed_forward_length")?,
    );
    let (heads, kv_heads) = (
        num("attention.head_count")?,
        num("attention.head_count_kv")?,
    );
    let (key_len, value_len) = (num("attention.key_length")?, num("attention.value_length")?);
    let window = num("attention.sliding_window")?;
    if key_len != value_len || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 || window == 0 {
        return Err(refuse(format!(
            "gemma3 attention geometry (heads {heads}, kv heads {kv_heads}, key {key_len}, value {value_len}, window {window}) has no engine block"
        )));
    }
    let eps = insp
        .get_f32("gemma3.attention.layer_norm_rms_epsilon")
        .ok_or_else(|| refuse("gemma3 artifact lacks its RMS norm epsilon".into()))?;
    let global_base = insp
        .get_f32("gemma3.rope.freq_base")
        .ok_or_else(|| refuse("gemma3 artifact lacks gemma3.rope.freq_base".into()))?;
    let index = |name: &str| -> Result<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
            .ok_or_else(|| {
                refuse(format!(
                    "artifact is missing required tensor {name:?} for gemma3"
                ))
            })
    };
    if insp.tensors.iter().any(|t| t.name == "output.weight") {
        return Err(refuse(
            "gemma3 artifact carries an untied output head; this graph ties it".into(),
        ));
    }
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token embedding is not 2-D".into()))? as usize;
    let mut layers = Vec::with_capacity(layers_n);
    for l in 0..layers_n {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let global = (l + 1) % GEMMA3_SWA_PATTERN == 0;
        layers.push(LayerSpec {
            pre_norm: index(&p("attn_norm"))?,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: Some(index(&p("attn_q_norm"))?),
                k_norm: Some(index(&p("attn_k_norm"))?),
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims: key_len,
                rope_base: if global {
                    global_base
                } else {
                    GEMMA3_SWA_ROPE_BASE
                },
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: if global { None } else { Some(window) },
            }),
            mixer_out_norm: Some(index(&p("post_attention_norm"))?),
            post_norm: index(&p("ffn_norm"))?,
            ffn: FfnSpec::GeGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: Some(index(&p("post_ffw_norm"))?),
        });
    }
    Ok(ModelGraph {
        architecture: "gemma3".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        embedding_scale: Some((hidden as f32).sqrt()),
        layers,
        final_norm: index("output_norm.weight")?,
        head: embedding,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Llama / Mistral / DeepSeek-R1-Distill-Llama (`general.architecture =
/// "llama"`): grouped-query attention with interleaved RoPE (and optional
/// `rope_freqs.weight` scaling for Llama 3.1/3.2), no per-head Q/K RMS norms,
/// SwiGLU FFNs, tied or untied output head.
pub fn llama(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        ChineError::new(ErrorCode::UnsupportedArchitecture, what)
            .with_action("Use a standard dense llama-architecture GGUF; unsupported variants are never approximated.")
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("llama.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("llama artifact lacks llama.{key}")))
    };
    if insp.get_u64("llama.expert_count").unwrap_or(0) > 0 {
        return Err(refuse(
            "llama artifact declares MoE experts (Mixtral); use a MoE adapter".into(),
        ));
    }
    let (layers_n, hidden, ffn) = (
        num("block_count")?,
        num("embedding_length")?,
        num("feed_forward_length")?,
    );
    let (heads, kv_heads) = (
        num("attention.head_count")?,
        num("attention.head_count_kv")?,
    );
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || !hidden.is_multiple_of(heads)
    {
        return Err(refuse(format!(
            "llama attention geometry (hidden {hidden}, heads {heads}, kv heads {kv_heads}) is invalid"
        )));
    }
    let default_hd = hidden / heads;
    let key_len = insp
        .get_u64("llama.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(default_hd);
    let value_len = insp
        .get_u64("llama.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(default_hd);
    if key_len != value_len || key_len == 0 {
        return Err(refuse(format!(
            "llama attention head lengths (key {key_len}, value {value_len}) must be equal and positive"
        )));
    }
    let rope_dims = insp
        .get_u64("llama.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if rope_dims == 0 || rope_dims > key_len || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "llama rope.dimension_count {rope_dims} is invalid for head_dim {key_len}"
        )));
    }
    let eps = insp
        .get_f32("llama.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-5);
    let rope_base = insp.get_f32("llama.rope.freq_base").unwrap_or(10_000.0);
    let window = insp
        .get_u64("llama.attention.sliding_window")
        .filter(|&w| w > 0)
        .map(|w| w as usize);

    let find_opt = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find_opt(name).ok_or_else(|| {
            refuse(format!(
                "artifact is missing required tensor {name:?} for llama"
            ))
        })
    };
    let rope_freqs = find_opt("rope_freqs.weight");
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token embedding is not 2-D".into()))? as usize;
    let head = find_opt("output.weight").unwrap_or(embedding);

    let mut layers = Vec::with_capacity(layers_n);
    for l in 0..layers_n {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let q_bias = find_opt(&format!("blk.{l}.attn_q.bias"));
        let k_bias = find_opt(&format!("blk.{l}.attn_k.bias"));
        let v_bias = find_opt(&format!("blk.{l}.attn_v.bias"));
        layers.push(LayerSpec {
            pre_norm: index(&p("attn_norm"))?,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias,
                k_bias,
                v_bias,
                q_norm: find_opt(&p("attn_q_norm")),
                k_norm: find_opt(&p("attn_k_norm")),
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: true,
                rope_freqs,
                output_gate: false,
                window,
            }),
            mixer_out_norm: None,
            post_norm: index(&p("ffn_norm"))?,
            ffn: FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: None,
        });
    }
    Ok(ModelGraph {
        architecture: "llama".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        embedding_scale: None,
        layers,
        final_norm: index("output_norm.weight")?,
        head,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Qwen2 / Qwen2.5 / Qwen2.5-Coder / DeepSeek-R1-Distill-Qwen
/// (`general.architecture = "qwen2"`): grouped-query attention with NeoX
/// split-half RoPE, additive QKV biases (`blk.{l}.attn_{q,k,v}.bias`),
/// SwiGLU FFNs, and tied or untied output head.
pub fn qwen2(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        ChineError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Use a standard dense qwen2/qwen2.5 GGUF; unsupported variants are never approximated.",
        )
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("qwen2.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("qwen2 artifact lacks qwen2.{key}")))
    };
    if insp.get_u64("qwen2.expert_count").unwrap_or(0) > 0 {
        return Err(refuse(
            "qwen2 artifact declares MoE experts (qwen2moe); use a MoE adapter".into(),
        ));
    }
    let (layers_n, hidden, ffn) = (
        num("block_count")?,
        num("embedding_length")?,
        num("feed_forward_length")?,
    );
    let (heads, kv_heads) = (
        num("attention.head_count")?,
        num("attention.head_count_kv")?,
    );
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || !hidden.is_multiple_of(heads)
    {
        return Err(refuse(format!(
            "qwen2 attention geometry (hidden {hidden}, heads {heads}, kv heads {kv_heads}) is invalid"
        )));
    }
    let default_hd = hidden / heads;
    let key_len = insp
        .get_u64("qwen2.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(default_hd);
    let value_len = insp
        .get_u64("qwen2.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(default_hd);
    if key_len != value_len || key_len == 0 {
        return Err(refuse(format!(
            "qwen2 attention head lengths (key {key_len}, value {value_len}) must be equal and positive"
        )));
    }
    let rope_dims = insp
        .get_u64("qwen2.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if rope_dims == 0 || rope_dims > key_len || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "qwen2 rope.dimension_count {rope_dims} is invalid for head_dim {key_len}"
        )));
    }
    let eps = insp
        .get_f32("qwen2.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);
    let rope_base = insp.get_f32("qwen2.rope.freq_base").unwrap_or(1_000_000.0);
    let window = insp
        .get_u64("qwen2.attention.sliding_window")
        .filter(|&w| w > 0)
        .map(|w| w as usize);

    let find_opt = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find_opt(name).ok_or_else(|| {
            refuse(format!(
                "artifact is missing required tensor {name:?} for qwen2"
            ))
        })
    };
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token embedding is not 2-D".into()))? as usize;
    let head = find_opt("output.weight").unwrap_or(embedding);

    let mut layers = Vec::with_capacity(layers_n);
    for l in 0..layers_n {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let q_bias = find_opt(&format!("blk.{l}.attn_q.bias"));
        let k_bias = find_opt(&format!("blk.{l}.attn_k.bias"));
        let v_bias = find_opt(&format!("blk.{l}.attn_v.bias"));
        layers.push(LayerSpec {
            pre_norm: index(&p("attn_norm"))?,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias,
                k_bias,
                v_bias,
                q_norm: find_opt(&p("attn_q_norm")),
                k_norm: find_opt(&p("attn_k_norm")),
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window,
            }),
            mixer_out_norm: None,
            post_norm: index(&p("ffn_norm"))?,
            ffn: FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: None,
        });
    }
    Ok(ModelGraph {
        architecture: "qwen2".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        embedding_scale: None,
        layers,
        final_norm: index("output_norm.weight")?,
        head,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Qwen3 Mixture-of-Experts (`qwen3moe`, ADR-014 item 6): grouped-query
/// attention with optional per-head Q/K RMS norms and full NeoX RoPE, paired
/// with exact top-K sparse MoE SwiGLU layers (plus optional shared expert when
/// all three `*_shexp.weight` tensors are present). Never drops experts.
pub fn qwen3moe(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        ChineError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Use a Qwen3-MoE GGUF artifact with stacked 3-D expert tensors (ffn_*_exps.weight).",
        )
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("qwen3moe.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("qwen3moe artifact lacks qwen3moe.{key}")))
    };
    let layers_n = num("block_count")?;
    let hidden = num("embedding_length")?;
    let heads = num("attention.head_count")?;
    let kv_heads = num("attention.head_count_kv")?;
    let expert_count = num("expert_count")?;
    let expert_used = num("expert_used_count")?;
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
        return Err(refuse(format!(
            "qwen3moe invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "qwen3moe invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let default_head_dim = hidden / heads;
    let key_len = insp
        .get_u64("qwen3moe.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(default_head_dim);
    let value_len = insp
        .get_u64("qwen3moe.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len || key_len == 0 {
        return Err(refuse(format!(
            "qwen3moe key_length {key_len} != value_length {value_len}"
        )));
    }
    let exp_ffn = insp
        .get_u64("qwen3moe.expert_feed_forward_length")
        .or_else(|| insp.get_u64("qwen3moe.feed_forward_length"))
        .map(|v| v as usize)
        .ok_or_else(|| refuse("qwen3moe artifact lacks feed_forward_length".into()))?;
    let shared_ffn = insp
        .get_u64("qwen3moe.expert_shared_feed_forward_length")
        .map(|v| v as usize)
        .unwrap_or(exp_ffn);
    let norm_topk_prob = insp
        .get("qwen3moe.expert_weights_norm")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let eps = insp
        .get("qwen3moe.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let rope_base = insp
        .get("qwen3moe.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1_000_000.0);
    let rope_dims = insp
        .get_u64("qwen3moe.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("qwen3moe artifact is missing tensor {name:?}")))
    };
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token_embd.weight is not 2-D".into()))? as usize;
    let head = find("output.weight").unwrap_or(embedding);

    let mut layers = Vec::with_capacity(layers_n);
    for l in 0..layers_n {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let shared = match (
            find(&p("ffn_gate_shexp")),
            find(&p("ffn_up_shexp")),
            find(&p("ffn_down_shexp")),
        ) {
            (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                gate,
                up,
                down,
                width: shared_ffn,
                gate_inp: find(&p("ffn_gate_inp_shexp")),
            }),
            _ => None,
        };
        let ffn = if let Some(router) = find(&p("ffn_gate_inp")) {
            let gate_up = if let Some(merged) = find(&p("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&p("ffn_gate_exps"))?,
                    up: index(&p("ffn_up_exps"))?,
                }
            };
            FfnSpec::Moe {
                router,
                gate_up,
                down_exps: index(&p("ffn_down_exps"))?,
                expert_count,
                expert_used,
                width: exp_ffn,
                norm_topk_prob,
                shared,
            }
        } else {
            // Hybrid MoE checkpoints can keep dense SwiGLU on leading layers.
            let dense_ffn = insp
                .get_u64("qwen3moe.feed_forward_length")
                .map(|v| v as usize)
                .unwrap_or(exp_ffn);
            FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: dense_ffn,
            }
        };
        layers.push(LayerSpec {
            pre_norm: index(&p("attn_norm"))?,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                q_norm: find(&p("attn_q_norm")),
                k_norm: find(&p("attn_k_norm")),
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: None,
            }),
            mixer_out_norm: None,
            post_norm: index(&p("ffn_norm"))?,
            ffn,
            ffn_out_norm: None,
        });
    }
    Ok(ModelGraph {
        architecture: "qwen3moe".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        embedding_scale: None,
        layers,
        final_norm: index("output_norm.weight")?,
        head,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Qwen3.5 / Qwen3.6 hybrid Mixture-of-Experts (`qwen35moe`): 3:1 Gated
/// DeltaNet linear attention + gated full attention (per-head Q/K RMSNorm,
/// partial NeoX RoPE, sigmoid output gate) paired with exact top-K sparse
/// MoE SwiGLU layers (split `ffn_{gate,up}_exps` or merged `ffn_gate_up_exps`)
/// and sigmoid-gated shared expert (`ffn_gate_inp_shexp`), plus optional
/// trailing MTP block. Derived verbatim from `llama.cpp/src/models/qwen35moe.cpp`.
pub fn qwen35moe(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        ChineError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Use a Qwen3.5/Qwen3.6 MoE GGUF artifact (general.architecture = qwen35moe).",
        )
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("qwen35moe.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("qwen35moe artifact lacks qwen35moe.{key}")))
    };
    let block_count = num("block_count")?;
    let nextn = insp.get_u64("qwen35moe.nextn_predict_layers").unwrap_or(0) as usize;
    if block_count <= nextn {
        return Err(refuse(format!(
            "qwen35moe block_count {block_count} <= nextn_predict_layers {nextn}"
        )));
    }
    let layers_n = block_count - nextn;
    let hidden = num("embedding_length")?;
    let heads = num("attention.head_count")?;
    let kv_heads = num("attention.head_count_kv")?;
    let key_len = num("attention.key_length")?;
    let value_len = insp
        .get_u64("qwen35moe.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || key_len == 0
        || key_len != value_len
    {
        return Err(refuse(format!(
            "qwen35moe invalid attention geometry: heads {heads}, kv_heads {kv_heads}, key {key_len}, value {value_len}"
        )));
    }
    let rope_dims = insp
        .get_u64("qwen35moe.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if rope_dims == 0 || rope_dims > key_len || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "qwen35moe invalid rope.dimension_count {rope_dims} for head_dim {key_len}"
        )));
    }
    let rope_base = insp
        .get_f32("qwen35moe.rope.freq_base")
        .unwrap_or(10_000_000.0);
    let eps = insp
        .get_f32("qwen35moe.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);

    // Gated DeltaNet parameters.
    let ssm_conv_kernel = num("ssm.conv_kernel")?;
    let ssm_inner = num("ssm.inner_size")?;
    let ssm_state_size = num("ssm.state_size")?;
    let ssm_dt_rank = num("ssm.time_step_rank")?;
    let ssm_groups = num("ssm.group_count")?;
    if ssm_conv_kernel == 0
        || ssm_inner == 0
        || ssm_state_size == 0
        || ssm_dt_rank == 0
        || ssm_groups == 0
        || !ssm_inner.is_multiple_of(ssm_dt_rank)
    {
        return Err(refuse(format!(
            "qwen35moe invalid GDN parameters: inner={ssm_inner}, dt_rank={ssm_dt_rank}, state={ssm_state_size}, groups={ssm_groups}, conv={ssm_conv_kernel}"
        )));
    }
    let head_v = ssm_inner / ssm_dt_rank;
    let conv_channels = ssm_inner + 2 * ssm_groups * ssm_state_size;

    // MoE parameters.
    let expert_count = num("expert_count")?;
    let expert_used = num("expert_used_count")?;
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "qwen35moe invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let exp_ffn = insp
        .get_u64("qwen35moe.expert_feed_forward_length")
        .or_else(|| {
            insp.get_u64("qwen35moe.feed_forward_length")
                .map(|ff| ff / expert_used as u64)
        })
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .ok_or_else(|| refuse("qwen35moe artifact lacks expert_feed_forward_length".into()))?;
    let shared_ffn = insp
        .get_u64("qwen35moe.expert_shared_feed_forward_length")
        .or_else(|| insp.get_u64("qwen35moe.feed_forward_length"))
        .map(|v| v as usize)
        .unwrap_or(exp_ffn);
    let norm_topk_prob = insp
        .get("qwen35moe.expert_weights_norm")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    // Authoritative per-layer recurrent vs full-attention map (matches llama.cpp qwen35moe.cpp).
    let is_recr: Vec<bool> = match insp.get("qwen35moe.attention.recurrent_layers") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                refuse("qwen35moe.attention.recurrent_layers must be an array".into())
            })?;
            if arr.len() < layers_n {
                return Err(refuse(format!(
                    "qwen35moe.attention.recurrent_layers has {} entries, need at least {layers_n}",
                    arr.len()
                )));
            }
            let mut flags = Vec::with_capacity(layers_n);
            for item in arr.iter().take(layers_n) {
                let flag = item
                    .as_bool()
                    .or_else(|| item.as_u64().map(|n| n != 0))
                    .ok_or_else(|| {
                        refuse("qwen35moe.attention.recurrent_layers entry is not bool/int".into())
                    })?;
                flags.push(flag);
            }
            flags
        }
        None => {
            let interval = insp
                .get_u64("qwen35moe.full_attention_interval")
                .unwrap_or(4) as usize;
            if interval == 0 {
                return Err(refuse(
                    "qwen35moe.full_attention_interval must be positive".into(),
                ));
            }
            (0..layers_n).map(|i| (i + 1) % interval != 0).collect()
        }
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("qwen35moe artifact is missing tensor {name:?}")))
    };
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token_embd.weight is not 2-D".into()))? as usize;
    let head = find("output.weight").unwrap_or(embedding);
    let output_norm = index("output_norm.weight")?;

    let build_moe_ffn = |l: usize| -> Result<FfnSpec> {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let router = index(&p("ffn_gate_inp"))?;
        let gate_up = if let Some(merged) = find(&p("ffn_gate_up_exps")) {
            MoeGateUpSpec::Merged(merged)
        } else {
            MoeGateUpSpec::Split {
                gate: index(&p("ffn_gate_exps"))?,
                up: index(&p("ffn_up_exps"))?,
            }
        };
        let down_exps = index(&p("ffn_down_exps"))?;
        let shared = match (
            find(&p("ffn_gate_shexp")),
            find(&p("ffn_up_shexp")),
            find(&p("ffn_down_shexp")),
        ) {
            (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                gate,
                up,
                down,
                width: shared_ffn,
                gate_inp: find(&p("ffn_gate_inp_shexp")),
            }),
            _ => None,
        };
        Ok(FfnSpec::Moe {
            router,
            gate_up,
            down_exps,
            expert_count,
            expert_used,
            width: exp_ffn,
            norm_topk_prob,
            shared,
        })
    };

    let build_full_attn = |l: usize| -> Result<MixerSpec> {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        Ok(MixerSpec::Attention(AttentionSpec {
            q: index(&p("attn_q"))?,
            k: index(&p("attn_k"))?,
            v: index(&p("attn_v"))?,
            o: index(&p("attn_output"))?,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: Some(index(&p("attn_q_norm"))?),
            k_norm: Some(index(&p("attn_k_norm"))?),
            heads,
            kv_heads,
            head_dim: key_len,
            rope_dims,
            rope_base,
            rope_interleaved: false,
            rope_freqs: None,
            output_gate: true,
            window: None,
        }))
    };

    let mut layers = Vec::with_capacity(layers_n);
    for (l, &recr) in is_recr.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mixer = if recr {
            MixerSpec::GatedDeltaNet(GatedDeltaNetSpec {
                qkv: index(&p("attn_qkv.weight"))?,
                z: index(&p("attn_gate.weight"))?,
                alpha: index(&p("ssm_alpha.weight"))?,
                beta: index(&p("ssm_beta.weight"))?,
                out: index(&p("ssm_out.weight"))?,
                ssm_a: index(&p("ssm_a"))?,
                ssm_dt: index(&p("ssm_dt.bias"))?,
                ssm_norm: index(&p("ssm_norm.weight"))?,
                conv1d: index(&p("ssm_conv1d.weight"))?,
                channels: conv_channels,
                groups: ssm_groups,
                state_size: ssm_state_size,
                head_v,
                dt_rank: ssm_dt_rank,
                conv_kernel: ssm_conv_kernel,
            })
        } else {
            build_full_attn(l)?
        };
        let post_norm = find(&p("post_attention_norm.weight"))
            .or_else(|| find(&p("ffn_norm.weight")))
            .ok_or_else(|| {
                refuse(format!(
                    "qwen35moe layer {l} lacks post_attention_norm.weight"
                ))
            })?;
        layers.push(LayerSpec {
            pre_norm: index(&p("attn_norm.weight"))?,
            mixer,
            mixer_out_norm: None,
            post_norm,
            ffn: build_moe_ffn(l)?,
            ffn_out_norm: None,
        });
    }

    // Optional single trailing MTP block (full attention + MoE FFN),
    // skipped cleanly if the artifact trims draft vocab via `d2t`.
    let mtp = if nextn == 1
        && find("d2t").is_none()
        && find(&format!("blk.{layers_n}.nextn.eh_proj.weight")).is_some()
    {
        let l = layers_n;
        let p = |s: &str| format!("blk.{l}.{s}");
        let post_norm = find(&p("post_attention_norm.weight"))
            .or_else(|| find(&p("ffn_norm.weight")))
            .ok_or_else(|| {
                refuse(format!(
                    "qwen35moe MTP block {l} lacks post_attention_norm.weight"
                ))
            })?;
        let final_norm = find(&p("nextn.shared_head_norm.weight")).unwrap_or(output_norm);
        Some(MtpSpec {
            enorm: index(&p("nextn.enorm.weight"))?,
            hnorm: index(&p("nextn.hnorm.weight"))?,
            eh_proj: index(&p("nextn.eh_proj.weight"))?,
            layer: LayerSpec {
                pre_norm: index(&p("attn_norm.weight"))?,
                mixer: build_full_attn(l)?,
                mixer_out_norm: None,
                post_norm,
                ffn: build_moe_ffn(l)?,
                ffn_out_norm: None,
            },
            final_norm,
        })
    } else {
        None
    };

    Ok(ModelGraph {
        architecture: "qwen35moe".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        embedding_scale: None,
        layers,
        final_norm: output_norm,
        head,
        mtp,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}
