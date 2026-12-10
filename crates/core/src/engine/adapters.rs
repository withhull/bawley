//! Adapters: resolved family contracts → [`ModelGraph`] (ADR-011). An
//! adapter only describes; it never executes.

use super::graph::{
    AttentionSpec, Dsv41EngramGlobalSpec, Dsv41EngramLayerSpec, Dsv4AttnSpec, Dsv4CompSpec,
    FfnSpec, GatedDeltaNetSpec, GluActivation, HcBlockSpec, HcHeadSpec, HyperConnDownSpec,
    HyperConnSpec, LayerSpec, MixerSpec, ModelGraph, MoeActivation, MoeGateUpSpec, MoeGating,
    MtpSpec, PleSpec, QsaIndexerSpec, SharedExpertSpec, SinkhornHcSpec, Tensor,
};
use crate::model::{Qwen3Config, TensorNames};
use crate::qwen35::{Qwen35AttentionTensors, Qwen35Config, Qwen35Layout};
use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::gguf::GgufInspection;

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
            qkv_z: None,
            alpha: t(alpha),
            beta: t(beta),
            beta_alpha: None,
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
            output_gate_sigmoid: false,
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
            o_bias: None,
            q_norm: Some(t(q_norm)),
            k_norm: Some(t(k_norm)),
            v_norm_unweighted: false,
            attn_sinks: None,
            attn_scale: None,
            kv_source_layer: None,
            heads: cfg.heads as usize,
            kv_heads: cfg.kv_heads as usize,
            head_dim: cfg.head_dim as usize,
            rope_dims: cfg.rope_dims as usize,
            rope_base: cfg.rope_base,
            rope_interleaved: false,
            rope_freqs: None,
            output_gate: true,
            window: None,
            qsa: None,
            msa: None,
        }),
    };
    LayerSpec {
        pre_norm: Some(t(&layer.attn_norm)),
        hc_attn: None,
        mixer,
        mixer_out_norm: None,
        post_norm: Some(t(&layer.post_attn_norm)),
        hc_ffn: None,
        ffn: FfnSpec::SwiGlu {
            gate: t(&layer.ffn_gate),
            up: t(&layer.ffn_up),
            down: t(&layer.ffn_down),
            width: cfg.ffn as usize,
        },
        ffn_out_norm: None,
        gemma4_ple_layer: None,
        dsv41_engram_layer: None,
        out_scale: None,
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
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(t(&layout.output_norm)),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head: layout
            .output
            .as_ref()
            .map(t)
            .unwrap_or(t(&layout.token_embd)),
        vocab_unpadded: None,
        final_logit_softcap: None,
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
        return Err(BawleyError::new(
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
                BawleyError::new(
                    ErrorCode::UnsupportedArchitecture,
                    format!("artifact is missing required tensor {name:?} for dense Qwen3"),
                )
            })
    };
    let mut layers = Vec::with_capacity(cfg.layers as usize);
    for l in 0..cfg.layers as usize {
        layers.push(LayerSpec {
            pre_norm: Some(index(&names.attn_norm[l])?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&names.attn_q[l])?,
                k: index(&names.attn_k[l])?,
                v: index(&names.attn_v[l])?,
                o: index(&names.attn_output[l])?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&names.attn_q_norm[l])?),
                k_norm: Some(index(&names.attn_k_norm[l])?),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads: cfg.heads as usize,
                kv_heads: cfg.kv_heads as usize,
                head_dim: cfg.key_length as usize,
                rope_dims: cfg.key_length as usize,
                rope_base: cfg.rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&names.ffn_norm[l])?),
            hc_ffn: None,
            ffn: FfnSpec::SwiGlu {
                gate: index(&names.ffn_gate[l])?,
                up: index(&names.ffn_up[l])?,
                down: index(&names.ffn_down[l])?,
                width: cfg.ffn as usize,
            },
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    let embedding = index(&names.token_embd)?;
    Ok(ModelGraph {
        architecture: "qwen3".to_string(),
        hidden: cfg.hidden as usize,
        vocab: cfg.vocab as usize,
        eps: cfg.rms_eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(index(&names.output_norm)?),
        hc_head: None,
        ple: None,
        head: match &names.output {
            Some(output) => index(output)?,
            None => embedding,
        },
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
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
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what)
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
            pre_norm: Some(index(&p("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&p("attn_q_norm"))?),
                k_norm: Some(index(&p("attn_k_norm"))?),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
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
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: Some(index(&p("post_attention_norm"))?),
            post_norm: Some(index(&p("ffn_norm"))?),
            hc_ffn: None,
            ffn: FfnSpec::GeGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: Some(index(&p("post_ffw_norm"))?),
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "gemma3".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: Some((hidden as f32).sqrt()),
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(index("output_norm.weight")?),
        hc_head: None,
        ple: None,
        head: embedding,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Google Gemma 4 (`general.architecture = "gemma4"`): E2B, E4B, 12B,
/// 26B-A4B MoE, and 31B, derived verbatim from `llama.cpp b13122` (`gemma4.cpp`).
/// Supports heterogeneous SWA vs. full-attention head dimensions, proportional
/// RoPE (`rope_freqs.weight`), shared KV layers (`shared_kv_layers`), optional
/// `attn_v` aliasing `attn_k`, unweighted V-RMSNorm, `attn_scale = 1.0`,
/// sandwich norms, off-GPU Per-Layer Embeddings (PLE), double-wide MLPs,
/// parallel shared GeGLU + routed GeGLU MoE (`26B-A4B`), per-layer output
/// scale, and final logit softcapping.
pub fn gemma4(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Confirm the artifact with 'bawley inspect'; Gemma 4 parameters are never guessed.",
        )
    };
    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("gemma4 artifact is missing positive {key:?}")))
    };

    let n_layers = req_u64("gemma4.block_count")?;
    let hidden = req_u64("gemma4.embedding_length")?;
    let eps = insp
        .get("gemma4.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let swa_window = insp
        .get_u64("gemma4.attention.sliding_window")
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    let swa_pattern: Vec<bool> = match insp.get("gemma4.attention.sliding_window_pattern") {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if arr.len() >= n_layers => arr
            .iter()
            .take(n_layers)
            .map(|v| match v {
                bawley_manifest::gguf::GgufValue::Bool(b) => Ok(*b),
                other => Err(refuse(format!(
                    "gemma4.attention.sliding_window_pattern entry must be bool, got {}",
                    other.type_name()
                ))),
            })
            .collect::<Result<Vec<_>>>()?,
        _ => {
            return Err(refuse(
                "gemma4 artifact is missing boolean array gemma4.attention.sliding_window_pattern"
                    .into(),
            ));
        }
    };
    let n_kv_shared = insp
        .get_u64("gemma4.attention.shared_kv_layers")
        .unwrap_or(0) as usize;
    if n_kv_shared >= n_layers {
        return Err(refuse(format!(
            "gemma4.attention.shared_kv_layers ({n_kv_shared}) must be < block_count ({n_layers})"
        )));
    }
    let n_layer_kv_from_start = n_layers - n_kv_shared;

    let key_len_full_opt = insp
        .get_u64("gemma4.attention.key_length")
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    let key_len_swa_opt = insp
        .get_u64("gemma4.attention.key_length_swa")
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    let rope_base_full = insp
        .get("gemma4.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1_000_000.0);
    let rope_base_swa = insp
        .get("gemma4.rope.freq_base_swa")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10_000.0);
    let rope_dims_full_opt = insp
        .get_u64("gemma4.rope.dimension_count")
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    let rope_dims_swa_opt = insp
        .get_u64("gemma4.rope.dimension_count_swa")
        .filter(|&v| v > 0)
        .map(|v| v as usize);
    let embd_per_layer = insp
        .get_u64("gemma4.embedding_length_per_layer_input")
        .unwrap_or(0) as usize;
    let final_logit_softcap = insp
        .get("gemma4.final_logit_softcapping")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0);

    let expert_count_meta = insp.get_u64("gemma4.expert_count").unwrap_or(0) as usize;
    let expert_used_meta = insp.get_u64("gemma4.expert_used_count").unwrap_or(0) as usize;

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("gemma4 artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "gemma4 token_embd.weight is missing vocab dim".into(),
        ));
    }

    let gemma4_ple = if embd_per_layer > 0 {
        Some(super::graph::Gemma4PleGlobalSpec {
            tok_embd: index("per_layer_token_embd.weight")?,
            model_proj: index("per_layer_model_proj.weight")?,
            proj_norm: index("per_layer_proj_norm.weight")?,
            embd_per_layer,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &is_swa) in swa_pattern.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let heads = get_u64_at("gemma4.attention.head_count", l)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                refuse(format!(
                    "gemma4 artifact is missing positive attention.head_count for layer {l}"
                ))
            })?;
        let kv_heads = get_u64_at("gemma4.attention.head_count_kv", l)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                refuse(format!(
                    "gemma4 artifact is missing positive attention.head_count_kv for layer {l}"
                ))
            })?;
        let key_len_full = key_len_full_opt.unwrap_or(hidden / heads);
        let key_len_swa = key_len_swa_opt.unwrap_or(key_len_full);
        let head_dim = if is_swa { key_len_swa } else { key_len_full };
        let rope_dims = if is_swa {
            rope_dims_swa_opt.unwrap_or(head_dim).min(head_dim)
        } else {
            rope_dims_full_opt.unwrap_or(head_dim).min(head_dim)
        };
        let has_kv = l < n_layer_kv_from_start;
        let kv_source_layer = if has_kv {
            None
        } else {
            let src_idx = (0..n_layer_kv_from_start)
                .rev()
                .find(|&j| swa_pattern[j] == is_swa)
                .ok_or_else(|| {
                    refuse(format!(
                        "gemma4 shared-KV layer {l} (is_swa={is_swa}) has no preceding KV-owning layer of the same attention type"
                    ))
                })?;
            Some(src_idx)
        };

        let q = index(&pw("attn_q"))?;
        let (k, v, k_norm) = if has_kv {
            let kt = index(&pw("attn_k"))?;
            let vt = find(&pw("attn_v")).unwrap_or(kt);
            let kn = index(&pw("attn_k_norm"))?;
            (kt, vt, Some(kn))
        } else {
            (q, q, None)
        };
        let rope_freqs = if !is_swa {
            find(&pw("rope_freqs")).or_else(|| find("rope_freqs.weight"))
        } else {
            None
        };

        let ffn_gate = index(&pw("ffn_gate"))?;
        let ffn_up = index(&pw("ffn_up"))?;
        let ffn_down = index(&pw("ffn_down"))?;
        let ffn_width = get_u64_at("gemma4.feed_forward_length", l)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| insp.tensors[ffn_gate.index].dims[1] as usize);

        let ffn = if let Some(router) = find(&pw("ffn_gate_inp")) {
            let expert_count = if expert_count_meta > 0 {
                expert_count_meta
            } else {
                insp.tensors[router.index].dims[1] as usize
            };
            let expert_used = if expert_used_meta > 0 {
                expert_used_meta
            } else {
                return Err(refuse(
                    "gemma4 MoE artifact is missing positive gemma4.expert_used_count".into(),
                ));
            };
            let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&pw("ffn_gate_exps"))?,
                    up: index(&pw("ffn_up_exps"))?,
                }
            };
            let down_exps = index(&pw("ffn_down_exps"))?;
            let exp_width = get_u64_at("gemma4.expert_feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
            FfnSpec::Moe {
                router,
                router_bias: None,
                router_scale: Some(index(&format!("blk.{l}.ffn_gate_inp.scale"))?),
                tid2eid: None,
                gate_up,
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: find(&format!("blk.{l}.ffn_down_exps.scale")),
                moe_pre_norm: Some(index(&pw("pre_ffw_norm_2"))?),
                moe_out_norm: Some(index(&pw("post_ffw_norm_2"))?),
                expert_count,
                expert_used,
                width: exp_width,
                gating: MoeGating::Softmax,
                activation: MoeActivation::GeluTanh,
                exp_probs_bias: None,
                norm_topk_prob: true,
                weights_norm_eps: 0.0,
                weights_scale: 1.0,
                shared: Some(SharedExpertSpec {
                    gate: ffn_gate,
                    up: ffn_up,
                    down: ffn_down,
                    gate_inp: None,
                    activation: GluActivation::GeluTanh,
                    out_norm: Some(index(&pw("post_ffw_norm_1"))?),
                    width: ffn_width,
                }),
            }
        } else {
            FfnSpec::GeGlu {
                gate: ffn_gate,
                up: ffn_up,
                down: ffn_down,
                width: ffn_width,
            }
        };

        let gemma4_ple_layer = if embd_per_layer > 0 {
            Some(super::graph::Gemma4PleLayerSpec {
                inp_gate: index(&pw("inp_gate"))?,
                proj: index(&pw("proj"))?,
                post_norm: index(&pw("post_norm"))?,
            })
        } else {
            None
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q,
                k,
                v,
                o: index(&pw("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&pw("attn_q_norm"))?),
                k_norm,
                v_norm_unweighted: has_kv,
                attn_sinks: None,
                attn_scale: Some(1.0),
                kv_source_layer,
                heads,
                kv_heads,
                head_dim,
                rope_dims,
                rope_base: if is_swa {
                    rope_base_swa
                } else {
                    rope_base_full
                },
                rope_interleaved: false,
                rope_freqs,
                output_gate: false,
                window: if is_swa { swa_window } else { None },
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: Some(index(&pw("post_attention_norm"))?),
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: Some(index(&pw("post_ffw_norm"))?),
            gemma4_ple_layer,
            dsv41_engram_layer: None,
            out_scale: find(&pw("layer_output_scale")),
        });
    }

    Ok(ModelGraph {
        architecture: "gemma4".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: Some((hidden as f32).sqrt()),
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        head,
        gemma4_ple,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap,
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
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what)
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
            pre_norm: Some(index(&p("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias,
                k_bias,
                v_bias,
                o_bias: None,
                q_norm: find_opt(&p("attn_q_norm")),
                k_norm: find_opt(&p("attn_k_norm")),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: true,
                rope_freqs,
                output_gate: false,
                window,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&p("ffn_norm"))?),
            hc_ffn: None,
            ffn: FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "llama".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(index("output_norm.weight")?),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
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
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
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
            pre_norm: Some(index(&p("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias,
                k_bias,
                v_bias,
                o_bias: None,
                q_norm: find_opt(&p("attn_q_norm")),
                k_norm: find_opt(&p("attn_k_norm")),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&p("ffn_norm"))?),
            hc_ffn: None,
            ffn: FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate"))?,
                up: index(&p("ffn_up"))?,
                down: index(&p("ffn_down"))?,
                width: ffn,
            },
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "qwen2".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(index("output_norm.weight")?),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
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
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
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
                activation: GluActivation::Silu,
                out_norm: None,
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
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps: index(&p("ffn_down_exps"))?,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_ffn,
                gating: MoeGating::Softmax,
                activation: MoeActivation::Silu,
                exp_probs_bias: None,
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale: 1.0,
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
            pre_norm: Some(index(&p("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q"))?,
                k: index(&p("attn_k"))?,
                v: index(&p("attn_v"))?,
                o: index(&p("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: find(&p("attn_q_norm")),
                k_norm: find(&p("attn_k_norm")),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&p("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "qwen3moe".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(index("output_norm.weight")?),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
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
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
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
                activation: GluActivation::Silu,
                out_norm: None,
            }),
            _ => None,
        };
        Ok(FfnSpec::Moe {
            router,
            router_bias: None,
            router_scale: None,
            tid2eid: None,
            gate_up,
            down_exps,
            gate_exps_bias: None,
            up_exps_bias: None,
            down_exps_bias: None,
            down_exps_scale: None,
            moe_pre_norm: None,
            moe_out_norm: None,
            expert_count,
            expert_used,
            width: exp_ffn,
            gating: MoeGating::Softmax,
            activation: MoeActivation::Silu,
            exp_probs_bias: None,
            norm_topk_prob,
            weights_norm_eps: 0.0,
            weights_scale: 1.0,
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
            o_bias: None,
            q_norm: Some(index(&p("attn_q_norm"))?),
            k_norm: Some(index(&p("attn_k_norm"))?),
            v_norm_unweighted: false,
            attn_sinks: None,
            attn_scale: None,
            kv_source_layer: None,
            heads,
            kv_heads,
            head_dim: key_len,
            rope_dims,
            rope_base,
            rope_interleaved: false,
            rope_freqs: None,
            output_gate: true,
            window: None,
            qsa: None,
            msa: None,
        }))
    };

    let mut layers = Vec::with_capacity(layers_n);
    for (l, &recr) in is_recr.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mixer = if recr {
            MixerSpec::GatedDeltaNet(GatedDeltaNetSpec {
                qkv: index(&p("attn_qkv.weight"))?,
                z: index(&p("attn_gate.weight"))?,
                qkv_z: None,
                alpha: index(&p("ssm_alpha.weight"))?,
                beta: index(&p("ssm_beta.weight"))?,
                beta_alpha: None,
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
                output_gate_sigmoid: false,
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
            pre_norm: Some(index(&p("attn_norm.weight"))?),
            hc_attn: None,
            mixer,
            mixer_out_norm: None,
            post_norm: Some(post_norm),
            hc_ffn: None,
            ffn: build_moe_ffn(l)?,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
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
                pre_norm: Some(index(&p("attn_norm.weight"))?),
                hc_attn: None,
                mixer: build_full_attn(l)?,
                mixer_out_norm: None,
                post_norm: Some(post_norm),
                hc_ffn: None,
                ffn: build_moe_ffn(l)?,
                ffn_out_norm: None,
                gemma4_ple_layer: None,
                dsv41_engram_layer: None,
                out_scale: None,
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
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(output_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Qwen3.8 / Qwen4 (`qwen4exp`, derived verbatim from `llama.cpp/src/models/qwen4exp.cpp`):
/// - Hyper-Connections (`hc_count >= 2` parallel residual streams, low-rank gated mixing,
///   `2 * sigmoid(inject)` scatter combine, final `output_hc_*` head mixer with no `output_norm`),
/// - 3:1 hybrid Gated DeltaNet (sigmoid output gate, optional merged `attn_qkv_gate` and
///   `ssm_beta_alpha`) + Qwen Sparse Attention (QSA block-pooled lightning indexer),
/// - Exact top-K sparse MoE (split or merged `ffn_gate_up_exps`) + sigmoid-gated shared expert
///   (or dense SwiGLU when `expert_count == 0`),
/// - Optional off-GPU host-streamed Per-Layer N-Gram Embeddings (`per_layer_token_embd.weight`).
pub fn qwen4exp(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what)
            .with_action("Use a Qwen3.8/Qwen4 GGUF artifact (general.architecture = qwen4exp).")
    };
    let num = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("qwen4exp.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("qwen4exp artifact lacks qwen4exp.{key}")))
    };
    let block_count = num("block_count")?;
    let nextn = insp.get_u64("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
    if block_count <= nextn {
        return Err(refuse(format!(
            "qwen4exp block_count {block_count} <= nextn_predict_layers {nextn}"
        )));
    }
    let layers_n = block_count - nextn;
    let hidden = num("embedding_length")?;
    let heads = num("attention.head_count")?;
    let kv_heads = num("attention.head_count_kv")?;
    let key_len = num("attention.key_length")?;
    let value_len = insp
        .get_u64("qwen4exp.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || key_len == 0
        || key_len != value_len
    {
        return Err(refuse(format!(
            "qwen4exp invalid attention geometry: heads {heads}, kv_heads {kv_heads}, key {key_len}, value {value_len}"
        )));
    }
    let rope_dims = insp
        .get_u64("qwen4exp.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if rope_dims == 0 || rope_dims > key_len || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "qwen4exp invalid rope.dimension_count {rope_dims} for head_dim {key_len}"
        )));
    }
    let rope_base = insp
        .get_f32("qwen4exp.rope.freq_base")
        .unwrap_or(10_000_000.0);
    let eps = insp
        .get_f32("qwen4exp.attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-6);

    // Hyper-Connections parameters.
    let hc_count = num("hyper_connection.count")?;
    let hc_low_rank = num("hyper_connection.low_rank")?;
    if hc_count <= 1 || hc_low_rank == 0 {
        return Err(refuse(format!(
            "qwen4exp requires hyper_connection.count > 1 and low_rank > 0 (got count={hc_count}, low_rank={hc_low_rank})"
        )));
    }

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
        || ssm_state_size * ssm_dt_rank != ssm_inner
    {
        return Err(refuse(format!(
            "qwen4exp invalid GDN parameters: inner={ssm_inner}, dt_rank={ssm_dt_rank}, state={ssm_state_size}, groups={ssm_groups}, conv={ssm_conv_kernel}"
        )));
    }
    let head_v = ssm_state_size;
    let conv_channels = ssm_state_size * ssm_groups * 2 + head_v * ssm_dt_rank;

    // QSA indexer parameters.
    let idx_n_head = num("attention.indexer.head_count")?;
    let idx_head_dim = num("attention.indexer.key_length")?;
    let idx_top_k = num("attention.indexer.top_k")?;
    if idx_n_head == 0 || idx_head_dim == 0 || idx_top_k == 0 {
        return Err(refuse(
            "qwen4exp indexer parameters must be positive".into(),
        ));
    }
    let compress_ratios: Vec<usize> = match insp.get("qwen4exp.attention.compress_ratios") {
        Some(v) => {
            if let Some(arr) = v.as_array() {
                (0..layers_n)
                    .map(|i| arr.get(i).and_then(|x| x.as_u64()).unwrap_or(0) as usize)
                    .collect()
            } else if let Some(scalar) = v.as_u64() {
                vec![scalar as usize; layers_n]
            } else {
                vec![0; layers_n]
            }
        }
        None => vec![0; layers_n],
    };
    for &r in &compress_ratios {
        if r == 1 || (r > 0 && !idx_top_k.is_multiple_of(r)) {
            return Err(refuse(format!(
                "qwen4exp compress_ratio {r} must be 0 or > 1 dividing indexer.top_k ({idx_top_k})"
            )));
        }
    }

    // Authoritative recurrent vs attention layer map.
    let is_recr: Vec<bool> = match insp.get("qwen4exp.attention.recurrent_layers") {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| {
                refuse("qwen4exp.attention.recurrent_layers must be an array".into())
            })?;
            if arr.len() < layers_n {
                return Err(refuse(format!(
                    "qwen4exp.attention.recurrent_layers has {} entries, need at least {layers_n}",
                    arr.len()
                )));
            }
            let mut flags = Vec::with_capacity(layers_n);
            for item in arr.iter().take(layers_n) {
                let flag = item
                    .as_bool()
                    .or_else(|| item.as_u64().map(|n| n != 0))
                    .ok_or_else(|| {
                        refuse("qwen4exp.attention.recurrent_layers entry is not bool/int".into())
                    })?;
                flags.push(flag);
            }
            flags
        }
        None => {
            let interval = insp
                .get_u64("qwen4exp.full_attention_interval")
                .unwrap_or(4) as usize;
            if interval == 0 {
                return Err(refuse(
                    "qwen4exp.full_attention_interval must be positive".into(),
                ));
            }
            (0..layers_n).map(|i| (i + 1) % interval != 0).collect()
        }
    };

    // MoE parameters (0 = dense SwiGLU variant).
    let expert_count = insp.get_u64("qwen4exp.expert_count").unwrap_or(0) as usize;
    let expert_used = insp.get_u64("qwen4exp.expert_used_count").unwrap_or(0) as usize;
    if expert_count > 0 && (expert_used == 0 || expert_used > expert_count) {
        return Err(refuse(format!(
            "qwen4exp invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let exp_ffn_for = |il: usize| -> Result<usize> {
        if let Some(v) = insp.get("qwen4exp.expert_feed_forward_length") {
            if let Some(arr) = v.as_array() {
                if let Some(n) = arr.get(il).and_then(|x| x.as_u64()).filter(|&n| n > 0) {
                    return Ok(n as usize);
                }
            } else if let Some(n) = v.as_u64().filter(|&n| n > 0) {
                return Ok(n as usize);
            }
        }
        let ff = insp
            .get_u64("qwen4exp.feed_forward_length")
            .ok_or_else(|| refuse("qwen4exp artifact lacks feed_forward_length".into()))?
            as usize;
        Ok(ff.checked_div(expert_used).unwrap_or(ff))
    };
    let shared_ffn = insp
        .get_u64("qwen4exp.expert_shared_feed_forward_length")
        .or_else(|| insp.get_u64("qwen4exp.feed_forward_length"))
        .map(|v| v as usize)
        .unwrap_or(0);
    let norm_topk_prob = insp
        .get("qwen4exp.expert_weights_norm")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("qwen4exp artifact is missing tensor {name:?}")))
    };
    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .ok_or_else(|| refuse("token_embd.weight is not 2-D".into()))? as usize;
    let head = find("output.weight").unwrap_or(embedding);

    let hc_head = HyperConnSpec {
        norm: index("output_hc_norm.weight")?,
        down: HyperConnDownSpec::Split {
            down: index("output_hc_down.weight")?,
            inject: None,
        },
        up: index("output_hc_up.weight")?,
        hc_count,
        low_rank: hc_low_rank,
    };

    // Optional PLE (Per-Layer N-Gram Embedding) module.
    let ple = if let Some(ple_layers_val) = insp.get("qwen4exp.ple.layers") {
        let arr = ple_layers_val
            .as_array()
            .ok_or_else(|| refuse("qwen4exp.ple.layers must be an array".into()))?;
        if arr.is_empty() {
            None
        } else {
            if arr.len() != 1 {
                return Err(refuse(format!(
                    "qwen4exp.ple.layers lists {} layers, only 1 PLE layer is supported",
                    arr.len()
                )));
            }
            let layer_idx = arr[0]
                .as_u64()
                .ok_or_else(|| refuse("qwen4exp.ple.layers[0] must be an integer".into()))?
                as usize;
            if layer_idx >= layers_n || !is_recr[layer_idx] {
                return Err(refuse(format!(
                    "qwen4exp PLE layer {layer_idx} must be a linear-attention layer in 0..{layers_n}"
                )));
            }
            let ngram_size = num("ple.ngram_size")?;
            let heads_per_ngram = num("ple.heads_per_ngram")?;
            let conv_kernel = num("ple.conv_kernel")?;
            let head_dim = num("embedding_length_per_layer_input")?;
            let eos_token_id = num("ple.eos_token_id")? as u32;
            if ngram_size < 2 || heads_per_ngram == 0 || conv_kernel == 0 || head_dim == 0 {
                return Err(refuse("qwen4exp PLE parameters are invalid".into()));
            }
            let ple_n_heads = (ngram_size - 1) * heads_per_ngram;
            let read_u64_arr = |key: &str, min_len: usize| -> Result<Vec<u64>> {
                let raw = insp
                    .get(&format!("qwen4exp.{key}"))
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| refuse(format!("qwen4exp lacks array qwen4exp.{key}")))?;
                if raw.len() < min_len {
                    return Err(refuse(format!(
                        "qwen4exp.{key} has {} items, need at least {min_len}",
                        raw.len()
                    )));
                }
                raw.iter()
                    .take(min_len)
                    .map(|x| {
                        x.as_u64()
                            .ok_or_else(|| refuse(format!("qwen4exp.{key} entry is not an int")))
                    })
                    .collect()
            };
            let multipliers = read_u64_arr("ple.layer_multipliers", ngram_size)?;
            let offsets_u64 = read_u64_arr("ple.head_offsets", ple_n_heads)?;
            let vocabs_u64 = read_u64_arr("ple.head_vocab_sizes", ple_n_heads)?;
            let head_offsets: Vec<u32> = offsets_u64.into_iter().map(|v| v as u32).collect();
            let head_vocab_sizes: Vec<u32> = vocabs_u64.into_iter().map(|v| v as u32).collect();
            let p = |s: &str| format!("blk.{layer_idx}.{s}.weight");
            Some(PleSpec {
                layer_idx,
                table: index("per_layer_token_embd.weight")?,
                table_scale: find("per_layer_token_embd.scale"),
                key: index(&p("ple_key"))?,
                value: index(&p("ple_value"))?,
                norm_key: index(&p("ple_norm_key"))?,
                norm_query: index(&p("ple_norm_query"))?,
                norm_conv: index(&p("ple_norm_conv"))?,
                conv1d: index(&p("ple_conv1d"))?,
                ngram_size,
                heads_per_ngram,
                head_dim,
                conv_kernel,
                eos_token_id,
                multipliers,
                head_offsets,
                head_vocab_sizes,
            })
        }
    } else {
        None
    };

    let build_hc = |l: usize, kind: &str| -> Result<HcBlockSpec> {
        let p = |s: &str| format!("blk.{l}.hc_{kind}_{s}.weight");
        let down = if let Some(merged) = find(&p("down_inject")) {
            HyperConnDownSpec::Merged(merged)
        } else {
            HyperConnDownSpec::Split {
                down: index(&p("down"))?,
                inject: Some(index(&p("inject"))?),
            }
        };
        Ok(HcBlockSpec::Qwen4(HyperConnSpec {
            norm: index(&p("norm"))?,
            down,
            up: index(&p("up"))?,
            hc_count,
            low_rank: hc_low_rank,
        }))
    };

    let mut layers = Vec::with_capacity(layers_n);
    for (l, &recr) in is_recr.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mixer = if recr {
            let (qkv, z, qkv_z) = if let Some(merged) = find(&p("attn_qkv_gate.weight")) {
                (merged, merged, Some(merged))
            } else {
                (
                    index(&p("attn_qkv.weight"))?,
                    index(&p("attn_gate.weight"))?,
                    None,
                )
            };
            let (beta, alpha, beta_alpha) = if let Some(merged) = find(&p("ssm_beta_alpha.weight"))
            {
                (merged, merged, Some(merged))
            } else {
                (
                    index(&p("ssm_beta.weight"))?,
                    index(&p("ssm_alpha.weight"))?,
                    None,
                )
            };
            MixerSpec::GatedDeltaNet(GatedDeltaNetSpec {
                qkv,
                z,
                qkv_z,
                alpha,
                beta,
                beta_alpha,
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
                output_gate_sigmoid: true,
            })
        } else {
            let qsa = if compress_ratios[l] > 0 {
                Some(QsaIndexerSpec {
                    q_proj: index(&p("indexer.q_proj.weight"))?,
                    k_proj: index(&p("indexer.k_proj.weight"))?,
                    q_norm: index(&p("indexer.q_norm.weight"))?,
                    k_norm: index(&p("indexer.k_norm.weight"))?,
                    n_head: idx_n_head,
                    head_dim: idx_head_dim,
                    top_k: idx_top_k,
                    compress_ratio: compress_ratios[l],
                })
            } else {
                None
            };
            MixerSpec::Attention(AttentionSpec {
                q: index(&p("attn_q.weight"))?,
                k: index(&p("attn_k.weight"))?,
                v: index(&p("attn_v.weight"))?,
                o: index(&p("attn_output.weight"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&p("attn_q_norm.weight"))?),
                k_norm: Some(index(&p("attn_k_norm.weight"))?),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: true,
                window: None,
                qsa,
                msa: None,
            })
        };

        let ffn = if let Some(router) = find(&p("ffn_gate_inp.weight")) {
            let exp_ffn = exp_ffn_for(l)?;
            let gate_up = if let Some(merged) = find(&p("ffn_gate_up_exps.weight")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&p("ffn_gate_exps.weight"))?,
                    up: index(&p("ffn_up_exps.weight"))?,
                }
            };
            let sh_w = if shared_ffn > 0 { shared_ffn } else { exp_ffn };
            let shared = match (
                find(&p("ffn_gate_shexp.weight")),
                find(&p("ffn_up_shexp.weight")),
                find(&p("ffn_down_shexp.weight")),
            ) {
                (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                    gate,
                    up,
                    down,
                    width: sh_w,
                    gate_inp: find(&p("ffn_gate_inp_shexp.weight")),
                    activation: GluActivation::Silu,
                    out_norm: None,
                }),
                _ => None,
            };
            FfnSpec::Moe {
                router,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps: index(&p("ffn_down_exps.weight"))?,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_ffn,
                gating: MoeGating::Softmax,
                activation: MoeActivation::Silu,
                exp_probs_bias: None,
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale: 1.0,
                shared,
            }
        } else {
            let dense_ffn = insp
                .get_u64("qwen4exp.feed_forward_length")
                .map(|v| v as usize)
                .ok_or_else(|| refuse("qwen4exp dense layer lacks feed_forward_length".into()))?;
            FfnSpec::SwiGlu {
                gate: index(&p("ffn_gate.weight"))?,
                up: index(&p("ffn_up.weight"))?,
                down: index(&p("ffn_down.weight"))?,
                width: dense_ffn,
            }
        };

        layers.push(LayerSpec {
            pre_norm: None,
            hc_attn: Some(build_hc(l, "attn")?),
            mixer,
            mixer_out_norm: None,
            post_norm: None,
            hc_ffn: Some(build_hc(l, "ffn")?),
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "qwen4exp".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: None,
        hc_head: Some(HcHeadSpec::Qwen4(hc_head)),
        ple,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// Qwen2 Mixture-of-Experts (`qwen2moe`: Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B):
/// grouped-query attention with optional QKV biases, NeoX RoPE, softmax top-K
/// sparse MoE with zero dropped experts, and sigmoid-gated shared expert.
/// Derived verbatim from `llama.cpp/src/models/qwen2moe.cpp`.
pub fn qwen2moe(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |msg: String| BawleyError::new(ErrorCode::UnsupportedArchitecture, msg);
    let u64_req = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("qwen2moe.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("qwen2moe artifact lacks qwen2moe.{key}")))
    };
    let n_layers = u64_req("block_count")?;
    let hidden = u64_req("embedding_length")?;
    let heads = u64_req("attention.head_count")?;
    let kv_heads = u64_req("attention.head_count_kv")?;
    let expert_count = u64_req("expert_count")?;
    let expert_used = u64_req("expert_used_count")?;
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "qwen2moe invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "qwen2moe invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let key_len = insp
        .get_u64("qwen2moe.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let value_len = insp
        .get_u64("qwen2moe.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len {
        return Err(refuse(format!(
            "qwen2moe key_length {key_len} != value_length {value_len}"
        )));
    }
    let base_ffn = insp
        .get_u64("qwen2moe.feed_forward_length")
        .map(|v| v as usize);
    let exp_ffn = insp
        .get_u64("qwen2moe.expert_feed_forward_length")
        .map(|v| v as usize)
        .or_else(|| base_ffn.map(|f| f / expert_used))
        .ok_or_else(|| refuse("qwen2moe artifact lacks expert_feed_forward_length".into()))?;
    let shared_ffn = insp
        .get_u64("qwen2moe.expert_shared_feed_forward_length")
        .map(|v| v as usize)
        .or(base_ffn)
        .unwrap_or(exp_ffn);
    let weights_scale = insp
        .get("qwen2moe.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let eps = insp
        .get("qwen2moe.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let rope_base = insp
        .get("qwen2moe.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1_000_000.0);
    let rope_dims = insp
        .get_u64("qwen2moe.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("qwen2moe artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "qwen2moe token_embd.weight is missing vocab dim".into(),
        ));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let pb = |s: &str| format!("blk.{l}.{s}.bias");
        let shared = match (
            find(&pw("ffn_gate_shexp")),
            find(&pw("ffn_up_shexp")),
            find(&pw("ffn_down_shexp")),
        ) {
            (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                gate,
                up,
                down,
                width: shared_ffn,
                gate_inp: find(&pw("ffn_gate_inp_shexp")),
                activation: GluActivation::Silu,
                out_norm: None,
            }),
            _ => None,
        };
        let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
            MoeGateUpSpec::Merged(merged)
        } else {
            MoeGateUpSpec::Split {
                gate: index(&pw("ffn_gate_exps"))?,
                up: index(&pw("ffn_up_exps"))?,
            }
        };
        let ffn = FfnSpec::Moe {
            router: index(&pw("ffn_gate_inp"))?,
            router_bias: None,
            router_scale: None,
            tid2eid: None,
            gate_up,
            down_exps: index(&pw("ffn_down_exps"))?,
            gate_exps_bias: None,
            up_exps_bias: None,
            down_exps_bias: None,
            down_exps_scale: None,
            moe_pre_norm: None,
            moe_out_norm: None,
            expert_count,
            expert_used,
            width: exp_ffn,
            gating: MoeGating::Softmax,
            activation: MoeActivation::Silu,
            exp_probs_bias: None,
            norm_topk_prob: false,
            weights_norm_eps: 0.0,
            weights_scale,
            shared,
        };
        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: find(&pb("attn_q")),
                k_bias: find(&pb("attn_k")),
                v_bias: find(&pb("attn_v")),
                o_bias: None,
                q_norm: None,
                k_norm: None,
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: None,
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "qwen2moe".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// DeepSeek MoE (`deepseek`: DeepSeek-MoE 16B / 20B): grouped-query attention,
/// interleaved RoPE, leading dense SwiGLU layers, and softmax top-K sparse MoE
/// with shared expert. Derived verbatim from `llama.cpp/src/models/deepseek.cpp`.
pub fn deepseek(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |msg: String| BawleyError::new(ErrorCode::UnsupportedArchitecture, msg);
    let u64_req = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("deepseek.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("deepseek artifact lacks deepseek.{key}")))
    };
    let n_layers = u64_req("block_count")?;
    let hidden = u64_req("embedding_length")?;
    let heads = u64_req("attention.head_count")?;
    let kv_heads = u64_req("attention.head_count_kv")?;
    let expert_count = u64_req("expert_count")?;
    let expert_used = u64_req("expert_used_count")?;
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "deepseek invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "deepseek invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let key_len = insp
        .get_u64("deepseek.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let value_len = insp
        .get_u64("deepseek.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len {
        return Err(refuse(format!(
            "deepseek key_length {key_len} != value_length {value_len}"
        )));
    }
    let dense_lead = insp
        .get_u64("deepseek.leading_dense_block_count")
        .map(|v| v as usize)
        .unwrap_or(0);
    let exp_ffn = insp
        .get_u64("deepseek.expert_feed_forward_length")
        .or_else(|| insp.get_u64("deepseek.feed_forward_length"))
        .map(|v| v as usize)
        .ok_or_else(|| refuse("deepseek artifact lacks expert_feed_forward_length".into()))?;
    let dense_ffn = insp
        .get_u64("deepseek.feed_forward_length")
        .map(|v| v as usize)
        .unwrap_or(exp_ffn);
    let n_expert_shared = insp
        .get_u64("deepseek.expert_shared_count")
        .map(|v| v as usize)
        .unwrap_or(0);
    let shared_ffn = exp_ffn.saturating_mul(n_expert_shared.max(1));
    let weights_scale = insp
        .get("deepseek.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let eps = insp
        .get("deepseek.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let rope_base = insp
        .get("deepseek.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10_000.0);
    let rope_dims = insp
        .get_u64("deepseek.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("deepseek artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "deepseek token_embd.weight is missing vocab dim".into(),
        ));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let pb = |s: &str| format!("blk.{l}.{s}.bias");
        let ffn = if l < dense_lead || find(&pw("ffn_gate_inp")).is_none() {
            FfnSpec::SwiGlu {
                gate: index(&pw("ffn_gate"))?,
                up: index(&pw("ffn_up"))?,
                down: index(&pw("ffn_down"))?,
                width: dense_ffn,
            }
        } else {
            let shared = match (
                find(&pw("ffn_gate_shexp")),
                find(&pw("ffn_up_shexp")),
                find(&pw("ffn_down_shexp")),
            ) {
                (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                    gate,
                    up,
                    down,
                    width: shared_ffn,
                    gate_inp: None,
                    activation: GluActivation::Silu,
                    out_norm: None,
                }),
                _ => None,
            };
            let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&pw("ffn_gate_exps"))?,
                    up: index(&pw("ffn_up_exps"))?,
                }
            };
            FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps: index(&pw("ffn_down_exps"))?,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                expert_count,
                expert_used,
                width: exp_ffn,
                gating: MoeGating::Softmax,
                activation: MoeActivation::Silu,
                exp_probs_bias: None,
                norm_topk_prob: false,
                weights_norm_eps: 0.0,
                weights_scale,
                moe_pre_norm: None,
                moe_out_norm: None,
                shared,
            }
        };
        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: find(&pb("attn_q")),
                k_bias: find(&pb("attn_k")),
                v_bias: find(&pb("attn_v")),
                o_bias: None,
                q_norm: None,
                k_norm: None,
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: true,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "deepseek".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// GLM-4 / GLM-Z1 dense (`glm4`: GLM-4-9B-0414, GLM-4-32B-0414, GLM-Z1-9B/32B):
/// grouped-query attention with optional QKV biases, interleaved partial RoPE,
/// sandwich post-attention and post-MLP RMS norms (`post_attention_norm` and
/// `post_ffw_norm`), and merged SwiGLU (`ffn_up.weight` `[hidden, 2 * n_ff]`).
/// Derived verbatim from `llama.cpp/src/models/glm4.cpp`.
pub fn glm4(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |msg: String| BawleyError::new(ErrorCode::UnsupportedArchitecture, msg);
    let u64_req = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("glm4.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("glm4 artifact lacks glm4.{key}")))
    };
    let n_layers = u64_req("block_count")?;
    let hidden = u64_req("embedding_length")?;
    let heads = u64_req("attention.head_count")?;
    let kv_heads = u64_req("attention.head_count_kv")?;
    let ffn_width = u64_req("feed_forward_length")?;
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "glm4 invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    let key_len = insp
        .get_u64("glm4.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let value_len = insp
        .get_u64("glm4.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len {
        return Err(refuse(format!(
            "glm4 key_length {key_len} != value_length {value_len}"
        )));
    }
    let eps = insp
        .get("glm4.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-5);
    let rope_base = insp
        .get("glm4.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10_000.0);
    let rope_dims = insp
        .get_u64("glm4.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("glm4 artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse("glm4 token_embd.weight is missing vocab dim".into()));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let pb = |s: &str| format!("blk.{l}.{s}.bias");
        let ffn = if let Some(gate) = find(&pw("ffn_gate")) {
            FfnSpec::SwiGlu {
                gate,
                up: index(&pw("ffn_up"))?,
                down: index(&pw("ffn_down"))?,
                width: ffn_width,
            }
        } else {
            FfnSpec::SwiGluMerged {
                gate_up: index(&pw("ffn_up"))?,
                down: index(&pw("ffn_down"))?,
                width: ffn_width,
            }
        };
        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: find(&pb("attn_q")),
                k_bias: find(&pb("attn_k")),
                v_bias: find(&pb("attn_v")),
                o_bias: None,
                q_norm: None,
                k_norm: None,
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: true,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: Some(index(&pw("post_attention_norm"))?),
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: Some(index(&pw("post_ffw_norm"))?),
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "glm4".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// GLM-4.5 / 4.6 / 4.7 MoE (`glm4moe`: GLM-4.5-Air 106B-A12B, GLM-4.5 355B):
/// GQA with optional QKV biases and optional Q/K RMSNorm, NeoX partial RoPE,
/// `post_attention_norm` as pre-FFN norm (applied after attention residual),
/// leading dense SwiGLU layers, and sigmoid-gated MoE with `exp_probs_b`
/// selection bias plus shared expert.
/// Derived verbatim from `llama.cpp/src/models/glm4-moe.cpp`.
pub fn glm4moe(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |msg: String| BawleyError::new(ErrorCode::UnsupportedArchitecture, msg);
    let u64_req = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("glm4moe.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("glm4moe artifact lacks glm4moe.{key}")))
    };
    let n_layers = u64_req("block_count")?;
    let hidden = u64_req("embedding_length")?;
    let heads = u64_req("attention.head_count")?;
    let kv_heads = u64_req("attention.head_count_kv")?;
    let expert_count = u64_req("expert_count")?;
    let expert_used = u64_req("expert_used_count")?;
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "glm4moe invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "glm4moe invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let key_len = insp
        .get_u64("glm4moe.attention.key_length")
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let value_len = insp
        .get_u64("glm4moe.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len {
        return Err(refuse(format!(
            "glm4moe key_length {key_len} != value_length {value_len}"
        )));
    }
    let dense_lead = insp
        .get_u64("glm4moe.leading_dense_block_count")
        .map(|v| v as usize)
        .unwrap_or(0);
    let base_ffn = insp
        .get_u64("glm4moe.feed_forward_length")
        .map(|v| v as usize);
    let exp_ffn = insp
        .get_u64("glm4moe.expert_feed_forward_length")
        .map(|v| v as usize)
        .or_else(|| base_ffn.map(|f| f / expert_used))
        .ok_or_else(|| refuse("glm4moe artifact lacks expert_feed_forward_length".into()))?;
    let dense_ffn = base_ffn.unwrap_or(exp_ffn);
    let n_expert_shared = insp
        .get_u64("glm4moe.expert_shared_count")
        .map(|v| v as usize)
        .unwrap_or(0);
    let shared_ffn = exp_ffn.saturating_mul(n_expert_shared.max(1));
    let norm_topk_prob = insp
        .get("glm4moe.expert_weights_norm")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let weights_scale = insp
        .get("glm4moe.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let gating = match insp.get_u64("glm4moe.expert_gating_func").unwrap_or(0) {
        1 => MoeGating::Softmax,
        0 | 2 => MoeGating::Sigmoid,
        other => {
            return Err(refuse(format!(
                "glm4moe unsupported expert_gating_func {other}"
            )));
        }
    };
    let eps = insp
        .get("glm4moe.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-5);
    let rope_base = insp
        .get("glm4moe.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1_000_000.0);
    let rope_dims = insp
        .get_u64("glm4moe.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("glm4moe artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "glm4moe token_embd.weight is missing vocab dim".into(),
        ));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let pb = |s: &str| format!("blk.{l}.{s}.bias");
        let ffn = if l < dense_lead || find(&pw("ffn_gate_inp")).is_none() {
            FfnSpec::SwiGlu {
                gate: index(&pw("ffn_gate"))?,
                up: index(&pw("ffn_up"))?,
                down: index(&pw("ffn_down"))?,
                width: dense_ffn,
            }
        } else {
            let shared = match (
                find(&pw("ffn_gate_shexp")),
                find(&pw("ffn_up_shexp")),
                find(&pw("ffn_down_shexp")),
            ) {
                (Some(gate), Some(up), Some(down)) => Some(SharedExpertSpec {
                    gate,
                    up,
                    down,
                    width: shared_ffn,
                    gate_inp: None,
                    activation: GluActivation::Silu,
                    out_norm: None,
                }),
                _ => None,
            };
            let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&pw("ffn_gate_exps"))?,
                    up: index(&pw("ffn_up_exps"))?,
                }
            };
            FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps: index(&pw("ffn_down_exps"))?,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_ffn,
                gating,
                activation: MoeActivation::Silu,
                exp_probs_bias: find(&pb("exp_probs_b")),
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale,
                shared,
            }
        };
        // In glm4-moe.cpp, `post_attention_norm` is applied AFTER the attention
        // residual add as the pre-FFN norm (not before the residual add).
        let post_norm = find(&pw("post_attention_norm"))
            .or_else(|| find(&pw("ffn_norm")))
            .ok_or_else(|| {
                refuse(format!(
                    "glm4moe artifact is missing blk.{l}.post_attention_norm.weight"
                ))
            })?;
        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: find(&pb("attn_q")),
                k_bias: find(&pb("attn_k")),
                v_bias: find(&pb("attn_v")),
                o_bias: None,
                q_norm: find(&pw("attn_q_norm")),
                k_norm: find(&pw("attn_k_norm")),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(post_norm),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "glm4moe".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// OpenAI GPT-OSS (`gpt-oss`: 20B / 120B, derived verbatim from
/// `llama.cpp/src/models/openai-moe.cpp`): alternating sliding-window and
/// full-causal GQA with QKV+O biases and learned per-head `attn_sinks`,
/// NeoX RoPE, `post_attention_norm` as pre-FFN norm, top-K-then-softmax
/// routing (`SoftmaxTopK`) with router bias, and `SwiGLU-OAI(1.702, 7.0)`
/// sparse MoE experts with per-expert gate/up/down biases.
pub fn gpt_oss(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |msg: String| BawleyError::new(ErrorCode::UnsupportedArchitecture, msg);
    let u64_req = |key: &str| -> Result<usize> {
        insp.get_u64(&format!("gpt-oss.{key}"))
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("gpt-oss artifact lacks gpt-oss.{key}")))
    };
    let n_layers = u64_req("block_count")?;
    let hidden = u64_req("embedding_length")?;
    let heads = u64_req("attention.head_count")?;
    let kv_heads = u64_req("attention.head_count_kv")?;
    let expert_count = u64_req("expert_count")?;
    let expert_used = u64_req("expert_used_count")?;
    if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "gpt-oss invalid head geometry: heads {heads}, kv_heads {kv_heads}"
        )));
    }
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "gpt-oss invalid expert geometry: expert_count {expert_count}, expert_used_count {expert_used}"
        )));
    }
    let key_len = insp
        .get_u64("gpt-oss.attention.key_length")
        .or_else(|| insp.get_u64("gpt-oss.rope.dimension_count"))
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let value_len = insp
        .get_u64("gpt-oss.attention.value_length")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    if key_len != value_len {
        return Err(refuse(format!(
            "gpt-oss key_length {key_len} != value_length {value_len}"
        )));
    }
    let exp_ffn = insp
        .get_u64("gpt-oss.expert_feed_forward_length")
        .or_else(|| insp.get_u64("gpt-oss.feed_forward_length"))
        .map(|v| v as usize)
        .ok_or_else(|| refuse("gpt-oss artifact lacks feed_forward_length".into()))?;
    let swa_window = insp
        .get_u64("gpt-oss.attention.sliding_window")
        .map(|v| v as usize);
    let swa_pattern: Vec<bool> = match insp.get("gpt-oss.attention.sliding_window_pattern") {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if arr.len() >= n_layers => arr
            .iter()
            .take(n_layers)
            .map(|v| v.as_bool().unwrap_or(false))
            .collect(),
        _ => {
            let pat = insp
                .get_u64("gpt-oss.attention.sliding_window_pattern")
                .map(|v| v as usize)
                .unwrap_or(2);
            (0..n_layers)
                .map(|il| pat == 0 || (il % pat) < pat.saturating_sub(1))
                .collect()
        }
    };
    let eps = insp
        .get("gpt-oss.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-5);
    let rope_base = insp
        .get("gpt-oss.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(150_000.0);
    let rope_base_swa = insp
        .get("gpt-oss.rope.freq_base_swa")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(rope_base);
    let rope_dims = insp
        .get_u64("gpt-oss.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(key_len);
    let weights_scale = insp
        .get("gpt-oss.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("gpt-oss artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "gpt-oss token_embd.weight is missing vocab dim".into(),
        ));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &is_swa) in swa_pattern.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let pb = |s: &str| format!("blk.{l}.{s}.bias");
        let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
            MoeGateUpSpec::Merged(merged)
        } else {
            MoeGateUpSpec::Split {
                gate: index(&pw("ffn_gate_exps"))?,
                up: index(&pw("ffn_up_exps"))?,
            }
        };
        let ffn = FfnSpec::Moe {
            router: index(&pw("ffn_gate_inp"))?,
            router_bias: find(&pb("ffn_gate_inp")),
            router_scale: None,
            tid2eid: None,
            gate_up,
            down_exps: index(&pw("ffn_down_exps"))?,
            gate_exps_bias: find(&pb("ffn_gate_exps")),
            up_exps_bias: find(&pb("ffn_up_exps")),
            down_exps_bias: find(&pb("ffn_down_exps")),
            down_exps_scale: None,
            moe_pre_norm: None,
            moe_out_norm: None,
            expert_count,
            expert_used,
            width: exp_ffn,
            gating: MoeGating::SoftmaxTopK,
            activation: MoeActivation::SwiGluOai {
                alpha: 1.702,
                limit: 7.0,
            },
            exp_probs_bias: None,
            norm_topk_prob: false,
            weights_norm_eps: 0.0,
            weights_scale,
            shared: None,
        };
        let post_norm = find(&pw("post_attention_norm"))
            .or_else(|| find(&pw("ffn_norm")))
            .ok_or_else(|| {
                refuse(format!(
                    "gpt-oss artifact is missing blk.{l}.post_attention_norm.weight"
                ))
            })?;
        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: find(&pb("attn_q")),
                k_bias: find(&pb("attn_k")),
                v_bias: find(&pb("attn_v")),
                o_bias: find(&pb("attn_output")),
                q_norm: None,
                k_norm: None,
                v_norm_unweighted: false,
                attn_sinks: find(&pw("attn_sinks")),
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base: if is_swa { rope_base_swa } else { rope_base },
                rope_interleaved: false,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: if is_swa { swa_window } else { None },
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(post_norm),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }
    Ok(ModelGraph {
        architecture: "gpt-oss".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// MiniMax-M2 / M2.5 / M2.7 MoE (`general.architecture = "minimax-m2"`):
/// derived verbatim from `llama.cpp b13122` (`minimax-m2.cpp`). GQA with
/// full-vector Q/K RMSNorm (`attn_q_norm [n_head * head_dim]`,
/// `attn_k_norm [n_head_kv * head_dim]`), partial NeoX RoPE, and bias-corrected
/// sigmoid/softmax sparse SwiGLU MoE (`norm_topk_prob = true`).
pub fn minimax_m2(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Confirm the artifact with 'bawley inspect'; MiniMax-M2 parameters are never guessed.",
        )
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("minimax-m2 artifact is missing positive {key:?}")))
    };

    let n_layers = req_u64("minimax-m2.block_count")?;
    let hidden = req_u64("minimax-m2.embedding_length")?;
    let heads = req_u64("minimax-m2.attention.head_count")?;
    let kv_heads = req_u64("minimax-m2.attention.head_count_kv")?;
    let expert_count = req_u64("minimax-m2.expert_count")?;
    let expert_used = req_u64("minimax-m2.expert_used_count")?;
    let key_len = insp
        .get_u64("minimax-m2.attention.key_length")
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let rope_dims = insp
        .get_u64("minimax-m2.rope.dimension_count")
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(key_len);
    let rope_base = insp
        .get("minimax-m2.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(5_000_000.0);
    let eps = insp
        .get("minimax-m2.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let weights_scale = insp
        .get("minimax-m2.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let gating = match insp.get_u64("minimax-m2.expert_gating_func").unwrap_or(2) {
        1 => MoeGating::Softmax,
        2 => MoeGating::Sigmoid,
        3 => MoeGating::SoftmaxTopK,
        other => {
            return Err(refuse(format!(
                "minimax-m2 unsupported expert_gating_func={other}"
            )));
        }
    };

    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("minimax-m2 artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "minimax-m2 token_embd.weight is missing vocab dim".into(),
        ));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
            MoeGateUpSpec::Merged(merged)
        } else {
            MoeGateUpSpec::Split {
                gate: index(&pw("ffn_gate_exps"))?,
                up: index(&pw("ffn_up_exps"))?,
            }
        };
        let down_exps = index(&pw("ffn_down_exps"))?;
        let exp_width = get_u64_at("minimax-m2.expert_feed_forward_length", l)
            .or_else(|| get_u64_at("minimax-m2.feed_forward_length", l))
            .filter(|&v| v > 0)
            .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&pw("attn_q_norm"))?),
                k_norm: Some(index(&pw("attn_k_norm"))?),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: None,
                qsa: None,
                msa: None,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn: FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_width,
                gating,
                activation: MoeActivation::Silu,
                exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
                norm_topk_prob: true,
                weights_norm_eps: 0.0,
                weights_scale,
                shared: None,
            },
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "minimax-m2".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        head,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// MiniMax-M3 (428B-A23B, `general.architecture = "minimax-m3"`): derived
/// verbatim from `llama.cpp b13122` (`src/models/minimax-m3.cpp`). GQA with
/// per-head QK-norm + partial NeoX RoPE, MiniMax Sparse Attention (MSA)
/// per-KV-head block-max indexer on sparse layers, leading dense SwiGLU-OAI
/// (`alpha=1.702, limit=7.0`) layers, and sigmoid/softmax SwiGLU-OAI routed
/// MoE + SwiGLU-OAI shared expert.
pub fn minimax_m3(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Confirm the artifact with 'bawley inspect'; MiniMax-M3 parameters are never guessed.",
        )
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("minimax-m3 artifact is missing positive {key:?}")))
    };

    let n_layers = req_u64("minimax-m3.block_count")?;
    let hidden = req_u64("minimax-m3.embedding_length")?;
    let heads = req_u64("minimax-m3.attention.head_count")?;
    let kv_heads = req_u64("minimax-m3.attention.head_count_kv")?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(refuse(format!(
            "minimax-m3 attention.head_count ({heads}) must be divisible by head_count_kv ({kv_heads})"
        )));
    }
    let key_len = insp
        .get_u64("minimax-m3.attention.key_length")
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(hidden / heads);
    let rope_dims = insp
        .get_u64("minimax-m3.rope.dimension_count")
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(key_len);
    let rope_base = insp
        .get("minimax-m3.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(5_000_000.0);
    let eps = insp
        .get("minimax-m3.attention.layer_norm_rms_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);

    let leading_dense = insp
        .get_u64("minimax-m3.leading_dense_block_count")
        .unwrap_or(0) as usize;
    let expert_count = req_u64("minimax-m3.expert_count")?;
    let expert_used = req_u64("minimax-m3.expert_used_count")?;
    let weights_scale = insp
        .get("minimax-m3.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let norm_topk_prob = match insp.get("minimax-m3.expert_weights_norm") {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        _ => true,
    };
    let gating = match insp.get_u64("minimax-m3.expert_gating_func").unwrap_or(2) {
        1 => MoeGating::Softmax,
        2 => MoeGating::Sigmoid,
        3 => MoeGating::SoftmaxTopK,
        other => {
            return Err(refuse(format!(
                "minimax-m3 unsupported expert_gating_func={other}"
            )));
        }
    };

    // MSA sparse attention parameters (minimax-m3.cpp lines 21-39).
    let idx_heads = req_u64("minimax-m3.attention.indexer.head_count")?;
    if idx_heads != kv_heads {
        return Err(refuse(format!(
            "minimax-m3 MSA requires indexer.head_count ({idx_heads}) == head_count_kv ({kv_heads})"
        )));
    }
    let idx_head_dim = req_u64("minimax-m3.attention.indexer.key_length")?;
    if idx_head_dim < rope_dims {
        return Err(refuse(format!(
            "minimax-m3 indexer.key_length ({idx_head_dim}) must be >= rope.dimension_count ({rope_dims})"
        )));
    }
    let idx_top_k = req_u64("minimax-m3.attention.indexer.top_k")?;
    let idx_block_size = req_u64("minimax-m3.attention.indexer.block_size")?;
    let idx_local_blocks = insp
        .get_u64("minimax-m3.attention.indexer.local_blocks")
        .unwrap_or(0) as usize;

    let mut is_msa = vec![false; n_layers];
    for (l, flag) in is_msa.iter_mut().enumerate() {
        *flag = l >= leading_dense;
    }
    if let Some(val) = insp.get("minimax-m3.attention.indexer.types") {
        match val {
            bawley_manifest::gguf::GgufValue::Array(arr) => {
                for (l, item) in arr.iter().take(n_layers).enumerate() {
                    if let Some(v) = item.as_u64() {
                        is_msa[l] = v != 0;
                    }
                }
            }
            v => {
                if let Some(flag) = v.as_u64() {
                    is_msa.fill(flag != 0);
                }
            }
        }
    }

    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("minimax-m3 artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(
            "minimax-m3 token_embd.weight is missing vocab dim".into(),
        ));
    }

    const OAI_ALPHA: f32 = 1.702;
    const OAI_LIMIT: f32 = 7.0;

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &layer_is_msa) in is_msa.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let msa = if layer_is_msa {
            Some(super::graph::MsaIndexerSpec {
                q_proj: index(&format!("blk.{l}.indexer.q_proj.weight"))?,
                k_proj: index(&format!("blk.{l}.indexer.k_proj.weight"))?,
                q_norm: index(&format!("blk.{l}.indexer.q_norm.weight"))?,
                k_norm: index(&format!("blk.{l}.indexer.k_norm.weight"))?,
                n_head: idx_heads,
                head_dim: idx_head_dim,
                top_k: idx_top_k,
                block_size: idx_block_size,
                local_blocks: idx_local_blocks,
            })
        } else {
            None
        };

        let ffn = if l < leading_dense {
            let gate = index(&pw("ffn_gate"))?;
            let up = index(&pw("ffn_up"))?;
            let down = index(&pw("ffn_down"))?;
            let width = get_u64_at("minimax-m3.feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[gate.index].dims[1] as usize);
            FfnSpec::SwiGluOai {
                gate,
                up,
                down,
                width,
                alpha: OAI_ALPHA,
                limit: OAI_LIMIT,
            }
        } else {
            let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&pw("ffn_gate_exps"))?,
                    up: index(&pw("ffn_up_exps"))?,
                }
            };
            let down_exps = index(&pw("ffn_down_exps"))?;
            let exp_width = get_u64_at("minimax-m3.expert_feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
            let shared = if let (Some(sg), Some(su), Some(sd)) = (
                find(&pw("ffn_gate_shexp")),
                find(&pw("ffn_up_shexp")),
                find(&pw("ffn_down_shexp")),
            ) {
                let sw = insp.tensors[sg.index].dims[1] as usize;
                Some(SharedExpertSpec {
                    gate: sg,
                    up: su,
                    down: sd,
                    width: sw,
                    gate_inp: None,
                    activation: GluActivation::SwiGluOai {
                        alpha: OAI_ALPHA,
                        limit: OAI_LIMIT,
                    },
                    out_norm: None,
                })
            } else {
                None
            };
            FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_width,
                gating,
                activation: MoeActivation::SwiGluOai {
                    alpha: OAI_ALPHA,
                    limit: OAI_LIMIT,
                },
                exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale,
                shared,
            }
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Attention(AttentionSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                o_bias: None,
                q_norm: Some(index(&pw("attn_q_norm"))?),
                k_norm: Some(index(&pw("attn_k_norm"))?),
                v_norm_unweighted: false,
                attn_sinks: None,
                attn_scale: None,
                kv_source_layer: None,
                heads,
                kv_heads,
                head_dim: key_len,
                rope_dims,
                rope_base,
                rope_interleaved: false,
                rope_freqs: find("rope_freqs.weight"),
                output_gate: false,
                window: None,
                qsa: None,
                msa,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "minimax-m3".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        head,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MlaDsaMode {
    None,
    /// `deepseek32`: full DSA indexer on every layer, NeoX indexer RoPE, `f_norm_eps = 1e-6`.
    DeepSeek32,
    /// `glm-dsa`: full or shared DSA indexer layers (`attention.indexer.types` or GLM-5/5.2 defaults),
    /// NORM interleaved indexer RoPE.
    GlmDsa,
}

fn build_mla_graph(insp: &GgufInspection, arch: &str, dsa_mode: MlaDsaMode) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(format!(
            "Confirm the artifact with 'bawley inspect'; {arch} parameters are never guessed."
        ))
    };
    let k = |suffix: &str| format!("{arch}.{suffix}");
    let req_u64 = |suffix: &str| -> Result<usize> {
        let key = k(suffix);
        insp.get_u64(&key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("{arch} artifact is missing positive {key:?}")))
    };

    let total_layers = req_u64("block_count")?;
    let nextn = insp.get_u64(&k("nextn_predict_layers")).unwrap_or(0) as usize;
    if nextn >= total_layers {
        return Err(refuse(format!(
            "{arch}.nextn_predict_layers ({nextn}) must be < block_count ({total_layers})"
        )));
    }
    let n_layers = total_layers - nextn;
    let hidden = req_u64("embedding_length")?;
    let heads = req_u64("attention.head_count")?;
    let kv_lora_rank = req_u64("attention.kv_lora_rank")?;
    let q_lora_rank = insp.get_u64(&k("attention.q_lora_rank")).unwrap_or(0) as usize;
    let rope_dims = insp
        .get_u64(&k("rope.dimension_count"))
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(64);
    let head_k_mla = insp
        .get_u64(&k("attention.key_length_mla"))
        .or_else(|| insp.get_u64(&k("attention.key_length")))
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(192);
    let head_v_mla = insp
        .get_u64(&k("attention.value_length_mla"))
        .or_else(|| insp.get_u64(&k("attention.value_length")))
        .filter(|&v| v > 0)
        .map(|v| v as usize)
        .unwrap_or(128);
    if head_k_mla <= rope_dims {
        return Err(refuse(format!(
            "{arch} attention.key_length_mla ({head_k_mla}) must exceed rope.dimension_count ({rope_dims})"
        )));
    }
    let nope_dim = head_k_mla - rope_dims;
    let eps = insp
        .get(&k("attention.layer_norm_rms_epsilon"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let norm_eps = insp
        .get(&k("attention.layer_norm_epsilon"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let rope_base = insp
        .get(&k("rope.freq_base"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10_000.0);

    // YaRN mscale attention scaling (deepseek2.cpp / deepseek32.cpp / glm-dsa.cpp).
    let scale_factor = insp
        .get(&k("rope.scaling.factor"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 1.0)
        .unwrap_or(1.0);
    let yarn_log_mul = if dsa_mode == MlaDsaMode::GlmDsa {
        // glm-dsa.cpp does not load rope_yarn_log_mul (stays 0.0).
        0.0
    } else {
        insp.get(&k("rope.scaling.yarn_log_multiplier"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(0.0)
    };
    let mscale = if scale_factor > 1.0 && yarn_log_mul > 0.0 {
        1.0 + yarn_log_mul * scale_factor.ln()
    } else {
        1.0
    };
    let kq_scale = (mscale * mscale) / (head_k_mla as f32).sqrt();

    let leading_dense = insp.get_u64(&k("leading_dense_block_count")).unwrap_or(0) as usize;
    let expert_count = req_u64("expert_count")?;
    let expert_used = req_u64("expert_used_count")?;
    let weights_scale = insp
        .get(&k("expert_weights_scale"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let norm_topk_prob = match insp.get(&k("expert_weights_norm")) {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        _ => true,
    };

    // DSA indexer hyperparameters (`deepseek32` and `glm-dsa`).
    let dsa_params = match dsa_mode {
        MlaDsaMode::None => None,
        MlaDsaMode::DeepSeek32 | MlaDsaMode::GlmDsa => {
            let idx_heads = req_u64("attention.indexer.head_count")?;
            let idx_head_dim = req_u64("attention.indexer.key_length")?;
            let idx_top_k = req_u64("attention.indexer.top_k")?;
            if idx_head_dim < rope_dims {
                return Err(refuse(format!(
                    "{arch} attention.indexer.key_length ({idx_head_dim}) must be >= rope.dimension_count ({rope_dims})"
                )));
            }
            let mut is_full = vec![true; n_layers];
            if dsa_mode == MlaDsaMode::GlmDsa {
                // glm-dsa.cpp lines 59-66: < 1M ctx defaults to all full indexers (GLM-5 / 5.1);
                // >= 1M ctx defaults to GLM-5.2 pattern [1, 1, 1, 0, 0, 0, 1, 0, 0, 0, ...].
                let ctx_train = insp.get_u64(&k("context_length")).unwrap_or(0);
                if ctx_train >= 1_048_576 {
                    for (l, full) in is_full.iter_mut().enumerate() {
                        *full = l < 2 || (l - 2).is_multiple_of(4);
                    }
                }
                if let Some(val) = insp.get(&k("attention.indexer.types")) {
                    match val {
                        bawley_manifest::gguf::GgufValue::Array(arr) => {
                            for (l, item) in arr.iter().take(n_layers).enumerate() {
                                if let Some(v) = item.as_u64() {
                                    is_full[l] = v != 0;
                                }
                            }
                        }
                        v => {
                            if let Some(flag) = v.as_u64() {
                                is_full.fill(flag != 0);
                            }
                        }
                    }
                }
                if !is_full.first().copied().unwrap_or(false) {
                    return Err(refuse(
                        "glm-dsa layer 0 must be a full indexer layer (shared indexer requires a preceding full layer)".into(),
                    ));
                }
            }
            Some((idx_heads, idx_head_dim, idx_top_k, is_full))
        }
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("{arch} artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let head = find("output.weight").unwrap_or(embedding);
    let final_norm = index("output_norm.weight")?;
    let vocab = insp.tensors[embedding.index]
        .dims
        .get(1)
        .copied()
        .unwrap_or(0) as usize;
    if vocab == 0 {
        return Err(refuse(format!(
            "{arch} token_embd.weight is missing vocab dim"
        )));
    }

    let gating = match insp.get_u64(&k("expert_gating_func")).unwrap_or(0) {
        1 => MoeGating::Softmax,
        2 => MoeGating::Sigmoid,
        3 => MoeGating::SoftmaxTopK,
        0 => match dsa_mode {
            // glm-dsa.cpp lines 55-57: defaults to SIGMOID.
            MlaDsaMode::GlmDsa | MlaDsaMode::DeepSeek32 => MoeGating::Sigmoid,
            // deepseek2.cpp lines 34-43: GLM-4.7-Flash (47/48 layers, 154880 vocab)
            // defaults to SIGMOID; legacy DeepSeek-V2 defaults to SOFTMAX.
            MlaDsaMode::None => {
                if (n_layers == 47 || n_layers == 48) && vocab == 154_880 {
                    MoeGating::Sigmoid
                } else {
                    MoeGating::Softmax
                }
            }
        },
        other => {
            return Err(refuse(format!(
                "{arch} unsupported expert_gating_func={other}"
            )));
        }
    };

    let get_u64_at = |suffix: &str, l: usize| -> Option<usize> {
        match insp.get(&k(suffix)) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };

    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let q_proj = if let Some(q_a) = find(&pw("attn_q_a")) {
            let rank = if q_lora_rank > 0 {
                q_lora_rank
            } else {
                insp.tensors[q_a.index].dims[1] as usize
            };
            super::graph::MlaQProjSpec::Lora {
                q_a,
                q_a_norm: index(&pw("attn_q_a_norm"))?,
                q_b: index(&pw("attn_q_b"))?,
                q_lora_rank: rank,
            }
        } else {
            if dsa_mode != MlaDsaMode::None {
                return Err(refuse(format!(
                    "{arch} layer {l} requires LoRA query projection (attn_q_a) for DSA indexer"
                )));
            }
            super::graph::MlaQProjSpec::Direct(index(&pw("attn_q"))?)
        };
        let k_b = index(&pw("attn_k_b"))?;
        let v_b = index(&pw("attn_v_b"))?;

        let dsa = if let Some((idx_heads, idx_head_dim, idx_top_k, ref is_full)) = dsa_params {
            if is_full[l] {
                Some(super::graph::DsaIndexerSpec::Full {
                    q_b: index(&format!("blk.{l}.indexer.attn_q_b.weight"))?,
                    k: index(&format!("blk.{l}.indexer.attn_k.weight"))?,
                    k_norm_weight: index(&format!("blk.{l}.indexer.k_norm.weight"))?,
                    k_norm_bias: index(&format!("blk.{l}.indexer.k_norm.bias"))?,
                    proj: index(&format!("blk.{l}.indexer.proj.weight"))?,
                    n_head: idx_heads,
                    head_dim: idx_head_dim,
                    top_k: idx_top_k,
                    rope_interleaved: dsa_mode == MlaDsaMode::GlmDsa,
                    norm_eps,
                })
            } else {
                Some(super::graph::DsaIndexerSpec::Shared { top_k: idx_top_k })
            }
        } else {
            None
        };

        let ffn = if l < leading_dense {
            let gate = index(&pw("ffn_gate"))?;
            let up = index(&pw("ffn_up"))?;
            let down = index(&pw("ffn_down"))?;
            let width = get_u64_at("feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[gate.index].dims[1] as usize);
            FfnSpec::SwiGlu {
                gate,
                up,
                down,
                width,
            }
        } else {
            let gate_up = if let Some(merged) = find(&pw("ffn_gate_up_exps")) {
                MoeGateUpSpec::Merged(merged)
            } else {
                MoeGateUpSpec::Split {
                    gate: index(&pw("ffn_gate_exps"))?,
                    up: index(&pw("ffn_up_exps"))?,
                }
            };
            let down_exps = index(&pw("ffn_down_exps"))?;
            let exp_width = get_u64_at("expert_feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
            let shared = if let (Some(sg), Some(su), Some(sd)) = (
                find(&pw("ffn_gate_shexp")),
                find(&pw("ffn_up_shexp")),
                find(&pw("ffn_down_shexp")),
            ) {
                let sw = insp.tensors[sg.index].dims[1] as usize;
                Some(SharedExpertSpec {
                    gate: sg,
                    up: su,
                    down: sd,
                    width: sw,
                    gate_inp: None,
                    activation: GluActivation::Silu,
                    out_norm: None,
                })
            } else {
                None
            };
            FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up,
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_width,
                gating,
                activation: MoeActivation::Silu,
                exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale,
                shared,
            }
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: None,
            mixer: MixerSpec::Mla(super::graph::MlaSpec {
                q_proj,
                kv_a_mqa: index(&pw("attn_kv_a_mqa"))?,
                kv_a_norm: index(&pw("attn_kv_a_norm"))?,
                k_b,
                v_b,
                o: index(&pw("attn_output"))?,
                heads,
                kv_lora_rank,
                nope_dim,
                rope_dims,
                v_dim: head_v_mla,
                rope_base,
                rope_interleaved: true,
                rope_freqs: find("rope_freqs.weight"),
                kq_scale,
                dsa,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: arch.to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        head,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// DeepSeek-V2 / V3 / R1, GLM-4.7-Flash (30B-A3B), and Kimi-K2
/// (`general.architecture = "deepseek2"`): derived verbatim from
/// `llama.cpp b13122` (`deepseek2.cpp`). Uses absorbed Multi-head Latent
/// Attention (`blk.{l}.attn_k_b` + `attn_v_b` with a single compressed KV
/// cache plane `[kv_lora_rank + rope_dims]`), interleaved RoPE, YaRN `mscale`
/// attention scaling, leading dense layers, and sigmoid/softmax sparse SwiGLU
/// MoE with a shared expert.
pub fn deepseek2(insp: &GgufInspection) -> Result<ModelGraph> {
    build_mla_graph(insp, "deepseek2", MlaDsaMode::None)
}

/// DeepSeek-V3.2 (685B-A37B, `general.architecture = "deepseek32"`): derived
/// verbatim from `llama.cpp b13122` (`deepseek32.cpp`). Absorbed MLA with
/// per-layer DSA Lightning Indexer (NeoX indexer RoPE, LayerNorm indexer K),
/// YaRN `mscale`, leading dense layers, and sigmoid sparse SwiGLU MoE + shared expert.
pub fn deepseek32(insp: &GgufInspection) -> Result<ModelGraph> {
    build_mla_graph(insp, "deepseek32", MlaDsaMode::DeepSeek32)
}

/// GLM-5 / GLM-5.1 / GLM-5.2 (744B-A40B, `general.architecture = "glm-dsa"`):
/// derived verbatim from `llama.cpp b13122` (`glm-dsa.cpp`). Absorbed MLA with
/// full and shared DSA Lightning Indexer layers (NORM interleaved indexer RoPE,
/// LayerNorm indexer K), leading dense layers, and sigmoid sparse SwiGLU MoE + shared expert.
pub fn glm_dsa(insp: &GgufInspection) -> Result<ModelGraph> {
    build_mla_graph(insp, "glm-dsa", MlaDsaMode::GlmDsa)
}

/// Inkling 2 (`general.architecture = "inkling2"`): derived verbatim from
/// `llama.cpp b13122` (`src/models/inkling2.cpp`). RoPE-free relative-position
/// bias attention with per-query dynamic sinks, L2-norm Q/K/R clipping,
/// unweighted V RMSNorm, log-scaled full-layer `tau`, causal short convolutions
/// (static + dynamic per-head K/V taps on full layers), AttnRes depth mixing,
/// sigmoid SiTU MoE (`expert_weights_norm_eps = 1e-20`), final logit softcap,
/// and padded vocabulary slicing (`vocab_size_unpadded`).
pub fn inkling2(insp: &GgufInspection) -> Result<ModelGraph> {
    build_inkling2_graph(insp, "inkling2", false)
}

/// Looped Inkling 2 (`general.architecture = "inkling2_loop"`): derived
/// verbatim from `llama.cpp b13122` (`src/models/inkling2-loop.cpp`). Shares
/// physical core weights across `n_passes` passes over `[core_start, core_end)`
/// with distinct per-pass KV/shortconv state, cross-pass AttnRes bank mixing,
/// and low-rank tanh gain/forget control gates on Q/K/V/FFN.
pub fn inkling2_loop(insp: &GgufInspection) -> Result<ModelGraph> {
    build_inkling2_graph(insp, "inkling2_loop", true)
}

fn build_inkling2_graph(insp: &GgufInspection, arch: &str, looped: bool) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Confirm the artifact with 'bawley inspect'; Inkling 2 parameters are never guessed.",
        )
    };
    let k = |suffix: &str| format!("{arch}.{suffix}");
    let req_u64 = |suffix: &str| -> Result<usize> {
        let key = k(suffix);
        insp.get_u64(&key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("{arch} artifact is missing positive {key:?}")))
    };
    let req_f32 = |suffix: &str| -> Result<f32> {
        let key = k(suffix);
        insp.get(&key)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| refuse(format!("{arch} artifact is missing finite {key:?}")))
    };
    let get_u64_at = |suffix: &str, l: usize| -> Option<usize> {
        let key = k(suffix);
        match insp.get(&key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };

    let n_layers = req_u64("block_count")?;
    let hidden = req_u64("embedding_length")?;
    let eps = req_f32("attention.layer_norm_rms_epsilon")?;
    let qk_clip = req_f32("attention.qk_clip")?;
    let attn_res_block_size = req_u64("attn_res.block_size")?;
    let n_conv = req_u64("shortconv.l_cache")?;
    if !(2..=64).contains(&n_conv) {
        return Err(refuse(format!(
            "{arch} shortconv.l_cache ({n_conv}) must be in 2..=64"
        )));
    }
    let n_rel = req_u64("attention.relative_length")?;
    let rel_extent_full = req_u64("attention.relative_extent")?;
    let rel_clip = req_f32("attention.relative_clip")?;
    let log_scale_floor = req_u64("attention.log_scale_floor")?;
    let log_scale_alpha = req_f32("attention.log_scale_alpha")?;
    let n_swa = req_u64("attention.sliding_window")?;
    let vocab_padded = req_u64("vocab_size")?;
    let vocab_unpadded = req_u64("vocab_size_unpadded")?;
    if vocab_unpadded > vocab_padded {
        return Err(refuse(format!(
            "{arch} vocab_size_unpadded ({vocab_unpadded}) > vocab_size ({vocab_padded})"
        )));
    }
    let situ_beta = req_f32("activation.situ_beta")?;
    let situ_linear_beta = req_f32("activation.situ_linear_beta")?;
    if eps <= 0.0
        || qk_clip <= 0.0
        || rel_clip <= 0.0
        || situ_beta <= 0.0
        || situ_linear_beta <= 0.0
    {
        return Err(refuse(format!(
            "{arch} norm/clip/situ parameters must be positive"
        )));
    }
    let weights_scale = insp
        .get(&k("expert_weights_scale"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0);
    let final_logit_softcap = insp
        .get(&k("final_logit_softcapping"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0);
    let expert_count = req_u64("expert_count")?;

    let loop_cfg: Option<(super::graph::Inkling2LoopSpec, usize)> = if looped {
        let core_start = req_u64("loop.start")?;
        let core_end = req_u64("loop.end")?;
        let n_passes = req_u64("loop.count")?;
        let gate_rank = req_u64("loop.gate_rank")?;
        let varying = match insp.get(&k("loop.varying")) {
            Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
            Some(v) => v.as_u64().unwrap_or(0) != 0,
            None => false,
        };
        let min_passes = if varying { 1 } else { 2 };
        if n_passes < min_passes
            || core_start == 0
            || core_start >= core_end
            || core_end > n_layers
            || !core_start.is_multiple_of(attn_res_block_size)
            || !core_end.is_multiple_of(attn_res_block_size)
        {
            return Err(refuse(format!(
                "inkling2_loop: invalid loop core [{core_start}, {core_end}) with block size {attn_res_block_size}, {n_passes} passes, gate_rank {gate_rank} for {n_layers} layers"
            )));
        }
        Some((
            super::graph::Inkling2LoopSpec {
                core_start,
                core_end,
                n_passes,
            },
            gate_rank,
        ))
    } else {
        None
    };

    // Per-layer SWA pattern (`<arch>.attention.sliding_window_pattern`).
    let swa_pattern: Vec<bool> = match insp.get(&k("attention.sliding_window_pattern")) {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if arr.len() == n_layers => arr
            .iter()
            .map(|v| match v {
                bawley_manifest::gguf::GgufValue::Bool(b) => *b,
                other => other.as_u64().unwrap_or(0) != 0,
            })
            .collect(),
        _ => {
            return Err(refuse(format!(
                "{arch} artifact is missing boolean/u32 sliding_window_pattern of length {n_layers}"
            )));
        }
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("{arch} artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let tok_norm = index("token_embd_norm.weight")?;
    let head = index("output.weight")?;
    let final_norm = index("output_norm.weight")?;
    let output_res_query = index("output_res_query.weight")?;

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &is_swa) in swa_pattern.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let heads = get_u64_at("attention.head_count", l)
            .filter(|&v| v > 0)
            .ok_or_else(|| refuse(format!("{arch} missing head_count for layer {l}")))?;
        let kv_heads = get_u64_at("attention.head_count_kv", l)
            .filter(|&v| v > 0)
            .ok_or_else(|| refuse(format!("{arch} missing head_count_kv for layer {l}")))?;
        if !heads.is_multiple_of(kv_heads) {
            return Err(refuse(format!(
                "{arch} layer {l} head_count ({heads}) not divisible by head_count_kv ({kv_heads})"
            )));
        }
        let q_t = index(&pw("attn_q"))?;
        let head_dim = get_u64_at("attention.key_length", l)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| (insp.tensors[q_t.index].dims[1] as usize) / heads);
        let expert_used = get_u64_at("expert_used_count", l)
            .filter(|&v| v > 0 && v <= expert_count)
            .ok_or_else(|| refuse(format!("{arch} missing expert_used_count for layer {l}")))?;

        let (q_inp_norm, k_inp_norm, v_inp_norm, k_conv_proj, v_conv_proj) = if is_swa {
            let n = index(&pw("attn_norm"))?;
            (n, n, n, None, None)
        } else {
            (
                index(&pw("attn_q_inp_norm"))?,
                index(&pw("attn_k_inp_norm"))?,
                index(&pw("attn_v_inp_norm"))?,
                Some(index(&pw("attn_k_conv_proj"))?),
                Some(index(&pw("attn_v_conv_proj"))?),
            )
        };
        let attn_res_query = if l > 0 {
            Some(index(&pw("attn_res_query"))?)
        } else {
            None
        };
        let (loop_passes, loop_ctrl) = match loop_cfg {
            Some((lp, gate_rank)) if l >= lp.core_start && l < lp.core_end => (
                lp.n_passes,
                Some(super::graph::Inkling2LoopCtrlSpec {
                    gate_rank,
                    msg_query: index(&pw("loop_msg_query"))?,
                    ctrl_down: [
                        index(&pw("loop_q_ctrl_down"))?,
                        index(&pw("loop_k_ctrl_down"))?,
                        index(&pw("loop_v_ctrl_down"))?,
                        index(&pw("loop_ffn_ctrl_down"))?,
                    ],
                    ctrl_gain: [
                        index(&pw("loop_q_ctrl_gain"))?,
                        index(&pw("loop_k_ctrl_gain"))?,
                        index(&pw("loop_v_ctrl_gain"))?,
                        index(&pw("loop_ffn_ctrl_gain"))?,
                    ],
                    ctrl_forget: [
                        index(&pw("loop_q_ctrl_forget"))?,
                        index(&pw("loop_k_ctrl_forget"))?,
                        index(&pw("loop_v_ctrl_forget"))?,
                        index(&pw("loop_ffn_ctrl_forget"))?,
                    ],
                }),
            ),
            _ => (1, None),
        };
        let gate_up_exps = index(&pw("ffn_gate_up_exps"))?;
        let down_exps = index(&pw("ffn_down_exps"))?;
        let exp_width = get_u64_at("expert_feed_forward_length", l)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);

        layers.push(LayerSpec {
            pre_norm: None,
            hc_attn: None,
            mixer: MixerSpec::Inkling2(super::graph::Inkling2AttnSpec {
                is_swa,
                heads,
                kv_heads,
                head_dim,
                window: is_swa.then_some(n_swa),
                n_conv,
                n_rel,
                rel_extent: if is_swa { n_swa } else { rel_extent_full },
                qk_clip,
                rel_clip,
                log_scale_floor,
                log_scale_alpha,
                q_inp_norm,
                k_inp_norm,
                v_inp_norm,
                q: q_t,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                gate: index(&pw("attn_gate"))?,
                q_clip: index(&pw("attn_q_clip"))?,
                sink_proj: index(&pw("attn_sink_proj"))?,
                rel: index(&pw("attn_rel"))?,
                rel_bias: index(&pw("attn_rel_bias"))?,
                rel_clip_w: index(&pw("attn_rel_clip"))?,
                k_conv: index(&pw("attn_k_conv"))?,
                v_conv: index(&pw("attn_v_conv"))?,
                k_conv_proj,
                v_conv_proj,
                post_conv: index(&pw("attn_post_conv"))?,
                attn_res_query,
                ffn_res_query: index(&pw("ffn_res_query"))?,
                ffn_post_conv: index(&pw("ffn_post_conv"))?,
                starts_new_res_block: l.is_multiple_of(attn_res_block_size),
                loop_passes,
                loop_ctrl,
            }),
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: None,
            ffn: FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up: MoeGateUpSpec::Merged(gate_up_exps),
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_width,
                gating: MoeGating::Sigmoid,
                activation: MoeActivation::Situ {
                    beta: situ_beta,
                    linear_beta: situ_linear_beta,
                },
                exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
                norm_topk_prob: true,
                weights_norm_eps: 1e-20,
                weights_scale,
                shared: None,
            },
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: arch.to_string(),
        hidden,
        vocab: vocab_padded,
        eps,
        embedding,
        tok_norm: Some(tok_norm),
        embedding_scale: None,
        hc_count: 1,
        layers,
        output_res_query: Some(output_res_query),
        inkling2_loop: loop_cfg.map(|(lp, _)| lp),
        final_norm: Some(final_norm),
        hc_head: None,
        ple: None,
        head,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: (vocab_unpadded < vocab_padded).then_some(vocab_unpadded),
        final_logit_softcap,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// GLM-5.3-Flash (`general.architecture = "glm5-next"`): derived verbatim from
/// `llama.cpp b13122` (`src/models/glm5-next.cpp`). Combines 4-stream Sinkhorn
/// mHC residual mixing (`hc_mult = 4`, `build_hc_mean` head collapse), hybrid
/// Kimi Delta Attention (KDA) linear layers (`head_count_kv[l] == 0`) and NoPE
/// absorbed MLA with K-Pool DSA sparse indexer (full and shared layers),
/// leading dense FFN, and clamped SwiGLU MoE + shared expert.
pub fn glm5_next(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what).with_action(
            "Confirm the artifact with 'bawley inspect'; GLM-5.3-Flash parameters are never guessed.",
        )
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .filter(|&v| v > 0)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("glm5-next artifact is missing positive {key:?}")))
    };
    let req_f32 = |key: &str| -> Result<f32> {
        insp.get(key)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| refuse(format!("glm5-next artifact is missing finite {key:?}")))
    };
    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };
    let get_f32_at = |key: &str, l: usize| -> Option<f32> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_f64()).map(|v| v as f32)
            }
            Some(v) => v.as_f64().map(|v| v as f32),
            None => None,
        }
    };

    let n_layers = req_u64("glm5-next.block_count")?;
    let hidden = req_u64("glm5-next.embedding_length")?;
    let eps = req_f32("glm5-next.attention.layer_norm_rms_epsilon")?;
    let norm_eps = insp
        .get("glm5-next.attention.layer_norm_epsilon")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1e-6);
    let head_k_mla = req_u64("glm5-next.attention.key_length_mla")?;
    let head_v_mla = req_u64("glm5-next.attention.value_length_mla")?;
    let q_lora_rank = req_u64("glm5-next.attention.q_lora_rank")?;
    let kv_lora_rank = req_u64("glm5-next.attention.kv_lora_rank")?;
    let conv_kernel = req_u64("glm5-next.ssm.conv_kernel")?;
    let kda_head_dim = req_u64("glm5-next.kda.head_dim")?;
    let kda_gate_lower_bound = insp
        .get("glm5-next.kda.gate_lower_bound")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite());

    let idx_n_head = req_u64("glm5-next.attention.indexer.head_count")?;
    let idx_head_dim = req_u64("glm5-next.attention.indexer.key_length")?;
    let idx_top_k = req_u64("glm5-next.attention.indexer.top_k")?;
    let idx_kpool = req_u64("glm5-next.attention.indexer.kpool")?;
    if idx_kpool <= 1 || !idx_top_k.is_multiple_of(idx_kpool) {
        return Err(refuse(format!(
            "glm5-next indexer kpool ({idx_kpool}) must be > 1 and divide top_k ({idx_top_k})"
        )));
    }
    let idx_select_tail = match insp.get("glm5-next.attention.indexer.kpool_select_tail") {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        Some(v) => v.as_u64().unwrap_or(1) != 0,
        None => true,
    };

    let hc_count = req_u64("glm5-next.hyper_connection.count")?;
    if hc_count != 4 {
        return Err(refuse(format!(
            "glm5-next requires hyper_connection.count == 4 (got {hc_count})"
        )));
    }
    let sinkhorn_iters = req_u64("glm5-next.hyper_connection.sinkhorn_iterations")?;
    let hc_eps = req_f32("glm5-next.hyper_connection.epsilon")?;

    let leading_dense = insp
        .get_u64("glm5-next.leading_dense_block_count")
        .unwrap_or(0) as usize;
    let expert_count = req_u64("glm5-next.expert_count")?;
    let expert_shared = insp.get_u64("glm5-next.expert_shared_count").unwrap_or(1) as usize;
    let weights_scale = insp
        .get("glm5-next.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let norm_topk_prob = match insp.get("glm5-next.expert_weights_norm") {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        Some(v) => v.as_u64().unwrap_or(1) != 0,
        None => true,
    };
    let gating = match insp.get_u64("glm5-next.expert_gating_func").unwrap_or(0) {
        1 => MoeGating::Softmax,
        _ => MoeGating::Sigmoid,
    };

    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("glm5-next artifact is missing tensor {name:?}")))
    };

    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index].dims[1] as usize;
    let final_norm = index("output_norm.weight")?;
    let head = index("output.weight")?;

    let mut layers = Vec::with_capacity(n_layers);
    let mut seen_full_indexer = false;
    for l in 0..n_layers {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let heads = get_u64_at("glm5-next.attention.head_count", l)
            .filter(|&v| v > 0)
            .ok_or_else(|| refuse(format!("glm5-next missing head_count for layer {l}")))?;
        let kv_heads = get_u64_at("glm5-next.attention.head_count_kv", l).unwrap_or(0);
        let is_recr = kv_heads == 0;

        let make_hc = |kind: &str| -> Result<HcBlockSpec> {
            Ok(HcBlockSpec::Sinkhorn(SinkhornHcSpec {
                fn_proj: index(&pw(&format!("hc_{kind}_fn")))?,
                base: index(&pw(&format!("hc_{kind}_base")))?,
                scale: index(&pw(&format!("hc_{kind}_scale")))?,
                hc_count,
                sinkhorn_iters,
                hc_eps,
                lagged_pre: false,
            }))
        };

        let mixer = if is_recr {
            MixerSpec::Kda(super::graph::KdaSpec {
                q: index(&pw("attn_q"))?,
                k: index(&pw("attn_k"))?,
                v: index(&pw("attn_v"))?,
                o: index(&pw("attn_output"))?,
                q_conv: index(&pw("ssm_conv1d_q"))?,
                k_conv: index(&pw("ssm_conv1d_k"))?,
                v_conv: index(&pw("ssm_conv1d_v"))?,
                f_a: index(&pw("ssm_f_a"))?,
                f_b: index(&pw("ssm_f_b"))?,
                dt_b: index(&format!("blk.{l}.ssm_dt.bias"))?,
                ssm_a: index(&format!("blk.{l}.ssm_a"))?,
                beta: index(&pw("ssm_beta"))?,
                g_a: index(&pw("ssm_g_a"))?,
                g_b: index(&pw("ssm_g_b"))?,
                o_norm: index(&pw("ssm_norm"))?,
                heads,
                head_dim: kda_head_dim,
                conv_kernel,
                gate_lower_bound: kda_gate_lower_bound,
            })
        } else {
            let is_full_idx = get_u64_at("glm5-next.attention.indexer.types", l)
                .map(|v| v != 0)
                .unwrap_or(true);
            let dsa = if is_full_idx {
                seen_full_indexer = true;
                Some(super::graph::DsaIndexerSpec::KPoolFull {
                    q_b: index(&pw("indexer.attn_q_b"))?,
                    k: index(&pw("indexer.attn_k"))?,
                    k_norm_weight: index(&pw("indexer.k_norm"))?,
                    k_norm_bias: index(&format!("blk.{l}.indexer.k_norm.bias"))?,
                    proj: index(&pw("indexer.proj"))?,
                    kpool_gate: index(&pw("indexer_compressor_gate"))?,
                    kpool_ape: index(&pw("indexer_compressor_ape"))?,
                    n_head: idx_n_head,
                    head_dim: idx_head_dim,
                    top_k: idx_top_k,
                    kpool: idx_kpool,
                    select_tail: idx_select_tail,
                    norm_eps,
                })
            } else {
                if !seen_full_indexer {
                    return Err(refuse(format!(
                        "glm5-next layer {l} has shared indexer before any full indexer layer"
                    )));
                }
                Some(super::graph::DsaIndexerSpec::Shared { top_k: idx_top_k })
            };
            MixerSpec::Mla(super::graph::MlaSpec {
                q_proj: super::graph::MlaQProjSpec::Lora {
                    q_a: index(&pw("attn_q_a"))?,
                    q_a_norm: index(&pw("attn_q_a_norm"))?,
                    q_b: index(&pw("attn_q_b"))?,
                    q_lora_rank,
                },
                kv_a_mqa: index(&pw("attn_kv_a_mqa"))?,
                kv_a_norm: index(&pw("attn_kv_a_norm"))?,
                k_b: index(&pw("attn_k_b"))?,
                v_b: index(&pw("attn_v_b"))?,
                o: index(&pw("attn_output"))?,
                heads,
                kv_lora_rank,
                nope_dim: head_k_mla,
                rope_dims: 0,
                v_dim: head_v_mla,
                rope_base: 10_000.0,
                rope_interleaved: true,
                rope_freqs: None,
                kq_scale: 1.0f32 / (head_k_mla as f32).sqrt(),
                dsa,
            })
        };

        let clamp_exp =
            get_f32_at("glm5-next.swiglu_clamp_exp", l).filter(|&v| v.is_finite() && v > 1e-6);
        let clamp_shexp = get_f32_at("glm5-next.swiglu_clamp_shexp", l)
            .filter(|&v| v.is_finite() && v > 1e-6)
            .or(clamp_exp);

        let ffn = if l < leading_dense {
            let gate = index(&pw("ffn_gate"))?;
            let up = index(&pw("ffn_up"))?;
            let down = index(&pw("ffn_down"))?;
            let width = insp.tensors[gate.index].dims[1] as usize;
            match clamp_shexp {
                Some(limit) => FfnSpec::SwiGluClamp {
                    gate,
                    up,
                    down,
                    width,
                    limit,
                },
                None => FfnSpec::SwiGlu {
                    gate,
                    up,
                    down,
                    width,
                },
            }
        } else {
            let expert_used = get_u64_at("glm5-next.expert_used_count", l)
                .filter(|&v| v > 0 && v <= expert_count)
                .ok_or_else(|| {
                    refuse(format!("glm5-next missing expert_used_count for layer {l}"))
                })?;
            let gate_exps = index(&pw("ffn_gate_exps"))?;
            let up_exps = index(&pw("ffn_up_exps"))?;
            let down_exps = index(&pw("ffn_down_exps"))?;
            let exp_width = get_u64_at("glm5-next.expert_feed_forward_length", l)
                .filter(|&v| v > 0)
                .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
            let shexp_gate = index(&pw("ffn_gate_shexp"))?;
            let shexp_up = index(&pw("ffn_up_shexp"))?;
            let shexp_down = index(&pw("ffn_down_shexp"))?;
            let shexp_width = insp.tensors[shexp_gate.index].dims[1] as usize;
            let _ = expert_shared;
            FfnSpec::Moe {
                router: index(&pw("ffn_gate_inp"))?,
                router_bias: None,
                router_scale: None,
                tid2eid: None,
                gate_up: MoeGateUpSpec::Split {
                    gate: gate_exps,
                    up: up_exps,
                },
                down_exps,
                gate_exps_bias: None,
                up_exps_bias: None,
                down_exps_bias: None,
                down_exps_scale: None,
                moe_pre_norm: None,
                moe_out_norm: None,
                expert_count,
                expert_used,
                width: exp_width,
                gating,
                activation: match clamp_exp {
                    Some(limit) => MoeActivation::SwiGluClamp { limit },
                    None => MoeActivation::Silu,
                },
                exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
                norm_topk_prob,
                weights_norm_eps: 0.0,
                weights_scale,
                shared: Some(SharedExpertSpec {
                    gate: shexp_gate,
                    up: shexp_up,
                    down: shexp_down,
                    width: shexp_width,
                    gate_inp: None,
                    activation: match clamp_shexp {
                        Some(limit) => GluActivation::SwiGluClamp { limit },
                        None => GluActivation::Silu,
                    },
                    out_norm: None,
                }),
            }
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: Some(make_hc("attn")?),
            mixer,
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: Some(make_hc("ffn")?),
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "glm5-next".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: Some(HcHeadSpec::Mean),
        ple: None,
        head,
        gemma4_ple: None,
        dsv41_engram: None,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// DeepSeek-V4 (`deepseek4`): 4-stream Sinkhorn mHC + `hc_head`, single-head
/// unified-KV attention with LoRA Q (`wq_a/wq_b` + unweighted Q RMSNorm),
/// trailing-offset NORM RoPE + De-RoPE, per-head `attn_sinks`, grouped LoRA
/// output (`wo_a/wo_b`), sliding-window raw KV, CSA+LID 2x-overlap (`ratio=4`)
/// and HCA (`ratio=128`) KV compression, plus `sqrt(softplus)` clamped-SwiGLU
/// MoE with optional leading `tid2eid` hash-routed layers and shared expert.
/// Derived verbatim from `llama.cpp/src/models/deepseek4.cpp`.
pub fn deepseek4(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what)
            .with_action("Use a DeepSeek-V4 GGUF artifact (general.architecture = deepseek4).")
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("deepseek4 artifact is missing {key:?}")))
    };
    let req_f32 = |key: &str| -> Result<f32> {
        insp.get(key)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| refuse(format!("deepseek4 artifact is missing finite {key:?}")))
    };
    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };
    let get_f32_at = |key: &str, l: usize| -> Option<f32> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_f64()).map(|v| v as f32)
            }
            Some(v) => v.as_f64().map(|v| v as f32),
            None => None,
        }
    };
    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("deepseek4 artifact is missing tensor {name:?}")))
    };

    let block_count = req_u64("deepseek4.block_count")?;
    let nextn = insp.get_u64("deepseek4.nextn_predict_layers").unwrap_or(0) as usize;
    let n_layers = if nextn > 0 && block_count > nextn {
        let n_main = block_count - nextn;
        if find(&format!("blk.{n_main}.nextn.eh_proj.weight")).is_some() {
            n_main
        } else {
            block_count
        }
    } else {
        block_count
    };
    if n_layers == 0 {
        return Err(refuse("deepseek4 block_count must be > 0".into()));
    }

    let hidden = req_u64("deepseek4.embedding_length")?;
    let heads = req_u64("deepseek4.attention.head_count")?;
    let head_dim = req_u64("deepseek4.attention.key_length")?;
    let rope_dims = insp
        .get_u64("deepseek4.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if rope_dims == 0 || rope_dims > head_dim || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "deepseek4 invalid rope.dimension_count {rope_dims} for head_dim {head_dim}"
        )));
    }
    let rope_base = insp
        .get("deepseek4.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(10_000.0);
    let compress_rope_base = insp
        .get("deepseek4.attention.compress_rope_freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(rope_base);
    let eps = req_f32("deepseek4.attention.layer_norm_rms_epsilon")?;
    let q_lora_rank = req_u64("deepseek4.attention.q_lora_rank")?;
    let window = req_u64("deepseek4.attention.sliding_window")?;
    let o_groups = req_u64("deepseek4.attention.output_group_count")?;
    let o_lora_rank = req_u64("deepseek4.attention.output_lora_rank")?;
    if heads == 0
        || o_groups == 0
        || !heads.is_multiple_of(o_groups)
        || o_lora_rank == 0
        || window == 0
    {
        return Err(refuse(format!(
            "deepseek4 invalid attention geometry: heads={heads}, o_groups={o_groups}, o_lora_rank={o_lora_rank}, window={window}"
        )));
    }

    let hc_count = req_u64("deepseek4.hyper_connection.count")?;
    if hc_count != 4 {
        return Err(refuse(format!(
            "deepseek4 requires hyper_connection.count == 4 (got {hc_count})"
        )));
    }
    let sinkhorn_iters = req_u64("deepseek4.hyper_connection.sinkhorn_iterations")?;
    let hc_eps = req_f32("deepseek4.hyper_connection.epsilon")?;
    let hash_layer_count = insp.get_u64("deepseek4.hash_layer_count").unwrap_or(0) as usize;

    let compress_ratios: Vec<usize> = match insp.get("deepseek4.attention.compress_ratios") {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if arr.len() >= n_layers => arr
            .iter()
            .take(n_layers)
            .map(|v| {
                v.as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| refuse("deepseek4 compress_ratios entry is not integer".into()))
            })
            .collect::<Result<Vec<_>>>()?,
        _ => {
            return Err(refuse(format!(
                "deepseek4 artifact lacks attention.compress_ratios with at least {n_layers} entries"
            )));
        }
    };

    let idx_n_head = insp
        .get_u64("deepseek4.attention.indexer.head_count")
        .unwrap_or(0) as usize;
    let idx_head_dim = insp
        .get_u64("deepseek4.attention.indexer.key_length")
        .unwrap_or(0) as usize;
    let idx_top_k = insp
        .get_u64("deepseek4.attention.indexer.top_k")
        .unwrap_or(0) as usize;

    let expert_count = req_u64("deepseek4.expert_count")?;
    let expert_used = req_u64("deepseek4.expert_used_count")?;
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "deepseek4 invalid expert geometry: expert_count={expert_count}, expert_used={expert_used}"
        )));
    }
    let weights_scale = insp
        .get("deepseek4.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let norm_topk_prob = match insp.get("deepseek4.expert_weights_norm") {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        Some(v) => v.as_u64().unwrap_or(1) != 0,
        None => true,
    };
    if let Some(gf) = insp.get_u64("deepseek4.expert_gating_func") {
        if gf != 4 {
            return Err(refuse(format!(
                "deepseek4 requires expert_gating_func == 4 (sqrtsoftplus), got {gf}"
            )));
        }
    }

    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index].dims[1] as usize;
    let final_norm = index("output_norm.weight")?;
    let head = index("output.weight")?;
    let hc_head = Some(HcHeadSpec::SinkhornHead {
        fn_proj: index("output_hc_fn.weight")?,
        base: index("output_hc_base.weight")?,
        scale: index("output_hc_scale.weight")?,
        hc_count,
        hc_eps,
    });

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &ratio) in compress_ratios.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let make_hc = |kind: &str| -> Result<HcBlockSpec> {
            Ok(HcBlockSpec::Sinkhorn(SinkhornHcSpec {
                fn_proj: index(&pw(&format!("hc_{kind}_fn")))?,
                base: index(&pw(&format!("hc_{kind}_base")))?,
                scale: index(&pw(&format!("hc_{kind}_scale")))?,
                hc_count,
                sinkhorn_iters,
                hc_eps,
                lagged_pre: false,
            }))
        };

        let comp = match ratio {
            0 => Dsv4CompSpec::None,
            128 => Dsv4CompSpec::V4Hca {
                ratio: 128,
                comp_wkv: index(&pw("attn_compressor_kv"))?,
                comp_wgate: index(&pw("attn_compressor_gate"))?,
                comp_ape: index(&pw("attn_compressor_ape"))?,
                comp_norm: index(&pw("attn_compressor_norm"))?,
            },
            4 => {
                if idx_n_head == 0 || idx_head_dim < rope_dims || idx_top_k == 0 {
                    return Err(refuse(format!(
                        "deepseek4 layer {l} CSA+LID requires valid indexer geometry (heads={idx_n_head}, dim={idx_head_dim}, top_k={idx_top_k})"
                    )));
                }
                Dsv4CompSpec::V4CsaLid {
                    ratio: 4,
                    comp_wkv: index(&pw("attn_compressor_kv"))?,
                    comp_wgate: index(&pw("attn_compressor_gate"))?,
                    comp_ape: index(&pw("attn_compressor_ape"))?,
                    comp_norm: index(&pw("attn_compressor_norm"))?,
                    lid_wkv: index(&pw("indexer_compressor_kv"))?,
                    lid_wgate: index(&pw("indexer_compressor_gate"))?,
                    lid_ape: index(&pw("indexer_compressor_ape"))?,
                    lid_norm: index(&pw("indexer_compressor_norm"))?,
                    idx_q_b: index(&pw("indexer.attn_q_b"))?,
                    idx_proj: index(&pw("indexer.proj"))?,
                    idx_n_head,
                    idx_head_dim,
                    idx_top_k,
                }
            }
            other => {
                return Err(refuse(format!(
                    "deepseek4 layer {l} unsupported compress ratio {other} (expected 0, 4, or 128)"
                )));
            }
        };

        let mixer = MixerSpec::Dsv4Attn(Dsv4AttnSpec {
            layer_idx: l,
            q_a: index(&pw("attn_q_a"))?,
            q_a_norm: index(&pw("attn_q_a_norm"))?,
            q_b: index(&pw("attn_q_b"))?,
            kv: index(&pw("attn_kv"))?,
            kv_norm: index(&pw("attn_kv_a_norm"))?,
            attn_sinks: index(&pw("attn_sinks"))?,
            wo_a: index(&pw("attn_output_a"))?,
            wo_b: index(&pw("attn_output_b"))?,
            q_lora_rank,
            heads,
            head_dim,
            rope_dims,
            rope_base: if ratio != 0 {
                compress_rope_base
            } else {
                rope_base
            },
            o_groups,
            o_lora_rank,
            window,
            q_rmsnorm: true,
            comp,
        });

        let clamp_exp =
            get_f32_at("deepseek4.swiglu_clamp_exp", l).filter(|&v| v.is_finite() && v > 1e-6);
        let clamp_shexp = get_f32_at("deepseek4.swiglu_clamp_shexp", l)
            .filter(|&v| v.is_finite() && v > 1e-6)
            .or(clamp_exp);

        let gate_exps = index(&pw("ffn_gate_exps"))?;
        let up_exps = index(&pw("ffn_up_exps"))?;
        let down_exps = index(&pw("ffn_down_exps"))?;
        let exp_width = get_u64_at("deepseek4.expert_feed_forward_length", l)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
        let shexp_gate = index(&pw("ffn_gate_shexp"))?;
        let shexp_up = index(&pw("ffn_up_shexp"))?;
        let shexp_down = index(&pw("ffn_down_shexp"))?;
        let shexp_width = insp.tensors[shexp_gate.index].dims[1] as usize;

        let (tid2eid, exp_probs_bias) = if l < hash_layer_count {
            (Some(index(&pw("ffn_gate_tid2eid"))?), None)
        } else {
            (None, find(&format!("blk.{l}.exp_probs_b.bias")))
        };

        let ffn = FfnSpec::Moe {
            router: index(&pw("ffn_gate_inp"))?,
            router_bias: None,
            router_scale: None,
            tid2eid,
            gate_up: MoeGateUpSpec::Split {
                gate: gate_exps,
                up: up_exps,
            },
            down_exps,
            gate_exps_bias: None,
            up_exps_bias: None,
            down_exps_bias: None,
            down_exps_scale: None,
            moe_pre_norm: None,
            moe_out_norm: None,
            expert_count,
            expert_used,
            width: exp_width,
            gating: MoeGating::SqrtSoftplus,
            activation: match clamp_exp {
                Some(limit) => MoeActivation::SwiGluClamp { limit },
                None => MoeActivation::Silu,
            },
            exp_probs_bias,
            norm_topk_prob,
            weights_norm_eps: 0.0,
            weights_scale,
            shared: Some(SharedExpertSpec {
                gate: shexp_gate,
                up: shexp_up,
                down: shexp_down,
                width: shexp_width,
                gate_inp: None,
                activation: match clamp_shexp {
                    Some(limit) => GluActivation::SwiGluClamp { limit },
                    None => GluActivation::Silu,
                },
                out_norm: None,
            }),
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: Some(make_hc("attn")?),
            mixer,
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: Some(make_hc("ffn")?),
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer: None,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "deepseek4".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head,
        ple: None,
        gemma4_ple: None,
        dsv41_engram: None,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}

/// DeepSeek-V4.1-Flash (`deepseek41`): lagged single-pass 4-stream Sinkhorn mHC
/// (no `hc_head`; final collapse uses the last FFN's `pre`), shared compressed
/// KV (`ratio` 0/1/2) and shared sparse indexer with optional 2-level candidate
/// block selection, off-GPU multi-layer Engram n-gram PLE residual injection,
/// and `sqrt(softplus)` clamped-SwiGLU MoE + shared expert. Derived verbatim
/// from `llama.cpp/src/models/deepseek41.cpp`.
pub fn deepseek41(insp: &GgufInspection) -> Result<ModelGraph> {
    let refuse = |what: String| {
        BawleyError::new(ErrorCode::UnsupportedArchitecture, what)
            .with_action("Use a DeepSeek-V4.1 GGUF artifact (general.architecture = deepseek41).")
    };
    let req_u64 = |key: &str| -> Result<usize> {
        insp.get_u64(key)
            .map(|v| v as usize)
            .ok_or_else(|| refuse(format!("deepseek41 artifact is missing {key:?}")))
    };
    let req_f32 = |key: &str| -> Result<f32> {
        insp.get(key)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .ok_or_else(|| refuse(format!("deepseek41 artifact is missing finite {key:?}")))
    };
    let get_u64_at = |key: &str, l: usize| -> Option<usize> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_u64()).map(|v| v as usize)
            }
            Some(v) => v.as_u64().map(|v| v as usize),
            None => None,
        }
    };
    let get_f32_at = |key: &str, l: usize| -> Option<f32> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => {
                arr.get(l).and_then(|v| v.as_f64()).map(|v| v as f32)
            }
            Some(v) => v.as_f64().map(|v| v as f32),
            None => None,
        }
    };
    let find = |name: &str| -> Option<Tensor> {
        insp.tensors
            .iter()
            .position(|t| t.name == name)
            .map(|index| Tensor { index })
    };
    let index = |name: &str| -> Result<Tensor> {
        find(name).ok_or_else(|| refuse(format!("deepseek41 artifact is missing tensor {name:?}")))
    };

    let n_layers = req_u64("deepseek41.block_count")?;
    if n_layers == 0 {
        return Err(refuse("deepseek41 block_count must be > 0".into()));
    }
    let hidden = req_u64("deepseek41.embedding_length")?;
    let heads = req_u64("deepseek41.attention.head_count")?;
    let head_dim = req_u64("deepseek41.attention.key_length")?;
    let rope_dims = insp
        .get_u64("deepseek41.rope.dimension_count")
        .map(|v| v as usize)
        .unwrap_or(head_dim);
    if rope_dims == 0 || rope_dims > head_dim || !rope_dims.is_multiple_of(2) {
        return Err(refuse(format!(
            "deepseek41 invalid rope.dimension_count {rope_dims} for head_dim {head_dim}"
        )));
    }
    let rope_base = insp
        .get("deepseek41.rope.freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(10_000.0);
    let compress_rope_base = insp
        .get("deepseek41.attention.compress_rope_freq_base")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(rope_base);
    let eps = req_f32("deepseek41.attention.layer_norm_rms_epsilon")?;
    let q_lora_rank = req_u64("deepseek41.attention.q_lora_rank")?;
    let window = req_u64("deepseek41.attention.sliding_window")?;
    let o_groups = req_u64("deepseek41.attention.output_group_count")?;
    let o_lora_rank = req_u64("deepseek41.attention.output_lora_rank")?;
    if heads == 0
        || o_groups == 0
        || !heads.is_multiple_of(o_groups)
        || o_lora_rank == 0
        || window == 0
    {
        return Err(refuse(format!(
            "deepseek41 invalid attention geometry: heads={heads}, o_groups={o_groups}, o_lora_rank={o_lora_rank}, window={window}"
        )));
    }

    let hc_count = req_u64("deepseek41.hyper_connection.count")?;
    if hc_count != 4 {
        return Err(refuse(format!(
            "deepseek41 requires hyper_connection.count == 4 (got {hc_count})"
        )));
    }
    let sinkhorn_iters = req_u64("deepseek41.hyper_connection.sinkhorn_iterations")?;
    let hc_eps = req_f32("deepseek41.hyper_connection.epsilon")?;

    let idx_n_head = req_u64("deepseek41.attention.indexer.head_count")?;
    let idx_head_dim = req_u64("deepseek41.attention.indexer.key_length")?;
    let idx_top_k = req_u64("deepseek41.attention.indexer.top_k")?;
    if idx_n_head == 0 || idx_head_dim < rope_dims || idx_top_k == 0 {
        return Err(refuse(format!(
            "deepseek41 invalid indexer geometry: heads={idx_n_head}, dim={idx_head_dim}, top_k={idx_top_k}"
        )));
    }

    let compress_ratios: Vec<usize> = match insp.get("deepseek41.attention.compress_ratios") {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if arr.len() >= n_layers => arr
            .iter()
            .take(n_layers)
            .map(|v| {
                v.as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| refuse("deepseek41 compress_ratios entry is not integer".into()))
            })
            .collect::<Result<Vec<_>>>()?,
        _ => {
            return Err(refuse(format!(
                "deepseek41 artifact lacks attention.compress_ratios with at least {n_layers} entries"
            )));
        }
    };

    let read_u32_list = |key: &str| -> Result<Vec<usize>> {
        match insp.get(key) {
            Some(bawley_manifest::gguf::GgufValue::Array(arr)) => arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| refuse(format!("deepseek41 {key:?} entry is not integer")))
                })
                .collect(),
            _ => Err(refuse(format!(
                "deepseek41 artifact is missing array {key:?}"
            ))),
        }
    };
    let kv_src_layers = read_u32_list("deepseek41.attention.kv_source_layers")?;
    let idx_src_layers = read_u32_list("deepseek41.attention.indexer.source_layers")?;
    if kv_src_layers.iter().any(|&il| il >= n_layers)
        || idx_src_layers.iter().any(|&il| il >= n_layers)
    {
        return Err(refuse(
            "deepseek41 kv/indexer source layer out of range".into(),
        ));
    }

    let mut kv_src: Vec<Option<usize>> = vec![None; n_layers];
    let mut topk_src: Vec<Option<usize>> = vec![None; n_layers];
    let mut last_kv: Option<usize> = None;
    let mut last_idx: Option<usize> = None;
    for (il, &ratio) in compress_ratios.iter().enumerate() {
        let is_kv = kv_src_layers.contains(&il);
        let is_idx = idx_src_layers.contains(&il);
        if (is_kv || is_idx) && ratio == 0 {
            return Err(refuse(format!(
                "deepseek41 source layer {il} has compress_ratio 0"
            )));
        }
        if is_kv {
            last_kv = Some(il);
        }
        if is_idx {
            last_idx = Some(il);
        }
        if ratio == 0 {
            continue;
        }
        let (Some(lk), Some(li)) = (last_kv, last_idx) else {
            return Err(refuse(format!(
                "deepseek41 layer {il} has ratio {ratio} before any kv/indexer source"
            )));
        };
        if ratio > 2 || li < lk || compress_ratios[lk] != ratio || compress_ratios[li] != ratio {
            return Err(refuse(format!(
                "deepseek41 layer {il}: ratio {ratio} without matching kv/indexer source"
            )));
        }
        kv_src[il] = Some(lk);
        topk_src[il] = Some(li);
    }

    let cand_src: Option<usize> = insp
        .get("deepseek41.attention.indexer.candidate_source_layer")
        .and_then(|v| v.as_i64())
        .and_then(|v| if v >= 0 { Some(v as usize) } else { None });
    let (cand_topk_blocks, cand_block_size) = if let Some(cs) = cand_src {
        let tb = req_u64("deepseek41.attention.indexer.candidate_top_k_blocks")?;
        let bs = req_u64("deepseek41.attention.indexer.candidate_block_size")?;
        if cs >= n_layers || topk_src[cs] != Some(cs) || tb == 0 || bs == 0 {
            return Err(refuse(
                "deepseek41 invalid candidate selection metadata".into(),
            ));
        }
        for il in (cs + 1)..n_layers {
            if topk_src[il] == Some(il) && compress_ratios[il] != compress_ratios[cs] {
                return Err(refuse(
                    "deepseek41 candidate consumers must share source compress_ratio".into(),
                ));
            }
        }
        (tb, bs)
    } else {
        (0, 0)
    };

    // Optional multi-layer off-GPU Engram PLE (`deepseek41.cpp:85-127`).
    let mut engram_layer_map: Vec<Option<usize>> = vec![None; n_layers];
    let dsv41_engram = match insp.get("deepseek41.ple.layers") {
        Some(bawley_manifest::gguf::GgufValue::Array(arr)) if !arr.is_empty() => {
            let e_layers: Vec<usize> = arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| refuse("deepseek41 ple.layers entry is not integer".into()))
                })
                .collect::<Result<Vec<_>>>()?;
            let ngram_size = req_u64("deepseek41.ple.ngram_size")?;
            let heads_per_ngram = req_u64("deepseek41.ple.heads_per_ngram")?;
            let ple_head_dim = req_u64("deepseek41.embedding_length_per_layer")?;
            let pad_id = req_u64("deepseek41.engram.pad_token_id")?;
            let token_map: Vec<i32> = match insp.get("deepseek41.engram.token_map") {
                Some(bawley_manifest::gguf::GgufValue::Array(tm)) => tm
                    .iter()
                    .map(|v| {
                        v.as_i64()
                            .and_then(|x| i32::try_from(x).ok())
                            .ok_or_else(|| {
                                refuse("deepseek41 engram.token_map entry is not i32".into())
                            })
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(refuse("deepseek41 missing engram.token_map".into())),
            };
            let multipliers: Vec<u64> = match insp.get("deepseek41.ple.layer_multipliers") {
                Some(bawley_manifest::gguf::GgufValue::Array(ms)) => ms
                    .iter()
                    .map(|v| {
                        v.as_u64().ok_or_else(|| {
                            refuse("deepseek41 ple.layer_multipliers entry is not u64".into())
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(refuse("deepseek41 missing ple.layer_multipliers".into())),
            };
            let head_offsets: Vec<u32> = match insp.get("deepseek41.ple.head_offsets") {
                Some(bawley_manifest::gguf::GgufValue::Array(ho)) => ho
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|x| u32::try_from(x).ok())
                            .ok_or_else(|| {
                                refuse("deepseek41 ple.head_offsets entry is not u32".into())
                            })
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(refuse("deepseek41 missing ple.head_offsets".into())),
            };
            let head_vocab_sizes: Vec<u32> = match insp.get("deepseek41.ple.head_vocab_sizes") {
                Some(bawley_manifest::gguf::GgufValue::Array(hv)) => hv
                    .iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|x| u32::try_from(x).ok())
                            .ok_or_else(|| {
                                refuse("deepseek41 ple.head_vocab_sizes entry is not u32".into())
                            })
                    })
                    .collect::<Result<Vec<_>>>()?,
                _ => return Err(refuse("deepseek41 missing ple.head_vocab_sizes".into())),
            };
            let n_e = e_layers.len();
            let n_cols = if ngram_size >= 2 {
                (ngram_size - 1) * heads_per_ngram
            } else {
                0
            };
            if n_cols == 0
                || ple_head_dim == 0
                || multipliers.len() != n_e * ngram_size
                || head_offsets.len() != n_e * n_cols
                || head_vocab_sizes.len() != n_e * n_cols
                || pad_id >= token_map.len()
            {
                return Err(refuse("deepseek41 engram metadata is inconsistent".into()));
            }
            for (e, &il) in e_layers.iter().enumerate() {
                if il >= n_layers || (e > 0 && il <= e_layers[e - 1]) {
                    return Err(refuse(format!(
                        "deepseek41 engram layer {il} out of range or out of order"
                    )));
                }
                engram_layer_map[il] = Some(e);
            }
            let table = index("per_layer_token_embd.weight")?;
            let table_rows = insp.tensors[table.index].dims[1] as usize;
            for c in 0..(n_e * n_cols) {
                if head_vocab_sizes[c] < 2
                    || (head_offsets[c] as usize) + (head_vocab_sizes[c] as usize) > table_rows
                {
                    return Err(refuse(format!(
                    "deepseek41 engram head {c} bucket range exceeds per_layer_token_embd rows ({table_rows})"
                )));
                }
            }
            Some(Dsv41EngramGlobalSpec {
                table,
                ngram_size,
                heads_per_ngram,
                head_dim: ple_head_dim,
                pad_id,
                token_map,
                multipliers,
                head_offsets,
                head_vocab_sizes,
            })
        }
        _ => None,
    };

    let expert_count = req_u64("deepseek41.expert_count")?;
    let expert_used = req_u64("deepseek41.expert_used_count")?;
    if expert_count == 0 || expert_used == 0 || expert_used > expert_count {
        return Err(refuse(format!(
            "deepseek41 invalid expert geometry: expert_count={expert_count}, expert_used={expert_used}"
        )));
    }
    let weights_scale = insp
        .get("deepseek41.expert_weights_scale")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let expert_weights_norm = match insp.get("deepseek41.expert_weights_norm") {
        Some(bawley_manifest::gguf::GgufValue::Bool(b)) => *b,
        Some(v) => v.as_u64().unwrap_or(1) != 0,
        None => true,
    };
    let norm_topk_prob = expert_weights_norm && expert_used > 1;
    if let Some(gf) = insp.get_u64("deepseek41.expert_gating_func") {
        if gf != 4 {
            return Err(refuse(format!(
                "deepseek41 requires expert_gating_func == 4 (sqrtsoftplus), got {gf}"
            )));
        }
    }

    let embedding = index("token_embd.weight")?;
    let vocab = insp.tensors[embedding.index].dims[1] as usize;
    let final_norm = index("output_norm.weight")?;
    let head = index("output.weight")?;

    let mut layers = Vec::with_capacity(n_layers);
    for (l, &ratio) in compress_ratios.iter().enumerate() {
        let pw = |s: &str| format!("blk.{l}.{s}.weight");
        let make_hc = |kind: &str| -> Result<HcBlockSpec> {
            Ok(HcBlockSpec::Sinkhorn(SinkhornHcSpec {
                fn_proj: index(&pw(&format!("hc_{kind}_fn")))?,
                base: index(&pw(&format!("hc_{kind}_base")))?,
                scale: index(&pw(&format!("hc_{kind}_scale")))?,
                hc_count,
                sinkhorn_iters,
                hc_eps,
                lagged_pre: true,
            }))
        };

        let comp = if ratio == 0 {
            Dsv4CompSpec::None
        } else {
            let ks = kv_src[l].unwrap();
            let ts = topk_src[l].unwrap();
            let (comp_wkv, comp_wgate, comp_norm, idx_k, idx_k_norm) = if ks == l {
                (
                    Some(index(&pw("attn_compressor_kv"))?),
                    if ratio > 1 {
                        Some(index(&pw("attn_compressor_gate"))?)
                    } else {
                        None
                    },
                    Some(index(&pw("attn_compressor_norm"))?),
                    Some(index(&pw("indexer.attn_k"))?),
                    Some(index(&pw("indexer.k_norm"))?),
                )
            } else {
                (None, None, None, None, None)
            };
            let (idx_q_b, idx_proj) = if ts == l {
                (
                    Some(index(&pw("indexer.attn_q_b"))?),
                    Some(index(&pw("indexer.proj"))?),
                )
            } else {
                (None, None)
            };
            Dsv4CompSpec::V41 {
                ratio,
                kv_src: ks,
                topk_src: ts,
                comp_wkv,
                comp_wgate,
                comp_norm,
                idx_k,
                idx_k_norm,
                idx_q_b,
                idx_proj,
                idx_n_head,
                idx_head_dim,
                idx_top_k,
                cand_src,
                cand_topk_blocks,
                cand_block_size,
            }
        };

        let mixer = MixerSpec::Dsv4Attn(Dsv4AttnSpec {
            layer_idx: l,
            q_a: index(&pw("attn_q_a"))?,
            q_a_norm: index(&pw("attn_q_a_norm"))?,
            q_b: index(&pw("attn_q_b"))?,
            kv: index(&pw("attn_kv"))?,
            kv_norm: index(&pw("attn_kv_a_norm"))?,
            attn_sinks: index(&pw("attn_sinks"))?,
            wo_a: index(&pw("attn_output_a"))?,
            wo_b: index(&pw("attn_output_b"))?,
            q_lora_rank,
            heads,
            head_dim,
            rope_dims,
            rope_base: if ratio != 0 {
                compress_rope_base
            } else {
                rope_base
            },
            o_groups,
            o_lora_rank,
            window,
            q_rmsnorm: false,
            comp,
        });

        let clamp_exp =
            get_f32_at("deepseek41.swiglu_clamp_exp", l).filter(|&v| v.is_finite() && v > 1e-6);
        let clamp_shexp = get_f32_at("deepseek41.swiglu_clamp_shexp", l)
            .filter(|&v| v.is_finite() && v > 1e-6)
            .or(clamp_exp);

        let gate_exps = index(&pw("ffn_gate_exps"))?;
        let up_exps = index(&pw("ffn_up_exps"))?;
        let down_exps = index(&pw("ffn_down_exps"))?;
        let exp_width = get_u64_at("deepseek41.expert_feed_forward_length", l)
            .filter(|&v| v > 0)
            .unwrap_or_else(|| insp.tensors[down_exps.index].dims[0] as usize);
        let shexp_gate = index(&pw("ffn_gate_shexp"))?;
        let shexp_up = index(&pw("ffn_up_shexp"))?;
        let shexp_down = index(&pw("ffn_down_shexp"))?;
        let shexp_width = insp.tensors[shexp_gate.index].dims[1] as usize;

        let ffn = FfnSpec::Moe {
            router: index(&pw("ffn_gate_inp"))?,
            router_bias: None,
            router_scale: None,
            tid2eid: None,
            gate_up: MoeGateUpSpec::Split {
                gate: gate_exps,
                up: up_exps,
            },
            down_exps,
            gate_exps_bias: None,
            up_exps_bias: None,
            down_exps_bias: None,
            down_exps_scale: None,
            moe_pre_norm: None,
            moe_out_norm: None,
            expert_count,
            expert_used,
            width: exp_width,
            gating: MoeGating::SqrtSoftplus,
            activation: match clamp_exp {
                Some(limit) => MoeActivation::SwiGluClamp { limit },
                None => MoeActivation::Silu,
            },
            exp_probs_bias: find(&format!("blk.{l}.exp_probs_b.bias")),
            norm_topk_prob,
            weights_norm_eps: 0.0,
            weights_scale,
            shared: Some(SharedExpertSpec {
                gate: shexp_gate,
                up: shexp_up,
                down: shexp_down,
                width: shexp_width,
                gate_inp: None,
                activation: match clamp_shexp {
                    Some(limit) => GluActivation::SwiGluClamp { limit },
                    None => GluActivation::Silu,
                },
                out_norm: None,
            }),
        };

        let dsv41_engram_layer = match engram_layer_map[l] {
            Some(module_idx) => Some(Dsv41EngramLayerSpec {
                module_idx,
                engram_kv: index(&pw("engram_kv"))?,
                engram_gate: index(&pw("engram_gate"))?,
            }),
            None => None,
        };

        layers.push(LayerSpec {
            pre_norm: Some(index(&pw("attn_norm"))?),
            hc_attn: Some(make_hc("attn")?),
            mixer,
            mixer_out_norm: None,
            post_norm: Some(index(&pw("ffn_norm"))?),
            hc_ffn: Some(make_hc("ffn")?),
            ffn,
            ffn_out_norm: None,
            gemma4_ple_layer: None,
            dsv41_engram_layer,
            out_scale: None,
        });
    }

    Ok(ModelGraph {
        architecture: "deepseek41".to_string(),
        hidden,
        vocab,
        eps,
        embedding,
        tok_norm: None,
        embedding_scale: None,
        hc_count,
        layers,
        output_res_query: None,
        inkling2_loop: None,
        final_norm: Some(final_norm),
        hc_head: Some(HcHeadSpec::LaggedPre),
        ple: None,
        gemma4_ple: None,
        dsv41_engram,
        head,
        vocab_unpadded: None,
        final_logit_softcap: None,
        mtp: None,
        eos_token_id: insp
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32),
    })
}
