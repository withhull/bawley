//! Synthetic GGUF fixtures.
//!
//! These builders produce *valid* GGUF files with tiny but real shapes. They
//! prove parser, planner, packer, and pipeline code paths. They are never
//! evidence that a real oversized model will behave the same way (PRD §18.1);
//! tests that use them must say so.

use std::path::Path;

use crate::error::Result;

/// A tiny Qwen3-shaped (or Qwen3-MoE-shaped) fixture configuration.
#[derive(Debug, Clone)]
pub struct SyntheticConfig {
    pub arch: String,
    pub name: String,
    pub layers: u32,
    pub hidden: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub vocab: u32,
    pub context: u64,
    pub expert_count: Option<u32>,
    pub expert_used: Option<u32>,
    /// Store expert tensors as Q4_0 to exercise quantized size math.
    pub quantize_experts: bool,
    /// Hybrid (qwen35) geometry; absent for dense-attention fixtures.
    pub hybrid: Option<HybridFixture>,
}

/// Geometry for the qwen35 synthetic fixture: alternating Gated DeltaNet
/// and full-attention layers plus an optional trailing MTP block.
#[derive(Debug, Clone)]
pub struct HybridFixture {
    /// Every Nth served layer is a full-attention layer (1-based).
    pub full_attention_interval: u32,
    /// Trailing non-served MTP (`nextn`) blocks appended after the stack.
    pub nextn_layers: u32,
    pub ssm_group_count: u32,
    pub ssm_state_size: u32,
    pub ssm_inner_size: u32,
    pub ssm_conv_kernel: u32,
    pub ssm_time_step_rank: u32,
    /// When set, the fixture carries a per-layer attention array instead of
    /// relying on the interval alone. The `U32s` variant writes a malformed
    /// array (non-boolean entries) for refusal tests.
    pub recurrent_layers_array: Option<RecurrentLayerFlags>,
    /// Write no `full_attention_interval` key at all (array-only artifact).
    pub omit_interval_key: bool,
}

/// Per-layer array contents for the hybrid fixture.
#[derive(Debug, Clone)]
pub enum RecurrentLayerFlags {
    /// llama.cpp semantics: true = recurrent (linear attention).
    Bools(Vec<bool>),
    /// Deliberately malformed: non-boolean entries.
    U32s(Vec<u32>),
}

impl SyntheticConfig {
    pub fn tiny_qwen3() -> Self {
        Self {
            arch: "qwen3".into(),
            name: "bawley-fixture-qwen3-tiny".into(),
            layers: 2,
            hidden: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 256,
            vocab: 512,
            context: 4096,
            expert_count: None,
            expert_used: None,
            quantize_experts: false,
            hybrid: None,
        }
    }

    /// Tiny Gemma 3 text (ADR-013): six layers so one is global, a
    /// window of 8 so short prompts cross it, tied head, F16 weights.
    /// Hidden 36 keeps embedding rows distinct: fixture values repeat every
    /// 64 elements, so a hidden size that is a multiple of 64 gives every
    /// token the same row and makes the model blind to its input.
    pub fn tiny_gemma3() -> Self {
        Self {
            arch: "gemma3".into(),
            name: "bawley-fixture-gemma3-tiny".into(),
            layers: 6,
            hidden: 36,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            ffn: 128,
            vocab: 512,
            context: 4096,
            expert_count: None,
            expert_used: None,
            quantize_experts: false,
            hybrid: None,
        }
    }

    pub fn tiny_llama() -> Self {
        Self {
            arch: "llama".into(),
            name: "bawley-fixture-llama-tiny".into(),
            layers: 2,
            hidden: 96,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 128,
            vocab: 512,
            context: 4096,
            expert_count: None,
            expert_used: None,
            quantize_experts: false,
            hybrid: None,
        }
    }

    /// Tiny Qwen2 / Qwen2.5 fixture with QKV biases (`attn_{q,k,v}.bias`),
    /// NeoX split-half RoPE, SwiGLU FFN, and non-64-divisible hidden size so
    /// token embedding rows stay distinct.
    pub fn tiny_qwen2() -> Self {
        Self {
            arch: "qwen2".into(),
            name: "bawley-fixture-qwen2-tiny".into(),
            layers: 2,
            hidden: 96,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 128,
            vocab: 512,
            context: 4096,
            expert_count: None,
            expert_used: None,
            quantize_experts: false,
            hybrid: None,
        }
    }

    pub fn tiny_qwen3moe() -> Self {
        Self {
            arch: "qwen3moe".into(),
            name: "bawley-fixture-qwen3moe-tiny".into(),
            layers: 2,
            hidden: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 64,
            vocab: 512,
            context: 4096,
            expert_count: Some(8),
            expert_used: Some(2),
            quantize_experts: true,
            hybrid: None,
        }
    }

    /// Tiny Qwen3.8 / Qwen4 (`qwen4exp`) hybrid MoE fixture exercising every
    /// Qwen4 architectural mechanism:
    /// - Hyper-Connections (`hc=2`, `low_rank=16`, merged + split `down_inject`, `output_hc_*`),
    /// - 3:1 hybrid grouped Gated DeltaNet (`groups=2, dt_rank=4`, sigmoid gate,
    ///   merged `attn_qkv_gate` + `ssm_beta_alpha` on layer 0, split on layers 1-2),
    /// - Qwen Sparse Attention (QSA indexer: `n_head=2, head_dim=16, top_k=4, compress_ratio=2`)
    ///   on layer 3,
    /// - Off-GPU host-streamed PLE n-gram table (`F8_E4M3` + F32 scale) on layer 1,
    /// - 8 routed experts (top-2 active, Q4_0, merged `ffn_gate_up_exps` on even layers +
    ///   split on odd layers) + sigmoid-gated shared expert.
    pub fn tiny_qwen4exp() -> Self {
        Self {
            arch: "qwen4exp".into(),
            name: "bawley-fixture-qwen4exp-tiny".into(),
            layers: 4,
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 64,
            vocab: 512,
            context: 4096,
            expert_count: Some(8),
            expert_used: Some(2),
            quantize_experts: true,
            hybrid: Some(HybridFixture {
                full_attention_interval: 4,
                nextn_layers: 0,
                ssm_group_count: 2,
                ssm_state_size: 8,
                ssm_inner_size: 32,
                ssm_conv_kernel: 4,
                ssm_time_step_rank: 4,
                recurrent_layers_array: None,
                omit_interval_key: false,
            }),
        }
    }

    /// Tiny Qwen3.5 / Qwen3.6 hybrid MoE (`qwen35moe`): 4 served layers
    /// (3 Gated DeltaNet + 1 gated full attention) with 8 routed experts
    /// (top-2 active, Q4_0) plus sigmoid-gated shared expert, and 1 MTP block.
    pub fn tiny_qwen35moe() -> Self {
        Self {
            arch: "qwen35moe".into(),
            name: "bawley-fixture-qwen35moe-tiny".into(),
            layers: 4,
            hidden: 96,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ffn: 64,
            vocab: 512,
            context: 4096,
            expert_count: Some(8),
            expert_used: Some(2),
            quantize_experts: true,
            hybrid: Some(HybridFixture {
                full_attention_interval: 4,
                nextn_layers: 1,
                ssm_group_count: 2,
                ssm_state_size: 8,
                ssm_inner_size: 16,
                ssm_conv_kernel: 4,
                ssm_time_step_rank: 2,
                recurrent_layers_array: None,
                omit_interval_key: false,
            }),
        }
    }

    /// Tiny qwen35 hybrid: four served layers (one full attention) plus
    /// one MTP block, mirroring the pinned 3:1 layout at fixture scale.
    pub fn tiny_qwen35() -> Self {
        Self {
            arch: "qwen35".into(),
            name: "bawley-fixture-qwen35-tiny".into(),
            layers: 4,
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            ffn: 64,
            vocab: 512,
            context: 4096,
            expert_count: None,
            expert_used: None,
            quantize_experts: false,
            hybrid: Some(HybridFixture {
                full_attention_interval: 4,
                nextn_layers: 1,
                ssm_group_count: 2,
                ssm_state_size: 8,
                ssm_inner_size: 16,
                ssm_conv_kernel: 4,
                ssm_time_step_rank: 2,
                recurrent_layers_array: None,
                omit_interval_key: false,
            }),
        }
    }

    /// Same fixture with an explicit per-layer boolean attention array
    /// (llama.cpp semantics: true = recurrent / linear attention).
    pub fn tiny_qwen35_with_recurrent_array() -> Self {
        let mut cfg = Self::tiny_qwen35();
        if let Some(h) = cfg.hybrid.as_mut() {
            h.recurrent_layers_array =
                Some(RecurrentLayerFlags::Bools(vec![true, true, true, false]));
        }
        cfg
    }

    /// Non-periodic array: attention sits on the first served layer, which
    /// the interval rule could never express (periodic attention is the
    /// last layer of a full group). The array is authoritative.
    pub fn tiny_qwen35_nonperiodic_array() -> Self {
        let mut cfg = Self::tiny_qwen35();
        cfg.name = "bawley-fixture-qwen35-nonperiodic".into();
        if let Some(h) = cfg.hybrid.as_mut() {
            h.recurrent_layers_array =
                Some(RecurrentLayerFlags::Bools(vec![false, true, true, true]));
        }
        cfg
    }

    /// Array-only artifact: no `full_attention_interval` key at all.
    pub fn tiny_qwen35_array_only() -> Self {
        let mut cfg = Self::tiny_qwen35_nonperiodic_array();
        cfg.name = "bawley-fixture-qwen35-array-only".into();
        if let Some(h) = cfg.hybrid.as_mut() {
            h.omit_interval_key = true;
        }
        cfg
    }

    /// A served stack that is not a multiple of the attention interval:
    /// five layers with interval four still has exactly one full-attention
    /// layer (the last of the only complete group), mirroring llama.cpp's
    /// `(i + 1) % interval == 0` rule.
    pub fn tiny_qwen35_non_divisible() -> Self {
        let mut cfg = Self::tiny_qwen35();
        cfg.layers = 5;
        cfg.name = "bawley-fixture-qwen35-nondiv".into();
        cfg
    }
}

const ALIGNMENT: u64 = 32;

struct Tensor {
    name: String,
    dims: Vec<u64>,
    type_id: u32,
    bytes: u64,
}

fn tensor(name: &str, dims: &[u64], type_id: u32) -> Result<Tensor> {
    let elems = dims
        .iter()
        .try_fold(1u64, |a, d| a.checked_mul(*d))
        .unwrap_or(0);
    Ok(Tensor {
        name: name.to_string(),
        dims: dims.to_vec(),
        type_id,
        bytes: crate::ggml::tensor_bytes(type_id, elems)?,
    })
}

/// Build a valid synthetic GGUF as bytes.
pub fn synthetic_qwen3_bytes(cfg: &SyntheticConfig) -> Vec<u8> {
    build(cfg).expect("synthetic fixture configuration is internally valid")
}

/// Write a synthetic GGUF to a path; returns the file length.
pub fn write_synthetic(path: &Path, cfg: &SyntheticConfig) -> Result<u64> {
    let bytes = build(cfg)?;
    std::fs::write(path, &bytes).map_err(crate::error::BawleyError::from)?;
    Ok(bytes.len() as u64)
}

fn build(cfg: &SyntheticConfig) -> Result<Vec<u8>> {
    // --- tensor list ---
    let mut tensors: Vec<Tensor> = Vec::new();
    let is_moe = cfg.arch == "qwen3moe" || cfg.expert_count.is_some();
    let is_qwen4 = cfg.arch == "qwen4exp";
    tensors.push(tensor(
        "token_embd.weight",
        &[cfg.hidden as u64, cfg.vocab as u64],
        1,
    )?);
    if is_qwen4 {
        let hc = 2u64;
        let lr = 16u64;
        let h = cfg.hidden as u64;
        tensors.push(tensor("output_hc_norm.weight", &[h, hc], 0)?);
        tensors.push(tensor("output_hc_down.weight", &[h * hc, lr], 1)?);
        tensors.push(tensor("output_hc_up.weight", &[lr, h * hc], 1)?);
        // Off-GPU host-streamed PLE n-gram table (F8_E4M3) + F32 per-tensor scale.
        tensors.push(tensor("per_layer_token_embd.weight", &[16, 128], 43)?);
        tensors.push(tensor("per_layer_token_embd.scale", &[1], 0)?);
    } else {
        tensors.push(tensor("output_norm.weight", &[cfg.hidden as u64], 0)?);
    }
    // The pinned qwen35 artifact ties its output to the token embedding
    // (no output.weight); dense qwen3 fixtures keep a separate head.
    let gemma = cfg.arch == "gemma3";
    if cfg.hybrid.is_none() && !gemma {
        tensors.push(tensor(
            "output.weight",
            &[cfg.hidden as u64, cfg.vocab as u64],
            1,
        )?);
    }
    fn push_attention_block(
        tensors: &mut Vec<Tensor>,
        p: &dyn Fn(&str) -> String,
        h: u64,
        q_out: u64,
        kv_out: u64,
        head_dim: u64,
    ) -> Result<()> {
        tensors.push(tensor(&p("attn_q.weight"), &[h, q_out * 2], 1)?);
        tensors.push(tensor(&p("attn_k.weight"), &[h, kv_out], 1)?);
        tensors.push(tensor(&p("attn_v.weight"), &[h, kv_out], 1)?);
        tensors.push(tensor(&p("attn_output.weight"), &[q_out, h], 1)?);
        tensors.push(tensor(&p("attn_q_norm.weight"), &[head_dim], 0)?);
        tensors.push(tensor(&p("attn_k_norm.weight"), &[head_dim], 0)?);
        Ok(())
    }
    let q_out = (cfg.heads * cfg.head_dim) as u64;
    let kv_out = (cfg.kv_heads * cfg.head_dim) as u64;
    let h = cfg.hidden as u64;
    if let Some(hy) = &cfg.hybrid {
        // qwen35 hybrid layout: Gated DeltaNet layers between full
        // attention layers, plus trailing MTP (`nextn`) blocks that are
        // not part of the served stack. The declared per-layer array, when
        // present, decides the layout (it is authoritative over the
        // interval); malformed-array fixtures keep interval-shaped tensors
        // because they exist only to be refused before tensors are read.
        let is_attention = |l: u32| -> bool {
            match &hy.recurrent_layers_array {
                Some(RecurrentLayerFlags::Bools(flags)) => {
                    !flags.get(l as usize).copied().unwrap_or(false)
                }
                _ => (l + 1).is_multiple_of(hy.full_attention_interval),
            }
        };
        let inner = hy.ssm_inner_size as u64;
        let groups = hy.ssm_group_count as u64;
        let conv_channels = inner + 2 * groups * hy.ssm_state_size as u64;
        let head_v = inner / hy.ssm_time_step_rank as u64;
        for l in 0..cfg.layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            if is_qwen4 {
                let hc = 2u64;
                let lr = 16u64;
                tensors.push(tensor(&p("hc_attn_norm.weight"), &[h, hc], 0)?);
                tensors.push(tensor(&p("hc_attn_up.weight"), &[lr, h * hc], 1)?);
                if l % 2 == 0 {
                    tensors.push(tensor(
                        &p("hc_attn_down_inject.weight"),
                        &[h * hc, lr + hc],
                        1,
                    )?);
                } else {
                    tensors.push(tensor(&p("hc_attn_down.weight"), &[h * hc, lr], 1)?);
                    tensors.push(tensor(&p("hc_attn_inject.weight"), &[h * hc, hc], 1)?);
                }
                tensors.push(tensor(&p("hc_ffn_norm.weight"), &[h, hc], 0)?);
                tensors.push(tensor(&p("hc_ffn_up.weight"), &[lr, h * hc], 1)?);
                if l % 2 == 0 {
                    tensors.push(tensor(
                        &p("hc_ffn_down_inject.weight"),
                        &[h * hc, lr + hc],
                        1,
                    )?);
                } else {
                    tensors.push(tensor(&p("hc_ffn_down.weight"), &[h * hc, lr], 1)?);
                    tensors.push(tensor(&p("hc_ffn_inject.weight"), &[h * hc, hc], 1)?);
                }
                // PLE on layer 1 (linear-attention layer).
                if l == 1 {
                    tensors.push(tensor(&p("ple_key.weight"), &[h, h * hc], 1)?);
                    tensors.push(tensor(&p("ple_value.weight"), &[h, h], 1)?);
                    tensors.push(tensor(&p("ple_norm_key.weight"), &[h, hc], 0)?);
                    tensors.push(tensor(&p("ple_norm_query.weight"), &[h, hc], 0)?);
                    tensors.push(tensor(&p("ple_norm_conv.weight"), &[h, hc], 0)?);
                    tensors.push(tensor(&p("ple_conv1d.weight"), &[2, 1, h * hc], 0)?);
                }
            } else {
                tensors.push(tensor(&p("attn_norm.weight"), &[h], 0)?);
            }
            if is_attention(l) {
                push_attention_block(&mut tensors, &p, h, q_out, kv_out, cfg.head_dim as u64)?;
                if is_qwen4 {
                    tensors.push(tensor(&p("indexer.q_proj.weight"), &[h, 32], 1)?);
                    tensors.push(tensor(&p("indexer.k_proj.weight"), &[h, 16], 1)?);
                    tensors.push(tensor(&p("indexer.q_norm.weight"), &[16], 0)?);
                    tensors.push(tensor(&p("indexer.k_norm.weight"), &[16], 0)?);
                }
            } else {
                if is_qwen4 && l == 0 {
                    tensors.push(tensor(
                        &p("attn_qkv_gate.weight"),
                        &[h, conv_channels + inner],
                        1,
                    )?);
                    tensors.push(tensor(
                        &p("ssm_beta_alpha.weight"),
                        &[h, 2 * hy.ssm_time_step_rank as u64],
                        1,
                    )?);
                } else {
                    tensors.push(tensor(&p("attn_qkv.weight"), &[h, conv_channels], 1)?);
                    tensors.push(tensor(&p("attn_gate.weight"), &[h, inner], 1)?);
                    tensors.push(tensor(
                        &p("ssm_alpha.weight"),
                        &[h, hy.ssm_time_step_rank as u64],
                        1,
                    )?);
                    tensors.push(tensor(
                        &p("ssm_beta.weight"),
                        &[h, hy.ssm_time_step_rank as u64],
                        1,
                    )?);
                }
                tensors.push(tensor(&p("ssm_a"), &[hy.ssm_time_step_rank as u64], 0)?);
                tensors.push(tensor(
                    &p("ssm_dt.bias"),
                    &[hy.ssm_time_step_rank as u64],
                    0,
                )?);
                tensors.push(tensor(
                    &p("ssm_conv1d.weight"),
                    &[hy.ssm_conv_kernel as u64, conv_channels],
                    0,
                )?);
                tensors.push(tensor(&p("ssm_norm.weight"), &[head_v], 0)?);
                tensors.push(tensor(&p("ssm_out.weight"), &[inner, h], 1)?);
            }
            if is_moe {
                let e = cfg.expert_count.unwrap_or(8) as u64;
                let f = cfg.ffn as u64;
                let expert_ty = if cfg.quantize_experts { 2 } else { 1 };
                tensors.push(tensor(&p("ffn_gate_inp.weight"), &[h, e], 0)?);
                if is_qwen4 && l % 2 == 0 {
                    tensors.push(tensor(
                        &p("ffn_gate_up_exps.weight"),
                        &[h, 2 * f, e],
                        expert_ty,
                    )?);
                } else {
                    tensors.push(tensor(&p("ffn_gate_exps.weight"), &[h, f, e], expert_ty)?);
                    tensors.push(tensor(&p("ffn_up_exps.weight"), &[h, f, e], expert_ty)?);
                }
                tensors.push(tensor(&p("ffn_down_exps.weight"), &[f, h, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_gate_inp_shexp.weight"), &[h], 0)?);
                tensors.push(tensor(&p("ffn_gate_shexp.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_up_shexp.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_down_shexp.weight"), &[f, h], 1)?);
            } else {
                tensors.push(tensor(&p("ffn_gate.weight"), &[h, cfg.ffn as u64], 1)?);
                tensors.push(tensor(&p("ffn_up.weight"), &[h, cfg.ffn as u64], 1)?);
                tensors.push(tensor(&p("ffn_down.weight"), &[cfg.ffn as u64, h], 1)?);
            }
            if !is_qwen4 {
                tensors.push(tensor(&p("post_attention_norm.weight"), &[h], 0)?);
            }
        }
        for l in 0..hy.nextn_layers {
            let p = |s: &str| format!("blk.{}.{s}", cfg.layers + l);
            tensors.push(tensor(&p("attn_norm.weight"), &[h], 0)?);
            push_attention_block(&mut tensors, &p, h, q_out, kv_out, cfg.head_dim as u64)?;
            if is_moe {
                let e = cfg.expert_count.unwrap_or(8) as u64;
                let f = cfg.ffn as u64;
                let expert_ty = if cfg.quantize_experts { 2 } else { 1 };
                tensors.push(tensor(&p("ffn_gate_inp.weight"), &[h, e], 0)?);
                tensors.push(tensor(&p("ffn_gate_exps.weight"), &[h, f, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_up_exps.weight"), &[h, f, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_down_exps.weight"), &[f, h, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_gate_inp_shexp.weight"), &[h], 0)?);
                tensors.push(tensor(&p("ffn_gate_shexp.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_up_shexp.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_down_shexp.weight"), &[f, h], 1)?);
            } else {
                tensors.push(tensor(&p("ffn_gate.weight"), &[h, cfg.ffn as u64], 1)?);
                tensors.push(tensor(&p("ffn_up.weight"), &[h, cfg.ffn as u64], 1)?);
                tensors.push(tensor(&p("ffn_down.weight"), &[cfg.ffn as u64, h], 1)?);
            }
            tensors.push(tensor(&p("post_attention_norm.weight"), &[h], 0)?);
            tensors.push(tensor(&p("nextn.eh_proj.weight"), &[h * 2, h], 1)?);
            tensors.push(tensor(&p("nextn.enorm.weight"), &[h], 0)?);
            tensors.push(tensor(&p("nextn.hnorm.weight"), &[h], 0)?);
            tensors.push(tensor(&p("nextn.shared_head_norm.weight"), &[h], 0)?);
        }
    } else {
        for l in 0..cfg.layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            tensors.push(tensor(&p("attn_norm.weight"), &[cfg.hidden as u64], 0)?);
            // GGUF stores dims fastest-first: for a linear (out x in) the dims
            // are [in, out] — matching llama.cpp's create_tensor convention.
            tensors.push(tensor(&p("attn_q.weight"), &[cfg.hidden as u64, q_out], 1)?);
            tensors.push(tensor(
                &p("attn_k.weight"),
                &[cfg.hidden as u64, kv_out],
                1,
            )?);
            tensors.push(tensor(
                &p("attn_v.weight"),
                &[cfg.hidden as u64, kv_out],
                1,
            )?);
            tensors.push(tensor(
                &p("attn_output.weight"),
                &[q_out, cfg.hidden as u64],
                1,
            )?);
            if cfg.arch == "qwen2" {
                tensors.push(tensor(&p("attn_q.bias"), &[q_out], 0)?);
                tensors.push(tensor(&p("attn_k.bias"), &[kv_out], 0)?);
                tensors.push(tensor(&p("attn_v.bias"), &[kv_out], 0)?);
            }
            if cfg.arch != "llama" && cfg.arch != "qwen2" {
                tensors.push(tensor(&p("attn_q_norm.weight"), &[cfg.head_dim as u64], 0)?);
                tensors.push(tensor(&p("attn_k_norm.weight"), &[cfg.head_dim as u64], 0)?);
            }
            tensors.push(tensor(&p("ffn_norm.weight"), &[cfg.hidden as u64], 0)?);
            if gemma {
                tensors.push(tensor(
                    &p("post_attention_norm.weight"),
                    &[cfg.hidden as u64],
                    0,
                )?);
                tensors.push(tensor(&p("post_ffw_norm.weight"), &[cfg.hidden as u64], 0)?);
            }
            if is_moe {
                let e = cfg.expert_count.unwrap_or(8) as u64;
                let f = cfg.ffn as u64;
                let h = cfg.hidden as u64;
                let expert_ty = if cfg.quantize_experts { 2 } else { 1 };
                tensors.push(tensor(&p("ffn_gate_inp.weight"), &[h, e], 0)?);
                tensors.push(tensor(&p("ffn_gate_exps.weight"), &[h, f, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_up_exps.weight"), &[h, f, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_down_exps.weight"), &[f, h, e], expert_ty)?);
                tensors.push(tensor(&p("ffn_gate_shexp.weight"), &[h, f], 1)?);
            } else {
                let f = cfg.ffn as u64;
                let h = cfg.hidden as u64;
                tensors.push(tensor(&p("ffn_gate.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_up.weight"), &[h, f], 1)?);
                tensors.push(tensor(&p("ffn_down.weight"), &[f, h], 1)?);
            }
        }
    }

    // --- data offsets (32-byte aligned, relative to data start) ---
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor: u64 = 0;
    for t in &tensors {
        let aligned = (cursor + ALIGNMENT - 1) & !(ALIGNMENT - 1);
        offsets.push(aligned);
        cursor = aligned + t.bytes;
    }
    let data_len = cursor;

    // --- header ---
    let mut out: Vec<u8> = Vec::with_capacity((cursor + 64 * 1024) as usize);
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());

    let mut kvs: Vec<(String, KV)> = Vec::new();
    let arch = &cfg.arch;
    kvs.push(("general.architecture".into(), KV::Str(arch.clone())));
    kvs.push(("general.name".into(), KV::Str(cfg.name.clone())));
    kvs.push(("general.alignment".into(), KV::U32(ALIGNMENT as u32)));
    kvs.push((
        "general.file_type".into(),
        KV::U32(if is_moe { 2 } else { 1 }),
    ));
    kvs.push(("general.quantization_version".into(), KV::U32(2)));
    kvs.push((
        format!("{arch}.block_count"),
        KV::U32(cfg.layers + cfg.hybrid.as_ref().map(|h| h.nextn_layers).unwrap_or(0)),
    ));
    kvs.push((
        format!("{arch}.context_length"),
        KV::U32(cfg.context as u32),
    ));
    kvs.push((format!("{arch}.embedding_length"), KV::U32(cfg.hidden)));
    kvs.push((format!("{arch}.attention.head_count"), KV::U32(cfg.heads)));
    kvs.push((
        format!("{arch}.attention.head_count_kv"),
        KV::U32(cfg.kv_heads),
    ));
    kvs.push((
        format!("{arch}.attention.key_length"),
        KV::U32(cfg.head_dim),
    ));
    kvs.push((
        format!("{arch}.attention.value_length"),
        KV::U32(cfg.head_dim),
    ));
    kvs.push((format!("{arch}.feed_forward_length"), KV::U32(cfg.ffn)));
    kvs.push((format!("{arch}.rope.freq_base"), KV::F32(1_000_000.0)));
    kvs.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        KV::F32(1e-6),
    ));
    if gemma {
        kvs.push((format!("{arch}.attention.sliding_window"), KV::U32(8)));
    }
    if let Some(hy) = &cfg.hybrid {
        kvs.push((
            format!("{arch}.rope.dimension_count"),
            KV::U32(cfg.head_dim),
        ));
        kvs.push((
            format!("{arch}.rope.dimension_sections"),
            KV::Array(4, vec![KV::U32(1), KV::U32(1), KV::U32(1), KV::U32(0)]),
        ));
        if !hy.omit_interval_key {
            kvs.push((
                format!("{arch}.full_attention_interval"),
                KV::U32(hy.full_attention_interval),
            ));
        }
        if hy.nextn_layers > 0 {
            kvs.push((
                format!("{arch}.nextn_predict_layers"),
                KV::U32(hy.nextn_layers),
            ));
        }
        kvs.push((
            format!("{arch}.ssm.conv_kernel"),
            KV::U32(hy.ssm_conv_kernel),
        ));
        kvs.push((format!("{arch}.ssm.state_size"), KV::U32(hy.ssm_state_size)));
        kvs.push((
            format!("{arch}.ssm.group_count"),
            KV::U32(hy.ssm_group_count),
        ));
        kvs.push((
            format!("{arch}.ssm.time_step_rank"),
            KV::U32(hy.ssm_time_step_rank),
        ));
        kvs.push((format!("{arch}.ssm.inner_size"), KV::U32(hy.ssm_inner_size)));
        if let Some(flags) = &hy.recurrent_layers_array {
            let (item_type, items) = match flags {
                RecurrentLayerFlags::Bools(flags) => {
                    (7, flags.iter().map(|b| KV::Bool(*b)).collect::<Vec<_>>())
                }
                RecurrentLayerFlags::U32s(values) => {
                    (4, values.iter().map(|v| KV::U32(*v)).collect::<Vec<_>>())
                }
            };
            kvs.push((
                format!("{arch}.attention.recurrent_layers"),
                KV::Array(item_type, items),
            ));
        }
    }
    if let (Some(ec), Some(eu)) = (cfg.expert_count, cfg.expert_used) {
        kvs.push((format!("{arch}.expert_count"), KV::U32(ec)));
        kvs.push((format!("{arch}.expert_used_count"), KV::U32(eu)));
        if cfg.arch == "qwen35moe" || is_qwen4 {
            kvs.push((
                format!("{arch}.expert_feed_forward_length"),
                KV::U32(cfg.ffn),
            ));
            kvs.push((
                format!("{arch}.expert_shared_feed_forward_length"),
                KV::U32(cfg.ffn),
            ));
        }
    }
    if is_qwen4 {
        kvs.push((format!("{arch}.hyper_connection.count"), KV::U32(2)));
        kvs.push((format!("{arch}.hyper_connection.low_rank"), KV::U32(16)));
        kvs.push((format!("{arch}.attention.indexer.head_count"), KV::U32(2)));
        kvs.push((format!("{arch}.attention.indexer.key_length"), KV::U32(16)));
        kvs.push((format!("{arch}.attention.indexer.top_k"), KV::U32(4)));
        kvs.push((
            format!("{arch}.attention.compress_ratios"),
            KV::Array(4, vec![KV::U32(0), KV::U32(0), KV::U32(0), KV::U32(2)]),
        ));
        kvs.push((format!("{arch}.ple.layers"), KV::Array(4, vec![KV::U32(1)])));
        kvs.push((format!("{arch}.ple.ngram_size"), KV::U32(3)));
        kvs.push((format!("{arch}.ple.heads_per_ngram"), KV::U32(2)));
        kvs.push((format!("{arch}.ple.conv_kernel"), KV::U32(2)));
        kvs.push((format!("{arch}.ple.eos_token_id"), KV::U32(2)));
        kvs.push((
            format!("{arch}.embedding_length_per_layer_input"),
            KV::U32(16),
        ));
        kvs.push((
            format!("{arch}.ple.layer_multipliers"),
            KV::Array(10, vec![KV::U64(131), KV::U64(137), KV::U64(139)]),
        ));
        kvs.push((
            format!("{arch}.ple.head_offsets"),
            KV::Array(10, vec![KV::U64(0), KV::U64(32), KV::U64(64), KV::U64(96)]),
        ));
        kvs.push((
            format!("{arch}.ple.head_vocab_sizes"),
            KV::Array(10, vec![KV::U64(32), KV::U64(32), KV::U64(32), KV::U64(32)]),
        ));
    }
    kvs.push(("tokenizer.ggml.model".into(), KV::Str("gpt2".to_string())));

    // Byte-level vocabulary: 256 byte pieces (GPT-2 alphabet, type 6), a
    // small deterministic merge table so BPE merging is exercised, filler
    // unused pieces, and control tokens. This makes the fixture tokenizer
    // *real*: text round-trips exactly and llama.cpp-style artifacts behave
    // the same way.
    let alphabet = crate::bytes_alphabet::bytes_to_unicode();
    let mut tokens: Vec<KV> = alphabet.iter().map(|c| KV::Str(c.to_string())).collect();
    // Byte pieces are NORMAL (1), exactly as in real GPT-2-style GGUFs;
    // type 6 (BYTE) means SPM-style "<0xNN>" fallback pieces in llama.cpp.
    let mut token_types: Vec<KV> = (0..256).map(|_| KV::I32(1)).collect();

    // Merge table (rank order matters): enough to compress "hello world"
    // into two committed pieces and to test multi-step merges.
    let space = alphabet[0x20];
    let merge_table: [(&str, &str, String); 10] = [
        ("h", "e", "he".to_string()),
        ("l", "l", "ll".to_string()),
        ("he", "ll", "hell".to_string()),
        ("hell", "o", "hello".to_string()),
        (&space.to_string(), "w", format!("{space}w")),
        ("w", "o", "wo".to_string()),
        ("wo", "r", "wor".to_string()),
        ("wor", "l", "worl".to_string()),
        ("worl", "d", "world".to_string()),
        (&space.to_string(), "world", format!("{space}world")),
    ];
    let mut merges: Vec<KV> = Vec::new();
    for (left, right, result) in merge_table {
        merges.push(KV::Str(format!("{left} {right}")));
        tokens.push(KV::Str(result));
        token_types.push(KV::I32(1));
    }
    while tokens.len() < cfg.vocab as usize - 5 {
        let i = tokens.len();
        tokens.push(KV::Str(format!("unused-{i}")));
        token_types.push(KV::I32(5));
    }
    // ChatML control tokens, exactly as real Qwen-family GGUFs carry them;
    // the fixture chat template emits these spellings, so special-aware
    // tokenization is exercised end to end.
    tokens.push(KV::Str(crate::chat::QWEN3_IM_START.into()));
    token_types.push(KV::I32(3));
    tokens.push(KV::Str(crate::chat::QWEN3_IM_END.into()));
    token_types.push(KV::I32(3));
    tokens.push(KV::Str("<|bos|>".into()));
    token_types.push(KV::I32(3));
    tokens.push(KV::Str("<|eos|>".into()));
    token_types.push(KV::I32(3));
    tokens.push(KV::Str("<|pad|>".into()));
    token_types.push(KV::I32(3));
    let bos_id = cfg.vocab - 3;
    let eos_id = cfg.vocab - 2;
    let pad_id = cfg.vocab - 1;

    kvs.push(("tokenizer.ggml.tokens".into(), KV::Array(8, tokens)));
    kvs.push((
        "tokenizer.ggml.token_type".into(),
        KV::Array(5, token_types),
    ));
    kvs.push(("tokenizer.ggml.merges".into(), KV::Array(8, merges)));
    kvs.push(("tokenizer.ggml.eos_token_id".into(), KV::U32(eos_id)));
    kvs.push(("tokenizer.ggml.bos_token_id".into(), KV::U32(bos_id)));
    kvs.push(("tokenizer.ggml.padding_token_id".into(), KV::U32(pad_id)));
    kvs.push((
        "tokenizer.chat_template".into(),
        KV::Str(crate::chat::QWEN3_CHAT_TEMPLATE.to_string()),
    ));

    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, value) in &kvs {
        write_string(&mut out, key);
        write_kv_value(&mut out, value);
    }

    // --- tensor infos ---
    for (t, offset) in tensors.iter().zip(&offsets) {
        write_string(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.type_id.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }

    // --- data section: deterministic, FINITE values per dtype ---
    //
    // The fixture proves code paths and numeric *equivalence* between
    // scheduling configurations. Raw pseudo-random bytes would decode to
    // NaN/inf half-floats and make numeric tests meaningless, so values are
    // encoded per dtype into a small, well-behaved range.
    pad_to_alignment(&mut out, ALIGNMENT);
    let base = out.len() as u64;
    out.resize((base + data_len) as usize, 0);
    for (t, offset) in tensors.iter().zip(&offsets) {
        write_tensor_values(&mut out, base + offset, t);
    }
    Ok(out)
}

/// Deterministic fixture value in [-0.5, 0.5): finite, non-degenerate.
fn fixture_value(elem: u64) -> f32 {
    (((elem * 31 + 7) % 64) as f32 - 32.0) / 64.0
}

/// IEEE binary16 encoding (round-to-nearest-even) for fixture data.
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mut mant = bits & 0x7f_ffff;
    if exp >= 0x1f {
        return sign | 0x7c00; // overflow to inf (not reachable for fixture values)
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        mant |= 0x80_0000;
        let shift = (14 - exp) as u32;
        let half_mant = mant >> shift;
        return sign | half_mant as u16;
    }
    // Round-to-nearest-even on the 13 dropped bits.
    let round = (mant >> 13) & 1;
    let sticky = mant & 0x1fff;
    if round == 1 && (sticky != 0 || ((mant >> 13) & 1) == 1) {
        mant += 1 << 13;
        if mant & 0x80_0000 != 0 {
            mant = 0;
            exp += 1;
        }
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn write_tensor_values(out: &mut [u8], start: u64, t: &Tensor) {
    let elems: u64 = t.dims.iter().product();
    let start = start as usize;
    match t.type_id {
        0 => {
            for e in 0..elems {
                let v = fixture_value(e);
                out[start + (e as usize) * 4..start + (e as usize) * 4 + 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
        1 => {
            for e in 0..elems {
                let half = f32_to_f16_bits(fixture_value(e));
                out[start + (e as usize) * 2..start + (e as usize) * 2 + 2]
                    .copy_from_slice(&half.to_le_bytes());
            }
        }
        2 => {
            // Q4_0: [f16 d][16 nibbles]; d = 1/32 keeps values in [-0.5, 0.5).
            let d = f32_to_f16_bits(0.03125);
            let blocks = elems / 32;
            for b in 0..blocks {
                let bo = start + (b as usize) * 18;
                out[bo..bo + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..16u64 {
                    let lo = (((b * 32 + j) * 7 + 3) % 16) as u8;
                    let hi = (((b * 32 + j + 16) * 7 + 3) % 16) as u8;
                    out[bo + 2 + j as usize] = lo | (hi << 4);
                }
            }
        }
        8 => {
            // Q8_0: [f16 d][32 i8]; d = 1/128 keeps values in [-0.5, 0.5).
            let d = f32_to_f16_bits(0.0078125);
            let blocks = elems / 32;
            for b in 0..blocks {
                let bo = start + (b as usize) * 34;
                out[bo..bo + 2].copy_from_slice(&d.to_le_bytes());
                for j in 0..32u64 {
                    let q = (((b * 32 + j) * 11 + 5) % 128) as i32 - 64;
                    out[bo + 2 + j as usize] = (q as i8) as u8;
                }
            }
        }
        43 => {
            // F8_E4M3FN: finite normal bytes (exp in 4..8, never 0x7f/0xff NaN).
            for e in 0..elems {
                let sign = if e % 2 == 0 { 0u8 } else { 0x80u8 };
                let exp = (4 + (e % 4)) as u8;
                let mant = ((e * 3 + 1) % 8) as u8;
                out[start + e as usize] = sign | (exp << 3) | mant;
            }
        }
        _ => {} // other types are not used by fixtures; region stays zeroed
    }
}

enum KV {
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(u32, Vec<KV>),
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_kv_value(out: &mut Vec<u8>, v: &KV) {
    match v {
        KV::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        KV::I32(x) => {
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        KV::U64(x) => {
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        KV::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_bits().to_le_bytes());
        }
        KV::Bool(x) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*x));
        }
        KV::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            write_string(out, s);
        }
        KV::Array(item_type, items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&item_type.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            // Array items carry no type tag; the item type was declared once.
            for item in items {
                write_value_payload(out, item);
            }
        }
    }
}

/// Write a value payload with no type tag (used for array items).
fn write_value_payload(out: &mut Vec<u8>, v: &KV) {
    match v {
        KV::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        KV::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        KV::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        KV::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        KV::Bool(x) => out.push(u8::from(*x)),
        KV::Str(s) => write_string(out, s),
        KV::Array(..) => unreachable!("nested arrays are not used in fixtures"),
    }
}

fn pad_to_alignment(out: &mut Vec<u8>, alignment: u64) {
    let rem = out.len() as u64 % alignment;
    if rem != 0 {
        out.resize(out.len() + (alignment - rem) as usize, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{inspect_reader, Limits};

    #[test]
    fn fixture_parses_and_validates() {
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen3());
        let mut cur = std::io::Cursor::new(bytes.clone());
        let insp = inspect_reader(&mut cur, bytes.len() as u64, &Limits::default(), None).unwrap();
        assert_eq!(insp.arch_id().as_deref(), Some("qwen3"));
        assert!(insp.layout_warnings.is_empty());
        assert!(insp
            .tensors
            .iter()
            .any(|t| t.name == "blk.1.ffn_down.weight"));
        assert!(!insp.tensors.iter().any(|t| t.name.contains("_exps")));
    }

    #[test]
    fn moe_fixture_has_experts() {
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen3moe());
        let mut cur = std::io::Cursor::new(bytes.clone());
        let insp = inspect_reader(&mut cur, bytes.len() as u64, &Limits::default(), None).unwrap();
        assert_eq!(insp.arch_id().as_deref(), Some("qwen3moe"));
        assert_eq!(insp.get_u64("qwen3moe.expert_count"), Some(8));
        let stats = insp.tensor_stats();
        assert!(stats.by_class.contains_key("moe_expert"));
        assert!(
            stats.by_type.contains_key("Q4_0"),
            "experts quantized in fixture"
        );
    }

    #[test]
    fn qwen35_fixture_carries_the_hybrid_contract() {
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let mut cur = std::io::Cursor::new(bytes.clone());
        let insp = inspect_reader(&mut cur, bytes.len() as u64, &Limits::default(), None).unwrap();
        assert_eq!(insp.arch_id().as_deref(), Some("qwen35"));
        assert_eq!(insp.get_u64("qwen35.block_count"), Some(5));
        assert_eq!(insp.get_u64("qwen35.nextn_predict_layers"), Some(1));
        assert_eq!(insp.get_u64("qwen35.ssm.state_size"), Some(8));
        assert_eq!(insp.get_u64("qwen35.full_attention_interval"), Some(4));
        assert!(insp
            .tensors
            .iter()
            .any(|t| t.name == "blk.0.ssm_conv1d.weight"));
        assert!(insp.tensors.iter().any(|t| t.name == "blk.3.attn_q.weight"));
        assert!(!insp
            .tensors
            .iter()
            .any(|t| t.name == "blk.3.ssm_conv1d.weight"));
        assert!(insp
            .tensors
            .iter()
            .any(|t| t.name == "blk.4.nextn.eh_proj.weight"));
        assert!(insp.layout_warnings.is_empty());
    }

    #[test]
    fn fixture_bytes_are_deterministic() {
        let a = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen3());
        let b = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen3());
        assert_eq!(a, b);
    }

    #[test]
    fn qwen4exp_fixture_carries_hc_qsa_ple_and_moe_contract() {
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen4exp());
        let mut cur = std::io::Cursor::new(bytes.clone());
        let insp = inspect_reader(&mut cur, bytes.len() as u64, &Limits::default(), None).unwrap();
        assert_eq!(insp.arch_id().as_deref(), Some("qwen4exp"));
        assert_eq!(insp.get_u64("qwen4exp.hyper_connection.count"), Some(2));
        assert_eq!(insp.get_u64("qwen4exp.attention.indexer.top_k"), Some(4));
        assert!(insp.layout_warnings.is_empty());
        let stats = insp.tensor_stats();
        assert!(stats.by_class.contains_key("host_streamed"));
        assert!(stats.by_class.contains_key("moe_expert"));
        assert!(stats.by_type.contains_key("F8_E4M3"));
    }

    #[test]
    fn write_synthetic_roundtrips() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fixture.gguf");
        let len = write_synthetic(&path, &SyntheticConfig::tiny_qwen3()).unwrap();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), len);
    }
}
