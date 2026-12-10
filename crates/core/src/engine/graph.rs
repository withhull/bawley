//! The typed model graph every adapter produces and the engine executes
//! (ADR-011). A graph is the artifact's computation, exactly: blocks are
//! never substituted, dropped or approximated. Every tensor binding is an
//! inspection index whose dtype and shape the engine checks at load.

/// A bound artifact tensor (its index in the inspection).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tensor {
    pub index: usize,
}

/// Qwen Sparse Attention (QSA) block-pooled lightning indexer (`qwen4exp`):
/// pools every `compress_ratio` raw indexer keys, scores full blocks with
/// unweighted rectified multi-head dot products scaled by `1/sqrt(head_dim)`,
/// and attends to the top `top_k / compress_ratio` blocks plus the incomplete tail.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerSpec {
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub n_head: usize,
    pub head_dim: usize,
    pub top_k: usize,
    pub compress_ratio: usize,
}

/// MiniMax Sparse Attention (MSA) per-KV-head block-max indexer (`minimax-m3`):
/// projects `index_q` (`[n_head, head_dim]`, one head per GQA KV head) and
/// `index_k` (`[head_dim]`), applies per-head RMSNorm + partial NeoX RoPE,
/// caches `index_k`, max-pools `dot(iq[h], ik[p])` across blocks of `block_size`
/// positions, forces the last `local_blocks` blocks via `+1e30` bias, and selects
/// top-`top_k` blocks independently per GQA KV head `h`.
#[derive(Debug, Clone, PartialEq)]
pub struct MsaIndexerSpec {
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub n_head: usize,
    pub head_dim: usize,
    pub top_k: usize,
    pub block_size: usize,
    pub local_blocks: usize,
}

/// Hyper-connection down/inject projection weights (`qwen4exp`): either
/// merged `[hc * hidden, low_rank + hc]` or separate `down` and optional `inject`
/// (`None` on the final head mixer `output_hc_*`).
#[derive(Debug, Clone, PartialEq)]
pub enum HyperConnDownSpec {
    Merged(Tensor),
    Split {
        down: Tensor,
        inject: Option<Tensor>,
    },
}

/// Hyper-connection stream mixer (`qwen4exp`): collapses `hc_count` parallel
/// residual streams into one `hidden` vector via low-rank gated mixing, and
/// optionally scatters the block output back across all streams via
/// `2 * sigmoid(inject)`.
#[derive(Debug, Clone, PartialEq)]
pub struct HyperConnSpec {
    pub norm: Tensor,
    pub down: HyperConnDownSpec,
    pub up: Tensor,
    pub hc_count: usize,
    pub low_rank: usize,
}

/// Sinkhorn-normalized manifold Hyper-Connections (`glm5-next`, `deepseek4`,
/// `deepseek41`): collapses `hc_count` (`4`) streams into one hidden vector via
/// `pre = sigmoid(mixes[0..4] * scale[0] + base[0..4]) + hc_eps`, projects
/// `post = 2 * sigmoid(mixes[4..8] * scale[1] + base[4..8])`, normalizes the
/// `4x4` stream mixing matrix `comb` with row softmax + `sinkhorn_iters`
/// Sinkhorn column/row normalizations, and scatters the block output back into
/// `res_hc`.
#[derive(Debug, Clone, PartialEq)]
pub struct SinkhornHcSpec {
    /// `[hc_count * hidden, (2 + hc_count) * hc_count]` (`hc_{attn,ffn}_fn.weight`)
    pub fn_proj: Tensor,
    /// `[(2 + hc_count) * hc_count]` (`hc_{attn,ffn}_base.weight`)
    pub base: Tensor,
    /// `[3]` (`hc_{attn,ffn}_scale.weight`)
    pub scale: Tensor,
    pub hc_count: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    /// Single-pass lagged pre-mix (`deepseek41`): collapses using the previous
    /// sub-block's `pre` weights (or copy 0 on layer 0 attn) while saving this
    /// sub-block's `pre` weights for the next sub-block.
    pub lagged_pre: bool,
}

/// Hyper-connection mixer variant for a layer's attention or FFN sub-block.
#[derive(Debug, Clone, PartialEq)]
pub enum HcBlockSpec {
    Qwen4(HyperConnSpec),
    Sinkhorn(SinkhornHcSpec),
}

/// Final hyper-connection stream collapse before `final_norm` / `head`.
#[derive(Debug, Clone, PartialEq)]
pub enum HcHeadSpec {
    /// Qwen4exp low-rank gated head mixer (replaces `output_norm`).
    Qwen4(HyperConnSpec),
    /// Arithmetic mean across all `hc_count` streams (`glm5-next` `build_hc_mean`),
    /// followed by `final_norm` (`output_norm`).
    Mean,
    /// DeepSeek-V4 learned Sinkhorn head mixer (`output_hc_{fn,base,scale}`),
    /// followed by `final_norm` (`output_norm`).
    SinkhornHead {
        fn_proj: Tensor,
        base: Tensor,
        scale: Tensor,
        hc_count: usize,
        hc_eps: f32,
    },
    /// DeepSeek-V4.1 lagged single-pass collapse using the final FFN's `pre`
    /// weights, followed by `final_norm` (`output_norm`).
    LaggedPre,
}

/// Off-GPU Per-Layer N-Gram Embedding (PLE / Engram) module (`qwen4exp`):
/// gathers `ple_n_heads` rows per token from `per_layer_token_embd.weight`
/// via exact XOR-multiply n-gram hashing without uploading the table to VRAM,
/// gates them against the wide residual stream, and applies a dilated causal
/// depthwise 1-D convolution before adding to `res_hc`.
#[derive(Debug, Clone, PartialEq)]
pub struct PleSpec {
    pub layer_idx: usize,
    pub table: Tensor,
    pub table_scale: Option<Tensor>,
    pub key: Tensor,
    pub value: Tensor,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    pub conv1d: Tensor,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

/// Gemma 4 global per-layer embedding (PLE) projection tensors:
/// `per_layer_token_embd.weight` stays off-GPU (host-indexed row lookup per
/// token, zero VRAM) and combines with `rmsnorm(per_layer_model_proj @ inpL)`
/// before feeding each layer's [`Gemma4PleLayerSpec`] gated residual block.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4PleGlobalSpec {
    pub tok_embd: Tensor,
    pub model_proj: Tensor,
    pub proj_norm: Tensor,
    pub embd_per_layer: usize,
}

/// Per-layer Gemma 4 PLE gated residual block (`gemma4.cpp`):
/// `cur += rmsnorm(per_layer_proj(gelu_tanh(per_layer_inp_gate(cur)) * inp_per_layer[l]), post_norm)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4PleLayerSpec {
    pub inp_gate: Tensor,
    pub proj: Tensor,
    pub post_norm: Tensor,
}

/// Grouped-query attention.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionSpec {
    /// Query projection; with `output_gate` it jointly produces the query
    /// and a sigmoid output gate (2 x heads x head_dim rows).
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    /// Optional 1-D additive biases on Q, K, V, and O projections (Qwen2, GLM-4, GPT-OSS).
    pub q_bias: Option<Tensor>,
    pub k_bias: Option<Tensor>,
    pub v_bias: Option<Tensor>,
    pub o_bias: Option<Tensor>,
    /// Per-head RMS norms of Q and K (weighted, before RoPE).
    pub q_norm: Option<Tensor>,
    pub k_norm: Option<Tensor>,
    /// Unweighted per-head RMS norm on V before KV store (`gemma4`).
    pub v_norm_unweighted: bool,
    /// Optional learned per-head attention sink logits `[heads]` (`gpt-oss`).
    pub attn_sinks: Option<Tensor>,
    /// Explicit attention score scale (`gemma4` uses `Some(1.0)`); `None` uses
    /// `1.0 / sqrt(head_dim)`.
    pub attn_scale: Option<f32>,
    /// Shared KV source layer (`gemma4`): when `Some(src_layer)`, this layer
    /// projects only Q and attends over `src_layer`'s already-populated KV cache
    /// (zero own K/V projection or KV cache allocation).
    pub kv_source_layer: Option<usize>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated dimensions per head (split-half RoPE over the leading
    /// `rope_dims`; equal to `head_dim` for full rotation).
    pub rope_dims: usize,
    pub rope_base: f32,
    /// Interleaved adjacent-pair RoPE `(x[2i], x[2i+1])` for Llama / Mistral
    /// when `true`; NeoX split-half `(x[i], x[i + half])` when `false`.
    pub rope_interleaved: bool,
    /// Optional per-pair RoPE frequency divisor tensor (`rope_freqs.weight`,
    /// used by Llama 3.1 / 3.2 and Gemma 4 full-attention layers).
    pub rope_freqs: Option<Tensor>,
    /// Sigmoid gate on the attention output from the joint Q projection.
    pub output_gate: bool,
    /// Sliding-window attention: each query attends only the last `window`
    /// positions up to and including its own; `None` is full causal
    /// attention.
    pub window: Option<usize>,
    /// Optional Qwen Sparse Attention (QSA) block-pooled indexer (`qwen4exp`).
    pub qsa: Option<QsaIndexerSpec>,
    /// Optional MiniMax Sparse Attention (MSA) per-KV-head block-max indexer (`minimax-m3`).
    pub msa: Option<MsaIndexerSpec>,
}

/// Gated DeltaNet linear attention (Qwen3.5 / Qwen4 recurrent layers).
#[derive(Debug, Clone, PartialEq)]
pub struct GatedDeltaNetSpec {
    pub qkv: Tensor,
    pub z: Tensor,
    /// Optional merged `[hidden, qkv_dim + z_dim]` weight (`attn_qkv_gate.weight`
    /// in `qwen4exp`); when `Some`, replaces separate `qkv` and `z`.
    pub qkv_z: Option<Tensor>,
    pub alpha: Tensor,
    pub beta: Tensor,
    /// Optional merged `[hidden, 2 * dt_rank]` weight (`ssm_beta_alpha.weight`
    /// in `qwen4exp`, beta rows first then alpha rows); when `Some`, replaces
    /// separate `beta` and `alpha`.
    pub beta_alpha: Option<Tensor>,
    pub out: Tensor,
    pub ssm_a: Tensor,
    pub ssm_dt: Tensor,
    pub ssm_norm: Tensor,
    pub conv1d: Tensor,
    /// Convolution channel width (q + k + v segments).
    pub channels: usize,
    /// Key heads (delta-rule groups).
    pub groups: usize,
    /// Key/query state size per group.
    pub state_size: usize,
    /// Value-head dimension.
    pub head_v: usize,
    /// Value heads (time-step rank).
    pub dt_rank: usize,
    pub conv_kernel: usize,
    /// Output gate activation: `false` = SiLU (`qwen35`/`qwen35moe`),
    /// `true` = Sigmoid (`qwen4exp`, `build_norm_gated`).
    pub output_gate_sigmoid: bool,
}

/// Query projection of Multi-head Latent Attention (`deepseek2`): either
/// low-rank compressed (`wq_a` -> `attn_q_a_norm` -> `wq_b`) or direct (`wq`).
#[derive(Debug, Clone, PartialEq)]
pub enum MlaQProjSpec {
    Lora {
        q_a: Tensor,
        q_a_norm: Tensor,
        q_b: Tensor,
        q_lora_rank: usize,
    },
    Direct(Tensor),
}

/// DeepSeek / GLM Sparse Attention (DSA) Lightning Indexer (`deepseek32`,
/// `glm-dsa`): either a full indexer layer (projects `indexer_q` from `qr`,
/// `indexer_k` and `indexer_weights` from post-norm `cur`, applies LayerNorm +
/// RoPE to `indexer_k`, scores all causal keys with
/// `sum_h w[h] * relu(dot(q[h], k[t]))`, and selects top-`top_k` positions) or
/// a shared indexer layer (`glm-dsa` GLM-5.2) that reuses the preceding full
/// indexer layer's selected positions with zero own weights.
#[derive(Debug, Clone, PartialEq)]
pub enum DsaIndexerSpec {
    Full {
        /// `[q_lora_rank, n_head * head_dim]` (`blk.{l}.indexer.attn_q_b.weight`)
        q_b: Tensor,
        /// `[hidden, head_dim]` (`blk.{l}.indexer.attn_k.weight`)
        k: Tensor,
        /// `[head_dim]` (`blk.{l}.indexer.k_norm.weight`, LayerNorm weight)
        k_norm_weight: Tensor,
        /// `[head_dim]` (`blk.{l}.indexer.k_norm.bias`, LayerNorm bias)
        k_norm_bias: Tensor,
        /// `[hidden, n_head]` (`blk.{l}.indexer.proj.weight`)
        proj: Tensor,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        /// Indexer RoPE style: `true` = NORM interleaved (`glm-dsa`),
        /// `false` = NEOX split-half (`deepseek32`).
        rope_interleaved: bool,
        /// LayerNorm epsilon for `k_norm` (`1e-6`).
        norm_eps: f32,
    },
    /// Shared indexer layer (`glm-dsa`, `glm5-next`): reuses `prev_top_k` from
    /// the last full-indexer layer in the same forward pass.
    Shared { top_k: usize },
    /// K-Pool compressed DSA Lightning Indexer (`glm5-next`): caches per-token
    /// LayerNormed `k` + `kpool_gate` scores, pools every `kpool` tokens via
    /// per-channel softmax(`gate + ape`), scores completed pools with
    /// `sum_h (weights[h] / sqrt(n_head * head_dim)) * relu(dot(iq[h], pooled_k[p]))`,
    /// selects top `top_k / kpool` pools, and optionally appends the incomplete tail.
    KPoolFull {
        q_b: Tensor,
        k: Tensor,
        k_norm_weight: Tensor,
        k_norm_bias: Tensor,
        proj: Tensor,
        kpool_gate: Tensor,
        kpool_ape: Tensor,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        kpool: usize,
        select_tail: bool,
        norm_eps: f32,
    },
}

/// Absorbed Multi-head Latent Attention (MLA, `deepseek2.cpp` / `deepseek32.cpp`
/// / `glm-dsa.cpp`): compresses K/V into a single cached latent
/// `[kv_lora_rank + rope_dims]` per token, absorbs `wk_b` into `q_nope` before
/// attention, and decompresses the weighted latent output via `wv_b` before `wo`.
#[derive(Debug, Clone, PartialEq)]
pub struct MlaSpec {
    pub q_proj: MlaQProjSpec,
    /// `[hidden, kv_lora_rank + rope_dims]`
    pub kv_a_mqa: Tensor,
    /// `[kv_lora_rank]`
    pub kv_a_norm: Tensor,
    /// Stacked per-head `[nope_dim, kv_lora_rank, heads]`
    pub k_b: Tensor,
    /// Stacked per-head `[kv_lora_rank, v_dim, heads]`
    pub v_b: Tensor,
    /// `[heads * v_dim, hidden]`
    pub o: Tensor,
    pub heads: usize,
    pub kv_lora_rank: usize,
    pub nope_dim: usize,
    pub rope_dims: usize,
    pub v_dim: usize,
    pub rope_base: f32,
    pub rope_interleaved: bool,
    pub rope_freqs: Option<Tensor>,
    pub kq_scale: f32,
    /// Optional DSA Lightning Indexer (`deepseek32`, `glm-dsa`).
    pub dsa: Option<DsaIndexerSpec>,
}

/// Cross-pass AttnRes control gates for a looped core layer (`inkling2-loop.cpp`):
/// on `pass > 0`, mixes 4 messages (`Q=0, K=1, V=2, FFN=3`) from the previous
/// pass's AttnRes bank and blends each input via low-rank tanh gain/forget gates:
/// `(1 - forget) * cur + gain * message`.
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2LoopCtrlSpec {
    pub gate_rank: usize,
    /// `[hidden, 4]` (`blk.{ip}.loop_msg_query.weight`)
    pub msg_query: Tensor,
    /// `[2 * hidden, gate_rank]` for `[Q, K, V, FFN]`
    pub ctrl_down: [Tensor; 4],
    /// `[gate_rank, hidden]` for `[Q, K, V, FFN]`
    pub ctrl_gain: [Tensor; 4],
    /// `[gate_rank, hidden]` for `[Q, K, V, FFN]`
    pub ctrl_forget: [Tensor; 4],
}

/// Looped core schedule for `inkling2_loop`: executes physical layers
/// `0..core_start`, repeats `core_start..core_end` for `n_passes` passes
/// (sharing physical weights with distinct per-pass KV/shortconv state and
/// cross-pass control messages on `pass > 0`), then executes `core_end..n_phys`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2LoopSpec {
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
}

/// Inkling 2 (`inkling2.cpp`) RoPE-free relative-position attention with
/// causal short convolutions (static + dynamic per-head K/V taps on full
/// layers), L2-norm Q/K/R clipping, unweighted V RMSNorm, log-scaled full-layer
/// `tau`, learned relative-position bias + per-query dynamic sinks, sigmoid
/// output gate, and AttnRes depth mixing queries.
#[derive(Debug, Clone, PartialEq)]
pub struct Inkling2AttnSpec {
    pub is_swa: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: Option<usize>,
    pub n_conv: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub q_inp_norm: Tensor,
    pub k_inp_norm: Tensor,
    pub v_inp_norm: Tensor,
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub gate: Tensor,
    pub q_clip: Tensor,
    pub sink_proj: Tensor,
    pub rel: Tensor,
    pub rel_bias: Tensor,
    pub rel_clip_w: Tensor,
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    pub k_conv_proj: Option<Tensor>,
    pub v_conv_proj: Option<Tensor>,
    pub post_conv: Tensor,
    pub attn_res_query: Option<Tensor>,
    pub ffn_res_query: Tensor,
    pub ffn_post_conv: Tensor,
    /// `true` when `l % attn_res_block_size == 0` (pushes `inpSA` to AttnRes
    /// `blocks` and starts a new residual stream from `attn_out`).
    pub starts_new_res_block: bool,
    /// Number of KV/shortconv pass slots owned by this physical layer (`1` for
    /// non-looped or prelude/postlude layers, `n_passes` for looped core layers).
    pub loop_passes: usize,
    /// Optional cross-pass control gates for looped core layers (`inkling2_loop`).
    pub loop_ctrl: Option<Inkling2LoopCtrlSpec>,
}

/// Kimi Delta Attention (KDA, `glm5-next.cpp`): separate Q/K/V causal conv1d +
/// SiLU, per-head L2 norm (`1e-6`), vector-valued low-rank decay gate `g1`
/// (`softplus(g_lin) * ssm_a` or bounded `lb * sigmoid(-(g_lin * ssm_a))`),
/// scalar `beta = sigmoid(ssm_beta @ x)`, delta-rule state recurrence
/// `M[j, i] *= exp(g1[i])`, low-rank sigmoid output gate `g2`, RMSNorm `ssm_norm`,
/// and output projection `wo`.
#[derive(Debug, Clone, PartialEq)]
pub struct KdaSpec {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub o: Tensor,
    pub q_conv: Tensor,
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    pub f_a: Tensor,
    pub f_b: Tensor,
    pub dt_b: Tensor,
    pub ssm_a: Tensor,
    pub beta: Tensor,
    pub g_a: Tensor,
    pub g_b: Tensor,
    pub o_norm: Tensor,
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub gate_lower_bound: Option<f32>,
}

/// DeepSeek-V4.1 global off-GPU multi-layer Engram PLE table (`deepseek41.cpp`):
/// `per_layer_token_embd.weight` stays off-GPU (zero VRAM) and is lazily read
/// per Engram layer via exact `engram_hash` with `engram_token_map`.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsv41EngramGlobalSpec {
    pub table: Tensor,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub pad_id: usize,
    pub token_map: Vec<i32>,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_vocab_sizes: Vec<u32>,
}

/// Per-layer DeepSeek-V4.1 Engram gated residual injection (`deepseek41.cpp`).
#[derive(Debug, Clone, PartialEq)]
pub struct Dsv41EngramLayerSpec {
    pub module_idx: usize,
    pub engram_kv: Tensor,
    pub engram_gate: Tensor,
}

/// Compressed KV + sparse indexer configuration for a DeepSeek-V4 / V4.1 attention layer.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Dsv4CompSpec {
    /// Raw SWA window only (`compress_ratio == 0`).
    None,
    /// DeepSeek-V4.1 (`ratio` 1 or 2) with shared KV source `kv_src`, shared
    /// top-k source `topk_src`, and optional 2-level candidate block selection.
    V41 {
        ratio: usize,
        kv_src: usize,
        topk_src: usize,
        /// Present when `kv_src == layer_idx`:
        comp_wkv: Option<Tensor>,
        comp_wgate: Option<Tensor>,
        comp_norm: Option<Tensor>,
        idx_k: Option<Tensor>,
        idx_k_norm: Option<Tensor>,
        /// Present when `topk_src == layer_idx`:
        idx_q_b: Option<Tensor>,
        idx_proj: Option<Tensor>,
        idx_n_head: usize,
        idx_head_dim: usize,
        idx_top_k: usize,
        cand_src: Option<usize>,
        cand_topk_blocks: usize,
        cand_block_size: usize,
    },
    /// DeepSeek-V4 HCA non-overlapping compression (`ratio == 128`, dense over all HCA rows).
    V4Hca {
        ratio: usize,
        comp_wkv: Tensor,
        comp_wgate: Tensor,
        comp_ape: Tensor,
        comp_norm: Tensor,
    },
    /// DeepSeek-V4 CSA+LID 2x-overlap compression (`ratio == 4`, top-K via LID indexer).
    V4CsaLid {
        ratio: usize,
        comp_wkv: Tensor,
        comp_wgate: Tensor,
        comp_ape: Tensor,
        comp_norm: Tensor,
        lid_wkv: Tensor,
        lid_wgate: Tensor,
        lid_ape: Tensor,
        lid_norm: Tensor,
        idx_q_b: Tensor,
        idx_proj: Tensor,
        idx_n_head: usize,
        idx_head_dim: usize,
        idx_top_k: usize,
    },
}

/// DeepSeek-V4 / V4.1 single-head unified-KV attention with LoRA Q (`wq_a/wq_b`),
/// trailing-offset NORM RoPE + De-RoPE, per-head `attn_sinks`, grouped LoRA output
/// (`wo_a/wo_b`), sliding-window raw KV, and optional compressed KV + DSA indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct Dsv4AttnSpec {
    pub layer_idx: usize,
    pub q_a: Tensor,
    pub q_a_norm: Tensor,
    pub q_b: Tensor,
    pub kv: Tensor,
    pub kv_norm: Tensor,
    pub attn_sinks: Tensor,
    pub wo_a: Tensor,
    pub wo_b: Tensor,
    pub q_lora_rank: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub window: usize,
    /// Per-head unweighted RMSNorm on Q before RoPE (`true` on `deepseek4`, `false` on `deepseek41`).
    pub q_rmsnorm: bool,
    pub comp: Dsv4CompSpec,
}

/// The token mixer of a layer.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum MixerSpec {
    Attention(AttentionSpec),
    GatedDeltaNet(GatedDeltaNetSpec),
    Mla(MlaSpec),
    Inkling2(Inkling2AttnSpec),
    Kda(KdaSpec),
    Dsv4Attn(Dsv4AttnSpec),
}

/// Optional shared expert accompanying a routed MoE block (e.g. Qwen3.5-MoE, Gemma 4 26B-A4B).
#[derive(Debug, Clone, PartialEq)]
pub struct SharedExpertSpec {
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    pub width: usize,
    /// Optional scalar gate vector `[hidden]` (`sigmoid(dot(gate_inp, h))`).
    pub gate_inp: Option<Tensor>,
    /// Gate activation (`Silu` default; `GeluTanh` for Gemma 4 26B-A4B).
    pub activation: GluActivation,
    /// Optional RMS norm on the shared branch output before adding to routed MoE (`gemma4` `ffn_post_norm_1`).
    pub out_norm: Option<Tensor>,
}

/// Routed MoE gate+up projections: either separate `ffn_gate_exps` +
/// `ffn_up_exps` tensors (`[hidden, width, experts]`) or one merged
/// `ffn_gate_up_exps` tensor (`[hidden, 2 * width, experts]` where each
/// expert's first `width` rows are gate and second `width` rows are up,
/// matching llama.cpp `build_moe_ffn`).
#[derive(Debug, Clone, PartialEq)]
pub enum MoeGateUpSpec {
    Split { gate: Tensor, up: Tensor },
    Merged(Tensor),
}

/// MoE router probability gating function (matches `llama_expert_gating_func_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeGating {
    /// `probs = softmax(logits)` over all experts (Qwen2/3/3.5/4 MoE, DeepSeek-MoE, Gemma 4).
    Softmax,
    /// `probs = sigmoid(logits)` over all experts (GLM-4.5/4.6/4.7 MoE, DeepSeek-V3).
    Sigmoid,
    /// Top-K selected from raw logits, then `weights = softmax(topk_logits)` (`gpt-oss`).
    SoftmaxTopK,
    /// `probs = sqrt(softplus(logits))` (`deepseek4`, `deepseek41`).
    SqrtSoftplus,
}

/// MoE expert FFN gate activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MoeActivation {
    Silu,
    GeluTanh,
    SwiGluOai { alpha: f32, limit: f32 },
    Situ { beta: f32, linear_beta: f32 },
    SwiGluClamp { limit: f32 },
}

/// Gate+up projection layout for dense gated FFNs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseGateUpSpec {
    Split {
        gate: Tensor,
        up: Tensor,
    },
    /// Single `[hidden, 2 * width]` matrix whose first `width` rows are gate
    /// and second `width` rows are up (GLM-4 `ffn_up.weight` + `ggml_swiglu`).
    Merged(Tensor),
}

/// The feed-forward block of a layer.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum FfnSpec {
    /// `down(silu(gate x) * up x)`.
    SwiGlu {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        width: usize,
    },
    /// Merged `ffn_up` SwiGLU (`GLM-4`): `y = gate_up @ x` of length `2 * width`,
    /// `down(silu(y[..width]) * y[width..])`.
    SwiGluMerged {
        gate_up: Tensor,
        down: Tensor,
        width: usize,
    },
    /// `down(gelu_tanh(gate x) * up x)` (GeGLU, ggml's tanh GELU).
    GeGlu {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        width: usize,
    },
    /// `down(swiglu_oai(gate x, up x, alpha, limit))` (`minimax-m3` leading dense layers).
    SwiGluOai {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        width: usize,
        alpha: f32,
        limit: f32,
    },
    /// `down(swiglu_clamp(gate x, up x, limit))` (`glm5-next` / `deepseek4` / `deepseek41`).
    SwiGluClamp {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        width: usize,
        limit: f32,
    },
    /// Sparse Mixture-of-Experts SwiGLU (ADR-014 item 6): exact softmax or
    /// sigmoid gating over all `expert_count` router logits, optional
    /// selection bias (`exp_probs_b`, applied only to top-K selection while
    /// gathering unbiased probabilities), deterministic top-K (`expert_used`)
    /// execution with zero dropped experts, optional top-K renormalization,
    /// optional `weights_scale`, and optional shared expert.
    Moe {
        router: Tensor,
        router_bias: Option<Tensor>,
        /// Optional Gemma 4 router scale `[hidden]`: when `Some`, the router
        /// runs on `rmsnorm(x_residual) * (1/sqrt(hidden)) * router_scale`
        /// instead of `post_norm(x_residual)`.
        router_scale: Option<Tensor>,
        /// Optional token-ID-to-expert-IDs hash routing table `{expert_used, vocab}`
        /// (`deepseek4` `blk.{l}.ffn_gate_tid2eid.weight` on leading hash layers).
        tid2eid: Option<Tensor>,
        gate_up: MoeGateUpSpec,
        down_exps: Tensor,
        gate_exps_bias: Option<Tensor>,
        up_exps_bias: Option<Tensor>,
        down_exps_bias: Option<Tensor>,
        /// Optional per-expert output scale `[expert_count]` (`gemma4` `ffn_down_exps.scale`).
        down_exps_scale: Option<Tensor>,
        /// Optional dedicated pre-norm for routed experts (`gemma4` `ffn_pre_norm_2`).
        moe_pre_norm: Option<Tensor>,
        /// Optional RMS norm on routed expert sum before adding shared branch (`gemma4` `ffn_post_norm_2`).
        moe_out_norm: Option<Tensor>,
        expert_count: usize,
        expert_used: usize,
        width: usize,
        gating: MoeGating,
        activation: MoeActivation,
        exp_probs_bias: Option<Tensor>,
        norm_topk_prob: bool,
        /// Optional additive epsilon for top-K weight normalization (`1e-20` in
        /// `inkling2`: `w / (sum + eps)`); `0.0` clamps `sum` at F16 min `6.1e-5`.
        weights_norm_eps: f32,
        weights_scale: f32,
        shared: Option<SharedExpertSpec>,
    },
}

/// Gate activation of a gated FFN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GluActivation {
    Silu,
    GeluTanh,
    SwiGluOai { alpha: f32, limit: f32 },
    SwiGluClamp { limit: f32 },
}

impl FfnSpec {
    /// Intermediate FFN width used for scratch sizing (`0` for MoE since MoE
    /// owns its own per-expert scratch sized to `expert_ffn`).
    pub fn dense_width(&self) -> usize {
        match self {
            Self::SwiGlu { width, .. }
            | Self::SwiGluMerged { width, .. }
            | Self::GeGlu { width, .. }
            | Self::SwiGluOai { width, .. }
            | Self::SwiGluClamp { width, .. } => *width,
            Self::Moe { .. } => 0,
        }
    }

    /// `(gate_up, down, width, activation)` for dense gated FFN variants.
    pub fn dense_parts(&self) -> Option<(DenseGateUpSpec, Tensor, usize, GluActivation)> {
        match self {
            Self::SwiGlu {
                gate,
                up,
                down,
                width,
            } => Some((
                DenseGateUpSpec::Split {
                    gate: *gate,
                    up: *up,
                },
                *down,
                *width,
                GluActivation::Silu,
            )),
            Self::SwiGluMerged {
                gate_up,
                down,
                width,
            } => Some((
                DenseGateUpSpec::Merged(*gate_up),
                *down,
                *width,
                GluActivation::Silu,
            )),
            Self::GeGlu {
                gate,
                up,
                down,
                width,
            } => Some((
                DenseGateUpSpec::Split {
                    gate: *gate,
                    up: *up,
                },
                *down,
                *width,
                GluActivation::GeluTanh,
            )),
            Self::SwiGluOai {
                gate,
                up,
                down,
                width,
                alpha,
                limit,
            } => Some((
                DenseGateUpSpec::Split {
                    gate: *gate,
                    up: *up,
                },
                *down,
                *width,
                GluActivation::SwiGluOai {
                    alpha: *alpha,
                    limit: *limit,
                },
            )),
            Self::SwiGluClamp {
                gate,
                up,
                down,
                width,
                limit,
            } => Some((
                DenseGateUpSpec::Split {
                    gate: *gate,
                    up: *up,
                },
                *down,
                *width,
                GluActivation::SwiGluClamp { limit: *limit },
            )),
            Self::Moe { .. } => None,
        }
    }
}

/// One layer: `x += out_norm(mixer(norm(x))); x += out_norm(ffn(norm(x)))`,
/// where each output norm is present only when the artifact has it (Gemma's
/// post-attention and post-FFN norms). For hyper-connection graphs (`qwen4exp`),
/// `hc_attn` and `hc_ffn` replace `pre_norm`/`post_norm` and plain residual adds.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub pre_norm: Option<Tensor>,
    pub hc_attn: Option<HcBlockSpec>,
    pub mixer: MixerSpec,
    /// RMS norm on the mixer output before its residual add.
    pub mixer_out_norm: Option<Tensor>,
    pub post_norm: Option<Tensor>,
    pub hc_ffn: Option<HcBlockSpec>,
    pub ffn: FfnSpec,
    /// RMS norm on the FFN output before its residual add.
    pub ffn_out_norm: Option<Tensor>,
    /// Optional Gemma 4 per-layer embedding gated residual block.
    pub gemma4_ple_layer: Option<Gemma4PleLayerSpec>,
    /// Optional DeepSeek-V4.1 per-layer Engram gated residual block.
    pub dsv41_engram_layer: Option<Dsv41EngramLayerSpec>,
    /// Optional scalar residual output multiplier `[1]` (`gemma4` `layer_output_scale.weight`).
    pub out_scale: Option<Tensor>,
}

/// A multi-token-prediction head (ADR-012 step 3): from the main model's
/// hidden state at position i and the embedding of token i+1, it drafts
/// token i+2. Drafts are only proposals; the main model verifies every one,
/// so the served output never depends on this head.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpSpec {
    /// Norm of the next token's embedding.
    pub enorm: Tensor,
    /// Norm of the main model's hidden state.
    pub hnorm: Tensor,
    /// `[enorm(e); hnorm(h)]` (2 x hidden) -> hidden.
    pub eh_proj: Tensor,
    /// One transformer layer with its own KV.
    pub layer: LayerSpec,
    /// Norm before the shared output head.
    pub final_norm: Tensor,
}

/// The complete served computation of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelGraph {
    /// Architecture id the adapter resolved (records and refusals).
    pub architecture: String,
    pub hidden: usize,
    pub vocab: usize,
    /// RMS norm epsilon shared by every norm in the graph.
    pub eps: f32,
    pub embedding: Tensor,
    /// Optional RMSNorm applied to token embeddings (`inkling2` `token_embd_norm.weight`).
    pub tok_norm: Option<Tensor>,
    /// Multiplier on embedding rows before the first layer (Gemma:
    /// `sqrt(hidden)`); `None` is 1.
    pub embedding_scale: Option<f32>,
    /// Number of parallel residual streams (`1` for standard models, `>= 2`
    /// for hyper-connection models like `qwen4exp`).
    pub hc_count: usize,
    pub layers: Vec<LayerSpec>,
    /// Optional AttnRes final mixing query (`inkling2` `output_res_query.weight`).
    pub output_res_query: Option<Tensor>,
    /// Optional looped-core execution schedule (`inkling2_loop`).
    pub inkling2_loop: Option<Inkling2LoopSpec>,
    /// Final RMSNorm before `head` (`None` when `hc_head` replaces it).
    pub final_norm: Option<Tensor>,
    /// Final hyper-connection mixer before `final_norm` / `head`.
    pub hc_head: Option<HcHeadSpec>,
    /// Optional off-GPU Per-Layer N-Gram Embedding table (`qwen4exp`).
    pub ple: Option<PleSpec>,
    /// Optional Gemma 4 global Per-Layer Embedding projection (`gemma4`).
    pub gemma4_ple: Option<Gemma4PleGlobalSpec>,
    /// Optional DeepSeek-V4.1 global off-GPU multi-layer Engram PLE (`deepseek41`).
    pub dsv41_engram: Option<Dsv41EngramGlobalSpec>,
    /// Output projection; the embedding itself when the artifact ties them.
    pub head: Tensor,
    /// Optional unpadded vocabulary length (`inkling2` `vocab_size_unpadded`):
    /// when `Some(u)` with `u < vocab`, final logits and argmax are sliced to `..u`.
    pub vocab_unpadded: Option<usize>,
    /// Optional final logit softcapping (`gemma4` / `inkling2`): `cap * tanh(logits / cap)`.
    pub final_logit_softcap: Option<f32>,
    /// Draft head for speculative decoding, when the artifact carries one.
    pub mtp: Option<MtpSpec>,
    pub eos_token_id: Option<u32>,
}
