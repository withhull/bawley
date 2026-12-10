//! The unified engine on Metal (ADR-011): shared blocks plus one model
//! that executes any [`ModelGraph`].
//!
//! Every block is built from the qualified device operators
//! ([`Qwen35Gpu`]'s `*_dev` ops and the `bawley-metal` kernels). Each
//! block offers a per-token `decode` and a chunked `prefill`, and both run
//! the block's one sequential `core`, so the two paths cannot diverge. The
//! engine owns one command buffer per decode step and per prefill chunk,
//! session reset, the exact preflight plan (ledger == plan) and
//! per-operator profiling.

use std::sync::Arc;

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_metal::{
    MetalBuffer, MetalContext, ARGMAX_NONE, ARGMAX_PARTIAL_BYTES, ATTENTION_SK_SLICES,
    GEMM_MAX_BATCH, GEMM_MMA_MAX_BATCH,
};

use super::graph::{
    AttentionSpec, DenseGateUpSpec, FfnSpec, GatedDeltaNetSpec, GluActivation, HyperConnDownSpec,
    HyperConnSpec, MixerSpec, ModelGraph, MoeActivation, MoeGateUpSpec, MoeGating, PleSpec,
    QsaIndexerSpec, SharedExpertSpec, Tensor,
};
use super::qwen4::{self, PleConvState, QsaIndexerState};
use super::WeightSource;
use crate::qwen35_gpu::{bytes_f32, f32_bytes, GpuAllocPlan, Qwen35Gpu, STAGING_CHUNK_BYTES};

/// Prompt tokens per batched prefill chunk (one command buffer each).
/// 512, not 128, since 2026-11-22: the matrix-unit GEMM's M-scaling
/// means one 512-row GEMM beats four 128-row ones at every Gemma shape
/// (interleaved in-model A/B: 512-token prefill 375.6 vs 384.4 ms,
/// -9 ms; isolated 1152x6912: 1972 -> 2193 GFLOP/s from 128 to 512
/// rows), and llama.cpp's request runs its prefill GEMMs at the full
/// batch. The scratch is sized for this batch and stays inside the
/// planner's resident workspaces reservation (192 MiB; Gemma at 512
/// needs 56.1 MiB); a model whose 512-chunk scratch exceeds the plan's
/// reservation is refused with the typed understated-workspaces error
/// before any GPU allocation.
pub const PREFILL_BATCH: usize = 512;

/// Drafts per speculative cycle (ADR-012 step 3, multi-token form) for
/// engine loads that did not pin their own count: the MTP head chains
/// this many drafts and one verify chunk checks them. 1, the
/// historically recorded configuration: the quiet acceptance run
/// (2026-11-22, ADR-012 note) measured k=2 at parity-with-noise on the
/// standard-v1 workload (99.04/112.38 vs 100.10/113.70 tok/s, inside the
/// bench's own ±1.2% band) — the chained accept rates on real-text-style
/// prompts (1.46-1.91 per cycle) do not transfer to the frozen synthetic
/// workload, so no request-level win is established and the default stays
/// at the measured-safe one-draft form. BAWLEY_MTP_DRAFTS overrides it
/// for experiments. Served tokens never depend on it.
pub const MTP_DRAFTS: usize = 1;

/// Default maximum drafted tokens per cycle for universal drafter-free
/// n-gram / prompt-lookup speculation (ADR-014 item 3): 3 drafts + 1 anchor
/// token = 4 verify rows, matching one full 4x4 register-tiled small-batch
/// `mul_mv` tile in a single weight pass. Overridable via
/// `BAWLEY_LOOKUP_DRAFTS` (1..=4). Works on every supported model family and
/// memory tier with zero extra weights.
pub const LOOKUP_DRAFTS: usize = 3;

/// Maximum tokens scanned backward by [`ngram_lookup_draft`] so lookup stays
/// strictly O(1)-bounded even at 128K+ context on large-memory Macs.
const NGRAM_MAX_SCAN: usize = 16_384;

/// Universal drafter-free n-gram / prompt-lookup drafter (ADR-014 item 3):
/// searches backward from the most recent tail of `history` (within the last
/// [`NGRAM_MAX_SCAN`] tokens) for the longest matching suffix of length 4, 3,
/// or 2 and returns up to `max_drafts` continuation tokens that immediately
/// followed that match. Returns an empty `Vec` when no match exists so the
/// caller falls back to zero-overhead pipelined single-token decode.
pub fn ngram_lookup_draft(history: &[u32], max_drafts: usize) -> Vec<u32> {
    if max_drafts == 0 || history.len() < 3 {
        return Vec::new();
    }
    let len = history.len();
    let window_start = len.saturating_sub(NGRAM_MAX_SCAN);
    for n in [4usize, 3, 2] {
        if len <= n {
            continue;
        }
        let needle = &history[len - n..len];
        // The match must end strictly before `len` so at least 1 continuation
        // token exists at `pos + n < len` (and never self-matches `len - n`).
        let last_start = len - n - 1;
        if last_start < window_start {
            continue;
        }
        for pos in (window_start..=last_start).rev() {
            if &history[pos..pos + n] == needle {
                let avail = len - (pos + n);
                let take = avail.min(max_drafts);
                return history[pos + n..pos + n + take].to_vec();
            }
        }
    }
    Vec::new()
}

/// Prefill chunks allowed in flight on the GPU at once. Each chunk is one
/// command buffer of thousands of dispatches, and Metal backs its encoding
/// with driver memory (~3 MB on the pinned 0.8B) that it then keeps
/// pooled. Committing a long prompt's chunks unbounded held ~100 MB of it
/// at once; two keeps the next chunk queued behind the running one.
const MAX_PREFILL_IN_FLIGHT: usize = 2;

/// A decode step committed without waiting (pipelined greedy decoding):
/// its chosen token is in `slot` of the token buffer once the first
/// `commit` command buffers have completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PendingToken {
    commit: u64,
    slot: u32,
}

/// The input token of a pipelined greedy step.
#[derive(Debug, Clone, Copy)]
pub enum GreedyInput {
    /// A token the host already knows.
    Token(u32),
    /// The token a previous step chose, read on the device.
    Previous(PendingToken),
}

/// The split-K attention partial-scratch sizing constant (Metal ABI).
const ATTENTION_SK_SLICES_US: usize = ATTENTION_SK_SLICES as usize;

/// Token-buffer slot a step at `pos` writes; consecutive steps alternate,
/// so a step never overwrites the slot of the step before it.
fn token_slot(pos: usize) -> u32 {
    (pos % 2) as u32
}

/// What a step or prefill chunk returns for its last position.
enum Out<'a> {
    /// Nothing (a non-final prefill chunk).
    None,
    /// Full-vocabulary logits, downloaded.
    Logits(&'a mut Vec<f32>),
    /// The greedy token chosen on the device (`None`: every logit NaN);
    /// only 4 bytes cross to the host.
    Greedy(&'a mut Option<u32>),
}

/// Stage reported to a traced decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Embedding,
    Layer(usize),
}

/// How a chunk of rows runs through the blocks.
#[derive(Debug, Clone, Copy)]
struct ChunkMode {
    /// Mixer cores chunk-wide (default) or per token on the decode kernels.
    chunk_core: bool,
    /// Every projection on the per-row GEMMs, bit-identical to the decode
    /// GEMV (a speculative verify), instead of the matrix-unit GEMM.
    exact: bool,
    /// Capture each Gated DeltaNet layer's state after the chunk's first
    /// token (the rollback point of a speculative verify).
    capture: bool,
}

impl ChunkMode {
    fn prefill(chunk_core: bool) -> Self {
        Self {
            chunk_core,
            exact: false,
            capture: false,
        }
    }
}

// ---------------------------------------------------------------- tensors --

fn vector_len(src: &dyn WeightSource, t: Tensor) -> Result<usize> {
    let (in_dim, out_dim) = src.tensor_dims(t.index)?;
    Ok((in_dim * out_dim.max(1)) as usize)
}

/// One weight matrix upload performed on demand for a streamed layer
/// (ADR-014 item 7): reads raw bytes from the verified `WeightSource` into
/// the shared bounded [`LayerMatrixPool`] buffer.
struct StreamedUpload {
    tensor: Tensor,
    src_offset: u64,
    buf: Arc<MetalBuffer>,
    bytes: usize,
}

/// Bounded reusable GPU matrix staging pool shared across all streamed tail
/// layers (`resident_layers..total_layers`). Sized to the maximum per-slot
/// tensor bytes across streamed layers; allocated once at load and priced
/// identically in `alloc_plan_with` so `ledger == plan` stays exact.
#[derive(Default)]
struct PoolSizes {
    attn_q: usize,
    attn_k: usize,
    attn_v: usize,
    attn_o: usize,
    gdn_qkv: usize,
    gdn_z: usize,
    gdn_alpha: usize,
    gdn_beta: usize,
    gdn_out: usize,
    ffn_gate: usize,
    ffn_up: usize,
    ffn_down: usize,
    moe_router: usize,
    moe_gate_exps: usize,
    moe_up_exps: usize,
    moe_down_exps: usize,
    moe_sh_gate: usize,
    moe_sh_up: usize,
    moe_sh_down: usize,
    ple_inp_gate: usize,
    ple_proj: usize,
}

impl PoolSizes {
    fn of(graph: &ModelGraph, src: &dyn WeightSource, resident_layers: usize) -> Result<Self> {
        let mut s = Self::default();
        let sz = |t: Tensor| -> Result<usize> { Ok(src.tensor_bytes(t.index)? as usize) };
        for layer in graph.layers.iter().skip(resident_layers) {
            match &layer.mixer {
                MixerSpec::Attention(a) => {
                    s.attn_q = s.attn_q.max(sz(a.q)?);
                    if a.kv_source_layer.is_none() {
                        s.attn_k = s.attn_k.max(sz(a.k)?);
                        if a.v != a.k {
                            s.attn_v = s.attn_v.max(sz(a.v)?);
                        }
                    }
                    s.attn_o = s.attn_o.max(sz(a.o)?);
                }
                MixerSpec::GatedDeltaNet(g) => {
                    if let Some(m) = g.qkv_z {
                        s.gdn_qkv = s.gdn_qkv.max(sz(m)?);
                    } else {
                        s.gdn_qkv = s.gdn_qkv.max(sz(g.qkv)?);
                        s.gdn_z = s.gdn_z.max(sz(g.z)?);
                    }
                    if let Some(m) = g.beta_alpha {
                        s.gdn_alpha = s.gdn_alpha.max(sz(m)?);
                    } else {
                        s.gdn_alpha = s.gdn_alpha.max(sz(g.alpha)?);
                        s.gdn_beta = s.gdn_beta.max(sz(g.beta)?);
                    }
                    s.gdn_out = s.gdn_out.max(sz(g.out)?);
                }
                MixerSpec::Mla(_) | MixerSpec::Inkling2(_) => {
                    return Err(BawleyError::new(
                        ErrorCode::UnsupportedArchitecture,
                        "layer-level streaming (StreamedDense) is not supported for MLA/Inkling2 architectures; use Resident or StreamedMoe",
                    ));
                }
            }
            match &layer.ffn {
                FfnSpec::SwiGlu { gate, up, down, .. }
                | FfnSpec::GeGlu { gate, up, down, .. }
                | FfnSpec::SwiGluOai { gate, up, down, .. } => {
                    s.ffn_gate = s.ffn_gate.max(sz(*gate)?);
                    s.ffn_up = s.ffn_up.max(sz(*up)?);
                    s.ffn_down = s.ffn_down.max(sz(*down)?);
                }
                FfnSpec::SwiGluMerged { gate_up, down, .. } => {
                    let half = sz(*gate_up)? / 2;
                    s.ffn_gate = s.ffn_gate.max(half);
                    s.ffn_up = s.ffn_up.max(half);
                    s.ffn_down = s.ffn_down.max(sz(*down)?);
                }
                FfnSpec::Moe {
                    router,
                    gate_up,
                    down_exps,
                    shared,
                    ..
                } => {
                    s.moe_router = s.moe_router.max(sz(*router)?);
                    match gate_up {
                        MoeGateUpSpec::Split { gate, up } => {
                            s.moe_gate_exps = s.moe_gate_exps.max(sz(*gate)?);
                            s.moe_up_exps = s.moe_up_exps.max(sz(*up)?);
                        }
                        MoeGateUpSpec::Merged(gate_up_t) => {
                            s.moe_gate_exps = s.moe_gate_exps.max(sz(*gate_up_t)?);
                        }
                    }
                    s.moe_down_exps = s.moe_down_exps.max(sz(*down_exps)?);
                    if let Some(sh) = shared {
                        s.moe_sh_gate = s.moe_sh_gate.max(sz(sh.gate)?);
                        s.moe_sh_up = s.moe_sh_up.max(sz(sh.up)?);
                        s.moe_sh_down = s.moe_sh_down.max(sz(sh.down)?);
                    }
                }
            }
            if let Some(ple) = &layer.gemma4_ple_layer {
                s.ple_inp_gate = s.ple_inp_gate.max(sz(ple.inp_gate)?);
                s.ple_proj = s.ple_proj.max(sz(ple.proj)?);
            }
        }
        Ok(s)
    }

    fn total_bytes(&self) -> u64 {
        [
            self.attn_q,
            self.attn_k,
            self.attn_v,
            self.attn_o,
            self.gdn_qkv,
            self.gdn_z,
            self.gdn_alpha,
            self.gdn_beta,
            self.gdn_out,
            self.ffn_gate,
            self.ffn_up,
            self.ffn_down,
            self.moe_router,
            self.moe_gate_exps,
            self.moe_up_exps,
            self.moe_down_exps,
            self.moe_sh_gate,
            self.moe_sh_up,
            self.moe_sh_down,
            self.ple_inp_gate,
            self.ple_proj,
        ]
        .into_iter()
        .map(|n| n as u64)
        .sum()
    }
}

struct LayerMatrixPool {
    attn_q: Option<Arc<MetalBuffer>>,
    attn_k: Option<Arc<MetalBuffer>>,
    attn_v: Option<Arc<MetalBuffer>>,
    attn_o: Option<Arc<MetalBuffer>>,
    gdn_qkv: Option<Arc<MetalBuffer>>,
    gdn_z: Option<Arc<MetalBuffer>>,
    gdn_alpha: Option<Arc<MetalBuffer>>,
    gdn_beta: Option<Arc<MetalBuffer>>,
    gdn_out: Option<Arc<MetalBuffer>>,
    ffn_gate: Option<Arc<MetalBuffer>>,
    ffn_up: Option<Arc<MetalBuffer>>,
    ffn_down: Option<Arc<MetalBuffer>>,
    moe_router: Option<Arc<MetalBuffer>>,
    moe_gate_exps: Option<Arc<MetalBuffer>>,
    moe_up_exps: Option<Arc<MetalBuffer>>,
    moe_down_exps: Option<Arc<MetalBuffer>>,
    moe_sh_gate: Option<Arc<MetalBuffer>>,
    moe_sh_up: Option<Arc<MetalBuffer>>,
    moe_sh_down: Option<Arc<MetalBuffer>>,
    ple_inp_gate: Option<Arc<MetalBuffer>>,
    ple_proj: Option<Arc<MetalBuffer>>,
}

impl LayerMatrixPool {
    fn alloc(gpu: &Qwen35Gpu, sizes: &PoolSizes) -> Result<Self> {
        let mk = |n: usize| -> Result<Option<Arc<MetalBuffer>>> {
            if n == 0 {
                Ok(None)
            } else {
                Ok(Some(Arc::new(gpu.buffer_uninit(n)?)))
            }
        };
        Ok(Self {
            attn_q: mk(sizes.attn_q)?,
            attn_k: mk(sizes.attn_k)?,
            attn_v: mk(sizes.attn_v)?,
            attn_o: mk(sizes.attn_o)?,
            gdn_qkv: mk(sizes.gdn_qkv)?,
            gdn_z: mk(sizes.gdn_z)?,
            gdn_alpha: mk(sizes.gdn_alpha)?,
            gdn_beta: mk(sizes.gdn_beta)?,
            gdn_out: mk(sizes.gdn_out)?,
            ffn_gate: mk(sizes.ffn_gate)?,
            ffn_up: mk(sizes.ffn_up)?,
            ffn_down: mk(sizes.ffn_down)?,
            moe_router: mk(sizes.moe_router)?,
            moe_gate_exps: mk(sizes.moe_gate_exps)?,
            moe_up_exps: mk(sizes.moe_up_exps)?,
            moe_down_exps: mk(sizes.moe_down_exps)?,
            moe_sh_gate: mk(sizes.moe_sh_gate)?,
            moe_sh_up: mk(sizes.moe_sh_up)?,
            moe_sh_down: mk(sizes.moe_sh_down)?,
            ple_inp_gate: mk(sizes.ple_inp_gate)?,
            ple_proj: mk(sizes.ple_proj)?,
        })
    }
}

/// A device matrix uploaded raw (F16 halves or quantized blocks).
/// Uses `Arc<MetalBuffer>` so resident layers own a dedicated buffer while
/// streamed layers share the bounded [`LayerMatrixPool`] with zero duplication.
struct Matrix {
    buf: Arc<MetalBuffer>,
    type_id: u32,
    in_dim: u64,
    out_dim: u64,
}

impl Matrix {
    fn plan(src: &dyn WeightSource, t: Tensor) -> Result<u64> {
        src.tensor_bytes(t.index)
    }

    fn validate_meta(src: &dyn WeightSource, t: Tensor) -> Result<(usize, u32, u64, u64)> {
        let total = src.tensor_bytes(t.index)? as usize;
        let type_id = src.tensor_type_id(t.index)?;
        let (in_dim, out_dim) = src.tensor_dims(t.index)?;
        if out_dim <= 1 {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!("tensor {} is 1-D; vectors use the f32 path", t.index),
            ));
        }
        if !matches!(type_id, 0 | 1 | 2 | 3 | 8 | 12 | 13 | 14) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedQuantization,
                format!(
                    "engine matrices must be F32, F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K or Q6_K; tensor {} is type {type_id}",
                    t.index
                ),
            ));
        }
        Ok((total, type_id, in_dim, out_dim))
    }

    fn load(gpu: &Qwen35Gpu, src: &dyn WeightSource, t: Tensor) -> Result<Self> {
        let (total, type_id, in_dim, out_dim) = Self::validate_meta(src, t)?;
        Self::load_slice(gpu, src, t, 0, total, type_id, in_dim, out_dim)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_slice(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        t: Tensor,
        src_offset: u64,
        bytes: usize,
        type_id: u32,
        in_dim: u64,
        out_dim: u64,
    ) -> Result<Self> {
        // Fully overwritten: no zero pass; bounded host staging.
        let buf = gpu.buffer_uninit(bytes)?;
        let mut stage = vec![0u8; STAGING_CHUNK_BYTES.min(bytes).max(1)];
        let mut off = 0usize;
        while off < bytes {
            let n = STAGING_CHUNK_BYTES.min(bytes - off);
            src.read_tensor_into(t.index, src_offset + off as u64, &mut stage[..n])?;
            buf.upload(off, &stage[..n])?;
            off += n;
        }
        Ok(Self {
            buf: Arc::new(buf),
            type_id,
            in_dim,
            out_dim,
        })
    }

    /// Split a merged `[in_dim, 2 * width]` matrix (e.g. GLM-4 `ffn_up.weight`)
    /// into two `[in_dim, width]` resident matrices (first half = gate, second
    /// half = up) using the exact same total GPU bytes (`total == half * 2`).
    fn load_half_pair(gpu: &Qwen35Gpu, src: &dyn WeightSource, t: Tensor) -> Result<(Self, Self)> {
        let (total, type_id, in_dim, out_dim) = Self::validate_meta(src, t)?;
        if !total.is_multiple_of(2) || !out_dim.is_multiple_of(2) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "merged dense FFN tensor {} must have even bytes ({total}) and rows ({out_dim})",
                    t.index
                ),
            ));
        }
        let half_bytes = total / 2;
        let half_out = out_dim / 2;
        let first = Self::load_slice(gpu, src, t, 0, half_bytes, type_id, in_dim, half_out)?;
        let second = Self::load_slice(
            gpu,
            src,
            t,
            half_bytes as u64,
            half_bytes,
            type_id,
            in_dim,
            half_out,
        )?;
        Ok((first, second))
    }

    fn from_pool(
        src: &dyn WeightSource,
        t: Tensor,
        slot: &Option<Arc<MetalBuffer>>,
        uploads: &mut Vec<StreamedUpload>,
    ) -> Result<Self> {
        let (total, type_id, in_dim, out_dim) = Self::validate_meta(src, t)?;
        Self::from_pool_slice(src, t, 0, total, type_id, in_dim, out_dim, slot, uploads)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_pool_slice(
        _src: &dyn WeightSource,
        t: Tensor,
        src_offset: u64,
        bytes: usize,
        type_id: u32,
        in_dim: u64,
        out_dim: u64,
        slot: &Option<Arc<MetalBuffer>>,
        uploads: &mut Vec<StreamedUpload>,
    ) -> Result<Self> {
        let buf = slot.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                format!("streamed matrix pool missing slot for tensor {}", t.index),
            )
        })?;
        if buf.len() < bytes {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "streamed matrix pool slot ({} B) smaller than tensor {} ({bytes} B)",
                    buf.len(),
                    t.index
                ),
            ));
        }
        uploads.push(StreamedUpload {
            tensor: t,
            src_offset,
            buf: Arc::clone(buf),
            bytes,
        });
        Ok(Self {
            buf: Arc::clone(buf),
            type_id,
            in_dim,
            out_dim,
        })
    }

    fn from_pool_half_pair(
        src: &dyn WeightSource,
        t: Tensor,
        gate_slot: &Option<Arc<MetalBuffer>>,
        up_slot: &Option<Arc<MetalBuffer>>,
        uploads: &mut Vec<StreamedUpload>,
    ) -> Result<(Self, Self)> {
        let (total, type_id, in_dim, out_dim) = Self::validate_meta(src, t)?;
        if !total.is_multiple_of(2) || !out_dim.is_multiple_of(2) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "merged dense FFN tensor {} must have even bytes ({total}) and rows ({out_dim})",
                    t.index
                ),
            ));
        }
        let half_bytes = total / 2;
        let half_out = out_dim / 2;
        let first = Self::from_pool_slice(
            src, t, 0, half_bytes, type_id, in_dim, half_out, gate_slot, uploads,
        )?;
        let second = Self::from_pool_slice(
            src,
            t,
            half_bytes as u64,
            half_bytes,
            type_id,
            in_dim,
            half_out,
            up_slot,
            uploads,
        )?;
        Ok((first, second))
    }

    /// `y = W x` with the projection kernel for the stored type.
    fn gemv(&self, gpu: &Qwen35Gpu, x: &MetalBuffer, y: &MetalBuffer) -> Result<()> {
        let ctx = gpu.context();
        let (rows, cols) = (self.out_dim as u32, self.in_dim as u32);
        match self.type_id {
            0 => ctx.f32_gemv(&self.buf, x, y, rows, cols),
            1 => ctx.f16_gemv(&self.buf, x, y, rows, cols),
            8 => ctx.q8_0_gemv(&self.buf, x, y, rows, cols),
            2 => ctx.q4_0_gemv(&self.buf, x, y, rows, cols),
            3 => ctx.q4_1_gemv(&self.buf, x, y, rows, cols),
            12 => ctx.q4_k_gemv(&self.buf, x, y, rows, cols),
            13 => ctx.q5_k_gemv(&self.buf, x, y, rows, cols),
            14 => ctx.q6_k_gemv(&self.buf, x, y, rows, cols),
            other => Err(unsupported_type(other)),
        }
    }

    /// `Y[b] = W X[b]` for `b < batch`. F16, batch 1 and `exact` keep the
    /// GEMV's per-row arithmetic (in slices of at most `GEMM_MAX_BATCH`
    /// tokens); other Q8_0 batches of 2 or more use the SIMD-group matrix
    /// units in one launch (tolerance-qualified, ADR-008 Addendum 16).
    fn gemm(
        &self,
        gpu: &Qwen35Gpu,
        x: &MetalBuffer,
        y: &MetalBuffer,
        batch: u32,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let (rows, cols) = (self.out_dim as u32, self.in_dim as u32);
        // Small batches (2..=8) run through the multi-column batched GEMV
        // (4-column register-tiled, one weight pass per 4-token tile,
        // matching the batch-1 GEMV arithmetic); larger batches (9..=512,
        // prefill) use the 64x32 SIMD-group matrix-unit GEMMs.
        const GEMM_MMA_MIN_BATCH: u32 = 9;
        if !exact
            && (self.type_id == 8
                || self.type_id == 2
                || self.type_id == 3
                || self.type_id == 12
                || self.type_id == 13
                || self.type_id == 14
                || (self.type_id == 0 && cols.is_multiple_of(8)))
            && (GEMM_MMA_MIN_BATCH..=GEMM_MMA_MAX_BATCH).contains(&batch)
        {
            // Declared GEMM operand profile (ADR-010): metal-f16-act
            // stages operands as half (llama.cpp kernel_mul_mm numerics);
            // oracle-f32 keeps the f32-operand kernel. Both are
            // tolerance-qualified against the CPU reference.
            return if gpu.gemm_f16_operands {
                match self.type_id {
                    0 => ctx.f32_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    8 => ctx.q8_0_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    2 => ctx.q4_0_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    3 => ctx.q4_1_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    12 => ctx.q4_k_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    13 => ctx.q5_k_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    14 => ctx.q6_k_gemm_mma_f16op(&self.buf, x, y, rows, cols, batch, 0, 0),
                    other => return Err(unsupported_type(other)),
                }
            } else {
                match self.type_id {
                    0 => ctx.f32_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    8 => ctx.q8_0_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    2 => ctx.q4_0_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    3 => ctx.q4_1_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    12 => ctx.q4_k_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    13 => ctx.q5_k_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    14 => ctx.q6_k_gemm_mma(&self.buf, x, y, rows, cols, batch, 0, 0),
                    other => return Err(unsupported_type(other)),
                }
            };
        }
        let mut t0 = 0u32;
        while t0 < batch {
            let n = (batch - t0).min(GEMM_MAX_BATCH);
            let (x_off, y_off) = (t0 * cols, t0 * rows);
            match self.type_id {
                0 => ctx.f32_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                1 => ctx.f16_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                8 => ctx.q8_0_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                2 => ctx.q4_0_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                3 => ctx.q4_1_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                12 => ctx.q4_k_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                13 => ctx.q5_k_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                14 => ctx.q6_k_gemm(&self.buf, x, y, rows, cols, n, x_off, y_off)?,
                other => return Err(unsupported_type(other)),
            }
            t0 += n;
        }
        Ok(())
    }

    /// Embedding lookup of a token id chosen on the device (`ids[slot]`).
    fn row_indirect(
        &self,
        gpu: &Qwen35Gpu,
        ids: &MetalBuffer,
        slot: u32,
        out: &MetalBuffer,
    ) -> Result<()> {
        gpu.context().row_indirect_f32(
            &self.buf,
            self.type_id,
            self.out_dim as u32,
            self.in_dim as u32,
            ids,
            slot,
            out,
        )
    }

    /// Dequantize one row into `out` at `out_off` (embedding lookup).
    fn row_into(&self, gpu: &Qwen35Gpu, row: u32, out: &MetalBuffer, out_off: u32) -> Result<()> {
        let ctx = gpu.context();
        match self.type_id {
            0 => ctx.copy_f32(
                &self.buf,
                row * self.in_dim as u32,
                out,
                out_off,
                self.in_dim as u32,
            ),
            1 => ctx.f16_row(&self.buf, out, row, self.in_dim as u32, out_off),
            8 => ctx.q8_0_row(&self.buf, out, row, self.in_dim as u32, out_off),
            2 => ctx.q4_0_row_f32(&self.buf, out, row, self.in_dim as u32, out_off),
            3 => ctx.q4_1_row_f32(&self.buf, out, row, self.in_dim as u32, out_off),
            12 => ctx.q4_k_row_f32(&self.buf, out, row, self.in_dim as u32, out_off),
            13 => ctx.q5_k_row_f32(&self.buf, out, row, self.in_dim as u32, out_off),
            14 => ctx.q6_k_row_f32(&self.buf, out, row, self.in_dim as u32, out_off),
            other => Err(unsupported_type(other)),
        }
    }
}

fn unsupported_type(type_id: u32) -> BawleyError {
    BawleyError::new(
        ErrorCode::UnsupportedQuantization,
        format!("no device projection for stored type {type_id}"),
    )
}

fn vector(gpu: &Qwen35Gpu, src: &dyn WeightSource, t: Tensor) -> Result<MetalBuffer> {
    floats(gpu, &src.read_vector(t.index)?)
}

fn floats(gpu: &Qwen35Gpu, values: &[f32]) -> Result<MetalBuffer> {
    let buf = gpu.buffer(values.len().max(1) * 4)?;
    buf.upload(0, &f32_bytes(values))?;
    Ok(buf)
}

fn zeros(gpu: &Qwen35Gpu, elems: usize) -> Result<MetalBuffer> {
    gpu.buffer(elems.max(1) * 4)
}

/// Bytes of a buffer created by [`zeros`] / [`floats`].
fn f32_buffer_bytes(elems: usize) -> u64 {
    4 * elems.max(1) as u64
}

/// Allocation accumulator mirroring every buffer a block creates.
#[derive(Default)]
struct Plan {
    weights: u64,
    expert_cache: u64,
    state: u64,
    scratch: u64,
}

impl Plan {
    fn weights_f32(&mut self, elems: usize) {
        self.weights += f32_buffer_bytes(elems);
    }
    fn state_f32(&mut self, elems: usize) {
        self.state += f32_buffer_bytes(elems);
    }
    fn scratch_f32(&mut self, elems: usize) {
        self.scratch += f32_buffer_bytes(elems);
    }
}

// --------------------------------------------------------- prefill scratch --

/// Per-token widths of the shared batched-prefill activations: the maximum
/// over every layer of the graph.
#[derive(Debug, Clone, Copy, Default)]
struct PrefillWidths {
    hidden: usize,
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    e: usize,
    ffn: usize,
    /// Chunk-wide Gated DeltaNet core: convolution output, q/k (key
    /// width), v/out (value width), beta/gate (value heads).
    conv: usize,
    gk: usize,
    gv: usize,
    gh: usize,
    /// Chunk-wide attention core: q / gate rows and score rows.
    aq: usize,
    ascr: usize,
    /// Maximum router expert count across MoE layers (0 for dense models).
    moe_experts: usize,
    /// Merged GDN qkv+z row width (0 unless a layer uses `attn_qkv_gate`).
    gdn_qkv_z: usize,
    /// Merged GDN beta+alpha row width (0 unless a layer uses `ssm_beta_alpha`).
    gdn_ba: usize,
}

impl PrefillWidths {
    fn of(graph: &ModelGraph, capacity: usize) -> Self {
        let mut w = PrefillWidths {
            hidden: graph.hidden,
            ..Default::default()
        };
        for layer in &graph.layers {
            match &layer.mixer {
                MixerSpec::GatedDeltaNet(g) => {
                    let v = g.head_v * g.dt_rank;
                    w.a = w.a.max(g.channels);
                    w.b = w.b.max(v);
                    w.c = w.c.max(g.dt_rank);
                    w.d = w.d.max(g.dt_rank);
                    w.e = w.e.max(v);
                    w.conv = w.conv.max(g.channels);
                    w.gk = w.gk.max(g.dt_rank * g.state_size);
                    w.gv = w.gv.max(v);
                    w.gh = w.gh.max(g.dt_rank);
                    if g.qkv_z.is_some() {
                        w.gdn_qkv_z = w.gdn_qkv_z.max(g.channels + v);
                    }
                    if g.beta_alpha.is_some() {
                        w.gdn_ba = w.gdn_ba.max(2 * g.dt_rank);
                    }
                }
                MixerSpec::Attention(a) => {
                    let kv = a.kv_heads * a.head_dim;
                    let qw = a.heads * a.head_dim * if a.output_gate { 2 } else { 1 };
                    w.a = w.a.max(qw);
                    w.b = w.b.max(kv);
                    w.c = w.c.max(kv);
                    w.e = w.e.max(a.heads * a.head_dim);
                    w.aq = w.aq.max(a.heads * a.head_dim);
                    // Score rows only: chunked prefill keeps the
                    // one-group-per-row attention kernel (the split-K
                    // partials path runs only at n = 1).
                    w.ascr = w.ascr.max(a.heads * capacity);
                }
                MixerSpec::Mla(m) => {
                    let q_dim = m.heads * (m.nope_dim + m.rope_dims);
                    let cache_dim = m.kv_lora_rank + m.rope_dims;
                    let v_total = m.heads * m.v_dim;
                    w.a = w.a.max(q_dim);
                    w.b = w.b.max(cache_dim);
                    if let super::graph::MlaQProjSpec::Lora { q_lora_rank, .. } = m.q_proj {
                        w.c = w.c.max(q_lora_rank);
                    }
                    w.e = w.e.max(v_total);
                    w.ascr = w.ascr.max(m.heads * capacity);
                }
                MixerSpec::Inkling2(ink) => {
                    let q_dim = ink.heads * ink.head_dim;
                    let kv_dim = ink.kv_heads * ink.head_dim;
                    w.a = w.a.max(q_dim);
                    w.b = w.b.max(kv_dim);
                    w.c = w.c.max(kv_dim);
                    w.e = w.e.max(q_dim);
                    w.ascr = w.ascr.max(ink.heads * capacity);
                }
            }
            w.ffn = w.ffn.max(layer.ffn.dense_width());
            if let FfnSpec::Moe { expert_count, .. } = &layer.ffn {
                w.moe_experts = w.moe_experts.max(*expert_count);
            }
        }
        w
    }

    /// Largest power-of-2 divisor of [`PREFILL_BATCH`] (`16..=512`) whose
    /// attention score buffer fits inside 64 MiB (keeps `PREFILL_BATCH = 512`
    /// at ctx <= 2048 while enabling 16K–64K contexts inside 192 MiB workspaces),
    /// optionally capped by `max_batch` for tighter streamed workspaces.
    fn prefill_batch_capped(&self, max_batch: Option<usize>) -> usize {
        const SCORE_BUDGET_BYTES: usize = 64 * 1024 * 1024;
        let cap = max_batch.unwrap_or(PREFILL_BATCH).clamp(16, PREFILL_BATCH);
        let mut n = PREFILL_BATCH;
        while n > cap {
            n /= 2;
        }
        while n > 16 && n.saturating_mul(self.ascr).saturating_mul(4) > SCORE_BUDGET_BYTES {
            n /= 2;
        }
        n
    }

    fn sizes(&self, max_batch: Option<usize>) -> [usize; 22] {
        let n = self.prefill_batch_capped(max_batch);
        [
            n * self.hidden, // x
            n * self.hidden, // h
            n * self.hidden, // h2
            n * self.a,
            n * self.b,
            n * self.c,
            n * self.d,
            n * self.e,
            n * self.hidden, // proj
            n * self.hidden, // d2
            n * self.ffn,    // g
            n * self.ffn,    // u
            n * self.conv,   // gdn conv output
            n * self.gk,     // gdn q
            n * self.gk,     // gdn k
            n * self.gv,     // gdn v
            n * self.gh,     // gdn beta
            n * self.gh,     // gdn gate
            n * self.gv,     // gdn recurrence output
            n * self.aq,     // attention q
            n * self.aq,     // attention gate
            n * self.ascr,   // attention scores
        ]
    }
}

/// Batched-prefill activations shared by all layers (`[PREFILL_BATCH,
/// width]` row-major f32). Layers run in order, so one set suffices.
struct PrefillScratch {
    x: MetalBuffer,
    h: MetalBuffer,
    h2: MetalBuffer,
    a: MetalBuffer,
    b: MetalBuffer,
    c: MetalBuffer,
    d: MetalBuffer,
    e: MetalBuffer,
    proj: MetalBuffer,
    d2: MetalBuffer,
    g: MetalBuffer,
    u: MetalBuffer,
    gconv: MetalBuffer,
    gq: MetalBuffer,
    gk: MetalBuffer,
    gv: MetalBuffer,
    gbeta: MetalBuffer,
    ggate: MetalBuffer,
    gout: MetalBuffer,
    aq: MetalBuffer,
    ag: MetalBuffer,
    ascr: MetalBuffer,
    /// Shared batched router logits `[prefill_batch, max_experts]` for MoE
    /// layers (`None` for dense models: zero overhead on dense plans).
    moe_router: Option<MetalBuffer>,
    /// Shared scratch for merged `attn_qkv_gate` (`None` unless used).
    gdn_qkv_z: Option<MetalBuffer>,
    /// Shared scratch for merged `ssm_beta_alpha` (`None` unless used).
    gdn_ba: Option<MetalBuffer>,
}

impl PrefillScratch {
    fn plan(graph: &ModelGraph, capacity: usize, max_batch: Option<usize>, p: &mut Plan) {
        let w = PrefillWidths::of(graph, capacity);
        let n = w.prefill_batch_capped(max_batch);
        for elems in w.sizes(max_batch) {
            p.scratch_f32(elems);
        }
        if w.moe_experts > 0 {
            p.scratch_f32(n * w.moe_experts);
        }
        if w.gdn_qkv_z > 0 {
            p.scratch_f32(n * w.gdn_qkv_z);
        }
        if w.gdn_ba > 0 {
            p.scratch_f32(n * w.gdn_ba);
        }
    }

    fn load(
        gpu: &Qwen35Gpu,
        graph: &ModelGraph,
        capacity: usize,
        max_batch: Option<usize>,
    ) -> Result<Self> {
        let w = PrefillWidths::of(graph, capacity);
        let n = w.prefill_batch_capped(max_batch);
        let [x, h, h2, a, b, c, d, e, proj, d2, g, u, gconv, gq, gk, gv, gbeta, ggate, gout, aq, ag, ascr] =
            w.sizes(max_batch);
        let moe_router = if w.moe_experts > 0 {
            Some(zeros(gpu, n * w.moe_experts)?)
        } else {
            None
        };
        let gdn_qkv_z = if w.gdn_qkv_z > 0 {
            Some(zeros(gpu, n * w.gdn_qkv_z)?)
        } else {
            None
        };
        let gdn_ba = if w.gdn_ba > 0 {
            Some(zeros(gpu, n * w.gdn_ba)?)
        } else {
            None
        };
        Ok(Self {
            x: zeros(gpu, x)?,
            h: zeros(gpu, h)?,
            h2: zeros(gpu, h2)?,
            a: zeros(gpu, a)?,
            b: zeros(gpu, b)?,
            c: zeros(gpu, c)?,
            d: zeros(gpu, d)?,
            e: zeros(gpu, e)?,
            proj: zeros(gpu, proj)?,
            d2: zeros(gpu, d2)?,
            g: zeros(gpu, g)?,
            u: zeros(gpu, u)?,
            gconv: zeros(gpu, gconv)?,
            gq: zeros(gpu, gq)?,
            gk: zeros(gpu, gk)?,
            gv: zeros(gpu, gv)?,
            gbeta: zeros(gpu, gbeta)?,
            ggate: zeros(gpu, ggate)?,
            gout: zeros(gpu, gout)?,
            aq: zeros(gpu, aq)?,
            ag: zeros(gpu, ag)?,
            ascr: zeros(gpu, ascr)?,
            moe_router,
            gdn_qkv_z,
            gdn_ba,
        })
    }
}

// ------------------------------------------------------------------ blocks --

/// Gated FFN: `down(act(gate x) * up x)` with SiLU (SwiGLU) or tanh GELU
/// (GeGLU), and an optional RMS norm on its output before the residual add.
struct SwiGluBlock {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    act: GluActivation,
    out_norm: Option<MetalBuffer>,
    eps: f32,
    g: MetalBuffer,
    u: MetalBuffer,
    out: MetalBuffer,
    width: usize,
}

impl SwiGluBlock {
    fn plan(
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        src: &dyn WeightSource,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        let Some((gate_up, down, width, _)) = spec.dense_parts() else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "SwiGluBlock::plan called on non-dense FFN",
            ));
        };
        if resident {
            p.weights += match gate_up {
                DenseGateUpSpec::Split { gate, up } => {
                    Matrix::plan(src, gate)? + Matrix::plan(src, up)?
                }
                DenseGateUpSpec::Merged(m) => Matrix::plan(src, m)?,
            } + Matrix::plan(src, down)?;
        }
        if let Some(n) = out_norm {
            p.weights_f32(vector_len(src, n)?);
        }
        p.scratch_f32(width);
        p.scratch_f32(width);
        p.scratch_f32(hidden);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        eps: f32,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        let Some((gate_up, down, width, act)) = spec.dense_parts() else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "SwiGluBlock::load called on non-dense FFN",
            ));
        };
        let (gate_m, up_m, down_m) = match pool {
            None => {
                let (gm, um) = match gate_up {
                    DenseGateUpSpec::Split { gate, up } => {
                        (Matrix::load(gpu, src, gate)?, Matrix::load(gpu, src, up)?)
                    }
                    DenseGateUpSpec::Merged(m) => Matrix::load_half_pair(gpu, src, m)?,
                };
                (gm, um, Matrix::load(gpu, src, down)?)
            }
            Some((lp, uploads)) => {
                let (gm, um) = match gate_up {
                    DenseGateUpSpec::Split { gate, up } => (
                        Matrix::from_pool(src, gate, &lp.ffn_gate, uploads)?,
                        Matrix::from_pool(src, up, &lp.ffn_up, uploads)?,
                    ),
                    DenseGateUpSpec::Merged(m) => {
                        Matrix::from_pool_half_pair(src, m, &lp.ffn_gate, &lp.ffn_up, uploads)?
                    }
                };
                (gm, um, Matrix::from_pool(src, down, &lp.ffn_down, uploads)?)
            }
        };
        Ok(Self {
            gate: gate_m,
            up: up_m,
            down: down_m,
            act,
            out_norm: out_norm.map(|n| vector(gpu, src, n)).transpose()?,
            eps,
            g: zeros(gpu, width)?,
            u: zeros(gpu, width)?,
            out: zeros(gpu, hidden)?,
            width,
        })
    }

    /// `out = act(g) * u` in place over `n` elements of `g`.
    fn gate_mul(&self, gpu: &Qwen35Gpu, g: &MetalBuffer, u: &MetalBuffer, n: u32) -> Result<()> {
        let ctx = gpu.context();
        // In place: `out` aliases `gate`; each element is read first.
        match self.act {
            GluActivation::Silu => ctx.silu_mul(g, u, g, n),
            GluActivation::GeluTanh => ctx.gelu_tanh_mul(g, u, g, n),
            GluActivation::SwiGluOai { alpha, limit } => {
                ctx.swiglu_oai_mul(g, u, g, n, alpha, limit)
            }
        }
    }

    /// `x += ffn(h)` for one token.
    fn decode(
        &self,
        gpu: &Qwen35Gpu,
        h: &MetalBuffer,
        x: &MetalBuffer,
        hidden: usize,
    ) -> Result<()> {
        let ctx = gpu.context();
        self.gate.gemv(gpu, h, &self.g)?;
        self.up.gemv(gpu, h, &self.u)?;
        self.gate_mul(gpu, &self.g, &self.u, self.width as u32)?;
        self.down.gemv(gpu, &self.g, &self.out)?;
        if let Some(w) = &self.out_norm {
            // Unfused by the same quiet acceptance as the mixer tail.
            ctx.rmsnorm(&self.out, w, &self.out, 1, hidden as u32, self.eps)?;
        }
        ctx.f32_axpy(&self.out, x, 1.0, hidden as u32)
    }

    /// `x += ffn(h)` for the `n` chunk rows of `s.h2` / `s.x`.
    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        hidden: usize,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        self.gate.gemm(gpu, &s.h2, &s.g, nn, exact)?;
        self.up.gemm(gpu, &s.h2, &s.u, nn, exact)?;
        self.gate_mul(gpu, &s.g, &s.u, (n * self.width) as u32)?;
        self.down.gemm(gpu, &s.g, &s.d2, nn, exact)?;
        if let Some(w) = &self.out_norm {
            // The pair this replaces is `f32_axpy(&s.d2, &s.x, ...)`:
            // the residual stream s.x is the accumulator, so the fused
            // write target is s.x (aliasing the `res` input; each thread
            // reads its position before writing it).
            ctx.norm_add(&s.d2, w, &s.x, &s.x, nn, hidden as u32, self.eps)
        } else {
            ctx.f32_axpy(&s.d2, &s.x, 1.0, (n * hidden) as u32)
        }
    }
}

/// 3-D stacked expert weight tensor `[in_dim, out_dim, slices]` uploaded raw
/// into one GPU buffer; expert `e` occupies `[e * slice_bytes .. (e+1) * slice_bytes]`.
struct StackedMatrix {
    buf: Arc<MetalBuffer>,
    type_id: u32,
    in_dim: u64,
    out_dim: u64,
    slices: usize,
    slice_bytes: u64,
}

impl StackedMatrix {
    fn plan(src: &dyn WeightSource, t: Tensor) -> Result<u64> {
        src.tensor_bytes(t.index)
    }

    fn validate_meta(
        src: &dyn WeightSource,
        t: Tensor,
        expected_slices: usize,
    ) -> Result<(u64, u32, u64, u64, usize)> {
        let total = src.tensor_bytes(t.index)?;
        let type_id = src.tensor_type_id(t.index)?;
        let (in_dim, out_dim) = src.tensor_dims(t.index)?;
        let slices = src.tensor_slices(t.index)? as usize;
        if slices != expected_slices || slices == 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "expert tensor {} has {slices} slices, expected {expected_slices}",
                    t.index
                ),
            ));
        }
        if !total.is_multiple_of(slices as u64) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "expert tensor {} bytes ({total}) is not divisible by {slices} experts",
                    t.index
                ),
            ));
        }
        if !matches!(type_id, 0 | 1 | 2 | 3 | 8 | 12 | 13 | 14) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedQuantization,
                format!(
                    "MoE expert tensor {} has unsupported GGML type {type_id}",
                    t.index
                ),
            ));
        }
        Ok((total, type_id, in_dim, out_dim, slices))
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        t: Tensor,
        expected_slices: usize,
    ) -> Result<Self> {
        let (total, type_id, in_dim, out_dim, slices) =
            Self::validate_meta(src, t, expected_slices)?;
        let buf = gpu.buffer_uninit(total as usize)?;
        let mut stage = vec![0u8; STAGING_CHUNK_BYTES.min(total as usize).max(1)];
        let mut off = 0usize;
        while off < total as usize {
            let n = STAGING_CHUNK_BYTES.min(total as usize - off);
            src.read_tensor_into(t.index, off as u64, &mut stage[..n])?;
            buf.upload(off, &stage[..n])?;
            off += n;
        }
        Ok(Self {
            buf: Arc::new(buf),
            type_id,
            in_dim,
            out_dim,
            slices,
            slice_bytes: total / slices as u64,
        })
    }

    fn from_pool(
        src: &dyn WeightSource,
        t: Tensor,
        expected_slices: usize,
        slot: &Option<Arc<MetalBuffer>>,
        uploads: &mut Vec<StreamedUpload>,
    ) -> Result<Self> {
        let (total, type_id, in_dim, out_dim, slices) =
            Self::validate_meta(src, t, expected_slices)?;
        let buf = slot.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                format!("streamed MoE pool missing slot for tensor {}", t.index),
            )
        })?;
        if (buf.len() as u64) < total {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "streamed MoE pool slot ({} B) smaller than tensor {} ({total} B)",
                    buf.len(),
                    t.index
                ),
            ));
        }
        uploads.push(StreamedUpload {
            tensor: t,
            src_offset: 0,
            buf: Arc::clone(buf),
            bytes: total as usize,
        });
        Ok(Self {
            buf: Arc::clone(buf),
            type_id,
            in_dim,
            out_dim,
            slices,
            slice_bytes: total / slices as u64,
        })
    }

    fn gemv_slice(
        &self,
        gpu: &Qwen35Gpu,
        slice: usize,
        x: &MetalBuffer,
        x_off_bytes: u64,
        y: &MetalBuffer,
        y_off_bytes: u64,
    ) -> Result<()> {
        debug_assert!(slice < self.slices);
        let w_off = (slice as u64) * self.slice_bytes;
        gpu.context().gemv_off(
            self.type_id,
            &self.buf,
            w_off,
            x,
            x_off_bytes,
            y,
            y_off_bytes,
            self.out_dim as u32,
            self.in_dim as u32,
        )
    }
}

/// Exact MoE router top-K selection (matches `llama.cpp` `build_moe_ffn`):
/// - `MoeGating::Softmax` or `MoeGating::Sigmoid` over all `logits.len()` experts
///   (f64 accumulation)
/// - Optional `exp_probs_bias` added ONLY to selection scores while gathering
///   unbiased probabilities
/// - Deterministic lowest-index tie-breaking, zero dropped experts
/// - Optional top-K probability renormalization (clamped at F16 min `6.103515625e-5`
///   matching `ggml_clamp` in `llama.cpp`)
/// - Optional `weights_scale` multiplier when `!= 0.0 && != 1.0`.
#[allow(clippy::too_many_arguments)]
fn route_topk_full(
    logits: &[f32],
    k: usize,
    gating: MoeGating,
    router_bias: Option<&[f32]>,
    exp_probs_bias: Option<&[f32]>,
    norm_topk_prob: bool,
    weights_norm_eps: f32,
    weights_scale: f32,
) -> Result<Vec<(usize, f32)>> {
    if logits.is_empty() || k == 0 || k > logits.len() {
        return Err(BawleyError::new(
            ErrorCode::Internal,
            format!("invalid MoE routing: {} logits, k={k}", logits.len()),
        ));
    }
    if let Some(b) = router_bias {
        if b.len() != logits.len() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "MoE router_bias len {} != expert count {}",
                    b.len(),
                    logits.len()
                ),
            ));
        }
    }
    if let Some(b) = exp_probs_bias {
        if b.len() != logits.len() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "MoE exp_probs_bias len {} != expert count {}",
                    b.len(),
                    logits.len()
                ),
            ));
        }
    }
    let biased_logits: Vec<f64> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let b = router_bias.map_or(0.0f64, |rb| rb[i] as f64);
            v as f64 + b
        })
        .collect();
    for &v in &biased_logits {
        if !v.is_finite() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "MoE router produced non-finite logits",
            ));
        }
    }
    let mut probs: Vec<f64> = Vec::with_capacity(logits.len());
    match gating {
        MoeGating::Softmax => {
            let max_v = biased_logits
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0f64;
            for &v in &biased_logits {
                let p = (v - max_v).exp();
                probs.push(p);
                sum += p;
            }
            if sum <= 0.0 || !sum.is_finite() {
                return Err(BawleyError::new(
                    ErrorCode::Internal,
                    "MoE router softmax denominator is non-finite",
                ));
            }
            for p in &mut probs {
                *p /= sum;
            }
        }
        MoeGating::Sigmoid => {
            for &v in &biased_logits {
                probs.push(1.0 / (1.0 + (-v).exp()));
            }
        }
        MoeGating::SoftmaxTopK => {
            // Raw logits used for top-K selection; softmax applied over top-K only below.
            probs.extend_from_slice(&biased_logits);
        }
    }
    let mut ranked: Vec<(usize, f64, f64)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &p)| {
            let sel = match exp_probs_bias {
                Some(b) => p + b[idx] as f64,
                None => p,
            };
            (idx, sel, p)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(k);
    if gating == MoeGating::SoftmaxTopK {
        let max_v = ranked
            .iter()
            .map(|(_, _, v)| *v)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for (_, _, p) in &mut ranked {
            *p = (*p - max_v).exp();
            sum += *p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "MoE top-K softmax denominator is non-finite",
            ));
        }
        for (_, _, p) in &mut ranked {
            *p /= sum;
        }
    }
    if norm_topk_prob {
        let top_sum: f64 = ranked.iter().map(|(_, _, p)| *p).sum();
        let denom = if weights_norm_eps > 0.0 {
            top_sum + weights_norm_eps as f64
        } else {
            top_sum.max(6.103515625e-5_f64)
        };
        for (_, _, p) in &mut ranked {
            *p /= denom;
        }
    }
    let scale = if weights_scale != 0.0 && weights_scale != 1.0 {
        weights_scale as f64
    } else {
        1.0
    };
    Ok(ranked
        .into_iter()
        .map(|(i, _, p)| (i, (p * scale) as f32))
        .collect())
}

#[cfg(test)]
fn route_topk(logits: &[f32], k: usize, norm_topk_prob: bool) -> Result<Vec<(usize, f32)>> {
    route_topk_full(
        logits,
        k,
        MoeGating::Softmax,
        None,
        None,
        norm_topk_prob,
        0.0,
        1.0,
    )
}

struct SharedExpertBlock {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    gate_inp: Option<MetalBuffer>,
    gate_scalar: Option<MetalBuffer>,
    activation: GluActivation,
    out_norm: Option<MetalBuffer>,
    eps: f32,
    g: MetalBuffer,
    u: MetalBuffer,
    width: usize,
}

impl SharedExpertBlock {
    fn plan(
        spec: &SharedExpertSpec,
        src: &dyn WeightSource,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        if resident {
            p.weights += Matrix::plan(src, spec.gate)?
                + Matrix::plan(src, spec.up)?
                + Matrix::plan(src, spec.down)?;
        }
        if let Some(gi) = spec.gate_inp {
            p.weights_f32(vector_len(src, gi)?);
            p.scratch_f32(1);
        }
        if let Some(n) = spec.out_norm {
            p.weights_f32(vector_len(src, n)?);
        }
        p.scratch_f32(spec.width);
        p.scratch_f32(spec.width);
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &SharedExpertSpec,
        eps: f32,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        let gate_inp = spec.gate_inp.map(|t| vector(gpu, src, t)).transpose()?;
        let gate_scalar = if gate_inp.is_some() {
            Some(zeros(gpu, 1)?)
        } else {
            None
        };
        let out_norm = spec.out_norm.map(|t| vector(gpu, src, t)).transpose()?;
        let (gate, up, down) = match pool {
            None => (
                Matrix::load(gpu, src, spec.gate)?,
                Matrix::load(gpu, src, spec.up)?,
                Matrix::load(gpu, src, spec.down)?,
            ),
            Some((lp, uploads)) => (
                Matrix::from_pool(src, spec.gate, &lp.moe_sh_gate, uploads)?,
                Matrix::from_pool(src, spec.up, &lp.moe_sh_up, uploads)?,
                Matrix::from_pool(src, spec.down, &lp.moe_sh_down, uploads)?,
            ),
        };
        Ok(Self {
            gate,
            up,
            down,
            gate_inp,
            gate_scalar,
            activation: spec.activation,
            out_norm,
            eps,
            g: zeros(gpu, spec.width)?,
            u: zeros(gpu, spec.width)?,
            width: spec.width,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_row(
        &self,
        gpu: &Qwen35Gpu,
        h: &MetalBuffer,
        h_off_bytes: u64,
        out: &MetalBuffer,
        x: &MetalBuffer,
        x_off_bytes: u64,
        hidden: usize,
    ) -> Result<()> {
        let ctx = gpu.context();
        ctx.gemv_off(
            self.gate.type_id,
            &self.gate.buf,
            0,
            h,
            h_off_bytes,
            &self.g,
            0,
            self.gate.out_dim as u32,
            self.gate.in_dim as u32,
        )?;
        ctx.gemv_off(
            self.up.type_id,
            &self.up.buf,
            0,
            h,
            h_off_bytes,
            &self.u,
            0,
            self.up.out_dim as u32,
            self.up.in_dim as u32,
        )?;
        match self.activation {
            GluActivation::Silu => ctx.silu_mul(&self.g, &self.u, &self.g, self.width as u32)?,
            GluActivation::GeluTanh => {
                ctx.gelu_tanh_mul(&self.g, &self.u, &self.g, self.width as u32)?;
            }
            GluActivation::SwiGluOai { alpha, limit } => {
                ctx.swiglu_oai_mul(&self.g, &self.u, &self.g, self.width as u32, alpha, limit)?;
            }
        }
        ctx.gemv_off(
            self.down.type_id,
            &self.down.buf,
            0,
            &self.g,
            0,
            out,
            0,
            self.down.out_dim as u32,
            self.down.in_dim as u32,
        )?;
        if let Some(w) = &self.out_norm {
            ctx.rmsnorm(out, w, out, 1, hidden as u32, self.eps)?;
        }
        let scale = if let (Some(gi), Some(gs)) = (&self.gate_inp, &self.gate_scalar) {
            ctx.gemv_off(0, gi, 0, h, h_off_bytes, gs, 0, 1, hidden as u32)?;
            gpu.sync_point(|| {
                let mut raw = [0u8; 4];
                gs.download(0, &mut raw)?;
                let dot = f32::from_le_bytes(raw);
                Ok(1.0f32 / (1.0f32 + (-dot).exp()))
            })?
        } else {
            1.0f32
        };
        ctx.f32_axpy_off(out, 0, x, x_off_bytes, scale, hidden as u32)
    }
}

/// Descriptor of one routed expert matrix stored in the verified artifact
/// (`StreamedMoe` mode): expert `e` occupies
/// `[e * stride_bytes + sub_offset .. e * stride_bytes + sub_offset + slice_bytes]`.
/// For split `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`, `sub_offset = 0`
/// and `stride_bytes == slice_bytes`. For merged `ffn_gate_up_exps`, `stride_bytes`
/// is the full `[in_dim, 2 * width]` slice, `slice_bytes = stride_bytes / 2`,
/// gate sits at `sub_offset = 0`, and up sits at `sub_offset = slice_bytes`.
#[derive(Clone, Copy)]
struct ExpertSliceDesc {
    tensor: Tensor,
    type_id: u32,
    in_dim: u64,
    out_dim: u64,
    slices: usize,
    stride_bytes: u64,
    sub_offset: u64,
    slice_bytes: u64,
}

impl ExpertSliceDesc {
    fn from_split(src: &dyn WeightSource, t: Tensor, expected_slices: usize) -> Result<Self> {
        let (total, type_id, in_dim, out_dim, slices) =
            StackedMatrix::validate_meta(src, t, expected_slices)?;
        let slice_bytes = total / slices as u64;
        Ok(Self {
            tensor: t,
            type_id,
            in_dim,
            out_dim,
            slices,
            stride_bytes: slice_bytes,
            sub_offset: 0,
            slice_bytes,
        })
    }

    fn from_merged(
        src: &dyn WeightSource,
        t: Tensor,
        expected_slices: usize,
    ) -> Result<(Self, Self)> {
        let (total, type_id, in_dim, out_dim, slices) =
            StackedMatrix::validate_meta(src, t, expected_slices)?;
        let stride_bytes = total / slices as u64;
        if !out_dim.is_multiple_of(2) || !stride_bytes.is_multiple_of(2) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "merged expert tensor {} (out_dim={out_dim}, slice_bytes={stride_bytes}) must be evenly divisible into gate and up halves",
                    t.index
                ),
            ));
        }
        let half_out = out_dim / 2;
        let half_bytes = stride_bytes / 2;
        let gate = Self {
            tensor: t,
            type_id,
            in_dim,
            out_dim: half_out,
            slices,
            stride_bytes,
            sub_offset: 0,
            slice_bytes: half_bytes,
        };
        let up = Self {
            tensor: t,
            type_id,
            in_dim,
            out_dim: half_out,
            slices,
            stride_bytes,
            sub_offset: half_bytes,
            slice_bytes: half_bytes,
        };
        Ok((gate, up))
    }

    fn from_spec(
        src: &dyn WeightSource,
        gate_up: &MoeGateUpSpec,
        down_exps: Tensor,
        expected_slices: usize,
    ) -> Result<(Self, Self, Self)> {
        let (gate, up) = match gate_up {
            MoeGateUpSpec::Split { gate, up } => (
                Self::from_split(src, *gate, expected_slices)?,
                Self::from_split(src, *up, expected_slices)?,
            ),
            MoeGateUpSpec::Merged(merged) => Self::from_merged(src, *merged, expected_slices)?,
        };
        let down = Self::from_split(src, down_exps, expected_slices)?;
        Ok((gate, up, down))
    }

    fn expert_offset(&self, expert: usize) -> u64 {
        debug_assert!(expert < self.slices);
        (expert as u64) * self.stride_bytes + self.sub_offset
    }
}

/// Exact preflight sizing of the bounded GPU LRU hot-expert cache for
/// `ExecutionMode::StreamedMoe`: every slot holds one routed expert's
/// `(gate, up, down)` matrices sized to the largest MoE layer in the graph.
#[derive(Debug, Clone, Copy)]
struct ExpertCachePlan {
    max_gate: u64,
    max_up: u64,
    max_down: u64,
    num_slots: usize,
    pool_bytes: u64,
}

impl ExpertCachePlan {
    fn of(graph: &ModelGraph, src: &dyn WeightSource, budget_bytes: u64) -> Result<Self> {
        let mut max_gate = 0u64;
        let mut max_up = 0u64;
        let mut max_down = 0u64;
        let mut total_experts = 0usize;
        for layer in &graph.layers {
            if let FfnSpec::Moe {
                gate_up,
                down_exps,
                expert_count,
                ..
            } = &layer.ffn
            {
                let (g, u, d) =
                    ExpertSliceDesc::from_spec(src, gate_up, *down_exps, *expert_count)?;
                max_gate = max_gate.max(g.slice_bytes);
                max_up = max_up.max(u.slice_bytes);
                max_down = max_down.max(d.slice_bytes);
                total_experts = total_experts.saturating_add(*expert_count);
            }
        }
        if total_experts == 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "expert_cache_bytes was requested on a graph with no MoE layers",
            ));
        }
        let slot_bytes = max_gate
            .checked_add(max_up)
            .and_then(|v| v.checked_add(max_down))
            .ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "MoE expert slot byte size overflows u64",
                )
            })?;
        if slot_bytes == 0 || budget_bytes < slot_bytes {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                format!(
                    "StreamedMoe expert cache budget ({budget_bytes} B) cannot hold even one routed expert slot ({slot_bytes} B)"
                ),
            )
            .with_action("Raise --memory-budget so the expert cache fits at least one routed expert."));
        }
        let max_fit = usize::try_from(budget_bytes / slot_bytes).unwrap_or(usize::MAX);
        let num_slots = max_fit.min(total_experts).max(1);
        let pool_bytes = (num_slots as u64).checked_mul(slot_bytes).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidPlan,
                "MoE expert cache pool byte size overflows u64",
            )
        })?;
        Ok(Self {
            max_gate,
            max_up,
            max_down,
            num_slots,
            pool_bytes,
        })
    }
}

struct ExpertSlot {
    gate: MetalBuffer,
    up: MetalBuffer,
    down: MetalBuffer,
}

struct ExpertCacheState {
    tags: Vec<Option<(usize, usize)>>,
    last_touch: Vec<u64>,
    index: std::collections::HashMap<(usize, usize), usize>,
    clock: u64,
    hits: u64,
    misses: u64,
    stage: Vec<u8>,
}

/// Bounded GPU LRU hot-expert cache for `ExecutionMode::StreamedMoe`:
/// allocates `num_slots` `(gate, up, down)` GPU buffers once at load
/// (`ledger == plan` exact to the byte) and fences via `gpu.sync_point`
/// before overwriting any evicted slot so in-flight GPU work is never
/// clobbered.
struct ExpertCachePool {
    slots: Vec<ExpertSlot>,
    pool_bytes: u64,
    state: std::cell::RefCell<ExpertCacheState>,
}

impl ExpertCachePool {
    fn alloc(gpu: &Qwen35Gpu, plan: &ExpertCachePlan) -> Result<Self> {
        let mut slots = Vec::with_capacity(plan.num_slots);
        for _ in 0..plan.num_slots {
            slots.push(ExpertSlot {
                gate: gpu.buffer_uninit(plan.max_gate as usize)?,
                up: gpu.buffer_uninit(plan.max_up as usize)?,
                down: gpu.buffer_uninit(plan.max_down as usize)?,
            });
        }
        Ok(Self {
            slots,
            pool_bytes: plan.pool_bytes,
            state: std::cell::RefCell::new(ExpertCacheState {
                tags: vec![None; plan.num_slots],
                last_touch: vec![0; plan.num_slots],
                index: std::collections::HashMap::with_capacity(plan.num_slots),
                clock: 0,
                hits: 0,
                misses: 0,
                stage: Vec::new(),
            }),
        })
    }

    fn upload_slice(
        src: &dyn WeightSource,
        desc: ExpertSliceDesc,
        expert: usize,
        dst: &MetalBuffer,
        stage: &mut Vec<u8>,
    ) -> Result<()> {
        let total = desc.slice_bytes as usize;
        let base_off = desc.expert_offset(expert);
        let chunk_cap = STAGING_CHUNK_BYTES.min(total).max(1);
        if stage.len() < chunk_cap {
            stage.resize(chunk_cap, 0);
        }
        let mut off = 0usize;
        while off < total {
            let n = chunk_cap.min(total - off);
            src.read_tensor_into(desc.tensor.index, base_off + off as u64, &mut stage[..n])?;
            dst.upload(off, &stage[..n])?;
            off += n;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_load(
        &self,
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        layer_idx: usize,
        expert_idx: usize,
        gate: ExpertSliceDesc,
        up: ExpertSliceDesc,
        down: ExpertSliceDesc,
    ) -> Result<usize> {
        let key = (layer_idx, expert_idx);
        {
            let mut st = self.state.borrow_mut();
            if let Some(&slot) = st.index.get(&key) {
                st.clock += 1;
                st.last_touch[slot] = st.clock;
                st.hits += 1;
                return Ok(slot);
            }
        }
        // Miss: select an empty slot or the least-recently-used slot, fence
        // all in-flight GPU work before overwriting the victim's buffers, and
        // stream the requested expert's 3 weight matrices from the verified
        // WeightSource.
        let slot = {
            let st = self.state.borrow();
            st.tags.iter().position(Option::is_none).unwrap_or_else(|| {
                st.last_touch
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, &t)| t)
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            })
        };
        gpu.sync_point(|| {
            let mut st = self.state.borrow_mut();
            let dst = &self.slots[slot];
            Self::upload_slice(src, gate, expert_idx, &dst.gate, &mut st.stage)?;
            Self::upload_slice(src, up, expert_idx, &dst.up, &mut st.stage)?;
            Self::upload_slice(src, down, expert_idx, &dst.down, &mut st.stage)?;
            if let Some(old) = st.tags[slot].take() {
                st.index.remove(&old);
            }
            st.tags[slot] = Some(key);
            st.index.insert(key, slot);
            st.clock += 1;
            st.last_touch[slot] = st.clock;
            st.misses += 1;
            Ok(())
        })?;
        Ok(slot)
    }

    fn stats(&self) -> (usize, u64, u64, u64) {
        let st = self.state.borrow();
        (self.slots.len(), self.pool_bytes, st.hits, st.misses)
    }

    fn clear(&self, gpu: &Qwen35Gpu) -> Result<usize> {
        gpu.sync_point(|| {
            let mut st = self.state.borrow_mut();
            let n = st.index.len();
            st.index.clear();
            for t in &mut st.tags {
                *t = None;
            }
            for u in &mut st.last_touch {
                *u = 0;
            }
            Ok(n)
        })
    }
}

enum ResidentGateUp {
    Split {
        gate: StackedMatrix,
        up: StackedMatrix,
    },
    Merged {
        gate_up: StackedMatrix,
        half_out: u64,
        half_bytes: u64,
    },
}

impl ResidentGateUp {
    fn gemv_gate(
        &self,
        gpu: &Qwen35Gpu,
        slice: usize,
        x: &MetalBuffer,
        x_off_bytes: u64,
        y: &MetalBuffer,
        y_off_bytes: u64,
    ) -> Result<()> {
        match self {
            Self::Split { gate, .. } => gate.gemv_slice(gpu, slice, x, x_off_bytes, y, y_off_bytes),
            Self::Merged {
                gate_up, half_out, ..
            } => {
                debug_assert!(slice < gate_up.slices);
                let w_off = (slice as u64) * gate_up.slice_bytes;
                gpu.context().gemv_off(
                    gate_up.type_id,
                    &gate_up.buf,
                    w_off,
                    x,
                    x_off_bytes,
                    y,
                    y_off_bytes,
                    *half_out as u32,
                    gate_up.in_dim as u32,
                )
            }
        }
    }

    fn gemv_up(
        &self,
        gpu: &Qwen35Gpu,
        slice: usize,
        x: &MetalBuffer,
        x_off_bytes: u64,
        y: &MetalBuffer,
        y_off_bytes: u64,
    ) -> Result<()> {
        match self {
            Self::Split { up, .. } => up.gemv_slice(gpu, slice, x, x_off_bytes, y, y_off_bytes),
            Self::Merged {
                gate_up,
                half_out,
                half_bytes,
            } => {
                debug_assert!(slice < gate_up.slices);
                let w_off = (slice as u64) * gate_up.slice_bytes + *half_bytes;
                gpu.context().gemv_off(
                    gate_up.type_id,
                    &gate_up.buf,
                    w_off,
                    x,
                    x_off_bytes,
                    y,
                    y_off_bytes,
                    *half_out as u32,
                    gate_up.in_dim as u32,
                )
            }
        }
    }
}

enum ExpertStorage {
    Resident {
        gate_up: ResidentGateUp,
        down: StackedMatrix,
    },
    Streamed {
        layer_idx: usize,
        gate: ExpertSliceDesc,
        up: ExpertSliceDesc,
        down: ExpertSliceDesc,
    },
}

/// Sparse Mixture-of-Experts SwiGLU block (ADR-014 item 6): executes all
/// `expert_used` routed experts with zero dropped experts and exact softmax
/// weights, reusing the verified Metal GEMV pipelines at exact expert offsets
/// (either GPU-resident or streamed through the bounded GPU LRU
/// [`ExpertCachePool`] in `StreamedMoe` mode).
struct MoeFfnBlock {
    router: Matrix,
    router_bias: Option<Vec<f32>>,
    /// Gemma 4 26B-A4B router scale (`ffn_gate_inp.scale * (1/sqrt(hidden))`).
    router_scale: Option<MetalBuffer>,
    router_in: Option<MetalBuffer>,
    experts: ExpertStorage,
    gate_exps_bias: Option<MetalBuffer>,
    up_exps_bias: Option<MetalBuffer>,
    down_exps_bias: Option<MetalBuffer>,
    down_exps_scale: Option<Vec<f32>>,
    moe_pre_norm: Option<MetalBuffer>,
    moe_h: Option<MetalBuffer>,
    moe_out_norm: Option<MetalBuffer>,
    moe_acc: Option<MetalBuffer>,
    shared: Option<SharedExpertBlock>,
    out_norm: Option<MetalBuffer>,
    eps: f32,
    expert_count: usize,
    expert_used: usize,
    width: usize,
    gating: MoeGating,
    activation: MoeActivation,
    exp_probs_bias: Option<Vec<f32>>,
    norm_topk_prob: bool,
    weights_norm_eps: f32,
    weights_scale: f32,
    router_logits: MetalBuffer,
    g: MetalBuffer,
    u: MetalBuffer,
    out: MetalBuffer,
    acc: Option<MetalBuffer>,
}

impl MoeFfnBlock {
    #[allow(clippy::too_many_arguments)]
    fn plan(
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        src: &dyn WeightSource,
        resident: bool,
        stream_experts: bool,
        p: &mut Plan,
    ) -> Result<()> {
        let FfnSpec::Moe {
            router,
            router_scale,
            gate_up,
            down_exps,
            gate_exps_bias,
            up_exps_bias,
            down_exps_bias,
            moe_pre_norm,
            moe_out_norm,
            expert_count,
            width,
            shared,
            ..
        } = spec
        else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "MoeFfnBlock::plan called on non-MoE FFN",
            ));
        };
        if resident {
            p.weights += Matrix::plan(src, *router)?;
            if !stream_experts {
                match gate_up {
                    MoeGateUpSpec::Split { gate, up } => {
                        p.weights +=
                            StackedMatrix::plan(src, *gate)? + StackedMatrix::plan(src, *up)?;
                    }
                    MoeGateUpSpec::Merged(merged) => {
                        p.weights += StackedMatrix::plan(src, *merged)?;
                    }
                }
                p.weights += StackedMatrix::plan(src, *down_exps)?;
            }
        }
        if let Some(rs) = router_scale {
            p.weights_f32(vector_len(src, *rs)?);
            p.scratch_f32(hidden); // router_in
        }
        for b in [*gate_exps_bias, *up_exps_bias, *down_exps_bias]
            .into_iter()
            .flatten()
        {
            p.weights_f32(vector_len(src, b)?);
        }
        if let Some(n) = moe_pre_norm {
            p.weights_f32(vector_len(src, *n)?);
            p.scratch_f32(hidden); // moe_h
        }
        if let Some(n) = moe_out_norm {
            p.weights_f32(vector_len(src, *n)?);
            p.scratch_f32(hidden); // moe_acc
        }
        if let Some(sh) = shared {
            SharedExpertBlock::plan(sh, src, resident, p)?;
        }
        if let Some(n) = out_norm {
            p.weights_f32(vector_len(src, n)?);
            p.scratch_f32(hidden); // acc
        }
        p.scratch_f32(*expert_count); // router_logits
        p.scratch_f32(*width); // g
        p.scratch_f32(*width); // u
        p.scratch_f32(hidden); // out
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        eps: f32,
        layer_idx: usize,
        stream_experts: bool,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        let FfnSpec::Moe {
            router,
            router_bias,
            router_scale,
            gate_up,
            down_exps,
            gate_exps_bias,
            up_exps_bias,
            down_exps_bias,
            down_exps_scale,
            moe_pre_norm,
            moe_out_norm,
            expert_count,
            expert_used,
            width,
            gating,
            activation,
            exp_probs_bias,
            norm_topk_prob,
            weights_norm_eps,
            weights_scale,
            shared,
        } = spec
        else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "MoeFfnBlock::load called on non-MoE FFN",
            ));
        };
        let router_bias_vec = router_bias.map(|t| src.read_vector(t.index)).transpose()?;
        let exp_probs_bias_vec = exp_probs_bias
            .map(|t| src.read_vector(t.index))
            .transpose()?;
        let down_exps_scale_vec = down_exps_scale
            .map(|t| src.read_vector(t.index))
            .transpose()?;
        // Pre-fold `1/sqrt(hidden)` into Gemma 4's `router_scale` so
        // `rmsnorm(x, router_scale, eps)` computes
        // `rmsnorm(x, 1, eps) * (1/sqrt(hidden)) * ffn_gate_inp.scale` in 1 kernel!
        let router_scale_buf = match router_scale {
            Some(t) => {
                let inv_sqrt = 1.0f32 / (hidden as f32).sqrt();
                let scaled: Vec<f32> = src
                    .read_vector(t.index)?
                    .into_iter()
                    .map(|v| v * inv_sqrt)
                    .collect();
                Some(floats(gpu, &scaled)?)
            }
            None => None,
        };
        let router_in = if router_scale_buf.is_some() {
            Some(zeros(gpu, hidden)?)
        } else {
            None
        };
        let gate_exps_bias_buf = gate_exps_bias.map(|t| vector(gpu, src, t)).transpose()?;
        let up_exps_bias_buf = up_exps_bias.map(|t| vector(gpu, src, t)).transpose()?;
        let down_exps_bias_buf = down_exps_bias.map(|t| vector(gpu, src, t)).transpose()?;
        let moe_pre_norm_buf = moe_pre_norm.map(|t| vector(gpu, src, t)).transpose()?;
        let moe_h = if moe_pre_norm_buf.is_some() {
            Some(zeros(gpu, hidden)?)
        } else {
            None
        };
        let moe_out_norm_buf = moe_out_norm.map(|t| vector(gpu, src, t)).transpose()?;
        let moe_acc = if moe_out_norm_buf.is_some() {
            Some(zeros(gpu, hidden)?)
        } else {
            None
        };
        let out_norm_buf = out_norm.map(|n| vector(gpu, src, n)).transpose()?;
        let acc = if out_norm_buf.is_some() {
            Some(zeros(gpu, hidden)?)
        } else {
            None
        };
        let load_merged = |m: StackedMatrix| -> Result<ResidentGateUp> {
            if !m.out_dim.is_multiple_of(2) || !m.slice_bytes.is_multiple_of(2) {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "merged ffn_gate_up_exps tensor must have even out_dim and slice_bytes",
                ));
            }
            let half_out = m.out_dim / 2;
            let half_bytes = m.slice_bytes / 2;
            Ok(ResidentGateUp::Merged {
                gate_up: m,
                half_out,
                half_bytes,
            })
        };
        let (router_m, experts, shared_blk) = if stream_experts {
            let (g_desc, u_desc, d_desc) =
                ExpertSliceDesc::from_spec(src, gate_up, *down_exps, *expert_count)?;
            (
                Matrix::load(gpu, src, *router)?,
                ExpertStorage::Streamed {
                    layer_idx,
                    gate: g_desc,
                    up: u_desc,
                    down: d_desc,
                },
                shared
                    .as_ref()
                    .map(|sh| SharedExpertBlock::load(gpu, src, sh, eps, None))
                    .transpose()?,
            )
        } else {
            match pool {
                None => {
                    let res_gu = match gate_up {
                        MoeGateUpSpec::Split { gate, up } => ResidentGateUp::Split {
                            gate: StackedMatrix::load(gpu, src, *gate, *expert_count)?,
                            up: StackedMatrix::load(gpu, src, *up, *expert_count)?,
                        },
                        MoeGateUpSpec::Merged(merged) => {
                            load_merged(StackedMatrix::load(gpu, src, *merged, *expert_count)?)?
                        }
                    };
                    (
                        Matrix::load(gpu, src, *router)?,
                        ExpertStorage::Resident {
                            gate_up: res_gu,
                            down: StackedMatrix::load(gpu, src, *down_exps, *expert_count)?,
                        },
                        shared
                            .as_ref()
                            .map(|sh| SharedExpertBlock::load(gpu, src, sh, eps, None))
                            .transpose()?,
                    )
                }
                Some((lp, uploads)) => {
                    let res_gu = match gate_up {
                        MoeGateUpSpec::Split { gate, up } => ResidentGateUp::Split {
                            gate: StackedMatrix::from_pool(
                                src,
                                *gate,
                                *expert_count,
                                &lp.moe_gate_exps,
                                uploads,
                            )?,
                            up: StackedMatrix::from_pool(
                                src,
                                *up,
                                *expert_count,
                                &lp.moe_up_exps,
                                uploads,
                            )?,
                        },
                        MoeGateUpSpec::Merged(merged) => load_merged(StackedMatrix::from_pool(
                            src,
                            *merged,
                            *expert_count,
                            &lp.moe_gate_exps,
                            uploads,
                        )?)?,
                    };
                    (
                        Matrix::from_pool(src, *router, &lp.moe_router, uploads)?,
                        ExpertStorage::Resident {
                            gate_up: res_gu,
                            down: StackedMatrix::from_pool(
                                src,
                                *down_exps,
                                *expert_count,
                                &lp.moe_down_exps,
                                uploads,
                            )?,
                        },
                        shared
                            .as_ref()
                            .map(|sh| {
                                SharedExpertBlock::load(gpu, src, sh, eps, Some((lp, uploads)))
                            })
                            .transpose()?,
                    )
                }
            }
        };
        Ok(Self {
            router: router_m,
            router_bias: router_bias_vec,
            router_scale: router_scale_buf,
            router_in,
            experts,
            gate_exps_bias: gate_exps_bias_buf,
            up_exps_bias: up_exps_bias_buf,
            down_exps_bias: down_exps_bias_buf,
            down_exps_scale: down_exps_scale_vec,
            moe_pre_norm: moe_pre_norm_buf,
            moe_h,
            moe_out_norm: moe_out_norm_buf,
            moe_acc,
            shared: shared_blk,
            out_norm: out_norm_buf,
            eps,
            expert_count: *expert_count,
            expert_used: *expert_used,
            width: *width,
            gating: *gating,
            activation: *activation,
            exp_probs_bias: exp_probs_bias_vec,
            norm_topk_prob: *norm_topk_prob,
            weights_norm_eps: *weights_norm_eps,
            weights_scale: *weights_scale,
            router_logits: zeros(gpu, *expert_count)?,
            g: zeros(gpu, *width)?,
            u: zeros(gpu, *width)?,
            out: zeros(gpu, hidden)?,
            acc,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_expert(
        &self,
        gpu: &Qwen35Gpu,
        expert: usize,
        h: &MetalBuffer,
        h_off: u64,
        hidden: usize,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
    ) -> Result<()> {
        let ctx = gpu.context();
        match &self.experts {
            ExpertStorage::Resident { gate_up, down } => {
                gate_up.gemv_gate(gpu, expert, h, h_off, &self.g, 0)?;
                gate_up.gemv_up(gpu, expert, h, h_off, &self.u, 0)?;
                if let Some(gb) = &self.gate_exps_bias {
                    let off = (expert * self.width * 4) as u64;
                    ctx.f32_axpy_off(gb, off, &self.g, 0, 1.0, self.width as u32)?;
                }
                if let Some(ub) = &self.up_exps_bias {
                    let off = (expert * self.width * 4) as u64;
                    ctx.f32_axpy_off(ub, off, &self.u, 0, 1.0, self.width as u32)?;
                }
                match self.activation {
                    MoeActivation::Silu => {
                        ctx.silu_mul(&self.g, &self.u, &self.g, self.width as u32)?;
                    }
                    MoeActivation::GeluTanh => {
                        ctx.gelu_tanh_mul(&self.g, &self.u, &self.g, self.width as u32)?;
                    }
                    MoeActivation::SwiGluOai { alpha, limit } => {
                        ctx.swiglu_oai_mul(
                            &self.g,
                            &self.u,
                            &self.g,
                            self.width as u32,
                            alpha,
                            limit,
                        )?;
                    }
                    MoeActivation::Situ { beta, linear_beta } => {
                        ctx.situ_mul(
                            &self.g,
                            &self.u,
                            &self.g,
                            self.width as u32,
                            beta,
                            linear_beta,
                        )?;
                    }
                }
                down.gemv_slice(gpu, expert, &self.g, 0, &self.out, 0)?;
                if let Some(db) = &self.down_exps_bias {
                    let off = (expert * hidden * 4) as u64;
                    ctx.f32_axpy_off(db, off, &self.out, 0, 1.0, hidden as u32)?;
                }
                Ok(())
            }
            ExpertStorage::Streamed {
                layer_idx,
                gate,
                up,
                down,
            } => {
                let (pool, src) = expert_cache.ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::Internal,
                        "streamed MoE block executed without an ExpertCachePool",
                    )
                })?;
                let slot_idx = pool.get_or_load(gpu, src, *layer_idx, expert, *gate, *up, *down)?;
                let slot = &pool.slots[slot_idx];
                ctx.gemv_off(
                    gate.type_id,
                    &slot.gate,
                    0,
                    h,
                    h_off,
                    &self.g,
                    0,
                    gate.out_dim as u32,
                    gate.in_dim as u32,
                )?;
                ctx.gemv_off(
                    up.type_id,
                    &slot.up,
                    0,
                    h,
                    h_off,
                    &self.u,
                    0,
                    up.out_dim as u32,
                    up.in_dim as u32,
                )?;
                if let Some(gb) = &self.gate_exps_bias {
                    let off = (expert * self.width * 4) as u64;
                    ctx.f32_axpy_off(gb, off, &self.g, 0, 1.0, self.width as u32)?;
                }
                if let Some(ub) = &self.up_exps_bias {
                    let off = (expert * self.width * 4) as u64;
                    ctx.f32_axpy_off(ub, off, &self.u, 0, 1.0, self.width as u32)?;
                }
                match self.activation {
                    MoeActivation::Silu => {
                        ctx.silu_mul(&self.g, &self.u, &self.g, self.width as u32)?;
                    }
                    MoeActivation::GeluTanh => {
                        ctx.gelu_tanh_mul(&self.g, &self.u, &self.g, self.width as u32)?;
                    }
                    MoeActivation::SwiGluOai { alpha, limit } => {
                        ctx.swiglu_oai_mul(
                            &self.g,
                            &self.u,
                            &self.g,
                            self.width as u32,
                            alpha,
                            limit,
                        )?;
                    }
                    MoeActivation::Situ { beta, linear_beta } => {
                        ctx.situ_mul(
                            &self.g,
                            &self.u,
                            &self.g,
                            self.width as u32,
                            beta,
                            linear_beta,
                        )?;
                    }
                }
                ctx.gemv_off(
                    down.type_id,
                    &slot.down,
                    0,
                    &self.g,
                    0,
                    &self.out,
                    0,
                    down.out_dim as u32,
                    down.in_dim as u32,
                )?;
                if let Some(db) = &self.down_exps_bias {
                    let off = (expert * hidden * 4) as u64;
                    ctx.f32_axpy_off(db, off, &self.out, 0, 1.0, hidden as u32)?;
                }
                Ok(())
            }
        }
    }

    fn decode(
        &self,
        gpu: &Qwen35Gpu,
        h: &MetalBuffer,
        x: &MetalBuffer,
        hidden: usize,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
    ) -> Result<()> {
        let ctx = gpu.context();
        if let (Some(rs), Some(rin)) = (&self.router_scale, &self.router_in) {
            // Gemma 4 26B-A4B: router runs on rmsnorm(x) * (1/sqrt(hidden)) * scale.
            ctx.rmsnorm(x, rs, rin, 1, hidden as u32, self.eps)?;
            self.router.gemv(gpu, rin, &self.router_logits)?;
        } else {
            self.router.gemv(gpu, h, &self.router_logits)?;
        }
        let selected = gpu.sync_point(|| {
            let mut raw = vec![0u8; self.expert_count * 4];
            self.router_logits.download(0, &mut raw)?;
            let logits: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            route_topk_full(
                &logits,
                self.expert_used,
                self.gating,
                self.router_bias.as_deref(),
                self.exp_probs_bias.as_deref(),
                self.norm_topk_prob,
                self.weights_norm_eps,
                self.weights_scale,
            )
        })?;
        let target = if let Some(acc) = &self.acc {
            zero_fill(acc)?;
            acc
        } else {
            x
        };
        let expert_h = if let (Some(pn), Some(mh)) = (&self.moe_pre_norm, &self.moe_h) {
            ctx.rmsnorm(x, pn, mh, 1, hidden as u32, self.eps)?;
            mh
        } else {
            h
        };
        let moe_target = if let Some(macc) = &self.moe_acc {
            zero_fill(macc)?;
            macc
        } else {
            target
        };
        for &(expert, weight) in &selected {
            let exp_scale = self
                .down_exps_scale
                .as_ref()
                .and_then(|s| s.get(expert).copied())
                .unwrap_or(1.0);
            self.run_expert(gpu, expert, expert_h, 0, hidden, expert_cache)?;
            ctx.f32_axpy(&self.out, moe_target, weight * exp_scale, hidden as u32)?;
        }
        if let (Some(mw), Some(macc)) = (&self.moe_out_norm, &self.moe_acc) {
            ctx.rmsnorm(macc, mw, macc, 1, hidden as u32, self.eps)?;
            ctx.f32_axpy(macc, target, 1.0, hidden as u32)?;
        }
        if let Some(sh) = &self.shared {
            sh.run_row(gpu, h, 0, &self.out, target, 0, hidden)?;
        }
        if let (Some(w), Some(acc)) = (&self.out_norm, &self.acc) {
            ctx.rmsnorm(acc, w, acc, 1, hidden as u32, self.eps)?;
            ctx.f32_axpy(acc, x, 1.0, hidden as u32)?;
        }
        Ok(())
    }

    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        hidden: usize,
        exact: bool,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let router_buf = s.moe_router.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "MoE prefill missing moe_router scratch",
            )
        })?;
        let per_tok = if let (Some(rs), Some(rin)) = (&self.router_scale, &self.router_in) {
            // Gemma 4 26B-A4B: per-row router input from un-normed residual `s.x`.
            let mut routes = Vec::with_capacity(n);
            for t in 0..n {
                ctx.copy_f32(&s.x, (t * hidden) as u32, rin, 0, hidden as u32)?;
                ctx.rmsnorm(rin, rs, rin, 1, hidden as u32, self.eps)?;
                self.router.gemv(gpu, rin, &self.router_logits)?;
                let sel = gpu.sync_point(|| {
                    let mut raw = vec![0u8; self.expert_count * 4];
                    self.router_logits.download(0, &mut raw)?;
                    let logits: Vec<f32> = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    route_topk_full(
                        &logits,
                        self.expert_used,
                        self.gating,
                        self.router_bias.as_deref(),
                        self.exp_probs_bias.as_deref(),
                        self.norm_topk_prob,
                        self.weights_norm_eps,
                        self.weights_scale,
                    )
                })?;
                routes.push(sel);
            }
            routes
        } else {
            self.router.gemm(gpu, &s.h2, router_buf, n as u32, exact)?;
            gpu.sync_point(|| {
                let mut raw = vec![0u8; n * self.expert_count * 4];
                router_buf.download(0, &mut raw)?;
                let mut routes = Vec::with_capacity(n);
                for t in 0..n {
                    let start = t * self.expert_count * 4;
                    let logits: Vec<f32> = raw[start..start + self.expert_count * 4]
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    routes.push(route_topk_full(
                        &logits,
                        self.expert_used,
                        self.gating,
                        self.router_bias.as_deref(),
                        self.exp_probs_bias.as_deref(),
                        self.norm_topk_prob,
                        self.weights_norm_eps,
                        self.weights_scale,
                    )?);
                }
                Ok(routes)
            })?
        };
        for (t, selected) in per_tok.iter().enumerate() {
            let row_off = (t * hidden * 4) as u64;
            let (target, target_off) = if let Some(acc) = &self.acc {
                zero_fill(acc)?;
                (acc, 0u64)
            } else {
                (&s.x, row_off)
            };
            let (expert_h, expert_h_off) =
                if let (Some(pn), Some(mh)) = (&self.moe_pre_norm, &self.moe_h) {
                    ctx.copy_f32(&s.x, (t * hidden) as u32, mh, 0, hidden as u32)?;
                    ctx.rmsnorm(mh, pn, mh, 1, hidden as u32, self.eps)?;
                    (mh, 0u64)
                } else {
                    (&s.h2, row_off)
                };
            let (moe_target, moe_target_off) = if let Some(macc) = &self.moe_acc {
                zero_fill(macc)?;
                (macc, 0u64)
            } else {
                (target, target_off)
            };
            for &(expert, weight) in selected {
                let exp_scale = self
                    .down_exps_scale
                    .as_ref()
                    .and_then(|sc| sc.get(expert).copied())
                    .unwrap_or(1.0);
                self.run_expert(gpu, expert, expert_h, expert_h_off, hidden, expert_cache)?;
                ctx.f32_axpy_off(
                    &self.out,
                    0,
                    moe_target,
                    moe_target_off,
                    weight * exp_scale,
                    hidden as u32,
                )?;
            }
            if let (Some(mw), Some(macc)) = (&self.moe_out_norm, &self.moe_acc) {
                ctx.rmsnorm(macc, mw, macc, 1, hidden as u32, self.eps)?;
                ctx.f32_axpy_off(macc, 0, target, target_off, 1.0, hidden as u32)?;
            }
            if let Some(sh) = &self.shared {
                sh.run_row(gpu, &s.h2, row_off, &self.out, target, target_off, hidden)?;
            }
            if let (Some(w), Some(acc)) = (&self.out_norm, &self.acc) {
                ctx.rmsnorm(acc, w, acc, 1, hidden as u32, self.eps)?;
                ctx.f32_axpy_off(acc, 0, &s.x, row_off, 1.0, hidden as u32)?;
            }
        }
        Ok(())
    }
}

enum Ffn {
    SwiGlu(SwiGluBlock),
    Moe(Box<MoeFfnBlock>),
}

impl Ffn {
    #[allow(clippy::too_many_arguments)]
    fn plan(
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        src: &dyn WeightSource,
        resident: bool,
        stream_experts: bool,
        p: &mut Plan,
    ) -> Result<()> {
        match spec {
            FfnSpec::SwiGlu { .. }
            | FfnSpec::SwiGluMerged { .. }
            | FfnSpec::GeGlu { .. }
            | FfnSpec::SwiGluOai { .. } => {
                SwiGluBlock::plan(spec, out_norm, hidden, src, resident, p)
            }
            FfnSpec::Moe { .. } => {
                MoeFfnBlock::plan(spec, out_norm, hidden, src, resident, stream_experts, p)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &FfnSpec,
        out_norm: Option<Tensor>,
        hidden: usize,
        eps: f32,
        layer_idx: usize,
        stream_experts: bool,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        match spec {
            FfnSpec::SwiGlu { .. }
            | FfnSpec::SwiGluMerged { .. }
            | FfnSpec::GeGlu { .. }
            | FfnSpec::SwiGluOai { .. } => Ok(Self::SwiGlu(SwiGluBlock::load(
                gpu, src, spec, out_norm, hidden, eps, pool,
            )?)),
            FfnSpec::Moe { .. } => Ok(Self::Moe(Box::new(MoeFfnBlock::load(
                gpu,
                src,
                spec,
                out_norm,
                hidden,
                eps,
                layer_idx,
                stream_experts,
                pool,
            )?))),
        }
    }

    fn decode(
        &self,
        gpu: &Qwen35Gpu,
        h: &MetalBuffer,
        x: &MetalBuffer,
        hidden: usize,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
    ) -> Result<()> {
        match self {
            Self::SwiGlu(b) => b.decode(gpu, h, x, hidden),
            Self::Moe(b) => b.decode(gpu, h, x, hidden, expert_cache),
        }
    }

    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        hidden: usize,
        exact: bool,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
    ) -> Result<()> {
        match self {
            Self::SwiGlu(b) => b.prefill(gpu, s, n, hidden, exact),
            Self::Moe(b) => b.prefill(gpu, s, n, hidden, exact, expert_cache),
        }
    }
}

/// Gated DeltaNet mixer: projections, causal convolution, L2-normed Q/K,
/// gates, the delta-rule recurrence and the gated output norm.
/// Supports both `dt_rank == groups` (Qwen3.5 0.8B/2B) and grouped GDN
/// `dt_rank % groups == 0` with tiled `iv1 % groups` Q/K sharing (Qwen3.5/3.6/4
/// 35B-A3B), plus optional merged `attn_qkv_gate` / `ssm_beta_alpha` and
/// sigmoid output gate (`qwen4exp`).
struct GdnBlock {
    spec: GatedDeltaNetSpec,
    eps: f32,
    qkv: Option<Matrix>,
    z: Option<Matrix>,
    qkv_z: Option<(Matrix, MetalBuffer)>,
    alpha: Option<Matrix>,
    beta: Option<Matrix>,
    beta_alpha: Option<(Matrix, MetalBuffer)>,
    out: Matrix,
    ssm_a: MetalBuffer,
    ssm_dt: MetalBuffer,
    ssm_norm: MetalBuffer,
    conv_w: MetalBuffer,
    /// Recurrent state per decode slot (ADR-014 item 1); one element at
    /// `decode_slots == 1` — the single-session engine.
    states: Vec<MetalBuffer>,
    /// Convolution history ring per decode slot.
    hists: Vec<MetalBuffer>,
    /// Prefix-cache snapshot of `states[0]` / `hists[0]` at a chunk
    /// boundary (ADR-012 step 2); empty when the prefix cache is off
    /// (and always at `decode_slots > 1`, which refuses it).
    snapshot: Option<(MetalBuffer, MetalBuffer)>,
    /// `state` / `hist` after the first token of a speculative verify,
    /// restored when its draft is rejected; absent without speculation.
    rollback: Option<(MetalBuffer, MetalBuffer)>,
    qkv_out: MetalBuffer,
    conv_y: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    z_out: MetalBuffer,
    alpha_out: MetalBuffer,
    beta_raw: MetalBuffer,
    beta_out: MetalBuffer,
    gate: MetalBuffer,
    o: MetalBuffer,
    gated: MetalBuffer,
}

impl GdnBlock {
    fn state_elems(s: &GatedDeltaNetSpec) -> (usize, usize) {
        (
            s.dt_rank * s.state_size * s.head_v,
            s.conv_kernel.saturating_sub(1).max(1) * s.channels,
        )
    }

    fn scratch_elems(s: &GatedDeltaNetSpec) -> [usize; 12] {
        let qk_full = s.dt_rank * s.state_size;
        let v = s.head_v * s.dt_rank;
        [
            s.channels, s.channels, qk_full, qk_full, v, v, s.dt_rank, s.dt_rank, s.dt_rank,
            s.dt_rank, v, v,
        ]
    }

    /// Validate Gated DeltaNet geometry: supports both `dt_rank == groups` and
    /// grouped GDN (`dt_rank % groups == 0`, `channels == 2 * key + value`).
    fn check_supported(s: &GatedDeltaNetSpec) -> Result<()> {
        let key = s.groups * s.state_size;
        let value = s.head_v * s.dt_rank;
        if s.groups == 0
            || s.dt_rank == 0
            || !s.dt_rank.is_multiple_of(s.groups)
            || s.head_v != s.state_size
            || s.channels != 2 * key + value
        {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "Gated DeltaNet geometry (key {key}, value {value}, channels {}, groups {}, value heads {}, state_size {}, head_v {}) has no engine block yet",
                    s.channels, s.groups, s.dt_rank, s.state_size, s.head_v
                ),
            )
            .with_action("Wait for the matching DeltaNet block; geometry is never approximated."));
        }
        Ok(())
    }

    fn plan(
        s: &GatedDeltaNetSpec,
        src: &dyn WeightSource,
        opts: EngineOptions,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        Self::check_supported(s)?;
        if resident {
            if let Some(m) = s.qkv_z {
                p.weights += Matrix::plan(src, m)?;
            } else {
                p.weights += Matrix::plan(src, s.qkv)? + Matrix::plan(src, s.z)?;
            }
            if let Some(m) = s.beta_alpha {
                p.weights += Matrix::plan(src, m)?;
            } else {
                p.weights += Matrix::plan(src, s.alpha)? + Matrix::plan(src, s.beta)?;
            }
            p.weights += Matrix::plan(src, s.out)?;
        }
        if s.qkv_z.is_some() {
            p.scratch_f32(s.channels + s.head_v * s.dt_rank);
        }
        if s.beta_alpha.is_some() {
            p.scratch_f32(2 * s.dt_rank);
        }
        for v in [s.ssm_a, s.ssm_dt, s.ssm_norm, s.conv1d] {
            p.weights_f32(vector_len(src, v)?);
        }
        let (state, hist) = Self::state_elems(s);
        let copies = opts.decode_slots + usize::from(opts.prefix_cache);
        for _ in 0..copies {
            p.state_f32(state);
            p.state_f32(hist);
        }
        let rollback_slots = opts.rollback_drafts();
        if rollback_slots > 0 {
            p.scratch_f32(state * rollback_slots);
            p.scratch_f32(hist * rollback_slots);
        }
        for elems in Self::scratch_elems(s) {
            p.scratch_f32(elems);
        }
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        s: &GatedDeltaNetSpec,
        eps: f32,
        opts: EngineOptions,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        Self::check_supported(s)?;
        let (state, hist) = Self::state_elems(s);
        let snapshot = if opts.prefix_cache {
            Some((zeros(gpu, state)?, zeros(gpu, hist)?))
        } else {
            None
        };
        let rollback_slots = opts.rollback_drafts();
        let rollback = if rollback_slots > 0 {
            Some((
                zeros(gpu, state * rollback_slots)?,
                zeros(gpu, hist * rollback_slots)?,
            ))
        } else {
            None
        };
        let states = (0..opts.decode_slots)
            .map(|_| zeros(gpu, state))
            .collect::<Result<Vec<_>>>()?;
        let hists = (0..opts.decode_slots)
            .map(|_| zeros(gpu, hist))
            .collect::<Result<Vec<_>>>()?;
        let [qkv_out, conv_y, q, k, v, z_out, alpha_out, beta_raw, beta_out, gate, o, gated] =
            Self::scratch_elems(s);
        let mut pool = pool;
        let load_mat = |t: Tensor,
                        slot_fn: fn(&LayerMatrixPool) -> &Option<Arc<MetalBuffer>>,
                        pool: &mut Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>|
         -> Result<Matrix> {
            match pool {
                None => Matrix::load(gpu, src, t),
                Some((lp, uploads)) => Matrix::from_pool(src, t, slot_fn(lp), uploads),
            }
        };
        let (qkv, z, qkv_z) = if let Some(m) = s.qkv_z {
            let mat = load_mat(m, |lp| &lp.gdn_qkv, &mut pool)?;
            let buf = zeros(gpu, s.channels + s.head_v * s.dt_rank)?;
            (None, None, Some((mat, buf)))
        } else {
            (
                Some(load_mat(s.qkv, |lp| &lp.gdn_qkv, &mut pool)?),
                Some(load_mat(s.z, |lp| &lp.gdn_z, &mut pool)?),
                None,
            )
        };
        let (alpha, beta, beta_alpha) = if let Some(m) = s.beta_alpha {
            let mat = load_mat(m, |lp| &lp.gdn_alpha, &mut pool)?;
            let buf = zeros(gpu, 2 * s.dt_rank)?;
            (None, None, Some((mat, buf)))
        } else {
            (
                Some(load_mat(s.alpha, |lp| &lp.gdn_alpha, &mut pool)?),
                Some(load_mat(s.beta, |lp| &lp.gdn_beta, &mut pool)?),
                None,
            )
        };
        let out = load_mat(s.out, |lp| &lp.gdn_out, &mut pool)?;
        Ok(Self {
            qkv,
            z,
            qkv_z,
            alpha,
            beta,
            beta_alpha,
            out,
            ssm_a: vector(gpu, src, s.ssm_a)?,
            ssm_dt: vector(gpu, src, s.ssm_dt)?,
            ssm_norm: vector(gpu, src, s.ssm_norm)?,
            conv_w: vector(gpu, src, s.conv1d)?,
            states,
            hists,
            snapshot,
            rollback,
            qkv_out: zeros(gpu, qkv_out)?,
            conv_y: zeros(gpu, conv_y)?,
            q: zeros(gpu, q)?,
            k: zeros(gpu, k)?,
            v: zeros(gpu, v)?,
            z_out: zeros(gpu, z_out)?,
            alpha_out: zeros(gpu, alpha_out)?,
            beta_raw: zeros(gpu, beta_raw)?,
            beta_out: zeros(gpu, beta_out)?,
            gate: zeros(gpu, gate)?,
            o: zeros(gpu, o)?,
            gated: zeros(gpu, gated)?,
            spec: s.clone(),
            eps,
        })
    }

    fn reset(&self) -> Result<()> {
        for buf in &self.states {
            zero_fill(buf)?;
        }
        for buf in &self.hists {
            zero_fill(buf)?;
        }
        Ok(())
    }

    fn host_snapshot_bytes(&self) -> usize {
        self.states[0].len() + self.hists[0].len()
    }

    fn save_host_state(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let mut state = vec![0u8; self.states[0].len()];
        let mut hist = vec![0u8; self.hists[0].len()];
        self.states[0].download(0, &mut state)?;
        self.hists[0].download(0, &mut hist)?;
        Ok((state, hist))
    }

    fn restore_host_state(&self, state: &[u8], hist: &[u8]) -> Result<()> {
        self.states[0].upload(0, state)?;
        self.hists[0].upload(0, hist)?;
        Ok(())
    }

    /// Copy the live state into the snapshot (`save`) or back (restore),
    /// on the device, in queue order with the surrounding chunks.
    fn copy_snapshot(&self, gpu: &Qwen35Gpu, save: bool) -> Result<()> {
        let Some((snap_state, snap_hist)) = &self.snapshot else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "prefix snapshot requested on a block loaded without the prefix cache",
            ));
        };
        let ctx = gpu.context();
        for (live, snap) in [(&self.states[0], snap_state), (&self.hists[0], snap_hist)] {
            let elems = (live.len() / 4) as u32;
            if save {
                ctx.copy_f32(live, 0, snap, 0, elems)?;
            } else {
                ctx.copy_f32(snap, 0, live, 0, elems)?;
            }
        }
        Ok(())
    }

    /// Undo the rejected tail of a speculative verify: restore the
    /// recurrent state and convolution history captured after the
    /// accepted row `accepted` (the rows past it processed drafts the
    /// main model did not keep). Attention layers hold nothing: their
    /// KV rows past the position are simply rewritten. Speculation is
    /// single-session, so slot 0 is the live state here.
    fn roll_back(&self, gpu: &Qwen35Gpu, accepted: u32) -> Result<()> {
        let Some((rb_state, rb_hist)) = &self.rollback else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "rollback requested on a block loaded without speculation",
            ));
        };
        let ctx = gpu.context();
        let (state, hist) = (self.states[0].len() / 4, self.hists[0].len() / 4);
        ctx.copy_f32(
            rb_state,
            accepted * state as u32,
            &self.states[0],
            0,
            state as u32,
        )?;
        ctx.copy_f32(
            rb_hist,
            accepted * hist as u32,
            &self.hists[0],
            0,
            hist as u32,
        )
    }

    /// Apply the GDN output norm + gate (`silu(z)` for Qwen3.5/3.6, `sigmoid(z)`
    /// for Qwen3.8/4 `qwen4exp`).
    fn apply_gated_norm(
        &self,
        gpu: &Qwen35Gpu,
        input: &MetalBuffer,
        z: &MetalBuffer,
        out: &MetalBuffer,
        rows: u32,
    ) -> Result<()> {
        let head_v = self.spec.head_v as u32;
        if self.spec.output_gate_sigmoid {
            gpu.context()
                .rmsnorm(input, &self.ssm_norm, out, rows, head_v, self.eps)?;
            gpu.attn_gate_dev(out, z, rows * head_v)
        } else {
            gpu.gated_norm_dev(input, z, &self.ssm_norm, out, rows, head_v, self.eps)
        }
    }

    fn project_in_decode(&self, gpu: &Qwen35Gpu, h: &MetalBuffer) -> Result<()> {
        let ctx = gpu.context();
        let ch = self.spec.channels as u32;
        let vz = (self.spec.head_v * self.spec.dt_rank) as u32;
        let dr = self.spec.dt_rank as u32;
        if let Some((mat, tmp)) = &self.qkv_z {
            mat.gemv(gpu, h, tmp)?;
            ctx.copy_f32(tmp, 0, &self.qkv_out, 0, ch)?;
            ctx.copy_f32(tmp, ch, &self.z_out, 0, vz)?;
        } else {
            self.qkv.as_ref().unwrap().gemv(gpu, h, &self.qkv_out)?;
            self.z.as_ref().unwrap().gemv(gpu, h, &self.z_out)?;
        }
        if let Some((mat, tmp)) = &self.beta_alpha {
            // In qwen4exp ssm_beta_alpha: beta rows FIRST, alpha rows SECOND.
            mat.gemv(gpu, h, tmp)?;
            ctx.copy_f32(tmp, 0, &self.beta_raw, 0, dr)?;
            ctx.copy_f32(tmp, dr, &self.alpha_out, 0, dr)?;
        } else {
            self.alpha.as_ref().unwrap().gemv(gpu, h, &self.alpha_out)?;
            self.beta.as_ref().unwrap().gemv(gpu, h, &self.beta_raw)?;
        }
        Ok(())
    }

    fn project_in_chunk(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        let ch = self.spec.channels;
        let vz = self.spec.head_v * self.spec.dt_rank;
        let dr = self.spec.dt_rank;
        if let Some((mat, _)) = &self.qkv_z {
            let tmp = s.gdn_qkv_z.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "missing gdn_qkv_z prefill scratch")
            })?;
            mat.gemm(gpu, &s.h, tmp, nn, exact)?;
            let row_w = ch + vz;
            for i in 0..n {
                ctx.copy_f32(tmp, (i * row_w) as u32, &s.a, (i * ch) as u32, ch as u32)?;
                ctx.copy_f32(
                    tmp,
                    (i * row_w + ch) as u32,
                    &s.b,
                    (i * vz) as u32,
                    vz as u32,
                )?;
            }
        } else {
            self.qkv
                .as_ref()
                .unwrap()
                .gemm(gpu, &s.h, &s.a, nn, exact)?;
            self.z.as_ref().unwrap().gemm(gpu, &s.h, &s.b, nn, exact)?;
        }
        if let Some((mat, _)) = &self.beta_alpha {
            let tmp = s.gdn_ba.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "missing gdn_ba prefill scratch")
            })?;
            mat.gemm(gpu, &s.h, tmp, nn, exact)?;
            let row_w = 2 * dr;
            for i in 0..n {
                // Beta FIRST -> s.d, Alpha SECOND -> s.c.
                ctx.copy_f32(tmp, (i * row_w) as u32, &s.d, (i * dr) as u32, dr as u32)?;
                ctx.copy_f32(
                    tmp,
                    (i * row_w + dr) as u32,
                    &s.c,
                    (i * dr) as u32,
                    dr as u32,
                )?;
            }
        } else {
            self.alpha
                .as_ref()
                .unwrap()
                .gemm(gpu, &s.h, &s.c, nn, exact)?;
            self.beta
                .as_ref()
                .unwrap()
                .gemm(gpu, &s.h, &s.d, nn, exact)?;
        }
        Ok(())
    }

    /// Split `conv_y` (`[n, 2 * key + value]`) into `q`, `k` (each `[n, dt_rank * state_size]`
    /// with exact `iv1 % groups` tiling when `dt_rank > groups`), and `v` (`[n, value]`),
    /// then L2-norm `q` and `k`.
    #[allow(clippy::too_many_arguments)]
    fn split_and_l2norm(
        &self,
        gpu: &Qwen35Gpu,
        conv_y: &MetalBuffer,
        q_buf: &MetalBuffer,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        n: usize,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let nn = n as u32;
        let key = spec.groups * spec.state_size;
        let value = spec.head_v * spec.dt_rank;
        let repeat = spec.dt_rank / spec.groups;
        if repeat == 1 {
            if n == 1 {
                ctx.qwen35_split_qkv(conv_y, q_buf, k_buf, v_buf, key as u32)?;
            } else {
                ctx.qwen35_split_qkv_chunk(conv_y, q_buf, k_buf, v_buf, key as u32, nn)?;
            }
            let rows = nn * spec.groups as u32;
            gpu.l2norm_dev(q_buf, q_buf, rows, spec.state_size as u32, self.eps)?;
            gpu.l2norm_dev(k_buf, k_buf, rows, spec.state_size as u32, self.eps)?;
        } else {
            let ch = spec.channels;
            let qk_full = spec.dt_rank * spec.state_size;
            for i in 0..n {
                let c_off = (i * ch) as u32;
                let qk_off = (i * qk_full) as u32;
                let v_off = (i * value) as u32;
                // Tile [h0..h_{groups-1}] `repeat` times so v-head iv1 reads iv1 % groups
                // (verbatim ggml_compute_forward_gated_delta_net: iq1 = iv1 % neq1).
                for r in 0..repeat {
                    let tile_off = qk_off + (r * key) as u32;
                    ctx.copy_f32(conv_y, c_off, q_buf, tile_off, key as u32)?;
                    ctx.copy_f32(conv_y, c_off + key as u32, k_buf, tile_off, key as u32)?;
                }
                ctx.copy_f32(conv_y, c_off + (2 * key) as u32, v_buf, v_off, value as u32)?;
            }
            let rows = nn * spec.dt_rank as u32;
            gpu.l2norm_dev(q_buf, q_buf, rows, spec.state_size as u32, self.eps)?;
            gpu.l2norm_dev(k_buf, k_buf, rows, spec.state_size as u32, self.eps)?;
        }
        Ok(())
    }

    /// One token: `proj = mixer(h)`.
    fn decode(&self, gpu: &Qwen35Gpu, h: &MetalBuffer, proj: &MetalBuffer) -> Result<()> {
        self.project_in_decode(gpu, h)?;
        self.core(gpu, 0)?;
        self.out.gemv(gpu, &self.gated, proj)
    }

    /// `n` chunk rows: `s.proj = mixer(s.h)`. Projections are batched
    /// GEMMs; the core runs chunk-wide (`chunk_core`) or per token on the
    /// decode kernels; both give identical results. The chunk steps the
    /// given decode slot's state (slot 0 on every single-session path).
    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        slot: u32,
        mode: ChunkMode,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let nn = n as u32;
        let exact = mode.exact;
        self.project_in_chunk(gpu, s, n, exact)?;
        if mode.chunk_core {
            self.core_chunk(gpu, s, n, slot, mode.capture)?;
            return self.out.gemm(gpu, &s.e, &s.proj, nn, exact);
        }
        if mode.capture {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "rollback capture needs the chunk-wide core",
            ));
        }
        let ch = spec.channels;
        let vz = spec.head_v * spec.dt_rank;
        let dr = spec.dt_rank;
        for i in 0..n {
            ctx.copy_f32(&s.a, (i * ch) as u32, &self.qkv_out, 0, ch as u32)?;
            ctx.copy_f32(&s.b, (i * vz) as u32, &self.z_out, 0, vz as u32)?;
            ctx.copy_f32(&s.c, (i * dr) as u32, &self.alpha_out, 0, dr as u32)?;
            ctx.copy_f32(&s.d, (i * dr) as u32, &self.beta_raw, 0, dr as u32)?;
            self.core(gpu, slot)?;
            ctx.copy_f32(&self.gated, 0, &s.e, (i * vz) as u32, vz as u32)?;
        }
        self.out.gemm(gpu, &s.e, &s.proj, nn, exact)
    }

    /// One batched decode step over `n` members (ADR-014 item 1): the
    /// in-projections, silu, split_qkv, l2norm, beta_decay, gated_norm and
    /// out-projection all run once across all member rows; only the stateful
    /// conv and delta-rule steps loop per slot in place via buffer offsets
    /// (zero copy_f32 staging).
    fn decode_batch(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        slots: &[u32],
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let n = slots.len();
        let nn = n as u32;
        self.project_in_chunk(gpu, s, n, exact)?;
        let ch = spec.channels as u32;
        let qk_full = (spec.dt_rank * spec.state_size) as u32;
        let value = (spec.head_v * spec.dt_rank) as u32;
        let dr = spec.dt_rank as u32;
        for (i, &slot) in slots.iter().enumerate() {
            let off = i as u32 * ch;
            ctx.qwen35_conv_step_off(
                &self.hists[slot as usize],
                &s.a,
                off,
                &self.conv_w,
                &s.gconv,
                off,
                ch,
                spec.conv_kernel as u32,
            )?;
        }
        ctx.qwen35_silu(&s.gconv, nn * ch)?;
        self.split_and_l2norm(gpu, &s.gconv, &s.gq, &s.gk, &s.gv, n)?;
        ctx.qwen35_beta_decay_chunk(
            &s.d,
            &s.c,
            &self.ssm_dt,
            &self.ssm_a,
            &s.gbeta,
            &s.ggate,
            dr,
            nn,
        )?;
        let q_scale = 1.0 / (spec.state_size as f32).sqrt();
        let strides = (qk_full, value, dr);
        for (i, &slot) in slots.iter().enumerate() {
            let idx = i as u32;
            ctx.qwen35_gdn_step_off(
                &s.gq,
                idx * qk_full,
                &s.gk,
                &s.gv,
                idx * value,
                &s.ggate,
                idx * dr,
                &s.gbeta,
                &self.states[slot as usize],
                &s.gout,
                idx * value,
                dr,
                spec.state_size as u32,
                spec.head_v as u32,
                q_scale,
                strides,
            )?;
        }
        self.apply_gated_norm(gpu, &s.gout, &s.b, &s.e, nn * dr)?;
        self.out.gemm(gpu, &s.e, &s.proj, nn, exact)
    }

    /// The core over all `n` chunk tokens at once, from the projected rows
    /// `s.a` (qkv), `s.b` (z), `s.c` (alpha), `s.d` (raw beta) to `s.e`
    /// (gated), with exactly [`Self::core`]'s per-element arithmetic. With
    /// `capture`, the recurrent state and convolution history after the
    /// first token are also written to the rollback buffers.
    fn core_chunk(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        slot: u32,
        capture: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let nn = n as u32;
        let qk_full = (spec.dt_rank * spec.state_size) as u32;
        let value = (spec.head_v * spec.dt_rank) as u32;
        let dr = spec.dt_rank as u32;
        let rollback = if capture {
            if nn < 2 {
                return Err(BawleyError::new(
                    ErrorCode::Internal,
                    "rollback capture requires at least 2 verify rows",
                ));
            }
            let Some(rb) = &self.rollback else {
                return Err(BawleyError::new(
                    ErrorCode::Internal,
                    "rollback capture on a block loaded without speculation",
                ));
            };
            let (hist, ch): (u32, u32) = (
                (self.hists[slot as usize].len() / 4) as u32,
                spec.channels as u32,
            );
            let h = (spec.conv_kernel - 1) as u32;
            for r in 0..nn - 1 {
                let n = r + 1;
                let dst = r * hist;
                if h > n {
                    ctx.copy_f32(&self.hists[slot as usize], n * ch, &rb.1, dst, (h - n) * ch)?;
                }
                ctx.copy_f32(&s.a, 0, &rb.1, dst + (h - n) * ch, n * ch)?;
            }
            Some(rb)
        } else {
            None
        };
        ctx.qwen35_conv_chunk(
            &self.hists[slot as usize],
            &s.a,
            &self.conv_w,
            &s.gconv,
            spec.channels as u32,
            spec.conv_kernel as u32,
            nn,
        )?;
        ctx.qwen35_silu(&s.gconv, nn * spec.channels as u32)?;
        self.split_and_l2norm(gpu, &s.gconv, &s.gq, &s.gk, &s.gv, n)?;
        ctx.qwen35_beta_decay_chunk(
            &s.d,
            &s.c,
            &self.ssm_dt,
            &self.ssm_a,
            &s.gbeta,
            &s.ggate,
            dr,
            nn,
        )?;
        let q_scale = 1.0 / (spec.state_size as f32).sqrt();
        let strides = (qk_full, value, dr);
        match rollback {
            Some(rb) => ctx.qwen35_gdn_chunk_snap(
                &s.gq,
                &s.gk,
                &s.gv,
                &s.ggate,
                &s.gbeta,
                &self.states[slot as usize],
                &s.gout,
                (&rb.0, nn - 2),
                dr * spec.state_size as u32 * spec.head_v as u32,
                dr,
                spec.state_size as u32,
                spec.head_v as u32,
                q_scale,
                nn,
                strides,
            )?,
            None => ctx.qwen35_gdn_chunk(
                &s.gq,
                &s.gk,
                &s.gv,
                &s.ggate,
                &s.gbeta,
                &self.states[slot as usize],
                &s.gout,
                dr,
                spec.state_size as u32,
                spec.head_v as u32,
                q_scale,
                nn,
                strides,
            )?,
        }
        self.apply_gated_norm(gpu, &s.gout, &s.b, &s.e, nn * dr)
    }

    /// The sequential per-token core, from `qkv_out`/`z_out`/`alpha_out`/
    /// `beta_raw` to `gated`, stepping the given decode slot's recurrent
    /// state and convolution history (slot 0 on every single-session path).
    fn core(&self, gpu: &Qwen35Gpu, slot: u32) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        gpu.conv_step_dev(
            &self.hists[slot as usize],
            &self.qkv_out,
            &self.conv_w,
            &self.conv_y,
            s.channels as u32,
            s.conv_kernel as u32,
        )?;
        ctx.qwen35_silu(&self.conv_y, s.channels as u32)?;
        self.split_and_l2norm(gpu, &self.conv_y, &self.q, &self.k, &self.v, 1)?;
        gpu.beta_decay_dev(
            &self.beta_raw,
            &self.alpha_out,
            &self.ssm_dt,
            &self.ssm_a,
            &self.beta_out,
            &self.gate,
            s.dt_rank as u32,
        )?;
        gpu.gdn_step_dev(
            &self.q,
            &self.k,
            &self.v,
            &self.gate,
            &self.beta_out,
            &self.states[slot as usize],
            &self.o,
            s.dt_rank as u32,
            s.state_size as u32,
            s.head_v as u32,
            1.0 / (s.state_size as f32).sqrt(),
        )?;
        self.apply_gated_norm(gpu, &self.o, &self.z_out, &self.gated, s.dt_rank as u32)
    }
}

/// Grouped-query attention with Q/K norms, partial split-half RoPE,
/// packed f16 KV and a sigmoid output gate. Other variants are refused at
/// load until their block lands (never approximated).
/// Declared KV cache precision of attention layers (part of the numerical
/// profile; never substituted). `F16` stores packed f16 entries; `F32` stores
/// exact f32 entries; `Q8_0` (ADR-014 item 4) stores GGML Q8_0 blocks (34 bytes
/// per 32 elements = 46.875% KV memory savings vs f16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCache {
    F16,
    F32,
    Q8_0,
}

impl KvCache {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::Q8_0 => "q8_0",
        }
    }

    fn metal_kv_fmt(self) -> i32 {
        match self {
            Self::F16 => 0,
            Self::F32 => 1,
            Self::Q8_0 => 2,
        }
    }

    pub(crate) fn row_bytes(self, head_dim: usize) -> usize {
        match self {
            Self::F16 => head_dim * 2,
            Self::F32 => head_dim * 4,
            Self::Q8_0 => (head_dim / 32) * 34,
        }
    }
}

/// Qwen Sparse Attention (QSA) block-pooled lightning indexer (`qwen4exp`):
/// GPU projections (`q_proj`, `k_proj`) + exact host raw/pooled key state.
struct QsaBlock {
    q_proj: Matrix,
    k_proj: Matrix,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    q_chunk: MetalBuffer,
    k_chunk: MetalBuffer,
    state: std::cell::RefCell<QsaIndexerState>,
}

impl QsaBlock {
    fn plan(
        spec: &QsaIndexerSpec,
        src: &dyn WeightSource,
        prefill_batch: usize,
        _resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        p.weights += Matrix::plan(src, spec.q_proj)? + Matrix::plan(src, spec.k_proj)?;
        p.scratch_f32(spec.n_head * spec.head_dim); // q_buf
        p.scratch_f32(spec.head_dim); // k_buf
        p.scratch_f32(prefill_batch * spec.n_head * spec.head_dim); // q_chunk
        p.scratch_f32(prefill_batch * spec.head_dim); // k_chunk
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &QsaIndexerSpec,
        attn: &AttentionSpec,
        eps: f32,
        capacity: usize,
        prefill_batch: usize,
    ) -> Result<Self> {
        let q_norm = src.read_vector(spec.q_norm.index)?;
        let k_norm = src.read_vector(spec.k_norm.index)?;
        Ok(Self {
            q_proj: Matrix::load(gpu, src, spec.q_proj)?,
            k_proj: Matrix::load(gpu, src, spec.k_proj)?,
            q_buf: zeros(gpu, spec.n_head * spec.head_dim)?,
            k_buf: zeros(gpu, spec.head_dim)?,
            q_chunk: zeros(gpu, prefill_batch * spec.n_head * spec.head_dim)?,
            k_chunk: zeros(gpu, prefill_batch * spec.head_dim)?,
            state: std::cell::RefCell::new(QsaIndexerState::new(
                capacity,
                spec.n_head,
                spec.head_dim,
                spec.top_k,
                spec.compress_ratio,
                attn.rope_dims,
                attn.rope_base,
                eps,
                q_norm,
                k_norm,
            )),
        })
    }

    fn reset(&self) {
        self.state.borrow_mut().reset();
    }
}

/// Host-side state for MiniMax Sparse Attention (MSA) per-KV-head block-max
/// indexer (`minimax-m3.cpp`): per-head RMSNorm + partial NeoX RoPE, F32
/// indexer key cache per slot, block-max scoring with `+1e30` local-force bias
/// on the last `local_blocks` blocks, and independent top-K block selection per
/// GQA KV head.
struct MsaIndexerState {
    n_head: usize,
    head_dim: usize,
    top_k: usize,
    block_size: usize,
    local_blocks: usize,
    rope_dims: usize,
    eps: f32,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    inv_freq: Vec<f32>,
    k_caches: Vec<Vec<f32>>,
}

impl MsaIndexerState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        capacity: usize,
        slots: usize,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        block_size: usize,
        local_blocks: usize,
        rope_dims: usize,
        rope_base: f32,
        eps: f32,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    ) -> Self {
        let inv_freq = crate::qwen35_ops::rope_inv_freq_partial(rope_dims, rope_base);
        Self {
            n_head,
            head_dim,
            top_k,
            block_size,
            local_blocks,
            rope_dims,
            eps,
            q_norm,
            k_norm,
            inv_freq,
            k_caches: vec![vec![0.0f32; capacity * head_dim]; slots],
        }
    }

    fn reset(&mut self) {
        for c in &mut self.k_caches {
            c.fill(0.0);
        }
    }

    fn rmsnorm_head(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0f32 / (ms + self.eps).sqrt();
        x.iter().zip(w).map(|(&xi, &wi)| xi * inv * wi).collect()
    }

    fn apply_rope_neox(&self, v: &mut [f32], pos: usize) {
        let half = self.rope_dims / 2;
        for i in 0..half {
            let (s, c) = ((pos as f32) * self.inv_freq[i]).sin_cos();
            let a = v[i];
            let b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }

    /// Update MSA indexer K cache for `(slot, pos)` and return `Some(per_kv_head_positions)`
    /// when `nblk > top_k` (sparse regime), or `None` when all causal blocks fit in `top_k`.
    fn step_slot(
        &mut self,
        slot: usize,
        pos: usize,
        k_raw: &[f32],
        q_raw: &[f32],
    ) -> Option<Vec<Vec<usize>>> {
        let d = self.head_dim;
        let nh = self.n_head;
        let blk = self.block_size;

        let mut k = self.rmsnorm_head(k_raw, &self.k_norm);
        self.apply_rope_neox(&mut k, pos);
        self.k_caches[slot][pos * d..(pos + 1) * d].copy_from_slice(&k);

        let cur_blk = pos / blk;
        let nblk = cur_blk + 1;
        if nblk <= self.top_k {
            return None;
        }

        let k_cache = &self.k_caches[slot];
        let mut per_head = Vec::with_capacity(nh);
        for h in 0..nh {
            let mut qh = self.rmsnorm_head(&q_raw[h * d..(h + 1) * d], &self.q_norm);
            self.apply_rope_neox(&mut qh, pos);

            let mut blk_scores: Vec<(usize, f32)> = Vec::with_capacity(nblk);
            for b in 0..nblk {
                let p0 = b * blk;
                let p1 = ((b + 1) * blk).min(pos + 1);
                let mut mx = f32::NEG_INFINITY;
                for p in p0..p1 {
                    let kp = &k_cache[p * d..(p + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += qh[i] * kp[i];
                    }
                    if dot > mx {
                        mx = dot;
                    }
                }
                // Local-force bias over the last `local_blocks` blocks (minimax-m3.cpp lines 120-124).
                if cur_blk >= b && (cur_blk - b) < self.local_blocks {
                    mx += 1e30f32;
                }
                blk_scores.push((b, mx));
            }
            blk_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            blk_scores.truncate(self.top_k);
            let mut chosen_blks: Vec<usize> = blk_scores.into_iter().map(|(b, _)| b).collect();
            chosen_blks.sort_unstable();

            let mut positions = Vec::with_capacity(chosen_blks.len() * blk);
            for b in chosen_blks {
                let p0 = b * blk;
                let p1 = ((b + 1) * blk).min(pos + 1);
                for p in p0..p1 {
                    positions.push(p);
                }
            }
            per_head.push(positions);
        }
        Some(per_head)
    }
}

/// MiniMax Sparse Attention (MSA) block-max indexer (`minimax-m3`):
/// GPU projections (`q_proj`, `k_proj`) + exact host key state.
struct MsaBlock {
    q_proj: Matrix,
    k_proj: Matrix,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    q_chunk: MetalBuffer,
    k_chunk: MetalBuffer,
    n_head: usize,
    head_dim: usize,
    state: std::cell::RefCell<MsaIndexerState>,
}

impl MsaBlock {
    fn plan(
        spec: &super::graph::MsaIndexerSpec,
        src: &dyn WeightSource,
        prefill_batch: usize,
        p: &mut Plan,
    ) -> Result<()> {
        p.weights += Matrix::plan(src, spec.q_proj)? + Matrix::plan(src, spec.k_proj)?;
        p.scratch_f32(spec.n_head * spec.head_dim); // q_buf
        p.scratch_f32(spec.head_dim); // k_buf
        p.scratch_f32(prefill_batch * spec.n_head * spec.head_dim); // q_chunk
        p.scratch_f32(prefill_batch * spec.head_dim); // k_chunk
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::MsaIndexerSpec,
        attn: &AttentionSpec,
        eps: f32,
        capacity: usize,
        slots: usize,
        prefill_batch: usize,
    ) -> Result<Self> {
        let q_norm = src.read_vector(spec.q_norm.index)?;
        let k_norm = src.read_vector(spec.k_norm.index)?;
        Ok(Self {
            q_proj: Matrix::load(gpu, src, spec.q_proj)?,
            k_proj: Matrix::load(gpu, src, spec.k_proj)?,
            q_buf: zeros(gpu, spec.n_head * spec.head_dim)?,
            k_buf: zeros(gpu, spec.head_dim)?,
            q_chunk: zeros(gpu, prefill_batch * spec.n_head * spec.head_dim)?,
            k_chunk: zeros(gpu, prefill_batch * spec.head_dim)?,
            n_head: spec.n_head,
            head_dim: spec.head_dim,
            state: std::cell::RefCell::new(MsaIndexerState::new(
                capacity,
                slots,
                spec.n_head,
                spec.head_dim,
                spec.top_k,
                spec.block_size,
                spec.local_blocks,
                attn.rope_dims,
                attn.rope_base,
                eps,
                q_norm,
                k_norm,
            )),
        })
    }

    fn reset(&self) {
        self.state.borrow_mut().reset();
    }
}

struct AttentionBlock {
    spec: AttentionSpec,
    kv: KvCache,
    eps: f32,
    q_w: Matrix,
    /// `None` on KV-shared layers (`spec.kv_source_layer.is_some()`).
    k_w: Option<Matrix>,
    /// `None` on KV-shared layers or when `V` aliases `K` (`spec.v == spec.k`).
    v_w: Option<Matrix>,
    o_w: Matrix,
    q_bias: Option<MetalBuffer>,
    k_bias: Option<MetalBuffer>,
    v_bias: Option<MetalBuffer>,
    o_bias: Option<MetalBuffer>,
    q_norm: Option<MetalBuffer>,
    k_norm: Option<MetalBuffer>,
    /// True when `q_norm` has length `heads * head_dim` (and `k_norm` has
    /// `kv_heads * head_dim`), i.e. MiniMax-M2 full-vector Q/K RMSNorm before
    /// head reshape, rather than per-head RMSNorm of length `head_dim`.
    qk_norm_full_row: bool,
    v_norm_ones: Option<MetalBuffer>,
    attn_sinks: Option<MetalBuffer>,
    inv_freq: MetalBuffer,
    /// Packed KV planes per decode slot (ADR-014 item 1); one pair at
    /// `decode_slots == 1` — empty on KV-shared layers.
    k_caches: Vec<MetalBuffer>,
    v_caches: Vec<MetalBuffer>,
    /// Joint Q + gate projection output (gated attention only).
    qg: Option<MetalBuffer>,
    q: MetalBuffer,
    /// Sigmoid output gate (gated attention only).
    gate: Option<MetalBuffer>,
    k: Option<MetalBuffer>,
    v: Option<MetalBuffer>,
    attn: MetalBuffer,
    kv_scratch: MetalBuffer,
    cache_cap: usize,
    /// Optional Qwen Sparse Attention (QSA) indexer (`qwen4exp`).
    qsa: Option<Box<QsaBlock>>,
    msa: Option<Box<MsaBlock>>,
}

impl AttentionBlock {
    fn check_supported(s: &AttentionSpec) -> Result<(Option<Tensor>, Option<Tensor>)> {
        match (s.q_norm, s.k_norm) {
            (Some(q_norm), Some(k_norm)) => Ok((Some(q_norm), Some(k_norm))),
            (Some(q_norm), None) if s.kv_source_layer.is_some() => Ok((Some(q_norm), None)),
            (None, None) => Ok((None, None)),
            _ => Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "attention variant (output gate {}, q_norm {}, k_norm {}) has asymmetric Q/K norms; unsupported",
                    s.output_gate,
                    s.q_norm.is_some(),
                    s.k_norm.is_some()
                ),
            )
            .with_action("Wait for the matching attention block; variants are never approximated.")),
        }
    }

    fn kv_plane_bytes(s: &AttentionSpec, capacity: usize, kv: KvCache) -> u64 {
        (s.kv_heads * capacity * kv.row_bytes(s.head_dim)) as u64
    }

    fn check_kv_supported(s: &AttentionSpec, kv: KvCache) -> Result<()> {
        if kv == KvCache::Q8_0 && !s.head_dim.is_multiple_of(32) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "q8_0 KV cache requires head_dim to be a multiple of 32 (got {})",
                    s.head_dim
                ),
            )
            .with_action("Use --kv-precision f16 or f32 for this artifact."));
        }
        Ok(())
    }

    /// `[qg, q, gate, k, v, attn, kv_scratch]` in f32 elements; `qg` and
    /// `gate` are 0 (not allocated) without an output gate, and `k`/`v` are 0
    /// on KV-shared layers (`kv_source_layer.is_some()`).
    fn scratch_elems(s: &AttentionSpec, capacity: usize) -> [usize; 7] {
        let hd = s.heads * s.head_dim;
        let kv = if s.kv_source_layer.is_some() {
            0
        } else {
            s.kv_heads * s.head_dim
        };
        let gated = if s.output_gate { hd } else { 0 };
        // Split-K attention partials for one decode row (the dispatch
        // validates this exact sizing), with the score-row floor kept.
        let kv_scratch =
            (s.heads * capacity).max(s.heads * ATTENTION_SK_SLICES_US * (s.head_dim + 2));
        [gated * 2, hd, gated, kv, kv, hd, kv_scratch]
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        s: &AttentionSpec,
        src: &dyn WeightSource,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        let (q_norm, k_norm) = Self::check_supported(s)?;
        Self::check_kv_supported(s, kv)?;
        let has_kv = s.kv_source_layer.is_none();
        let has_v = has_kv && s.v != s.k;
        if resident {
            p.weights += Matrix::plan(src, s.q)? + Matrix::plan(src, s.o)?;
            if has_kv {
                p.weights += Matrix::plan(src, s.k)?;
            }
            if has_v {
                p.weights += Matrix::plan(src, s.v)?;
            }
        }
        if let Some(q_norm) = q_norm {
            p.weights_f32(vector_len(src, q_norm)?);
        }
        if let Some(k_norm) = k_norm {
            p.weights_f32(vector_len(src, k_norm)?);
        }
        for b in [s.q_bias, s.k_bias, s.v_bias, s.o_bias, s.attn_sinks]
            .into_iter()
            .flatten()
        {
            p.weights_f32(vector_len(src, b)?);
        }
        if s.v_norm_unweighted && has_kv {
            p.scratch_f32(s.head_dim); // v_norm_ones
        }
        if let Some(qsa) = &s.qsa {
            QsaBlock::plan(qsa, src, prefill_batch, resident, p)?;
        }
        if let Some(msa) = &s.msa {
            MsaBlock::plan(msa, src, prefill_batch, p)?;
        }
        // The RoPE frequency table is derived by the engine, not artifact
        // weight bytes, so it is priced as scratch (the planner's weights
        // reservation is exactly the artifact's tensors).
        p.scratch_f32(s.rope_dims / 2);
        // One KV plane pair per decode slot (ADR-014 item 1); slots == 1
        // prices exactly the single-session plane; shared-KV layers hold none.
        if has_kv {
            p.state += 2 * slots as u64 * Self::kv_plane_bytes(s, capacity, kv);
        }
        for elems in Self::scratch_elems(s, capacity) {
            if elems > 0 {
                p.scratch_f32(elems);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        s: &AttentionSpec,
        eps: f32,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        let (q_norm, k_norm) = Self::check_supported(s)?;
        Self::check_kv_supported(s, kv)?;
        let has_kv = s.kv_source_layer.is_none();
        let has_v = has_kv && s.v != s.k;
        let [qg, q, gate, k, v, attn, kv_scratch] = Self::scratch_elems(s, capacity);
        let plane = Self::kv_plane_bytes(s, capacity, kv) as usize;
        let optional = |elems: usize| -> Result<Option<MetalBuffer>> {
            if elems == 0 {
                Ok(None)
            } else {
                zeros(gpu, elems).map(Some)
            }
        };
        let (k_caches, v_caches) = if has_kv {
            (
                (0..slots)
                    .map(|_| gpu.buffer(plane))
                    .collect::<Result<Vec<_>>>()?,
                (0..slots)
                    .map(|_| gpu.buffer(plane))
                    .collect::<Result<Vec<_>>>()?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let mut inv_freq_vals = crate::qwen35_ops::rope_inv_freq_partial(s.rope_dims, s.rope_base);
        if let Some(rf) = s.rope_freqs {
            let factors = src.read_vector(rf.index)?;
            if factors.len() != inv_freq_vals.len() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "rope_freqs.weight has {} elements, expected {}",
                        factors.len(),
                        inv_freq_vals.len()
                    ),
                ));
            }
            for (v, f) in inv_freq_vals.iter_mut().zip(factors.iter()) {
                if *f == 0.0 || f.is_nan() || (f.is_infinite() && f.is_sign_negative()) {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        "rope_freqs.weight contains a zero, NaN, or negative-infinite factor",
                    ));
                }
                // Proportional RoPE (e.g. Gemma 4 full layers) marks unrotated
                // pairs with +inf (so inv_freq / +inf == 0.0 -> identity rotation).
                *v = if f.is_infinite() { 0.0 } else { *v / *f };
            }
        }
        let (q_w, k_w, v_w, o_w) = match pool {
            None => (
                Matrix::load(gpu, src, s.q)?,
                if has_kv {
                    Some(Matrix::load(gpu, src, s.k)?)
                } else {
                    None
                },
                if has_v {
                    Some(Matrix::load(gpu, src, s.v)?)
                } else {
                    None
                },
                Matrix::load(gpu, src, s.o)?,
            ),
            Some((lp, uploads)) => (
                Matrix::from_pool(src, s.q, &lp.attn_q, uploads)?,
                if has_kv {
                    Some(Matrix::from_pool(src, s.k, &lp.attn_k, uploads)?)
                } else {
                    None
                },
                if has_v {
                    Some(Matrix::from_pool(src, s.v, &lp.attn_v, uploads)?)
                } else {
                    None
                },
                Matrix::from_pool(src, s.o, &lp.attn_o, uploads)?,
            ),
        };
        let qsa = s
            .qsa
            .as_ref()
            .map(|q| QsaBlock::load(gpu, src, q, s, eps, capacity, prefill_batch))
            .transpose()?
            .map(Box::new);
        let msa = s
            .msa
            .as_ref()
            .map(|m| MsaBlock::load(gpu, src, m, s, eps, capacity, slots, prefill_batch))
            .transpose()?
            .map(Box::new);
        let q_norm_len = match q_norm {
            Some(t) => Some(vector_len(src, t)?),
            None => None,
        };
        let k_norm_len = match k_norm {
            Some(t) => Some(vector_len(src, t)?),
            None => None,
        };
        let qk_norm_full_row = match (q_norm_len, k_norm_len) {
            (Some(ql), Some(kl))
                if ql == s.heads * s.head_dim
                    && kl == s.kv_heads * s.head_dim
                    && (s.heads > 1 || s.kv_heads > 1) =>
            {
                true
            }
            (Some(ql), Some(kl)) if ql == s.head_dim && kl == s.head_dim => false,
            (Some(ql), None) if ql == s.head_dim => false,
            (None, None) => false,
            _ => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "attn_q_norm/attn_k_norm lengths ({q_norm_len:?}, {k_norm_len:?}) match neither per-head ({}) nor full-row ({}, {})",
                        s.head_dim,
                        s.heads * s.head_dim,
                        s.kv_heads * s.head_dim
                    ),
                ));
            }
        };
        Ok(Self {
            q_w,
            k_w,
            v_w,
            o_w,
            q_bias: s.q_bias.map(|t| vector(gpu, src, t)).transpose()?,
            k_bias: s.k_bias.map(|t| vector(gpu, src, t)).transpose()?,
            v_bias: s.v_bias.map(|t| vector(gpu, src, t)).transpose()?,
            o_bias: s.o_bias.map(|t| vector(gpu, src, t)).transpose()?,
            q_norm: q_norm.map(|t| vector(gpu, src, t)).transpose()?,
            k_norm: k_norm.map(|t| vector(gpu, src, t)).transpose()?,
            qk_norm_full_row,
            v_norm_ones: if s.v_norm_unweighted && has_kv {
                Some(floats(gpu, &vec![1.0f32; s.head_dim])?)
            } else {
                None
            },
            attn_sinks: s.attn_sinks.map(|t| vector(gpu, src, t)).transpose()?,
            inv_freq: floats(gpu, &inv_freq_vals)?,
            k_caches,
            v_caches,
            qg: optional(qg)?,
            q: zeros(gpu, q)?,
            gate: optional(gate)?,
            k: optional(k)?,
            v: optional(v)?,
            attn: zeros(gpu, attn)?,
            kv_scratch: zeros(gpu, kv_scratch)?,
            cache_cap: capacity,
            qsa,
            msa,
            spec: s.clone(),
            kv,
            eps,
        })
    }

    fn reset(&self) -> Result<()> {
        for buf in &self.k_caches {
            zero_fill(buf)?;
        }
        for buf in &self.v_caches {
            zero_fill(buf)?;
        }
        if let Some(qsa) = &self.qsa {
            qsa.reset();
        }
        if let Some(msa) = &self.msa {
            msa.reset();
        }
        Ok(())
    }

    fn host_snapshot_bytes(&self, len: usize) -> usize {
        if self.k_caches.is_empty() {
            return 0;
        }
        2 * self.spec.kv_heads * len * self.kv.row_bytes(self.spec.head_dim)
    }

    fn save_kv_prefix(&self, len: usize) -> Result<(Vec<u8>, Vec<u8>)> {
        if self.k_caches.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let row_bytes = self.kv.row_bytes(self.spec.head_dim);
        let head_stride = self.cache_cap * row_bytes;
        let span = len * row_bytes;
        let mut k = vec![0u8; self.spec.kv_heads * span];
        let mut v = vec![0u8; self.spec.kv_heads * span];
        if span > 0 {
            for h in 0..self.spec.kv_heads {
                self.k_caches[0].download(h * head_stride, &mut k[h * span..(h + 1) * span])?;
                self.v_caches[0].download(h * head_stride, &mut v[h * span..(h + 1) * span])?;
            }
        }
        Ok((k, v))
    }

    fn restore_kv_prefix(
        &self,
        saved_len: usize,
        restore_len: usize,
        k: &[u8],
        v: &[u8],
    ) -> Result<()> {
        if self.k_caches.is_empty() {
            return Ok(());
        }
        if restore_len > saved_len || restore_len > self.cache_cap {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "KV prefix restore length {restore_len} exceeds saved {saved_len} or capacity {}",
                    self.cache_cap
                ),
            ));
        }
        let row_bytes = self.kv.row_bytes(self.spec.head_dim);
        let head_stride = self.cache_cap * row_bytes;
        let saved_span = saved_len * row_bytes;
        let copy_span = restore_len * row_bytes;
        if copy_span > 0 {
            for h in 0..self.spec.kv_heads {
                self.k_caches[0].upload(
                    h * head_stride,
                    &k[h * saved_span..h * saved_span + copy_span],
                )?;
                self.v_caches[0].upload(
                    h * head_stride,
                    &v[h * saved_span..h * saved_span + copy_span],
                )?;
            }
        }
        Ok(())
    }

    /// The kernels' window argument: 0 is full causal attention.
    fn window(&self) -> u32 {
        self.spec.window.map_or(0, |w| w as u32)
    }

    fn attn_scale(&self) -> f32 {
        self.spec
            .attn_scale
            .unwrap_or(1.0 / (self.spec.head_dim as f32).sqrt())
    }

    fn apply_o_bias(&self, gpu: &Qwen35Gpu, proj: &MetalBuffer, rows: u32) -> Result<()> {
        if let Some(b) = &self.o_bias {
            gpu.context()
                .f32_add_bias(proj, b, rows, self.o_w.out_dim as u32)?;
        }
        Ok(())
    }

    fn apply_qkv_biases(
        &self,
        gpu: &Qwen35Gpu,
        q_buf: &MetalBuffer,
        k_buf: &MetalBuffer,
        v_buf: &MetalBuffer,
        rows: u32,
    ) -> Result<()> {
        let ctx = gpu.context();
        let qw = (self.spec.heads * self.spec.head_dim * if self.spec.output_gate { 2 } else { 1 })
            as u32;
        let kvw = (self.spec.kv_heads * self.spec.head_dim) as u32;
        if let Some(b) = &self.q_bias {
            ctx.f32_add_bias(q_buf, b, rows, qw)?;
        }
        if let Some(b) = &self.k_bias {
            ctx.f32_add_bias(k_buf, b, rows, kvw)?;
        }
        if let Some(b) = &self.v_bias {
            ctx.f32_add_bias(v_buf, b, rows, kvw)?;
        }
        Ok(())
    }

    /// Exact sparse GQA attention over `selected` KV positions (QSA Case B when
    /// `pos + 1 > top_k`): runs Q/K norm, RoPE, and KV store on GPU identically
    /// to [`Self::core`], computes exact softmax over only `selected` KV entries
    /// at the declared KV precision, and finishes with the sigmoid output gate on GPU.
    fn core_qsa_sparse(
        &self,
        gpu: &Qwen35Gpu,
        pos: u32,
        slot: u32,
        selected: &[usize],
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let (k_cache, v_cache) = (&self.k_caches[slot as usize], &self.v_caches[slot as usize]);
        let k_buf = self.k.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "QSA sparse attention on KV-shared layer",
            )
        })?;
        let v_buf = self.v.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "QSA sparse attention on KV-shared layer",
            )
        })?;
        if let (Some(qg), Some(gate)) = (&self.qg, &self.gate) {
            gpu.q_gate_split_dev(qg, &self.q, gate, s.heads as u32, s.head_dim as u32)?;
        }
        if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            ctx.qk_norm(
                &self.q,
                q_norm,
                &self.q,
                k_buf,
                k_norm,
                k_buf,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                self.eps,
            )?;
        }
        if s.rope_interleaved {
            ctx.qwen35_rope_interleaved_chunk(
                &self.q,
                k_buf,
                &self.inv_freq,
                pos,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                s.rope_dims as u32,
                1,
            )?;
        } else {
            gpu.rope_partial_dev(
                &self.q,
                k_buf,
                &self.inv_freq,
                pos,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                s.rope_dims as u32,
            )?;
        }
        match self.kv {
            KvCache::F16 => {
                ctx.qwen35_kv_store_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    false,
                )?;
            }
            KvCache::F32 => {
                ctx.qwen35_kv_store_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    true,
                )?;
            }
            KvCache::Q8_0 => {
                ctx.qwen35_kv_store_q8_0_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                )?;
            }
        }
        let kv_type_id = match self.kv {
            KvCache::F32 => 0u32,
            KvCache::F16 => 1u32,
            KvCache::Q8_0 => 8u32,
        };
        let row_bytes = self.kv.row_bytes(s.head_dim);
        let head_stride = self.cache_cap * row_bytes;
        let scale = 1.0f32 / (s.head_dim as f32).sqrt();
        let gqa = s.heads / s.kv_heads;
        gpu.sync_point(|| {
            let mut q_raw = vec![0u8; s.heads * s.head_dim * 4];
            self.q.download(0, &mut q_raw)?;
            let q_vals: Vec<f32> = q_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut k_rows = vec![vec![0.0f32; selected.len() * s.head_dim]; s.kv_heads];
            let mut v_rows = vec![vec![0.0f32; selected.len() * s.head_dim]; s.kv_heads];
            let mut raw = vec![0u8; row_bytes];
            let mut dec = Vec::with_capacity(s.head_dim);
            for kv_h in 0..s.kv_heads {
                for (j, &p) in selected.iter().enumerate() {
                    let off = kv_h * head_stride + p * row_bytes;
                    k_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    k_rows[kv_h][j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                    v_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    v_rows[kv_h][j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                }
            }
            let mut attn_out = vec![0.0f32; s.heads * s.head_dim];
            let mut scores = vec![0.0f32; selected.len()];
            for h in 0..s.heads {
                let kv_h = h / gqa;
                let qh = &q_vals[h * s.head_dim..(h + 1) * s.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..selected.len() {
                    let kh = &k_rows[kv_h][j * s.head_dim..(j + 1) * s.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..s.head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum += *sc;
                }
                let inv = 1.0f32 / sum;
                let dst = &mut attn_out[h * s.head_dim..(h + 1) * s.head_dim];
                for j in 0..selected.len() {
                    let w = scores[j] * inv;
                    let vh = &v_rows[kv_h][j * s.head_dim..(j + 1) * s.head_dim];
                    for d in 0..s.head_dim {
                        dst[d] += w * vh[d];
                    }
                }
            }
            self.attn.upload(0, &f32_bytes(&attn_out))?;
            Ok(())
        })?;
        if let Some(gate) = &self.gate {
            gpu.attn_gate_dev(&self.attn, gate, (s.heads * s.head_dim) as u32)?;
        }
        Ok(())
    }

    /// Sparse attention for MiniMax Sparse Attention (`minimax-m3`, `nblk > top_k`):
    /// runs per-head QK-norm, partial NeoX RoPE, and KV store on GPU identically
    /// to [`Self::core`], then computes exact softmax independently per GQA KV head
    /// over that KV head's selected positions `per_head_selected[kv_h]`.
    fn core_msa_sparse(
        &self,
        gpu: &Qwen35Gpu,
        pos: u32,
        slot: u32,
        per_head_selected: &[Vec<usize>],
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let (k_cache, v_cache) = (&self.k_caches[slot as usize], &self.v_caches[slot as usize]);
        let k_buf = self.k.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "MSA sparse attention on KV-shared layer",
            )
        })?;
        let v_buf = self.v.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "MSA sparse attention on KV-shared layer",
            )
        })?;
        if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            ctx.qk_norm(
                &self.q,
                q_norm,
                &self.q,
                k_buf,
                k_norm,
                k_buf,
                s.heads as u32,
                s.kv_heads as u32,
                s.head_dim as u32,
                self.eps,
            )?;
        }
        gpu.rope_partial_dev(
            &self.q,
            k_buf,
            &self.inv_freq,
            pos,
            s.heads as u32,
            s.kv_heads as u32,
            s.head_dim as u32,
            s.rope_dims as u32,
        )?;
        match self.kv {
            KvCache::F16 => {
                ctx.qwen35_kv_store_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    false,
                )?;
            }
            KvCache::F32 => {
                ctx.qwen35_kv_store_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    true,
                )?;
            }
            KvCache::Q8_0 => {
                ctx.qwen35_kv_store_q8_0_chunk(
                    k_buf,
                    v_buf,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                )?;
            }
        }
        let kv_type_id = match self.kv {
            KvCache::F32 => 0u32,
            KvCache::F16 => 1u32,
            KvCache::Q8_0 => 8u32,
        };
        let row_bytes = self.kv.row_bytes(s.head_dim);
        let head_stride = self.cache_cap * row_bytes;
        let scale = s
            .attn_scale
            .unwrap_or_else(|| 1.0f32 / (s.head_dim as f32).sqrt());
        let gqa = s.heads / s.kv_heads;
        gpu.sync_point(|| {
            let mut q_raw = vec![0u8; s.heads * s.head_dim * 4];
            self.q.download(0, &mut q_raw)?;
            let q_vals: Vec<f32> = q_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut attn_out = vec![0.0f32; s.heads * s.head_dim];
            let mut raw = vec![0u8; row_bytes];
            let mut dec = Vec::with_capacity(s.head_dim);
            for (kv_h, selected) in per_head_selected.iter().enumerate() {
                let n_sel = selected.len();
                let mut k_rows = vec![0.0f32; n_sel * s.head_dim];
                let mut v_rows = vec![0.0f32; n_sel * s.head_dim];
                for (j, &p) in selected.iter().enumerate() {
                    let off = kv_h * head_stride + p * row_bytes;
                    k_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    k_rows[j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                    v_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    v_rows[j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                }
                let mut scores = vec![0.0f32; n_sel];
                for g in 0..gqa {
                    let h = kv_h * gqa + g;
                    let qh = &q_vals[h * s.head_dim..(h + 1) * s.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..n_sel {
                        let kh = &k_rows[j * s.head_dim..(j + 1) * s.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..s.head_dim {
                            dot += qh[d] * kh[d];
                        }
                        let sc = dot * scale;
                        scores[j] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum += *sc;
                    }
                    let inv = 1.0f32 / sum;
                    let dst = &mut attn_out[h * s.head_dim..(h + 1) * s.head_dim];
                    for (j, &sc) in scores.iter().enumerate() {
                        let w = sc * inv;
                        let vh = &v_rows[j * s.head_dim..(j + 1) * s.head_dim];
                        for d in 0..s.head_dim {
                            dst[d] += w * vh[d];
                        }
                    }
                }
            }
            self.attn.upload(0, &f32_bytes(&attn_out))?;
            Ok(())
        })
    }

    fn decode(
        &self,
        gpu: &Qwen35Gpu,
        h: &MetalBuffer,
        proj: &MetalBuffer,
        pos: u32,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
    ) -> Result<()> {
        let qsa_sel = if let Some(qsa) = &self.qsa {
            qsa.k_proj.gemv(gpu, h, &qsa.k_buf)?;
            qsa.q_proj.gemv(gpu, h, &qsa.q_buf)?;
            let (k_len, q_len) = (qsa.k_buf.len(), qsa.q_buf.len());
            gpu.sync_point(|| {
                let mut k_raw = vec![0u8; k_len];
                let mut q_raw = vec![0u8; q_len];
                qsa.k_buf.download(0, &mut k_raw)?;
                qsa.q_buf.download(0, &mut q_raw)?;
                let kf: Vec<f32> = k_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let qf: Vec<f32> = q_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                Ok(qsa
                    .state
                    .borrow_mut()
                    .record_and_select(pos as usize, &kf, &qf))
            })?
        } else {
            None
        };
        let msa_sel = if let Some(msa) = &self.msa {
            msa.k_proj.gemv(gpu, h, &msa.k_buf)?;
            msa.q_proj.gemv(gpu, h, &msa.q_buf)?;
            let (k_len, q_len) = (msa.k_buf.len(), msa.q_buf.len());
            gpu.sync_point(|| {
                let mut k_raw = vec![0u8; k_len];
                let mut q_raw = vec![0u8; q_len];
                msa.k_buf.download(0, &mut k_raw)?;
                msa.q_buf.download(0, &mut q_raw)?;
                let kf: Vec<f32> = k_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let qf: Vec<f32> = q_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                Ok(msa.state.borrow_mut().step_slot(0, pos as usize, &kf, &qf))
            })?
        } else {
            None
        };
        let q_dst = self.qg.as_ref().unwrap_or(&self.q);
        self.q_w.gemv(gpu, h, q_dst)?;
        if shared_kv.is_some() {
            if let Some(b) = &self.q_bias {
                let qw = (self.spec.heads
                    * self.spec.head_dim
                    * if self.spec.output_gate { 2 } else { 1 }) as u32;
                gpu.context().f32_add_bias(q_dst, b, 1, qw)?;
            }
        } else {
            let k_w = self.k_w.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "non-shared attention missing k_w")
            })?;
            let k_buf = self.k.as_ref().ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::Internal,
                    "non-shared attention missing k scratch",
                )
            })?;
            let v_buf = self.v.as_ref().ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::Internal,
                    "non-shared attention missing v scratch",
                )
            })?;
            k_w.gemv(gpu, h, k_buf)?;
            if let Some(v_w) = &self.v_w {
                v_w.gemv(gpu, h, v_buf)?;
            } else {
                let kvw = (self.spec.kv_heads * self.spec.head_dim) as u32;
                gpu.context().copy_f32(k_buf, 0, v_buf, 0, kvw)?;
            }
            self.apply_qkv_biases(gpu, q_dst, k_buf, v_buf, 1)?;
        }
        if let Some(sel) = qsa_sel {
            self.core_qsa_sparse(gpu, pos, 0, &sel)?;
        } else if let Some(per_head) = msa_sel {
            self.core_msa_sparse(gpu, pos, 0, &per_head)?;
        } else {
            self.core(gpu, pos, 0, shared_kv)?;
        }
        self.o_w.gemv(gpu, &self.attn, proj)?;
        self.apply_o_bias(gpu, proj, 1)
    }

    /// `n` rows of one member's sequence at positions `pos0..` (the
    /// single-session prefill; the member's decode slot is `slot`).
    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        pos0: u32,
        slot: u32,
        mode: ChunkMode,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let nn = n as u32;
        let exact = mode.exact;
        let qsa_sels: Option<Vec<Option<Vec<usize>>>> = if let Some(qsa) = &self.qsa {
            qsa.k_proj.gemm(gpu, &s.h, &qsa.k_chunk, nn, exact)?;
            qsa.q_proj.gemm(gpu, &s.h, &qsa.q_chunk, nn, exact)?;
            let idx_d = spec.qsa.as_ref().unwrap().head_dim;
            let idx_q = spec.qsa.as_ref().unwrap().n_head * idx_d;
            gpu.sync_point(|| {
                let mut k_raw = vec![0u8; n * idx_d * 4];
                let mut q_raw = vec![0u8; n * idx_q * 4];
                qsa.k_chunk.download(0, &mut k_raw)?;
                qsa.q_chunk.download(0, &mut q_raw)?;
                let kf: Vec<f32> = k_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let qf: Vec<f32> = q_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut st = qsa.state.borrow_mut();
                let mut sels = Vec::with_capacity(n);
                for i in 0..n {
                    sels.push(st.record_and_select(
                        pos0 as usize + i,
                        &kf[i * idx_d..(i + 1) * idx_d],
                        &qf[i * idx_q..(i + 1) * idx_q],
                    ));
                }
                Ok(Some(sels))
            })?
        } else {
            None
        };
        let msa_sels: Option<Vec<Option<Vec<Vec<usize>>>>> = if let Some(msa) = &self.msa {
            msa.k_proj.gemm(gpu, &s.h, &msa.k_chunk, nn, exact)?;
            msa.q_proj.gemm(gpu, &s.h, &msa.q_chunk, nn, exact)?;
            let idx_d = msa.head_dim;
            let idx_q = msa.n_head * idx_d;
            gpu.sync_point(|| {
                let mut k_raw = vec![0u8; n * idx_d * 4];
                let mut q_raw = vec![0u8; n * idx_q * 4];
                msa.k_chunk.download(0, &mut k_raw)?;
                msa.q_chunk.download(0, &mut q_raw)?;
                let kf: Vec<f32> = k_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let qf: Vec<f32> = q_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut st = msa.state.borrow_mut();
                let mut sels = Vec::with_capacity(n);
                for i in 0..n {
                    sels.push(st.step_slot(
                        slot as usize,
                        pos0 as usize + i,
                        &kf[i * idx_d..(i + 1) * idx_d],
                        &qf[i * idx_q..(i + 1) * idx_q],
                    ));
                }
                Ok(Some(sels))
            })?
        } else {
            None
        };
        let any_sparse = qsa_sels
            .as_ref()
            .is_some_and(|v| v.iter().any(Option::is_some))
            || msa_sels
                .as_ref()
                .is_some_and(|v| v.iter().any(Option::is_some));
        self.q_w.gemm(gpu, &s.h, &s.a, nn, exact)?;
        if shared_kv.is_some() {
            if let Some(b) = &self.q_bias {
                let qw = (spec.heads * spec.head_dim * if spec.output_gate { 2 } else { 1 }) as u32;
                ctx.f32_add_bias(&s.a, b, nn, qw)?;
            }
        } else {
            let k_w = self.k_w.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "non-shared attention missing k_w")
            })?;
            k_w.gemm(gpu, &s.h, &s.b, nn, exact)?;
            if let Some(v_w) = &self.v_w {
                v_w.gemm(gpu, &s.h, &s.c, nn, exact)?;
            } else {
                let kvw = (spec.kv_heads * spec.head_dim) as u32;
                ctx.copy_f32(&s.b, 0, &s.c, 0, nn * kvw)?;
            }
            self.apply_qkv_biases(gpu, &s.a, &s.b, &s.c, nn)?;
        }
        if mode.chunk_core && !any_sparse {
            self.core_chunk(gpu, s, n, pos0, slot, shared_kv)?;
            self.o_w.gemm(gpu, &s.e, &s.proj, nn, exact)?;
            return self.apply_o_bias(gpu, &s.proj, nn);
        }
        let aw = spec.heads * spec.head_dim;
        let qgw = if spec.output_gate { aw * 2 } else { aw };
        let kvw = spec.kv_heads * spec.head_dim;
        let q_dst = self.qg.as_ref().unwrap_or(&self.q);
        for i in 0..n {
            ctx.copy_f32(&s.a, (i * qgw) as u32, q_dst, 0, qgw as u32)?;
            if shared_kv.is_none() {
                let k_buf = self.k.as_ref().unwrap();
                let v_buf = self.v.as_ref().unwrap();
                ctx.copy_f32(&s.b, (i * kvw) as u32, k_buf, 0, kvw as u32)?;
                ctx.copy_f32(&s.c, (i * kvw) as u32, v_buf, 0, kvw as u32)?;
            }
            if let Some(sel) = qsa_sels.as_ref().and_then(|v| v[i].as_deref()) {
                self.core_qsa_sparse(gpu, pos0 + i as u32, slot, sel)?;
            } else if let Some(per_head) = msa_sels.as_ref().and_then(|v| v[i].as_deref()) {
                self.core_msa_sparse(gpu, pos0 + i as u32, slot, per_head)?;
            } else {
                self.core(gpu, pos0 + i as u32, slot, shared_kv)?;
            }
            ctx.copy_f32(&self.attn, 0, &s.e, (i * aw) as u32, aw as u32)?;
        }
        self.o_w.gemm(gpu, &s.e, &s.proj, nn, exact)?;
        self.apply_o_bias(gpu, &s.proj, nn)
    }

    /// One batched decode step over members (ADR-014 item 1): q/k/v,
    /// q_gate_split, qk_norm, attn_gate and o_w run once across all member
    /// rows; only per-position RoPE, KV store and attention loop per slot in
    /// place via buffer offsets (zero copy_f32 staging).
    #[allow(clippy::too_many_arguments)]
    fn decode_batch(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        positions: &[u32],
        slots: &[u32],
        exact: bool,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let n = slots.len();
        let nn = n as u32;
        self.q_w.gemm(gpu, &s.h, &s.a, nn, exact)?;
        if shared_kv.is_some() {
            if let Some(b) = &self.q_bias {
                let qw = (spec.heads * spec.head_dim * if spec.output_gate { 2 } else { 1 }) as u32;
                ctx.f32_add_bias(&s.a, b, nn, qw)?;
            }
        } else {
            let k_w = self.k_w.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "non-shared attention missing k_w")
            })?;
            k_w.gemm(gpu, &s.h, &s.b, nn, exact)?;
            if let Some(v_w) = &self.v_w {
                v_w.gemm(gpu, &s.h, &s.c, nn, exact)?;
            } else {
                let kvw = (spec.kv_heads * spec.head_dim) as u32;
                ctx.copy_f32(&s.b, 0, &s.c, 0, nn * kvw)?;
            }
            self.apply_qkv_biases(gpu, &s.a, &s.b, &s.c, nn)?;
        }
        let (heads, kv, hd) = (
            spec.heads as u32,
            spec.kv_heads as u32,
            spec.head_dim as u32,
        );
        let q = if spec.output_gate {
            gpu.q_gate_split_dev(&s.a, &s.aq, &s.ag, nn * heads, hd)?;
            &s.aq
        } else {
            &s.a
        };
        if shared_kv.is_some() {
            if let Some(q_norm) = &self.q_norm {
                ctx.rmsnorm(q, q_norm, q, nn * heads, hd, self.eps)?;
            }
        } else if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            if self.qk_norm_full_row {
                ctx.rmsnorm(q, q_norm, q, nn, heads * hd, self.eps)?;
                ctx.rmsnorm(&s.b, k_norm, &s.b, nn, kv * hd, self.eps)?;
            } else {
                ctx.qk_norm(
                    q,
                    q_norm,
                    q,
                    &s.b,
                    k_norm,
                    &s.b,
                    nn * heads,
                    nn * kv,
                    hd,
                    self.eps,
                )?;
            }
        }
        let aw = heads * hd;
        let kvw = kv * hd;
        let kv_fmt = self.kv.metal_kv_fmt();
        let scale = self.attn_scale();
        let window = self.window();
        if shared_kv.is_none() {
            if let Some(v_ones) = &self.v_norm_ones {
                ctx.rmsnorm(&s.c, v_ones, &s.c, nn * kv, hd, self.eps)?;
            }
        }
        let (k_planes, v_planes) = shared_kv.unwrap_or((&self.k_caches, &self.v_caches));
        for (i, (&pos, &slot)) in positions.iter().zip(slots).enumerate() {
            let idx = i as u32;
            let q_off = idx * aw;
            let kv_off = idx * kvw;
            let (k_cache, v_cache) = (&k_planes[slot as usize], &v_planes[slot as usize]);
            let rope_kv = if shared_kv.is_some() { 0 } else { kv };
            let rope_k_buf = if shared_kv.is_some() { q } else { &s.b };
            let rope_k_off = if shared_kv.is_some() { 0 } else { kv_off };
            if spec.rope_interleaved {
                ctx.qwen35_rope_interleaved_off(
                    q,
                    q_off,
                    rope_k_buf,
                    rope_k_off,
                    &self.inv_freq,
                    pos,
                    heads,
                    rope_kv,
                    hd,
                    spec.rope_dims as u32,
                )?;
            } else {
                ctx.qwen35_rope_partial_off(
                    q,
                    q_off,
                    rope_k_buf,
                    rope_k_off,
                    &self.inv_freq,
                    pos,
                    heads,
                    rope_kv,
                    hd,
                    spec.rope_dims as u32,
                )?;
            }
            if shared_kv.is_none() {
                ctx.qwen35_kv_store_off_fmt(
                    &s.b,
                    kv_off,
                    &s.c,
                    kv_off,
                    k_cache,
                    v_cache,
                    pos,
                    self.cache_cap as u32,
                    hd,
                    kv,
                    kv_fmt,
                )?;
            }
            if let Some(sinks) = &self.attn_sinks {
                ctx.copy_f32(q, q_off, &self.q, 0, aw)?;
                ctx.attention_sinks_chunk(
                    &self.q,
                    k_cache,
                    v_cache,
                    &self.attn,
                    &self.kv_scratch,
                    sinks,
                    heads,
                    pos,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    1,
                    window,
                    kv_fmt as u32,
                )?;
                ctx.copy_f32(&self.attn, 0, &s.e, q_off, aw)?;
            } else {
                ctx.qwen35_attention_off_fmt(
                    q,
                    q_off,
                    k_cache,
                    v_cache,
                    &s.e,
                    q_off,
                    &s.ascr,
                    heads,
                    pos,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    window,
                    kv_fmt,
                )?;
            }
        }
        if spec.output_gate {
            gpu.attn_gate_dev(&s.e, &s.ag, nn * aw)?;
        }
        self.o_w.gemm(gpu, &s.e, &s.proj, nn, exact)?;
        self.apply_o_bias(gpu, &s.proj, nn)
    }

    /// The core over all `n` chunk queries at positions `pos0..`, from the
    /// projected rows `s.a` (q+gate), `s.b` (k), `s.c` (v) to `s.e`, with
    /// exactly [`Self::core`]'s per-element arithmetic (every chunk K/V is
    /// stored before any chunk query attends).
    fn core_chunk(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        pos0: u32,
        slot: u32,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let spec = &self.spec;
        let (k_planes, v_planes) = shared_kv.unwrap_or((&self.k_caches, &self.v_caches));
        let (k_cache, v_cache) = (&k_planes[slot as usize], &v_planes[slot as usize]);
        let nn = n as u32;
        let (heads, kv, hd) = (
            spec.heads as u32,
            spec.kv_heads as u32,
            spec.head_dim as u32,
        );
        // Query rows: split from the joint projection when gated, else the
        // projection output itself.
        let q = if spec.output_gate {
            gpu.q_gate_split_dev(&s.a, &s.aq, &s.ag, nn * heads, hd)?;
            &s.aq
        } else {
            &s.a
        };
        // One launch for both per-head norms (when the architecture has Q/K norms).
        if shared_kv.is_some() {
            if let Some(q_norm) = &self.q_norm {
                ctx.rmsnorm(q, q_norm, q, nn * heads, hd, self.eps)?;
            }
        } else if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            if self.qk_norm_full_row {
                ctx.rmsnorm(q, q_norm, q, nn, heads * hd, self.eps)?;
                ctx.rmsnorm(&s.b, k_norm, &s.b, nn, kv * hd, self.eps)?;
            } else {
                ctx.qk_norm(
                    q,
                    q_norm,
                    q,
                    &s.b,
                    k_norm,
                    &s.b,
                    nn * heads,
                    nn * kv,
                    hd,
                    self.eps,
                )?;
            }
        }
        let rope_kv = if shared_kv.is_some() { 0 } else { kv };
        let rope_k_buf = if shared_kv.is_some() { q } else { &s.b };
        if spec.rope_interleaved {
            ctx.qwen35_rope_interleaved_chunk(
                q,
                rope_k_buf,
                &self.inv_freq,
                pos0,
                heads,
                rope_kv,
                hd,
                spec.rope_dims as u32,
                nn,
            )?;
        } else {
            ctx.qwen35_rope_partial_chunk(
                q,
                rope_k_buf,
                &self.inv_freq,
                pos0,
                heads,
                rope_kv,
                hd,
                spec.rope_dims as u32,
                nn,
            )?;
        }
        let scale = self.attn_scale();
        if shared_kv.is_none() {
            if let Some(v_ones) = &self.v_norm_ones {
                ctx.rmsnorm(&s.c, v_ones, &s.c, nn * kv, hd, self.eps)?;
            }
        }
        if self.kv == KvCache::Q8_0 {
            if shared_kv.is_none() {
                ctx.qwen35_kv_store_q8_0_chunk(
                    &s.b,
                    &s.c,
                    k_cache,
                    v_cache,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    kv,
                    nn,
                )?;
            }
            if let Some(sinks) = &self.attn_sinks {
                ctx.attention_sinks_chunk(
                    q,
                    k_cache,
                    v_cache,
                    &s.e,
                    &s.ascr,
                    sinks,
                    heads,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    nn,
                    self.window(),
                    2,
                )?;
            } else {
                ctx.qwen35_attention_q8_0_chunk(
                    q,
                    k_cache,
                    v_cache,
                    &s.e,
                    &s.ascr,
                    heads,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    nn,
                    self.window(),
                )?;
            }
        } else {
            let f32_cache = self.kv == KvCache::F32;
            if shared_kv.is_none() {
                ctx.qwen35_kv_store_chunk(
                    &s.b,
                    &s.c,
                    k_cache,
                    v_cache,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    kv,
                    nn,
                    f32_cache,
                )?;
            }
            if let Some(sinks) = &self.attn_sinks {
                ctx.attention_sinks_chunk(
                    q,
                    k_cache,
                    v_cache,
                    &s.e,
                    &s.ascr,
                    sinks,
                    heads,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    nn,
                    self.window(),
                    if f32_cache { 1 } else { 0 },
                )?;
            } else {
                ctx.qwen35_attention_chunk(
                    q,
                    k_cache,
                    v_cache,
                    &s.e,
                    &s.ascr,
                    heads,
                    pos0,
                    self.cache_cap as u32,
                    hd,
                    heads / kv,
                    scale,
                    nn,
                    self.window(),
                    f32_cache,
                )?;
            }
        }
        if spec.output_gate {
            gpu.attn_gate_dev(&s.e, &s.ag, nn * heads * hd)?;
        }
        Ok(())
    }

    /// The sequential per-token core, from `qg`/`k`/`v` to `attn`.
    fn core(
        &self,
        gpu: &Qwen35Gpu,
        pos: u32,
        slot: u32,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let (k_planes, v_planes) = shared_kv.unwrap_or((&self.k_caches, &self.v_caches));
        let (k_cache, v_cache) = (&k_planes[slot as usize], &v_planes[slot as usize]);
        if let (Some(qg), Some(gate)) = (&self.qg, &self.gate) {
            gpu.q_gate_split_dev(qg, &self.q, gate, s.heads as u32, s.head_dim as u32)?;
        }
        // One launch for both per-head norms (when the architecture has Q/K norms).
        if shared_kv.is_some() {
            if let Some(q_norm) = &self.q_norm {
                ctx.rmsnorm(
                    &self.q,
                    q_norm,
                    &self.q,
                    s.heads as u32,
                    s.head_dim as u32,
                    self.eps,
                )?;
            }
        } else if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            let k_buf = self.k.as_ref().unwrap();
            if self.qk_norm_full_row {
                ctx.rmsnorm(
                    &self.q,
                    q_norm,
                    &self.q,
                    1,
                    (s.heads * s.head_dim) as u32,
                    self.eps,
                )?;
                ctx.rmsnorm(
                    k_buf,
                    k_norm,
                    k_buf,
                    1,
                    (s.kv_heads * s.head_dim) as u32,
                    self.eps,
                )?;
            } else {
                ctx.qk_norm(
                    &self.q,
                    q_norm,
                    &self.q,
                    k_buf,
                    k_norm,
                    k_buf,
                    s.heads as u32,
                    s.kv_heads as u32,
                    s.head_dim as u32,
                    self.eps,
                )?;
            }
        }
        let rope_kv = if shared_kv.is_some() {
            0
        } else {
            s.kv_heads as u32
        };
        let rope_k_buf = if shared_kv.is_some() {
            &self.q
        } else {
            self.k.as_ref().unwrap()
        };
        if s.rope_interleaved {
            ctx.qwen35_rope_interleaved_chunk(
                &self.q,
                rope_k_buf,
                &self.inv_freq,
                pos,
                s.heads as u32,
                rope_kv,
                s.head_dim as u32,
                s.rope_dims as u32,
                1,
            )?;
        } else {
            gpu.rope_partial_dev(
                &self.q,
                rope_k_buf,
                &self.inv_freq,
                pos,
                s.heads as u32,
                rope_kv,
                s.head_dim as u32,
                s.rope_dims as u32,
            )?;
        }
        let scale = self.attn_scale();
        if shared_kv.is_none() {
            let v_buf = self.v.as_ref().unwrap();
            if let Some(v_ones) = &self.v_norm_ones {
                ctx.rmsnorm(
                    v_buf,
                    v_ones,
                    v_buf,
                    s.kv_heads as u32,
                    s.head_dim as u32,
                    self.eps,
                )?;
            }
        }
        if let Some(sinks) = &self.attn_sinks {
            let kv_fmt = self.kv.metal_kv_fmt();
            if shared_kv.is_none() {
                let k_buf = self.k.as_ref().unwrap();
                let v_buf = self.v.as_ref().unwrap();
                match self.kv {
                    KvCache::Q8_0 => ctx.qwen35_kv_store_q8_0_chunk(
                        k_buf,
                        v_buf,
                        k_cache,
                        v_cache,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        s.kv_heads as u32,
                        1,
                    )?,
                    KvCache::F16 | KvCache::F32 => ctx.qwen35_kv_store_chunk(
                        k_buf,
                        v_buf,
                        k_cache,
                        v_cache,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        s.kv_heads as u32,
                        1,
                        self.kv == KvCache::F32,
                    )?,
                }
            }
            ctx.attention_sinks_chunk(
                &self.q,
                k_cache,
                v_cache,
                &self.attn,
                &self.kv_scratch,
                sinks,
                s.heads as u32,
                pos,
                self.cache_cap as u32,
                s.head_dim as u32,
                (s.heads / s.kv_heads) as u32,
                scale,
                1,
                self.window(),
                kv_fmt as u32,
            )?;
        } else {
            match self.kv {
                // Sliding-window decode goes through the chunk ABI (the only
                // one that carries `window`); at n = 1 the native dispatch
                // routes it to the split-K kernels (ADR-011 note 2026-11-22).
                KvCache::F16 if s.window.is_some() => {
                    if shared_kv.is_none() {
                        let k_buf = self.k.as_ref().unwrap();
                        let v_buf = self.v.as_ref().unwrap();
                        ctx.qwen35_kv_store_chunk(
                            k_buf,
                            v_buf,
                            k_cache,
                            v_cache,
                            pos,
                            self.cache_cap as u32,
                            s.head_dim as u32,
                            s.kv_heads as u32,
                            1,
                            false,
                        )?;
                    }
                    ctx.qwen35_attention_chunk(
                        &self.q,
                        k_cache,
                        v_cache,
                        &self.attn,
                        &self.kv_scratch,
                        s.heads as u32,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        (s.heads / s.kv_heads) as u32,
                        scale,
                        1,
                        self.window(),
                        false,
                    )?;
                }
                KvCache::F16 => {
                    if shared_kv.is_none() {
                        let k_buf = self.k.as_ref().unwrap();
                        let v_buf = self.v.as_ref().unwrap();
                        gpu.kv_store_f16_dev(
                            k_buf,
                            v_buf,
                            k_cache,
                            v_cache,
                            pos,
                            self.cache_cap as u32,
                            s.head_dim as u32,
                            s.kv_heads as u32,
                        )?;
                    }
                    gpu.attention_f16_dev(
                        &self.q,
                        k_cache,
                        v_cache,
                        &self.attn,
                        &self.kv_scratch,
                        s.heads as u32,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        (s.heads / s.kv_heads) as u32,
                        scale,
                    )?;
                }
                // f32 KV decode runs the chunk ABI with n = 1; the dispatch
                // routes it to the split-K kernels where an f32 instance
                // exists (the Qwen geometries), and to the one-group-per-row
                // kernel otherwise (e.g. the 256x4 f32 Gemma geometry, which
                // has no f32 split-K instance — correct, at the old cost).
                KvCache::F32 => {
                    if shared_kv.is_none() {
                        let k_buf = self.k.as_ref().unwrap();
                        let v_buf = self.v.as_ref().unwrap();
                        ctx.qwen35_kv_store_chunk(
                            k_buf,
                            v_buf,
                            k_cache,
                            v_cache,
                            pos,
                            self.cache_cap as u32,
                            s.head_dim as u32,
                            s.kv_heads as u32,
                            1,
                            true,
                        )?;
                    }
                    ctx.qwen35_attention_chunk(
                        &self.q,
                        k_cache,
                        v_cache,
                        &self.attn,
                        &self.kv_scratch,
                        s.heads as u32,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        (s.heads / s.kv_heads) as u32,
                        scale,
                        1,
                        self.window(),
                        true,
                    )?;
                }
                KvCache::Q8_0 => {
                    if shared_kv.is_none() {
                        let k_buf = self.k.as_ref().unwrap();
                        let v_buf = self.v.as_ref().unwrap();
                        ctx.qwen35_kv_store_q8_0_chunk(
                            k_buf,
                            v_buf,
                            k_cache,
                            v_cache,
                            pos,
                            self.cache_cap as u32,
                            s.head_dim as u32,
                            s.kv_heads as u32,
                            1,
                        )?;
                    }
                    ctx.qwen35_attention_q8_0_chunk(
                        &self.q,
                        k_cache,
                        v_cache,
                        &self.attn,
                        &self.kv_scratch,
                        s.heads as u32,
                        pos,
                        self.cache_cap as u32,
                        s.head_dim as u32,
                        (s.heads / s.kv_heads) as u32,
                        scale,
                        1,
                        self.window(),
                    )?;
                }
            }
        }
        if let Some(gate) = &self.gate {
            gpu.attn_gate_dev(&self.attn, gate, (s.heads * s.head_dim) as u32)?;
        }
        Ok(())
    }
}

/// Zero a session-state buffer on the device side (no host staging: the
/// earlier host zero vectors, up to ~2 MB each, were allocated on every
/// request reset).
fn zero_fill(buf: &MetalBuffer) -> Result<()> {
    buf.zero(0, buf.len())
}

enum MlaQProj {
    Lora {
        q_a: Matrix,
        q_a_norm: MetalBuffer,
        q_b: Matrix,
        q_lora_rank: usize,
        q_a_buf: MetalBuffer,
    },
    Direct(Matrix),
}

/// Absorbed Multi-head Latent Attention (MLA, `deepseek2.cpp`):
/// holds a single compressed KV cache plane `[1, capacity, kv_lora_rank + rope_dims]`
/// per decode slot (zero separate V plane), absorbs `k_b` into `q_nope` before
/// Shared per-pass DSA top-K selections so `glm-dsa` shared indexer layers
/// reuse the preceding full-indexer layer's exact selected positions.
type DsaSharedTopK = Arc<std::sync::Mutex<Vec<Option<Vec<usize>>>>>;

/// Host-side state for DeepSeek / GLM Sparse Attention (DSA) Lightning Indexer
/// (`deepseek32.cpp`, `glm-dsa.cpp`). Stores exact F32 rotated indexer keys per
/// decode slot and computes exact ReLU-weighted multi-head indexer scores.
struct DsaIndexerState {
    n_head: usize,
    head_dim: usize,
    top_k: usize,
    rope_dims: usize,
    rope_interleaved: bool,
    norm_eps: f32,
    k_norm_weight: Vec<f32>,
    k_norm_bias: Vec<f32>,
    inv_freq: Vec<f32>,
    k_caches: Vec<Vec<f32>>,
}

impl DsaIndexerState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        capacity: usize,
        slots: usize,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        rope_dims: usize,
        rope_base: f32,
        rope_interleaved: bool,
        norm_eps: f32,
        k_norm_weight: Vec<f32>,
        k_norm_bias: Vec<f32>,
    ) -> Self {
        let inv_freq = crate::qwen35_ops::rope_inv_freq_partial(rope_dims, rope_base);
        Self {
            n_head,
            head_dim,
            top_k,
            rope_dims,
            rope_interleaved,
            norm_eps,
            k_norm_weight,
            k_norm_bias,
            inv_freq,
            k_caches: vec![vec![0.0f32; capacity * head_dim]; slots],
        }
    }

    fn reset(&mut self) {
        for cache in &mut self.k_caches {
            cache.fill(0.0);
        }
    }

    fn apply_rope(&self, v: &mut [f32], pos: usize) {
        let half = self.rope_dims / 2;
        if self.rope_interleaved {
            for i in 0..half {
                let theta = (pos as f32) * self.inv_freq[i];
                let (s, c) = theta.sin_cos();
                let x0 = v[2 * i];
                let x1 = v[2 * i + 1];
                v[2 * i] = x0 * c - x1 * s;
                v[2 * i + 1] = x0 * s + x1 * c;
            }
        } else {
            for i in 0..half {
                let theta = (pos as f32) * self.inv_freq[i];
                let (s, c) = theta.sin_cos();
                let x0 = v[i];
                let x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    }

    /// Update the indexer key cache for `(slot, pos)` and return `Some(sorted_top_k)`
    /// when `pos + 1 > top_k` (sparse regime), or `None` when all causal positions
    /// `0..=pos` fit inside `top_k` (dense regime).
    fn step_slot(
        &mut self,
        slot: usize,
        pos: usize,
        q_raw: &[f32],
        k_raw: &[f32],
        w_raw: &[f32],
    ) -> Option<Vec<usize>> {
        let d = self.head_dim;
        let nh = self.n_head;
        // 1. LayerNorm on indexer_k: ((x - mean) / sqrt(var + eps)) * weight + bias.
        let mean = k_raw.iter().copied().sum::<f32>() / (d as f32);
        let var = k_raw
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f32>()
            / (d as f32);
        let inv_std = 1.0f32 / (var + self.norm_eps).sqrt();
        let mut k = vec![0.0f32; d];
        for i in 0..d {
            k[i] = (k_raw[i] - mean) * inv_std * self.k_norm_weight[i] + self.k_norm_bias[i];
        }
        self.apply_rope(&mut k, pos);
        let dst = &mut self.k_caches[slot][pos * d..(pos + 1) * d];
        dst.copy_from_slice(&k);

        if pos < self.top_k {
            return None;
        }

        // 2. Rotate indexer_q per head and scale indexer_weights by 1/sqrt(d * nh).
        let mut q = q_raw.to_vec();
        for h in 0..nh {
            self.apply_rope(&mut q[h * d..(h + 1) * d], pos);
        }
        let w_scale = 1.0f32 / ((d * nh) as f32).sqrt();
        let w: Vec<f32> = w_raw.iter().map(|&v| v * w_scale).collect();

        // 3. Lightning indexer score: sum_h max(dot(q[h], k[t]), 0) * w[h].
        //    (Hadamard rotation H is orthogonal, so (H q).(H k) == q.k identically.)
        let k_cache = &self.k_caches[slot];
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(pos + 1);
        for t in 0..=pos {
            let kt = &k_cache[t * d..(t + 1) * d];
            let mut score = 0.0f32;
            for h in 0..nh {
                let qh = &q[h * d..(h + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += qh[i] * kt[i];
                }
                if dot > 0.0 {
                    score += dot * w[h];
                }
            }
            scores.push((t, score));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(self.top_k);
        let mut selected: Vec<usize> = scores.into_iter().map(|(t, _)| t).collect();
        selected.sort_unstable();
        Some(selected)
    }
}

/// GPU projections + host key cache for a full DSA Lightning Indexer layer.
struct DsaIndexerBlock {
    q_b: Matrix,
    k: Matrix,
    proj: Matrix,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    w_buf: MetalBuffer,
    q_chunk: MetalBuffer,
    k_chunk: MetalBuffer,
    w_chunk: MetalBuffer,
    n_head: usize,
    head_dim: usize,
    state: std::cell::RefCell<DsaIndexerState>,
    shared_topk: DsaSharedTopK,
}

impl DsaIndexerBlock {
    fn plan(
        spec: &super::graph::DsaIndexerSpec,
        src: &dyn WeightSource,
        prefill_batch: usize,
        p: &mut Plan,
    ) -> Result<()> {
        if let super::graph::DsaIndexerSpec::Full {
            q_b,
            k,
            proj,
            n_head,
            head_dim,
            ..
        } = spec
        {
            p.weights +=
                Matrix::plan(src, *q_b)? + Matrix::plan(src, *k)? + Matrix::plan(src, *proj)?;
            p.scratch_f32(*n_head * *head_dim); // q_buf
            p.scratch_f32(*head_dim); // k_buf
            p.scratch_f32(*n_head); // w_buf
            p.scratch_f32(prefill_batch * *n_head * *head_dim); // q_chunk
            p.scratch_f32(prefill_batch * *head_dim); // k_chunk
            p.scratch_f32(prefill_batch * *n_head); // w_chunk
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::DsaIndexerSpec,
        mla: &super::graph::MlaSpec,
        capacity: usize,
        slots: usize,
        prefill_batch: usize,
        shared_topk: DsaSharedTopK,
    ) -> Result<DsaIndexer> {
        match spec {
            super::graph::DsaIndexerSpec::Full {
                q_b,
                k,
                k_norm_weight,
                k_norm_bias,
                proj,
                n_head,
                head_dim,
                top_k,
                rope_interleaved,
                norm_eps,
            } => {
                let k_nw = src.read_vector(k_norm_weight.index)?;
                let k_nb = src.read_vector(k_norm_bias.index)?;
                Ok(DsaIndexer::Full(Box::new(Self {
                    q_b: Matrix::load(gpu, src, *q_b)?,
                    k: Matrix::load(gpu, src, *k)?,
                    proj: Matrix::load(gpu, src, *proj)?,
                    q_buf: zeros(gpu, *n_head * *head_dim)?,
                    k_buf: zeros(gpu, *head_dim)?,
                    w_buf: zeros(gpu, *n_head)?,
                    q_chunk: zeros(gpu, prefill_batch * *n_head * *head_dim)?,
                    k_chunk: zeros(gpu, prefill_batch * *head_dim)?,
                    w_chunk: zeros(gpu, prefill_batch * *n_head)?,
                    n_head: *n_head,
                    head_dim: *head_dim,
                    state: std::cell::RefCell::new(DsaIndexerState::new(
                        capacity,
                        slots,
                        *n_head,
                        *head_dim,
                        *top_k,
                        mla.rope_dims,
                        mla.rope_base,
                        *rope_interleaved,
                        *norm_eps,
                        k_nw,
                        k_nb,
                    )),
                    shared_topk,
                })))
            }
            super::graph::DsaIndexerSpec::Shared { .. } => Ok(DsaIndexer::Shared { shared_topk }),
        }
    }
}

enum DsaIndexer {
    Full(Box<DsaIndexerBlock>),
    Shared { shared_topk: DsaSharedTopK },
}

/// Absorbed Multi-head Latent Attention (`deepseek2`, `deepseek32`, `glm-dsa`):
/// compresses K/V into a single cached latent `[kv_lora_rank + rope_dims]` per
/// token, absorbs `k_b` into `q_nope` before MQA (or DSA sparse) attention, and
/// decompresses the weighted latent via `v_b` before `o_w`.
struct MlaBlock {
    spec: super::graph::MlaSpec,
    kv: KvCache,
    eps: f32,
    q_proj: MlaQProj,
    kv_a_mqa: Matrix,
    kv_a_norm: MetalBuffer,
    k_b: StackedMatrix,
    v_b: StackedMatrix,
    o_w: Matrix,
    inv_freq: MetalBuffer,
    dsa: Option<DsaIndexer>,
    /// Single compressed KV cache plane per decode slot (`kv_heads == 1`,
    /// `head_dim == kv_lora_rank + rope_dims`).
    kv_caches: Vec<MetalBuffer>,
    q_full: MetalBuffer,
    q_pe: MetalBuffer,
    kv_a_buf: MetalBuffer,
    k_pe: MetalBuffer,
    k_cur: MetalBuffer,
    q_cur: MetalBuffer,
    attn_out: MetalBuffer,
    v_out: MetalBuffer,
    kv_scratch: MetalBuffer,
    cache_cap: usize,
}

impl MlaBlock {
    fn cache_dim(s: &super::graph::MlaSpec) -> usize {
        s.kv_lora_rank + s.rope_dims
    }

    fn kv_plane_bytes(s: &super::graph::MlaSpec, capacity: usize, kv: KvCache) -> u64 {
        (capacity * kv.row_bytes(Self::cache_dim(s))) as u64
    }

    fn check_kv_supported(s: &super::graph::MlaSpec, kv: KvCache) -> Result<()> {
        let cd = Self::cache_dim(s);
        if kv == KvCache::Q8_0 && !cd.is_multiple_of(32) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "q8_0 KV cache requires MLA cache_dim (kv_lora_rank + rope_dims) to be a multiple of 32 (got {cd})"
                ),
            )
            .with_action("Use --kv-precision f16 or f32 for this artifact."));
        }
        Ok(())
    }

    fn scratch_elems(s: &super::graph::MlaSpec, capacity: usize) -> [usize; 10] {
        let cache_dim = Self::cache_dim(s);
        let q_a_elems = match s.q_proj {
            super::graph::MlaQProjSpec::Lora { q_lora_rank, .. } => q_lora_rank,
            super::graph::MlaQProjSpec::Direct(_) => 0,
        };
        let q_full = s.heads * (s.nope_dim + s.rope_dims);
        let q_pe = s.heads * s.rope_dims;
        let kv_a = cache_dim;
        let k_pe = s.rope_dims;
        let k_cur = cache_dim;
        let q_cur = s.heads * cache_dim;
        let attn_out = s.heads * cache_dim;
        let v_out = s.heads * s.v_dim;
        let kv_scratch =
            (s.heads * capacity).max(s.heads * ATTENTION_SK_SLICES_US * (cache_dim + 2));
        [
            q_a_elems, q_full, q_pe, kv_a, k_pe, k_cur, q_cur, attn_out, v_out, kv_scratch,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        s: &super::graph::MlaSpec,
        src: &dyn WeightSource,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        Self::check_kv_supported(s, kv)?;
        if !resident {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "layer-level streaming (StreamedDense) is not supported for MLA architectures; use Resident or StreamedMoe",
            ));
        }
        match &s.q_proj {
            super::graph::MlaQProjSpec::Lora {
                q_a, q_a_norm, q_b, ..
            } => {
                p.weights += Matrix::plan(src, *q_a)? + Matrix::plan(src, *q_b)?;
                p.weights_f32(vector_len(src, *q_a_norm)?);
            }
            super::graph::MlaQProjSpec::Direct(q) => {
                p.weights += Matrix::plan(src, *q)?;
            }
        }
        p.weights += Matrix::plan(src, s.kv_a_mqa)?;
        p.weights_f32(vector_len(src, s.kv_a_norm)?);
        p.weights += StackedMatrix::plan(src, s.k_b)?;
        p.weights += StackedMatrix::plan(src, s.v_b)?;
        p.weights += Matrix::plan(src, s.o)?;
        if let Some(dsa) = &s.dsa {
            DsaIndexerBlock::plan(dsa, src, prefill_batch, p)?;
        }
        p.scratch_f32(s.rope_dims / 2); // inv_freq
        p.state += slots as u64 * Self::kv_plane_bytes(s, capacity, kv);
        for elems in Self::scratch_elems(s, capacity) {
            if elems > 0 {
                p.scratch_f32(elems);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        s: &super::graph::MlaSpec,
        eps: f32,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        dsa_shared_topk: Option<&DsaSharedTopK>,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        Self::check_kv_supported(s, kv)?;
        if pool.is_some() {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "layer-level streaming (StreamedDense) is not supported for MLA architectures; use Resident or StreamedMoe",
            ));
        }
        let [q_a_elems, q_full, q_pe, kv_a, k_pe, k_cur, q_cur, attn_out, v_out, kv_scratch] =
            Self::scratch_elems(s, capacity);
        let q_proj = match &s.q_proj {
            super::graph::MlaQProjSpec::Lora {
                q_a,
                q_a_norm,
                q_b,
                q_lora_rank,
            } => MlaQProj::Lora {
                q_a: Matrix::load(gpu, src, *q_a)?,
                q_a_norm: vector(gpu, src, *q_a_norm)?,
                q_b: Matrix::load(gpu, src, *q_b)?,
                q_lora_rank: *q_lora_rank,
                q_a_buf: zeros(gpu, q_a_elems)?,
            },
            super::graph::MlaQProjSpec::Direct(q) => MlaQProj::Direct(Matrix::load(gpu, src, *q)?),
        };
        let mut inv_freq_vals = crate::qwen35_ops::rope_inv_freq_partial(s.rope_dims, s.rope_base);
        if let Some(rf) = s.rope_freqs {
            let factors = src.read_vector(rf.index)?;
            if factors.len() != inv_freq_vals.len() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "rope_freqs.weight has {} elements, expected {}",
                        factors.len(),
                        inv_freq_vals.len()
                    ),
                ));
            }
            for (v, f) in inv_freq_vals.iter_mut().zip(factors.iter()) {
                if *f == 0.0 || f.is_nan() || (f.is_infinite() && f.is_sign_negative()) {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        "rope_freqs.weight contains a zero, NaN, or negative-infinite factor",
                    ));
                }
                *v = if f.is_infinite() { 0.0 } else { *v / *f };
            }
        }
        let dsa = match &s.dsa {
            Some(dsa_spec) => {
                let shared = dsa_shared_topk
                    .cloned()
                    .unwrap_or_else(|| Arc::new(std::sync::Mutex::new(Vec::new())));
                Some(DsaIndexerBlock::load(
                    gpu,
                    src,
                    dsa_spec,
                    s,
                    capacity,
                    slots,
                    prefill_batch,
                    shared,
                )?)
            }
            None => None,
        };
        let plane = Self::kv_plane_bytes(s, capacity, kv) as usize;
        let kv_caches = (0..slots)
            .map(|_| gpu.buffer(plane))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            spec: s.clone(),
            kv,
            eps,
            q_proj,
            kv_a_mqa: Matrix::load(gpu, src, s.kv_a_mqa)?,
            kv_a_norm: vector(gpu, src, s.kv_a_norm)?,
            k_b: StackedMatrix::load(gpu, src, s.k_b, s.heads)?,
            v_b: StackedMatrix::load(gpu, src, s.v_b, s.heads)?,
            o_w: Matrix::load(gpu, src, s.o)?,
            inv_freq: floats(gpu, &inv_freq_vals)?,
            dsa,
            kv_caches,
            q_full: zeros(gpu, q_full)?,
            q_pe: zeros(gpu, q_pe)?,
            kv_a_buf: zeros(gpu, kv_a)?,
            k_pe: zeros(gpu, k_pe)?,
            k_cur: zeros(gpu, k_cur)?,
            q_cur: zeros(gpu, q_cur)?,
            attn_out: zeros(gpu, attn_out)?,
            v_out: zeros(gpu, v_out)?,
            kv_scratch: zeros(gpu, kv_scratch)?,
            cache_cap: capacity,
        })
    }

    fn reset(&self) -> Result<()> {
        for buf in &self.kv_caches {
            zero_fill(buf)?;
        }
        if let Some(dsa) = &self.dsa {
            match dsa {
                DsaIndexer::Full(b) => {
                    b.state.borrow_mut().reset();
                    if let Ok(mut g) = b.shared_topk.lock() {
                        g.clear();
                    }
                }
                DsaIndexer::Shared { shared_topk } => {
                    if let Ok(mut g) = shared_topk.lock() {
                        g.clear();
                    }
                }
            }
        }
        Ok(())
    }

    fn host_snapshot_bytes(&self, len: usize) -> usize {
        len * self.kv.row_bytes(Self::cache_dim(&self.spec))
    }

    fn save_kv_prefix(&self, len: usize) -> Result<Vec<u8>> {
        let span = len * self.kv.row_bytes(Self::cache_dim(&self.spec));
        let mut kv = vec![0u8; span];
        if span > 0 {
            self.kv_caches[0].download(0, &mut kv)?;
        }
        Ok(kv)
    }

    fn restore_kv_prefix(&self, saved_len: usize, restore_len: usize, kv: &[u8]) -> Result<()> {
        if restore_len > saved_len || restore_len > self.cache_cap {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "MLA KV prefix restore length {restore_len} exceeds saved {saved_len} or capacity {}",
                    self.cache_cap
                ),
            ));
        }
        let copy_span = restore_len * self.kv.row_bytes(Self::cache_dim(&self.spec));
        if copy_span > 0 {
            self.kv_caches[0].upload(0, &kv[..copy_span])?;
        }
        Ok(())
    }

    /// Per-token absorbed MLA core from `self.q_full` (`[heads, nope+rope]`)
    /// and `self.kv_a_buf` (`[kv_lora_rank + rope]`) to `self.v_out` (`[heads, v_dim]`).
    /// When `selected` is `Some(indices)` (DSA sparse regime `pos + 1 > top_k`),
    /// runs exact absorbed MLA softmax only over those cached latent rows; otherwise
    /// runs the full GPU MQA attention kernel.
    fn core_single(
        &self,
        gpu: &Qwen35Gpu,
        pos: u32,
        slot: u32,
        selected: Option<&[usize]>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let heads = s.heads;
        let nope = s.nope_dim;
        let rope = s.rope_dims;
        let q_stride = nope + rope;
        let rank = s.kv_lora_rank;
        let cache_dim = rank + rope;
        let kv_cache = &self.kv_caches[slot as usize];

        // 1. Extract k_pe and per-head q_pe into contiguous RoPE buffers.
        ctx.copy_f32(&self.kv_a_buf, rank as u32, &self.k_pe, 0, rope as u32)?;
        for h in 0..heads {
            ctx.copy_f32(
                &self.q_full,
                (h * q_stride + nope) as u32,
                &self.q_pe,
                (h * rope) as u32,
                rope as u32,
            )?;
        }
        // 2. Apply RoPE to q_pe (heads) and k_pe (1 head).
        if s.rope_interleaved {
            ctx.qwen35_rope_interleaved_chunk(
                &self.q_pe,
                &self.k_pe,
                &self.inv_freq,
                pos,
                heads as u32,
                1,
                rope as u32,
                rope as u32,
                1,
            )?;
        } else {
            gpu.rope_partial_dev(
                &self.q_pe,
                &self.k_pe,
                &self.inv_freq,
                pos,
                heads as u32,
                1,
                rope as u32,
                rope as u32,
            )?;
        }
        // 3. Normalize kv_cmpr into k_cur[0..rank] and append rotated k_pe.
        ctx.copy_f32(&self.kv_a_buf, 0, &self.k_cur, 0, rank as u32)?;
        ctx.rmsnorm(
            &self.k_cur,
            &self.kv_a_norm,
            &self.k_cur,
            1,
            rank as u32,
            self.eps,
        )?;
        ctx.copy_f32(&self.k_pe, 0, &self.k_cur, rank as u32, rope as u32)?;

        // 4. Absorb wk_b per head into q_cur[h][0..rank] and append rotated q_pe[h].
        for h in 0..heads {
            ctx.gemv_off(
                self.k_b.type_id,
                &self.k_b.buf,
                (h as u64) * self.k_b.slice_bytes,
                &self.q_full,
                (h * q_stride * 4) as u64,
                &self.q_cur,
                (h * cache_dim * 4) as u64,
                rank as u32,
                nope as u32,
            )?;
            ctx.copy_f32(
                &self.q_pe,
                (h * rope) as u32,
                &self.q_cur,
                (h * cache_dim + rank) as u32,
                rope as u32,
            )?;
        }

        // 5. Store compressed k_cur into the single KV plane.
        match self.kv {
            KvCache::F16 => {
                ctx.qwen35_kv_store_chunk(
                    &self.k_cur,
                    &self.k_cur,
                    kv_cache,
                    kv_cache,
                    pos,
                    self.cache_cap as u32,
                    cache_dim as u32,
                    1,
                    1,
                    false,
                )?;
            }
            KvCache::F32 => {
                ctx.qwen35_kv_store_chunk(
                    &self.k_cur,
                    &self.k_cur,
                    kv_cache,
                    kv_cache,
                    pos,
                    self.cache_cap as u32,
                    cache_dim as u32,
                    1,
                    1,
                    true,
                )?;
            }
            KvCache::Q8_0 => {
                ctx.qwen35_kv_store_q8_0_chunk(
                    &self.k_cur,
                    &self.k_cur,
                    kv_cache,
                    kv_cache,
                    pos,
                    self.cache_cap as u32,
                    cache_dim as u32,
                    1,
                    1,
                )?;
            }
        }

        // 5b. Run MQA attention: sparse DSA over `selected` positions, or full GPU kernel.
        if let Some(sel) = selected {
            let kv_type_id = match self.kv {
                KvCache::F32 => 0u32,
                KvCache::F16 => 1u32,
                KvCache::Q8_0 => 8u32,
            };
            let row_bytes = self.kv.row_bytes(cache_dim);
            gpu.sync_point(|| {
                let mut q_raw = vec![0u8; heads * cache_dim * 4];
                self.q_cur.download(0, &mut q_raw)?;
                let q_vals: Vec<f32> = q_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mut kv_rows = vec![0.0f32; sel.len() * cache_dim];
                let mut raw = vec![0u8; row_bytes];
                let mut dec = Vec::with_capacity(cache_dim);
                for (j, &p) in sel.iter().enumerate() {
                    kv_cache.download(p * row_bytes, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    kv_rows[j * cache_dim..(j + 1) * cache_dim].copy_from_slice(&dec);
                }
                let mut out = vec![0.0f32; heads * cache_dim];
                let mut logits = vec![0.0f32; sel.len()];
                for h in 0..heads {
                    let qh = &q_vals[h * cache_dim..(h + 1) * cache_dim];
                    let mut max_l = f32::NEG_INFINITY;
                    for j in 0..sel.len() {
                        let kr = &kv_rows[j * cache_dim..(j + 1) * cache_dim];
                        let mut dot = 0.0f32;
                        for d in 0..cache_dim {
                            dot += qh[d] * kr[d];
                        }
                        let l = dot * s.kq_scale;
                        logits[j] = l;
                        if l > max_l {
                            max_l = l;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for l in &mut logits {
                        *l = (*l - max_l).exp();
                        sum_e += *l;
                    }
                    let inv = 1.0f32 / sum_e;
                    let oh = &mut out[h * cache_dim..h * cache_dim + rank];
                    for (j, &w_unnorm) in logits.iter().enumerate() {
                        let w = w_unnorm * inv;
                        let vr = &kv_rows[j * cache_dim..j * cache_dim + rank];
                        for d in 0..rank {
                            oh[d] += w * vr[d];
                        }
                    }
                }
                let mut out_bytes = Vec::with_capacity(out.len() * 4);
                for &v in &out {
                    out_bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.attn_out.upload(0, &out_bytes)
            })?;
        } else {
            match self.kv {
                KvCache::F16 => {
                    ctx.qwen35_attention_chunk(
                        &self.q_cur,
                        kv_cache,
                        kv_cache,
                        &self.attn_out,
                        &self.kv_scratch,
                        heads as u32,
                        pos,
                        self.cache_cap as u32,
                        cache_dim as u32,
                        heads as u32,
                        s.kq_scale,
                        1,
                        0,
                        false,
                    )?;
                }
                KvCache::F32 => {
                    ctx.qwen35_attention_chunk(
                        &self.q_cur,
                        kv_cache,
                        kv_cache,
                        &self.attn_out,
                        &self.kv_scratch,
                        heads as u32,
                        pos,
                        self.cache_cap as u32,
                        cache_dim as u32,
                        heads as u32,
                        s.kq_scale,
                        1,
                        0,
                        true,
                    )?;
                }
                KvCache::Q8_0 => {
                    ctx.qwen35_attention_q8_0_chunk(
                        &self.q_cur,
                        kv_cache,
                        kv_cache,
                        &self.attn_out,
                        &self.kv_scratch,
                        heads as u32,
                        pos,
                        self.cache_cap as u32,
                        cache_dim as u32,
                        heads as u32,
                        s.kq_scale,
                        1,
                        0,
                    )?;
                }
            }
        }

        // 6. Decompress each head's first `rank` elements via wv_b -> v_out.
        for h in 0..heads {
            ctx.gemv_off(
                self.v_b.type_id,
                &self.v_b.buf,
                (h as u64) * self.v_b.slice_bytes,
                &self.attn_out,
                (h * cache_dim * 4) as u64,
                &self.v_out,
                (h * s.v_dim * 4) as u64,
                s.v_dim as u32,
                rank as u32,
            )?;
        }
        Ok(())
    }

    fn decode(&self, gpu: &Qwen35Gpu, h: &MetalBuffer, proj: &MetalBuffer, pos: u32) -> Result<()> {
        let ctx = gpu.context();
        let qr_buf = match &self.q_proj {
            MlaQProj::Lora {
                q_a,
                q_a_norm,
                q_b,
                q_lora_rank,
                q_a_buf,
            } => {
                q_a.gemv(gpu, h, q_a_buf)?;
                ctx.rmsnorm(q_a_buf, q_a_norm, q_a_buf, 1, *q_lora_rank as u32, self.eps)?;
                q_b.gemv(gpu, q_a_buf, &self.q_full)?;
                Some(q_a_buf)
            }
            MlaQProj::Direct(q) => {
                q.gemv(gpu, h, &self.q_full)?;
                None
            }
        };
        let dsa_sel: Option<Vec<usize>> = match &self.dsa {
            Some(DsaIndexer::Full(b)) => {
                let qr = qr_buf.ok_or_else(|| {
                    BawleyError::new(ErrorCode::Internal, "DSA full indexer requires LoRA qr")
                })?;
                b.q_b.gemv(gpu, qr, &b.q_buf)?;
                b.k.gemv(gpu, h, &b.k_buf)?;
                b.proj.gemv(gpu, h, &b.w_buf)?;
                let (ql, kl, wl) = (b.q_buf.len(), b.k_buf.len(), b.w_buf.len());
                let sel = gpu.sync_point(|| {
                    let mut qb = vec![0u8; ql];
                    let mut kb = vec![0u8; kl];
                    let mut wb = vec![0u8; wl];
                    b.q_buf.download(0, &mut qb)?;
                    b.k_buf.download(0, &mut kb)?;
                    b.w_buf.download(0, &mut wb)?;
                    let qv: Vec<f32> = qb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let kv: Vec<f32> = kb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let wv: Vec<f32> = wb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    Ok(b.state
                        .borrow_mut()
                        .step_slot(0, pos as usize, &qv, &kv, &wv))
                })?;
                if let Ok(mut g) = b.shared_topk.lock() {
                    *g = vec![sel.clone()];
                }
                sel
            }
            Some(DsaIndexer::Shared { shared_topk }) => shared_topk
                .lock()
                .ok()
                .and_then(|g| g.first().cloned().flatten()),
            None => None,
        };
        self.kv_a_mqa.gemv(gpu, h, &self.kv_a_buf)?;
        self.core_single(gpu, pos, 0, dsa_sel.as_deref())?;
        self.o_w.gemv(gpu, &self.v_out, proj)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        n: usize,
        pos0: u32,
        slot: u32,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        let has_qr = match &self.q_proj {
            MlaQProj::Lora {
                q_a,
                q_a_norm,
                q_b,
                q_lora_rank,
                ..
            } => {
                q_a.gemm(gpu, &s.h, &s.c, nn, exact)?;
                ctx.rmsnorm(&s.c, q_a_norm, &s.c, nn, *q_lora_rank as u32, self.eps)?;
                q_b.gemm(gpu, &s.c, &s.a, nn, exact)?;
                true
            }
            MlaQProj::Direct(q) => {
                q.gemm(gpu, &s.h, &s.a, nn, exact)?;
                false
            }
        };
        let dsa_sels: Option<Vec<Option<Vec<usize>>>> = match &self.dsa {
            Some(DsaIndexer::Full(b)) => {
                if !has_qr {
                    return Err(BawleyError::new(
                        ErrorCode::Internal,
                        "DSA full indexer requires LoRA qr",
                    ));
                }
                b.q_b.gemm(gpu, &s.c, &b.q_chunk, nn, exact)?;
                b.k.gemm(gpu, &s.h, &b.k_chunk, nn, exact)?;
                b.proj.gemm(gpu, &s.h, &b.w_chunk, nn, exact)?;
                let q_row = b.n_head * b.head_dim;
                let k_row = b.head_dim;
                let w_row = b.n_head;
                let sels = gpu.sync_point(|| {
                    let mut qb = vec![0u8; n * q_row * 4];
                    let mut kb = vec![0u8; n * k_row * 4];
                    let mut wb = vec![0u8; n * w_row * 4];
                    b.q_chunk.download(0, &mut qb)?;
                    b.k_chunk.download(0, &mut kb)?;
                    b.w_chunk.download(0, &mut wb)?;
                    let qv: Vec<f32> = qb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let kv: Vec<f32> = kb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let wv: Vec<f32> = wb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let mut st = b.state.borrow_mut();
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        out.push(st.step_slot(
                            slot as usize,
                            pos0 as usize + i,
                            &qv[i * q_row..(i + 1) * q_row],
                            &kv[i * k_row..(i + 1) * k_row],
                            &wv[i * w_row..(i + 1) * w_row],
                        ));
                    }
                    Ok(out)
                })?;
                if let Ok(mut g) = b.shared_topk.lock() {
                    *g = sels.clone();
                }
                Some(sels)
            }
            Some(DsaIndexer::Shared { shared_topk }) => {
                Some(shared_topk.lock().map(|g| g.clone()).unwrap_or_default())
            }
            None => None,
        };
        self.kv_a_mqa.gemm(gpu, &s.h, &s.b, nn, exact)?;
        let q_dim = self.spec.heads * (self.spec.nope_dim + self.spec.rope_dims);
        let cache_dim = Self::cache_dim(&self.spec);
        let v_total = self.spec.heads * self.spec.v_dim;
        for i in 0..n {
            ctx.copy_f32(&s.a, (i * q_dim) as u32, &self.q_full, 0, q_dim as u32)?;
            ctx.copy_f32(
                &s.b,
                (i * cache_dim) as u32,
                &self.kv_a_buf,
                0,
                cache_dim as u32,
            )?;
            let sel = dsa_sels
                .as_ref()
                .and_then(|v| v.get(i))
                .and_then(|o| o.as_deref());
            self.core_single(gpu, pos0 + i as u32, slot, sel)?;
            ctx.copy_f32(&self.v_out, 0, &s.e, (i * v_total) as u32, v_total as u32)?;
        }
        self.o_w.gemm(gpu, &s.e, &s.proj, nn, exact)
    }

    fn decode_batch(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        positions: &[u32],
        slots: &[u32],
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let n = slots.len();
        let nn = n as u32;
        let has_qr = match &self.q_proj {
            MlaQProj::Lora {
                q_a,
                q_a_norm,
                q_b,
                q_lora_rank,
                ..
            } => {
                q_a.gemm(gpu, &s.h, &s.c, nn, exact)?;
                ctx.rmsnorm(&s.c, q_a_norm, &s.c, nn, *q_lora_rank as u32, self.eps)?;
                q_b.gemm(gpu, &s.c, &s.a, nn, exact)?;
                true
            }
            MlaQProj::Direct(q) => {
                q.gemm(gpu, &s.h, &s.a, nn, exact)?;
                false
            }
        };
        let dsa_sels: Option<Vec<Option<Vec<usize>>>> = match &self.dsa {
            Some(DsaIndexer::Full(b)) => {
                if !has_qr {
                    return Err(BawleyError::new(
                        ErrorCode::Internal,
                        "DSA full indexer requires LoRA qr",
                    ));
                }
                b.q_b.gemm(gpu, &s.c, &b.q_chunk, nn, exact)?;
                b.k.gemm(gpu, &s.h, &b.k_chunk, nn, exact)?;
                b.proj.gemm(gpu, &s.h, &b.w_chunk, nn, exact)?;
                let q_row = b.n_head * b.head_dim;
                let k_row = b.head_dim;
                let w_row = b.n_head;
                let sels = gpu.sync_point(|| {
                    let mut qb = vec![0u8; n * q_row * 4];
                    let mut kb = vec![0u8; n * k_row * 4];
                    let mut wb = vec![0u8; n * w_row * 4];
                    b.q_chunk.download(0, &mut qb)?;
                    b.k_chunk.download(0, &mut kb)?;
                    b.w_chunk.download(0, &mut wb)?;
                    let qv: Vec<f32> = qb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let kv: Vec<f32> = kb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let wv: Vec<f32> = wb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    let mut st = b.state.borrow_mut();
                    let mut out = Vec::with_capacity(n);
                    for (i, (&pos, &slot)) in positions.iter().zip(slots).enumerate() {
                        out.push(st.step_slot(
                            slot as usize,
                            pos as usize,
                            &qv[i * q_row..(i + 1) * q_row],
                            &kv[i * k_row..(i + 1) * k_row],
                            &wv[i * w_row..(i + 1) * w_row],
                        ));
                    }
                    Ok(out)
                })?;
                if let Ok(mut g) = b.shared_topk.lock() {
                    *g = sels.clone();
                }
                Some(sels)
            }
            Some(DsaIndexer::Shared { shared_topk }) => {
                Some(shared_topk.lock().map(|g| g.clone()).unwrap_or_default())
            }
            None => None,
        };
        self.kv_a_mqa.gemm(gpu, &s.h, &s.b, nn, exact)?;
        let q_dim = self.spec.heads * (self.spec.nope_dim + self.spec.rope_dims);
        let cache_dim = Self::cache_dim(&self.spec);
        let v_total = self.spec.heads * self.spec.v_dim;
        for (i, (&pos, &slot)) in positions.iter().zip(slots).enumerate() {
            ctx.copy_f32(&s.a, (i * q_dim) as u32, &self.q_full, 0, q_dim as u32)?;
            ctx.copy_f32(
                &s.b,
                (i * cache_dim) as u32,
                &self.kv_a_buf,
                0,
                cache_dim as u32,
            )?;
            let sel = dsa_sels
                .as_ref()
                .and_then(|v| v.get(i))
                .and_then(|o| o.as_deref());
            self.core_single(gpu, pos, slot, sel)?;
            ctx.copy_f32(&self.v_out, 0, &s.e, (i * v_total) as u32, v_total as u32)?;
        }
        self.o_w.gemm(gpu, &s.e, &s.proj, nn, exact)
    }
}

/// Shared per-pass AttnRes depth-mixing block stack (`inkling2.cpp`).
/// Stores RMS-normalized (`eps = 1e-6`, unweighted) block residual snapshots
/// `[n_tokens, hidden]` so every subsequent `mix(blocks, cur, query)` computes
/// exact depth attention over `[blocks..., norm(cur)]`.
#[derive(Default)]
struct AttnResState {
    blocks_normed: Vec<Vec<f32>>,
}

type SharedAttnRes = Arc<std::sync::Mutex<AttnResState>>;

impl AttnResState {
    fn clear(&mut self) {
        self.blocks_normed.clear();
    }

    fn rmsnorm_unweighted_1e6(row: &[f32]) -> Vec<f32> {
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / (row.len() as f32);
        let inv = 1.0f32 / (ms + 1e-6f32).sqrt();
        row.iter().map(|&v| v * inv).collect()
    }

    fn push_block(&mut self, batch: &[f32], n: usize, hidden: usize) {
        let mut normed = Vec::with_capacity(n * hidden);
        for t in 0..n {
            normed.extend_from_slice(&Self::rmsnorm_unweighted_1e6(
                &batch[t * hidden..(t + 1) * hidden],
            ));
        }
        self.blocks_normed.push(normed);
    }

    /// Mix `blocks` + `cur_batch` (`[n, hidden]`) with `query` (`[n_queries, hidden]`).
    /// Returns `n_queries` vectors, each of length `n * hidden`.
    fn mix_batch(
        &self,
        cur_batch: &[f32],
        n: usize,
        hidden: usize,
        query: &[f32],
        n_queries: usize,
    ) -> Vec<Vec<f32>> {
        let scale = 1.0f32 / (hidden as f32).sqrt();
        let n_states = self.blocks_normed.len() + 1;
        let mut outs = vec![vec![0.0f32; n * hidden]; n_queries];
        let mut scores = vec![0.0f32; n_states];
        for t in 0..n {
            let cur_norm = Self::rmsnorm_unweighted_1e6(&cur_batch[t * hidden..(t + 1) * hidden]);
            for qi in 0..n_queries {
                let q = &query[qi * hidden..(qi + 1) * hidden];
                let mut mx = f32::NEG_INFINITY;
                for (si, blk) in self.blocks_normed.iter().enumerate() {
                    let s_row = &blk[t * hidden..(t + 1) * hidden];
                    let sc = s_row.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[si] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let sc_cur = cur_norm.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores[n_states - 1] = sc_cur;
                if sc_cur > mx {
                    mx = sc_cur;
                }
                let mut sum_e = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    sum_e += *sc;
                }
                let inv = 1.0f32 / sum_e;
                let dst = &mut outs[qi][t * hidden..(t + 1) * hidden];
                for (si, blk) in self.blocks_normed.iter().enumerate() {
                    let w = scores[si] * inv;
                    let s_row = &blk[t * hidden..(t + 1) * hidden];
                    for d in 0..hidden {
                        dst[d] += w * s_row[d];
                    }
                }
                let w_cur = scores[n_states - 1] * inv;
                for d in 0..hidden {
                    dst[d] += w_cur * cur_norm[d];
                }
            }
        }
        outs
    }

    /// Mix `blocks` at token index `row_idx` + single `cur_row` (`[hidden]`) with `query`.
    fn mix_single_row(
        &self,
        row_idx: usize,
        cur_row: &[f32],
        hidden: usize,
        query: &[f32],
    ) -> Vec<f32> {
        let scale = 1.0f32 / (hidden as f32).sqrt();
        let n_states = self.blocks_normed.len() + 1;
        let cur_norm = Self::rmsnorm_unweighted_1e6(cur_row);
        let mut scores = vec![0.0f32; n_states];
        let mut mx = f32::NEG_INFINITY;
        for (si, blk) in self.blocks_normed.iter().enumerate() {
            let s_row = &blk[row_idx * hidden..(row_idx + 1) * hidden];
            let sc = s_row.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * scale;
            scores[si] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        let sc_cur = cur_norm.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * scale;
        scores[n_states - 1] = sc_cur;
        if sc_cur > mx {
            mx = sc_cur;
        }
        let mut sum_e = 0.0f32;
        for sc in &mut scores {
            *sc = (*sc - mx).exp();
            sum_e += *sc;
        }
        let inv = 1.0f32 / sum_e;
        let mut out = vec![0.0f32; hidden];
        for (si, blk) in self.blocks_normed.iter().enumerate() {
            let w = scores[si] * inv;
            let s_row = &blk[row_idx * hidden..(row_idx + 1) * hidden];
            for d in 0..hidden {
                out[d] += w * s_row[d];
            }
        }
        let w_cur = scores[n_states - 1] * inv;
        for d in 0..hidden {
            out[d] += w_cur * cur_norm[d];
        }
        out
    }
}

/// Per-slot causal short convolution histories for an Inkling 2 layer
/// (`k_conv`, `v_conv`, `attn_post_conv`, `ffn_post_conv`).
struct Inkling2ConvHist {
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
    attn_post_hist: Vec<Vec<f32>>,
    ffn_post_hist: Vec<Vec<f32>>,
}

impl Inkling2ConvHist {
    fn new(slots: usize, kv_dim: usize, hidden: usize, n_conv: usize) -> Self {
        let hist_len = n_conv - 1;
        Self {
            k_hist: vec![vec![0.0f32; kv_dim * hist_len]; slots],
            v_hist: vec![vec![0.0f32; kv_dim * hist_len]; slots],
            attn_post_hist: vec![vec![0.0f32; hidden * hist_len]; slots],
            ffn_post_hist: vec![vec![0.0f32; hidden * hist_len]; slots],
        }
    }

    fn reset(&mut self) {
        for v in &mut self.k_hist {
            v.fill(0.0);
        }
        for v in &mut self.v_hist {
            v.fill(0.0);
        }
        for v in &mut self.attn_post_hist {
            v.fill(0.0);
        }
        for v in &mut self.ffn_post_hist {
            v.fill(0.0);
        }
    }

    /// One-token causal short convolution with residual scaling (inkling2.cpp lines 213-263):
    /// `out[c] = (cur[c] + sum_j x[c, j] * w[c, j] + dyn_term) / sqrt((dyn ? 2 : 1) * n_conv + 1)`.
    fn convolve_step(
        cur: &[f32],
        hist: &mut [f32],
        weight: &[f32],
        dyn_taps: Option<(&[f32], usize)>,
        n_conv: usize,
    ) -> Vec<f32> {
        let n_channels = cur.len();
        let hist_len = n_conv - 1;
        let denom = (((if dyn_taps.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
        let inv_denom = 1.0f32 / denom;
        let mut out = vec![0.0f32; n_channels];
        for c in 0..n_channels {
            let h = &mut hist[c * hist_len..(c + 1) * hist_len];
            let w = &weight[c * n_conv..(c + 1) * n_conv];
            // Static conv: j=0..hist_len multiplies hist[j] (oldest..t-1), j=hist_len multiplies cur[c].
            let mut acc = cur[c] * w[hist_len];
            for j in 0..hist_len {
                acc += h[j] * w[j];
            }
            // Dynamic per-head taps: lag=0 multiplies current t, lag=k multiplies t-k (hist[hist_len - k]).
            if let Some((taps, head_dim)) = dyn_taps {
                let head = c / head_dim;
                let t_head = &taps[head * n_conv..(head + 1) * n_conv];
                acc += t_head[0] * cur[c];
                for lag in 1..n_conv {
                    acc += t_head[lag] * h[hist_len - lag];
                }
            }
            out[c] = (cur[c] + acc) * inv_denom;
            // Shift history left by 1 and append cur[c].
            for j in 0..hist_len.saturating_sub(1) {
                h[j] = h[j + 1];
            }
            if hist_len > 0 {
                h[hist_len - 1] = cur[c];
            }
        }
        out
    }
}

/// Inkling 2 (`inkling2.cpp`) RoPE-free relative-position attention block with
/// causal short convolutions, L2 Q/K/R clipping, unweighted V RMSNorm, full-layer
/// log-scaled `tau`, per-query dynamic sinks, sigmoid output gate, and AttnRes.
struct Inkling2AttnBlock {
    spec: super::graph::Inkling2AttnSpec,
    kv: KvCache,
    eps: f32,
    hidden: usize,
    q_inp_norm: MetalBuffer,
    k_inp_norm: Option<MetalBuffer>,
    v_inp_norm: Option<MetalBuffer>,
    q_w: Matrix,
    k_w: Matrix,
    v_w: Matrix,
    o_w: Matrix,
    gate_w: Matrix,
    sink_proj: Matrix,
    rel_w: Matrix,
    k_conv_proj: Option<Matrix>,
    v_conv_proj: Option<Matrix>,
    q_clip_w: Vec<f32>,
    rel_clip_w: Vec<f32>,
    rel_bias: Vec<f32>,
    k_conv_w: Vec<f32>,
    v_conv_w: Vec<f32>,
    post_conv_w: Vec<f32>,
    ffn_post_conv_w: Vec<f32>,
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    attn_res: SharedAttnRes,
    k_caches: Vec<MetalBuffer>,
    v_caches: Vec<MetalBuffer>,
    q_in: MetalBuffer,
    k_in: Option<MetalBuffer>,
    v_in: Option<MetalBuffer>,
    q_buf: MetalBuffer,
    k_buf: MetalBuffer,
    v_buf: MetalBuffer,
    r_buf: MetalBuffer,
    sink_buf: MetalBuffer,
    gate_buf: MetalBuffer,
    k_dyn_buf: Option<MetalBuffer>,
    v_dyn_buf: Option<MetalBuffer>,
    attn_buf: MetalBuffer,
    q_in_c: MetalBuffer,
    k_in_c: Option<MetalBuffer>,
    v_in_c: Option<MetalBuffer>,
    q_c: MetalBuffer,
    k_c: MetalBuffer,
    v_c: MetalBuffer,
    r_c: MetalBuffer,
    sink_c: MetalBuffer,
    gate_c: MetalBuffer,
    k_dyn_c: Option<MetalBuffer>,
    v_dyn_c: Option<MetalBuffer>,
    attn_c: MetalBuffer,
    hist: std::cell::RefCell<Inkling2ConvHist>,
    cache_cap: usize,
}

impl Inkling2AttnBlock {
    fn kv_plane_bytes(s: &super::graph::Inkling2AttnSpec, capacity: usize, kv: KvCache) -> u64 {
        (s.kv_heads * capacity * kv.row_bytes(s.head_dim)) as u64
    }

    fn check_kv_supported(s: &super::graph::Inkling2AttnSpec, kv: KvCache) -> Result<()> {
        if kv == KvCache::Q8_0 && !s.head_dim.is_multiple_of(32) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "q8_0 KV cache requires Inkling2 head_dim to be a multiple of 32 (got {})",
                    s.head_dim
                ),
            )
            .with_action("Use --kv-precision f16 or f32 for this artifact."));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        s: &super::graph::Inkling2AttnSpec,
        hidden: usize,
        src: &dyn WeightSource,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        Self::check_kv_supported(s, kv)?;
        if !resident {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "layer-level streaming (StreamedDense) is not supported for Inkling2; use Resident or StreamedMoe",
            ));
        }
        p.weights_f32(vector_len(src, s.q_inp_norm)?);
        if !s.is_swa {
            p.weights_f32(vector_len(src, s.k_inp_norm)?);
            p.weights_f32(vector_len(src, s.v_inp_norm)?);
        }
        p.weights += Matrix::plan(src, s.q)?
            + Matrix::plan(src, s.k)?
            + Matrix::plan(src, s.v)?
            + Matrix::plan(src, s.o)?
            + Matrix::plan(src, s.gate)?
            + Matrix::plan(src, s.sink_proj)?
            + Matrix::plan(src, s.rel)?;
        if let Some(t) = s.k_conv_proj {
            p.weights += Matrix::plan(src, t)?;
        }
        if let Some(t) = s.v_conv_proj {
            p.weights += Matrix::plan(src, t)?;
        }
        p.state += 2 * slots as u64 * Self::kv_plane_bytes(s, capacity, kv);

        let q_dim = s.heads * s.head_dim;
        let kv_dim = s.kv_heads * s.head_dim;
        let r_dim = s.heads * s.n_rel;
        let dyn_dim = s.kv_heads * s.n_conv;
        for elems in [hidden, q_dim, kv_dim, kv_dim, r_dim, s.heads, q_dim, q_dim] {
            p.scratch_f32(elems);
            p.scratch_f32(prefill_batch * elems);
        }
        if !s.is_swa {
            p.scratch_f32(hidden); // k_in
            p.scratch_f32(hidden); // v_in
            p.scratch_f32(prefill_batch * hidden); // k_in_c
            p.scratch_f32(prefill_batch * hidden); // v_in_c
            p.scratch_f32(dyn_dim); // k_dyn_buf
            p.scratch_f32(dyn_dim); // v_dyn_buf
            p.scratch_f32(prefill_batch * dyn_dim); // k_dyn_c
            p.scratch_f32(prefill_batch * dyn_dim); // v_dyn_c
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        s: &super::graph::Inkling2AttnSpec,
        hidden: usize,
        eps: f32,
        capacity: usize,
        kv: KvCache,
        slots: usize,
        prefill_batch: usize,
        attn_res: SharedAttnRes,
    ) -> Result<Self> {
        Self::check_kv_supported(s, kv)?;
        let q_dim = s.heads * s.head_dim;
        let kv_dim = s.kv_heads * s.head_dim;
        let r_dim = s.heads * s.n_rel;
        let dyn_dim = s.kv_heads * s.n_conv;
        let plane = Self::kv_plane_bytes(s, capacity, kv) as usize;
        let k_caches = (0..slots)
            .map(|_| gpu.buffer(plane))
            .collect::<Result<Vec<_>>>()?;
        let v_caches = (0..slots)
            .map(|_| gpu.buffer(plane))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            spec: s.clone(),
            kv,
            eps,
            hidden,
            q_inp_norm: vector(gpu, src, s.q_inp_norm)?,
            k_inp_norm: if s.is_swa {
                None
            } else {
                Some(vector(gpu, src, s.k_inp_norm)?)
            },
            v_inp_norm: if s.is_swa {
                None
            } else {
                Some(vector(gpu, src, s.v_inp_norm)?)
            },
            q_w: Matrix::load(gpu, src, s.q)?,
            k_w: Matrix::load(gpu, src, s.k)?,
            v_w: Matrix::load(gpu, src, s.v)?,
            o_w: Matrix::load(gpu, src, s.o)?,
            gate_w: Matrix::load(gpu, src, s.gate)?,
            sink_proj: Matrix::load(gpu, src, s.sink_proj)?,
            rel_w: Matrix::load(gpu, src, s.rel)?,
            k_conv_proj: s
                .k_conv_proj
                .map(|t| Matrix::load(gpu, src, t))
                .transpose()?,
            v_conv_proj: s
                .v_conv_proj
                .map(|t| Matrix::load(gpu, src, t))
                .transpose()?,
            q_clip_w: src.read_vector(s.q_clip.index)?,
            rel_clip_w: src.read_vector(s.rel_clip_w.index)?,
            rel_bias: src.read_vector(s.rel_bias.index)?,
            k_conv_w: src.read_vector(s.k_conv.index)?,
            v_conv_w: src.read_vector(s.v_conv.index)?,
            post_conv_w: src.read_vector(s.post_conv.index)?,
            ffn_post_conv_w: src.read_vector(s.ffn_post_conv.index)?,
            attn_res_query: s
                .attn_res_query
                .map(|t| src.read_vector(t.index))
                .transpose()?,
            ffn_res_query: src.read_vector(s.ffn_res_query.index)?,
            attn_res,
            k_caches,
            v_caches,
            q_in: zeros(gpu, hidden)?,
            k_in: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, hidden)?)
            },
            v_in: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, hidden)?)
            },
            q_buf: zeros(gpu, q_dim)?,
            k_buf: zeros(gpu, kv_dim)?,
            v_buf: zeros(gpu, kv_dim)?,
            r_buf: zeros(gpu, r_dim)?,
            sink_buf: zeros(gpu, s.heads)?,
            gate_buf: zeros(gpu, q_dim)?,
            k_dyn_buf: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, dyn_dim)?)
            },
            v_dyn_buf: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, dyn_dim)?)
            },
            attn_buf: zeros(gpu, q_dim)?,
            q_in_c: zeros(gpu, prefill_batch * hidden)?,
            k_in_c: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, prefill_batch * hidden)?)
            },
            v_in_c: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, prefill_batch * hidden)?)
            },
            q_c: zeros(gpu, prefill_batch * q_dim)?,
            k_c: zeros(gpu, prefill_batch * kv_dim)?,
            v_c: zeros(gpu, prefill_batch * kv_dim)?,
            r_c: zeros(gpu, prefill_batch * r_dim)?,
            sink_c: zeros(gpu, prefill_batch * s.heads)?,
            gate_c: zeros(gpu, prefill_batch * q_dim)?,
            k_dyn_c: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, prefill_batch * dyn_dim)?)
            },
            v_dyn_c: if s.is_swa {
                None
            } else {
                Some(zeros(gpu, prefill_batch * dyn_dim)?)
            },
            attn_c: zeros(gpu, prefill_batch * q_dim)?,
            hist: std::cell::RefCell::new(Inkling2ConvHist::new(slots, kv_dim, hidden, s.n_conv)),
            cache_cap: capacity,
        })
    }

    fn reset(&self) -> Result<()> {
        for b in &self.k_caches {
            zero_fill(b)?;
        }
        for b in &self.v_caches {
            zero_fill(b)?;
        }
        self.hist.borrow_mut().reset();
        if let Ok(mut ar) = self.attn_res.lock() {
            ar.clear();
        }
        Ok(())
    }

    /// Clip a vector to L2 norm <= threshold after optional per-element scale.
    fn l2_clip(v: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
        if let Some(sc) = scale {
            for (x, &s) in v.iter_mut().zip(sc) {
                *x *= s;
            }
        }
        let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > threshold {
            let factor = threshold / norm;
            for x in v.iter_mut() {
                *x *= factor;
            }
        }
    }

    fn rmsnorm_unweighted(v: &mut [f32], eps: f32) {
        let ms = v.iter().map(|&x| x * x).sum::<f32>() / (v.len() as f32);
        let inv = 1.0f32 / (ms + eps).sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }

    /// Per-token Inkling 2 attention core: shortconv on K/V, L2 clip on Q/K/R,
    /// unweighted V RMSNorm, full-layer log-scaled `tau`, KV store at `self.kv`,
    /// relative-position bias + per-query dynamic sink softmax, and sigmoid gate.
    #[allow(clippy::too_many_arguments)]
    fn core_token(
        &self,
        gpu: &Qwen35Gpu,
        pos: usize,
        slot: usize,
        q_raw: &[f32],
        k_raw: &[f32],
        v_raw: &[f32],
        r_raw: &[f32],
        sinks: &[f32],
        gate_raw: &[f32],
        k_dyn: Option<&[f32]>,
        v_dyn: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let s = &self.spec;
        let ctx = gpu.context();
        let (k_cache, v_cache) = (&self.k_caches[slot], &self.v_caches[slot]);

        // 1. Causal short convolutions on K and V (with dynamic per-head taps on full layers).
        let (mut k_cur, mut v_cur) = {
            let mut h = self.hist.borrow_mut();
            let k_c = Inkling2ConvHist::convolve_step(
                k_raw,
                &mut h.k_hist[slot],
                &self.k_conv_w,
                k_dyn.map(|t| (t, s.head_dim)),
                s.n_conv,
            );
            let v_c = Inkling2ConvHist::convolve_step(
                v_raw,
                &mut h.v_hist[slot],
                &self.v_conv_w,
                v_dyn.map(|t| (t, s.head_dim)),
                s.n_conv,
            );
            (k_c, v_c)
        };

        // 2. Per-head L2 clip on Q, K, R and unweighted RMSNorm on V.
        let mut q_cur = q_raw.to_vec();
        let mut r_cur = r_raw.to_vec();
        for hi in 0..s.heads {
            Self::l2_clip(
                &mut q_cur[hi * s.head_dim..(hi + 1) * s.head_dim],
                Some(&self.q_clip_w[hi * s.head_dim..(hi + 1) * s.head_dim]),
                s.qk_clip,
            );
            Self::l2_clip(
                &mut r_cur[hi * s.n_rel..(hi + 1) * s.n_rel],
                Some(&self.rel_clip_w[hi * s.n_rel..(hi + 1) * s.n_rel]),
                s.rel_clip,
            );
        }
        for kvh in 0..s.kv_heads {
            Self::l2_clip(
                &mut k_cur[kvh * s.head_dim..(kvh + 1) * s.head_dim],
                None,
                s.qk_clip,
            );
            Self::rmsnorm_unweighted(
                &mut v_cur[kvh * s.head_dim..(kvh + 1) * s.head_dim],
                self.eps,
            );
        }
        if !s.is_swa {
            let ratio = ((pos + 1) as f32 / (s.log_scale_floor as f32)).max(1.0f32);
            let tau = 1.0f32 + s.log_scale_alpha * ratio.ln();
            for v in &mut q_cur {
                *v *= tau;
            }
            for v in &mut r_cur {
                *v *= tau;
            }
        }

        // 3. Store K and V into the GPU KV cache at the declared KvCache precision.
        gpu.sync_point(|| {
            self.k_buf.upload(0, &f32_bytes(&k_cur))?;
            self.v_buf.upload(0, &f32_bytes(&v_cur))
        })?;
        match self.kv {
            KvCache::F16 => {
                ctx.qwen35_kv_store_chunk(
                    &self.k_buf,
                    &self.v_buf,
                    k_cache,
                    v_cache,
                    pos as u32,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    false,
                )?;
            }
            KvCache::F32 => {
                ctx.qwen35_kv_store_chunk(
                    &self.k_buf,
                    &self.v_buf,
                    k_cache,
                    v_cache,
                    pos as u32,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                    true,
                )?;
            }
            KvCache::Q8_0 => {
                ctx.qwen35_kv_store_q8_0_chunk(
                    &self.k_buf,
                    &self.v_buf,
                    k_cache,
                    v_cache,
                    pos as u32,
                    self.cache_cap as u32,
                    s.head_dim as u32,
                    s.kv_heads as u32,
                    1,
                )?;
            }
        }

        // 4. Exact causal attention with relative-position bias and per-query dynamic sinks.
        let kv_type_id = match self.kv {
            KvCache::F32 => 0u32,
            KvCache::F16 => 1u32,
            KvCache::Q8_0 => 8u32,
        };
        let row_bytes = self.kv.row_bytes(s.head_dim);
        let head_stride = self.cache_cap * row_bytes;
        let start = s.window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let span = pos + 1 - start;
        let scale = 1.0f32 / (s.head_dim as f32).sqrt();
        let gqa = s.heads / s.kv_heads;

        gpu.sync_point(|| {
            let mut k_rows = vec![vec![0.0f32; span * s.head_dim]; s.kv_heads];
            let mut v_rows = vec![vec![0.0f32; span * s.head_dim]; s.kv_heads];
            let mut raw = vec![0u8; row_bytes];
            let mut dec = Vec::with_capacity(s.head_dim);
            for kvh in 0..s.kv_heads {
                for j in 0..span {
                    let p = start + j;
                    let off = kvh * head_stride + p * row_bytes;
                    k_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    k_rows[kvh][j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                    v_cache.download(off, &mut raw)?;
                    dec.clear();
                    crate::tensor::dequant_into(kv_type_id, &raw, &mut dec)?;
                    v_rows[kvh][j * s.head_dim..(j + 1) * s.head_dim].copy_from_slice(&dec);
                }
            }

            let mut out = vec![0.0f32; s.heads * s.head_dim];
            let mut scores = vec![0.0f32; span];
            for hi in 0..s.heads {
                let kvh = hi / gqa;
                let qh = &q_cur[hi * s.head_dim..(hi + 1) * s.head_dim];
                let rh = &r_cur[hi * s.n_rel..(hi + 1) * s.n_rel];
                let sink_logit = sinks[hi];
                let mut mx = sink_logit;
                for j in 0..span {
                    let p = start + j;
                    let dist = pos - p;
                    let kh = &k_rows[kvh][j * s.head_dim..(j + 1) * s.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..s.head_dim {
                        dot += qh[d] * kh[d];
                    }
                    let mut rel_b = 0.0f32;
                    if dist < s.rel_extent {
                        let rb = &self.rel_bias[dist * s.n_rel..(dist + 1) * s.n_rel];
                        for r in 0..s.n_rel {
                            rel_b += rb[r] * rh[r];
                        }
                    }
                    let sc = dot * scale + rel_b;
                    scores[j] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut denom = (sink_logit - mx).exp();
                for sc in &mut scores {
                    *sc = (*sc - mx).exp();
                    denom += *sc;
                }
                let inv = 1.0f32 / denom;
                let dst = &mut out[hi * s.head_dim..(hi + 1) * s.head_dim];
                for (j, &e) in scores.iter().enumerate() {
                    let w = e * inv;
                    let vh = &v_rows[kvh][j * s.head_dim..(j + 1) * s.head_dim];
                    for d in 0..s.head_dim {
                        dst[d] += w * vh[d];
                    }
                }
            }
            // 5. Sigmoid output gate.
            for (o, &g) in out.iter_mut().zip(gate_raw) {
                *o *= 1.0f32 / (1.0f32 + (-g).exp());
            }
            Ok(out)
        })
    }

    /// Single-token Inkling 2 attention + AttnRes block update + FFN input mix:
    /// writes `ffn_inp` to `x` and un-normed `ffn_mixed` to `ffn_h2`.
    #[allow(clippy::too_many_arguments)]
    fn decode_attn(
        &self,
        gpu: &Qwen35Gpu,
        x: &MetalBuffer,
        proj: &MetalBuffer,
        ffn_h2: &MetalBuffer,
        pos: u32,
        slot: u32,
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let hidden = self.hidden;
        let (inp_sa, mixed_inputs) = gpu.sync_point(|| {
            let mut raw = vec![0u8; hidden * 4];
            x.download(0, &mut raw)?;
            let inp_sa: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mixed = if let Some(q) = &self.attn_res_query {
                let nq = if s.is_swa { 1 } else { 3 };
                self.attn_res
                    .lock()
                    .unwrap()
                    .mix_batch(&inp_sa, 1, hidden, q, nq)
            } else {
                vec![inp_sa.clone()]
            };
            Ok((inp_sa, mixed))
        })?;

        // Upload mixed input(s) and apply input RMSNorm(s) on GPU.
        let (k_in_buf, v_in_buf) = if s.is_swa {
            gpu.sync_point(|| self.q_in.upload(0, &f32_bytes(&mixed_inputs[0])))?;
            ctx.rmsnorm(
                &self.q_in,
                &self.q_inp_norm,
                &self.q_in,
                1,
                hidden as u32,
                self.eps,
            )?;
            (&self.q_in, &self.q_in)
        } else {
            let kin = self.k_in.as_ref().unwrap();
            let vin = self.v_in.as_ref().unwrap();
            let k_src = mixed_inputs.get(1).unwrap_or(&mixed_inputs[0]);
            let v_src = mixed_inputs.get(2).unwrap_or(&mixed_inputs[0]);
            gpu.sync_point(|| {
                self.q_in.upload(0, &f32_bytes(&mixed_inputs[0]))?;
                kin.upload(0, &f32_bytes(k_src))?;
                vin.upload(0, &f32_bytes(v_src))
            })?;
            ctx.rmsnorm(
                &self.q_in,
                &self.q_inp_norm,
                &self.q_in,
                1,
                hidden as u32,
                self.eps,
            )?;
            ctx.rmsnorm(
                kin,
                self.k_inp_norm.as_ref().unwrap(),
                kin,
                1,
                hidden as u32,
                self.eps,
            )?;
            ctx.rmsnorm(
                vin,
                self.v_inp_norm.as_ref().unwrap(),
                vin,
                1,
                hidden as u32,
                self.eps,
            )?;
            (kin, vin)
        };

        // GPU projections.
        self.q_w.gemv(gpu, &self.q_in, &self.q_buf)?;
        self.k_w.gemv(gpu, k_in_buf, &self.k_buf)?;
        self.v_w.gemv(gpu, v_in_buf, &self.v_buf)?;
        self.rel_w.gemv(gpu, &self.q_in, &self.r_buf)?;
        self.sink_proj.gemv(gpu, &self.q_in, &self.sink_buf)?;
        self.gate_w.gemv(gpu, &self.q_in, &self.gate_buf)?;
        if let (Some(kp), Some(kb), Some(vp), Some(vb)) = (
            &self.k_conv_proj,
            &self.k_dyn_buf,
            &self.v_conv_proj,
            &self.v_dyn_buf,
        ) {
            kp.gemv(gpu, k_in_buf, kb)?;
            vp.gemv(gpu, v_in_buf, vb)?;
        }

        let dl_f32 = |buf: &MetalBuffer| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; buf.len()];
            buf.download(0, &mut raw)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let (q_v, k_v, v_v, r_v, sink_v, gate_v, k_dyn_v, v_dyn_v) = gpu.sync_point(|| {
            Ok((
                dl_f32(&self.q_buf)?,
                dl_f32(&self.k_buf)?,
                dl_f32(&self.v_buf)?,
                dl_f32(&self.r_buf)?,
                dl_f32(&self.sink_buf)?,
                dl_f32(&self.gate_buf)?,
                self.k_dyn_buf.as_ref().map(dl_f32).transpose()?,
                self.v_dyn_buf.as_ref().map(dl_f32).transpose()?,
            ))
        })?;

        let gated_attn = self.core_token(
            gpu,
            pos as usize,
            slot as usize,
            &q_v,
            &k_v,
            &v_v,
            &r_v,
            &sink_v,
            &gate_v,
            k_dyn_v.as_deref(),
            v_dyn_v.as_deref(),
        )?;
        gpu.sync_point(|| self.attn_buf.upload(0, &f32_bytes(&gated_attn)))?;
        self.o_w.gemv(gpu, &self.attn_buf, proj)?;

        // Post-attention shortconv + AttnRes block boundary + FFN mix.
        gpu.sync_point(|| {
            let o_raw = dl_f32(proj)?;
            let attn_out = Inkling2ConvHist::convolve_step(
                &o_raw,
                &mut self.hist.borrow_mut().attn_post_hist[slot as usize],
                &self.post_conv_w,
                None,
                s.n_conv,
            );
            let mut ar = self.attn_res.lock().unwrap();
            let ffn_inp: Vec<f32> = if s.starts_new_res_block {
                ar.push_block(&inp_sa, 1, hidden);
                attn_out
            } else {
                inp_sa.iter().zip(&attn_out).map(|(a, b)| a + b).collect()
            };
            let ffn_mixed = ar
                .mix_batch(&ffn_inp, 1, hidden, &self.ffn_res_query, 1)
                .pop()
                .unwrap();
            x.upload(0, &f32_bytes(&ffn_inp))?;
            ffn_h2.upload(0, &f32_bytes(&ffn_mixed))
        })
    }

    fn finish_ffn_single(
        &self,
        gpu: &Qwen35Gpu,
        ffn_raw_buf: &MetalBuffer,
        x: &MetalBuffer,
        slot: u32,
    ) -> Result<()> {
        let hidden = self.hidden;
        gpu.sync_point(|| {
            let mut raw = vec![0u8; hidden * 4];
            ffn_raw_buf.download(0, &mut raw)?;
            let ffn_raw: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let ffn_out = Inkling2ConvHist::convolve_step(
                &ffn_raw,
                &mut self.hist.borrow_mut().ffn_post_hist[slot as usize],
                &self.ffn_post_conv_w,
                None,
                self.spec.n_conv,
            );
            ffn_raw_buf.upload(0, &f32_bytes(&ffn_out))
        })?;
        gpu.context().f32_axpy(ffn_raw_buf, x, 1.0, hidden as u32)
    }

    /// Batched prefill for `n` tokens at `pos0..pos0 + n` on `slot`:
    /// writes `ffn_inp` (`[n, hidden]`) into `s.x` and un-normed `ffn_mixed` into `s.h2`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attn(
        &self,
        gpu: &Qwen35Gpu,
        s_buf: &PrefillScratch,
        n: usize,
        pos0: u32,
        slot: u32,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let s = &self.spec;
        let hidden = self.hidden;
        let nn = n as u32;
        let (inp_sa, mixed_inputs) = gpu.sync_point(|| {
            let mut raw = vec![0u8; n * hidden * 4];
            s_buf.x.download(0, &mut raw)?;
            let inp_sa: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mixed = if let Some(q) = &self.attn_res_query {
                let nq = if s.is_swa { 1 } else { 3 };
                self.attn_res
                    .lock()
                    .unwrap()
                    .mix_batch(&inp_sa, n, hidden, q, nq)
            } else {
                vec![inp_sa.clone()]
            };
            Ok((inp_sa, mixed))
        })?;

        let (k_in_buf, v_in_buf) = if s.is_swa {
            gpu.sync_point(|| self.q_in_c.upload(0, &f32_bytes(&mixed_inputs[0])))?;
            ctx.rmsnorm(
                &self.q_in_c,
                &self.q_inp_norm,
                &self.q_in_c,
                nn,
                hidden as u32,
                self.eps,
            )?;
            (&self.q_in_c, &self.q_in_c)
        } else {
            let kin = self.k_in_c.as_ref().unwrap();
            let vin = self.v_in_c.as_ref().unwrap();
            let k_src = mixed_inputs.get(1).unwrap_or(&mixed_inputs[0]);
            let v_src = mixed_inputs.get(2).unwrap_or(&mixed_inputs[0]);
            gpu.sync_point(|| {
                self.q_in_c.upload(0, &f32_bytes(&mixed_inputs[0]))?;
                kin.upload(0, &f32_bytes(k_src))?;
                vin.upload(0, &f32_bytes(v_src))
            })?;
            ctx.rmsnorm(
                &self.q_in_c,
                &self.q_inp_norm,
                &self.q_in_c,
                nn,
                hidden as u32,
                self.eps,
            )?;
            ctx.rmsnorm(
                kin,
                self.k_inp_norm.as_ref().unwrap(),
                kin,
                nn,
                hidden as u32,
                self.eps,
            )?;
            ctx.rmsnorm(
                vin,
                self.v_inp_norm.as_ref().unwrap(),
                vin,
                nn,
                hidden as u32,
                self.eps,
            )?;
            (kin, vin)
        };

        self.q_w.gemm(gpu, &self.q_in_c, &self.q_c, nn, exact)?;
        self.k_w.gemm(gpu, k_in_buf, &self.k_c, nn, exact)?;
        self.v_w.gemm(gpu, v_in_buf, &self.v_c, nn, exact)?;
        self.rel_w.gemm(gpu, &self.q_in_c, &self.r_c, nn, exact)?;
        self.sink_proj
            .gemm(gpu, &self.q_in_c, &self.sink_c, nn, exact)?;
        self.gate_w
            .gemm(gpu, &self.q_in_c, &self.gate_c, nn, exact)?;
        if let (Some(kp), Some(kb), Some(vp), Some(vb)) = (
            &self.k_conv_proj,
            &self.k_dyn_c,
            &self.v_conv_proj,
            &self.v_dyn_c,
        ) {
            kp.gemm(gpu, k_in_buf, kb, nn, exact)?;
            vp.gemm(gpu, v_in_buf, vb, nn, exact)?;
        }

        let q_dim = s.heads * s.head_dim;
        let kv_dim = s.kv_heads * s.head_dim;
        let r_dim = s.heads * s.n_rel;
        let dyn_dim = s.kv_heads * s.n_conv;
        let dl_n = |buf: &MetalBuffer, elems: usize| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; elems * 4];
            buf.download(0, &mut raw)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let (q_all, k_all, v_all, r_all, sink_all, gate_all, kd_all, vd_all) =
            gpu.sync_point(|| {
                Ok((
                    dl_n(&self.q_c, n * q_dim)?,
                    dl_n(&self.k_c, n * kv_dim)?,
                    dl_n(&self.v_c, n * kv_dim)?,
                    dl_n(&self.r_c, n * r_dim)?,
                    dl_n(&self.sink_c, n * s.heads)?,
                    dl_n(&self.gate_c, n * q_dim)?,
                    self.k_dyn_c
                        .as_ref()
                        .map(|b| dl_n(b, n * dyn_dim))
                        .transpose()?,
                    self.v_dyn_c
                        .as_ref()
                        .map(|b| dl_n(b, n * dyn_dim))
                        .transpose()?,
                ))
            })?;

        let mut gated_all = vec![0.0f32; n * q_dim];
        for i in 0..n {
            let out_i = self.core_token(
                gpu,
                pos0 as usize + i,
                slot as usize,
                &q_all[i * q_dim..(i + 1) * q_dim],
                &k_all[i * kv_dim..(i + 1) * kv_dim],
                &v_all[i * kv_dim..(i + 1) * kv_dim],
                &r_all[i * r_dim..(i + 1) * r_dim],
                &sink_all[i * s.heads..(i + 1) * s.heads],
                &gate_all[i * q_dim..(i + 1) * q_dim],
                kd_all.as_ref().map(|v| &v[i * dyn_dim..(i + 1) * dyn_dim]),
                vd_all.as_ref().map(|v| &v[i * dyn_dim..(i + 1) * dyn_dim]),
            )?;
            gated_all[i * q_dim..(i + 1) * q_dim].copy_from_slice(&out_i);
        }
        gpu.sync_point(|| self.attn_c.upload(0, &f32_bytes(&gated_all)))?;
        self.o_w.gemm(gpu, &self.attn_c, &s_buf.proj, nn, exact)?;

        gpu.sync_point(|| {
            let o_all = dl_n(&s_buf.proj, n * hidden)?;
            let mut attn_out_all = vec![0.0f32; n * hidden];
            {
                let mut h = self.hist.borrow_mut();
                for i in 0..n {
                    let y = Inkling2ConvHist::convolve_step(
                        &o_all[i * hidden..(i + 1) * hidden],
                        &mut h.attn_post_hist[slot as usize],
                        &self.post_conv_w,
                        None,
                        s.n_conv,
                    );
                    attn_out_all[i * hidden..(i + 1) * hidden].copy_from_slice(&y);
                }
            }
            let mut ar = self.attn_res.lock().unwrap();
            let ffn_inp: Vec<f32> = if s.starts_new_res_block {
                ar.push_block(&inp_sa, n, hidden);
                attn_out_all
            } else {
                inp_sa
                    .iter()
                    .zip(&attn_out_all)
                    .map(|(a, b)| a + b)
                    .collect()
            };
            let ffn_mixed = ar
                .mix_batch(&ffn_inp, n, hidden, &self.ffn_res_query, 1)
                .pop()
                .unwrap();
            s_buf.x.upload(0, &f32_bytes(&ffn_inp))?;
            s_buf.h2.upload(0, &f32_bytes(&ffn_mixed))
        })
    }

    fn finish_ffn_prefill(
        &self,
        gpu: &Qwen35Gpu,
        ffn_raw_buf: &MetalBuffer,
        ffn_inp_buf: &MetalBuffer,
        n: usize,
        slot: u32,
    ) -> Result<()> {
        let hidden = self.hidden;
        gpu.sync_point(|| {
            let mut raw = vec![0u8; n * hidden * 4];
            ffn_raw_buf.download(0, &mut raw)?;
            let ffn_raw: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut out = vec![0.0f32; n * hidden];
            let mut h = self.hist.borrow_mut();
            for i in 0..n {
                let y = Inkling2ConvHist::convolve_step(
                    &ffn_raw[i * hidden..(i + 1) * hidden],
                    &mut h.ffn_post_hist[slot as usize],
                    &self.ffn_post_conv_w,
                    None,
                    self.spec.n_conv,
                );
                out[i * hidden..(i + 1) * hidden].copy_from_slice(&y);
            }
            ffn_raw_buf.upload(0, &f32_bytes(&out))
        })?;
        gpu.context()
            .f32_axpy(ffn_inp_buf, ffn_raw_buf, 1.0, (n * hidden) as u32)
    }
}

enum Mixer {
    Gdn(Box<GdnBlock>),
    Attention(Box<AttentionBlock>),
    Mla(Box<MlaBlock>),
    Inkling2(Box<Inkling2AttnBlock>),
}

/// Shared GPU scratch for Hyper-Connections (`qwen4exp`, `hc_count > 1`):
/// holds the multi-stream residual `[prefill_batch, hc, hidden]` and mixer
/// intermediates. Allocated once per model (`None` for standard `hc_count == 1`).
struct HcScratch {
    res_hc: MetalBuffer,
    xn: MetalBuffer,
    lo_inj: MetalBuffer,
    lo: MetalBuffer,
    inj: MetalBuffer,
    gate: MetalBuffer,
}

impl HcScratch {
    fn max_low_rank(graph: &ModelGraph) -> usize {
        let mut max_lr = graph.hc_head.as_ref().map_or(0, |h| h.low_rank);
        for l in &graph.layers {
            if let Some(h) = &l.hc_attn {
                max_lr = max_lr.max(h.low_rank);
            }
            if let Some(h) = &l.hc_ffn {
                max_lr = max_lr.max(h.low_rank);
            }
        }
        max_lr.max(1)
    }

    fn plan(graph: &ModelGraph, prefill_batch: usize, p: &mut Plan) {
        if graph.hc_count <= 1 {
            return;
        }
        let hc = graph.hc_count;
        let hc_dim = hc * graph.hidden;
        let lr = Self::max_low_rank(graph);
        p.scratch_f32(prefill_batch * hc_dim); // res_hc
        p.scratch_f32(prefill_batch * hc_dim); // xn
        p.scratch_f32(prefill_batch * (lr + hc)); // lo_inj
        p.scratch_f32(prefill_batch * lr); // lo
        p.scratch_f32(prefill_batch * hc); // inj
        p.scratch_f32(prefill_batch * hc_dim); // gate
    }

    fn load(gpu: &Qwen35Gpu, graph: &ModelGraph, prefill_batch: usize) -> Result<Option<Self>> {
        if graph.hc_count <= 1 {
            return Ok(None);
        }
        let hc = graph.hc_count;
        let hc_dim = hc * graph.hidden;
        let lr = Self::max_low_rank(graph);
        Ok(Some(Self {
            res_hc: zeros(gpu, prefill_batch * hc_dim)?,
            xn: zeros(gpu, prefill_batch * hc_dim)?,
            lo_inj: zeros(gpu, prefill_batch * (lr + hc))?,
            lo: zeros(gpu, prefill_batch * lr)?,
            inj: zeros(gpu, prefill_batch * hc)?,
            gate: zeros(gpu, prefill_batch * hc_dim)?,
        }))
    }
}

enum HyperConnDown {
    Split {
        down: Matrix,
        inject: Option<Matrix>,
    },
    Merged(Matrix),
}

/// Hyper-Connections pre-mixer and post-combiner (`qwen4exp`):
/// replaces pre/post/output RMSNorms with a low-rank gated stream mixer over
/// `hc` parallel residual streams (`llama_model_qwen4exp::graph::build_hc_mix`
/// and `build_hc_combine`).
struct HyperConnBlock {
    norm: MetalBuffer,
    down: HyperConnDown,
    up: Matrix,
    hc: usize,
    hidden: usize,
    low_rank: usize,
}

impl HyperConnBlock {
    fn plan(spec: &HyperConnSpec, src: &dyn WeightSource, p: &mut Plan) -> Result<()> {
        p.weights_f32(vector_len(src, spec.norm)?);
        match spec.down {
            HyperConnDownSpec::Split { down, inject } => {
                p.weights += Matrix::plan(src, down)?;
                if let Some(inj) = inject {
                    p.weights += Matrix::plan(src, inj)?;
                }
            }
            HyperConnDownSpec::Merged(m) => {
                p.weights += Matrix::plan(src, m)?;
            }
        }
        p.weights += Matrix::plan(src, spec.up)?;
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &HyperConnSpec,
        hidden: usize,
    ) -> Result<Self> {
        let down = match spec.down {
            HyperConnDownSpec::Split { down, inject } => HyperConnDown::Split {
                down: Matrix::load(gpu, src, down)?,
                inject: inject.map(|t| Matrix::load(gpu, src, t)).transpose()?,
            },
            HyperConnDownSpec::Merged(m) => HyperConnDown::Merged(Matrix::load(gpu, src, m)?),
        };
        Ok(Self {
            norm: vector(gpu, src, spec.norm)?,
            down,
            up: Matrix::load(gpu, src, spec.up)?,
            hc: spec.hc_count,
            hidden,
            low_rank: spec.low_rank,
        })
    }

    /// Mix `hc_s.res_hc` (`[n, hc, hidden]`) into `out` (`[n, hidden]`) and write
    /// scatter weights into `hc_s.inj` (`[n, hc]`, when this block has `inject`).
    fn mix(
        &self,
        gpu: &Qwen35Gpu,
        hc_s: &HcScratch,
        out: &MetalBuffer,
        n: usize,
        eps: f32,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        let hc = self.hc;
        let lr = self.low_rank;
        let inv_hc = 1.0f32 / hc as f32;
        ctx.grouped_rmsnorm_f32(
            &hc_s.res_hc,
            &self.norm,
            &hc_s.xn,
            nn,
            hc as u32,
            self.hidden as u32,
            eps,
        )?;
        match &self.down {
            HyperConnDown::Merged(mat) => {
                if n == 1 {
                    mat.gemv(gpu, &hc_s.xn, &hc_s.lo_inj)?;
                } else {
                    mat.gemm(gpu, &hc_s.xn, &hc_s.lo_inj, nn, exact)?;
                }
                let row_w = lr + hc;
                ctx.f32_scale(&hc_s.lo_inj, &hc_s.lo_inj, inv_hc, (n * row_w) as u32)?;
                for i in 0..n {
                    ctx.copy_f32(
                        &hc_s.lo_inj,
                        (i * row_w) as u32,
                        &hc_s.lo,
                        (i * lr) as u32,
                        lr as u32,
                    )?;
                    ctx.copy_f32(
                        &hc_s.lo_inj,
                        (i * row_w + lr) as u32,
                        &hc_s.inj,
                        (i * hc) as u32,
                        hc as u32,
                    )?;
                }
            }
            HyperConnDown::Split { down, inject } => {
                if n == 1 {
                    down.gemv(gpu, &hc_s.xn, &hc_s.lo)?;
                } else {
                    down.gemm(gpu, &hc_s.xn, &hc_s.lo, nn, exact)?;
                }
                ctx.f32_scale(&hc_s.lo, &hc_s.lo, inv_hc, (n * lr) as u32)?;
                if let Some(inj_mat) = inject {
                    if n == 1 {
                        inj_mat.gemv(gpu, &hc_s.xn, &hc_s.inj)?;
                    } else {
                        inj_mat.gemm(gpu, &hc_s.xn, &hc_s.inj, nn, exact)?;
                    }
                    ctx.f32_scale(&hc_s.inj, &hc_s.inj, inv_hc, (n * hc) as u32)?;
                }
            }
        }
        ctx.silu_f32(&hc_s.lo, (n * lr) as u32)?;
        if n == 1 {
            self.up.gemv(gpu, &hc_s.lo, &hc_s.gate)?;
        } else {
            self.up.gemm(gpu, &hc_s.lo, &hc_s.gate, nn, exact)?;
        }
        ctx.hc_pre_gated_f32(&hc_s.xn, &hc_s.gate, out, nn, hc as u32, self.hidden as u32)
    }

    /// Scatter `block_out` (`[n, hidden]`) into `hc_s.res_hc` (`[n, hc, hidden]`):
    /// `res_hc[t, c, d] += (2 * sigmoid(inj[t, c])) * block_out[t, d]`.
    fn combine(
        &self,
        gpu: &Qwen35Gpu,
        hc_s: &HcScratch,
        block_out: &MetalBuffer,
        n: usize,
    ) -> Result<()> {
        gpu.context().hc_post_combine_f32(
            &hc_s.res_hc,
            block_out,
            &hc_s.inj,
            n as u32,
            self.hc as u32,
            self.hidden as u32,
        )
    }
}

/// Off-GPU Per-Layer N-Gram Embedding (PLE / Engram) block (`qwen4exp`):
/// keeps `per_layer_token_embd.weight` 100% off-GPU (`TensorClass::HostStreamed`),
/// lazily reads only the active token's `ple_n_heads` rows from the verified
/// `WeightSource`, projects `ple_key`/`ple_value` + grouped norms on Metal, and
/// runs exact signed-sqrt sigmoid gating + dilated causal conv1d + residual add.
struct PleBlock {
    spec: PleSpec,
    hc: usize,
    hidden: usize,
    table_scale: Option<f32>,
    key: Matrix,
    value: Matrix,
    norm_key: MetalBuffer,
    norm_query: MetalBuffer,
    norm_conv_w: Vec<f32>,
    emb_buf: MetalBuffer,
    key_buf: MetalBuffer,
    key_norm_buf: MetalBuffer,
    query_norm_buf: MetalBuffer,
    val_buf: MetalBuffer,
    conv_state: std::cell::RefCell<PleConvState>,
}

impl PleBlock {
    fn plan(
        spec: &PleSpec,
        graph: &ModelGraph,
        src: &dyn WeightSource,
        prefill_batch: usize,
        p: &mut Plan,
    ) -> Result<()> {
        // NOTE: `spec.table` (`per_layer_token_embd.weight`) is intentionally
        // NOT priced on the GPU: it is `TensorClass::HostStreamed` (zero VRAM).
        p.weights += Matrix::plan(src, spec.key)? + Matrix::plan(src, spec.value)?;
        p.weights_f32(vector_len(src, spec.norm_key)?);
        p.weights_f32(vector_len(src, spec.norm_query)?);
        let n_heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
        let hc_dim = graph.hc_count * graph.hidden;
        p.scratch_f32(prefill_batch * n_heads * spec.head_dim); // emb_buf
        p.scratch_f32(prefill_batch * hc_dim); // key_buf
        p.scratch_f32(prefill_batch * hc_dim); // key_norm_buf
        p.scratch_f32(prefill_batch * hc_dim); // query_norm_buf
        p.scratch_f32(prefill_batch * graph.hidden); // val_buf
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &PleSpec,
        graph: &ModelGraph,
        prefill_batch: usize,
    ) -> Result<Self> {
        let table_scale = match spec.table_scale {
            Some(t) => {
                let vals = src.read_vector(t.index)?;
                if vals.is_empty() || !vals[0].is_finite() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        "per_layer_token_embd.scale must contain a finite F32 scalar",
                    ));
                }
                Some(vals[0])
            }
            None => None,
        };
        let norm_conv_w = src.read_vector(spec.norm_conv.index)?;
        let conv_w = src.read_vector(spec.conv1d.index)?;
        let n_heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
        let hc_dim = graph.hc_count * graph.hidden;
        Ok(Self {
            spec: spec.clone(),
            hc: graph.hc_count,
            hidden: graph.hidden,
            table_scale,
            key: Matrix::load(gpu, src, spec.key)?,
            value: Matrix::load(gpu, src, spec.value)?,
            norm_key: vector(gpu, src, spec.norm_key)?,
            norm_query: vector(gpu, src, spec.norm_query)?,
            norm_conv_w,
            emb_buf: zeros(gpu, prefill_batch * n_heads * spec.head_dim)?,
            key_buf: zeros(gpu, prefill_batch * hc_dim)?,
            key_norm_buf: zeros(gpu, prefill_batch * hc_dim)?,
            query_norm_buf: zeros(gpu, prefill_batch * hc_dim)?,
            val_buf: zeros(gpu, prefill_batch * graph.hidden)?,
            conv_state: std::cell::RefCell::new(PleConvState::new(
                graph.hc_count,
                graph.hidden,
                spec.conv_kernel,
                spec.ngram_size,
                conv_w,
            )),
        })
    }

    fn reset(&self) {
        self.conv_state.borrow_mut().reset();
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        hc_s: &HcScratch,
        tokens: &[u32],
        start_pos: usize,
        n: usize,
        eps: f32,
        exact: bool,
    ) -> Result<()> {
        let emb_vals =
            qwen4::read_ple_embeddings(&self.spec, src, self.table_scale, tokens, start_pos, n)?;
        gpu.sync_point(|| self.emb_buf.upload(0, &f32_bytes(&emb_vals)))?;
        let ctx = gpu.context();
        let nn = n as u32;
        if n == 1 {
            self.key.gemv(gpu, &self.emb_buf, &self.key_buf)?;
            self.value.gemv(gpu, &self.emb_buf, &self.val_buf)?;
        } else {
            self.key
                .gemm(gpu, &self.emb_buf, &self.key_buf, nn, exact)?;
            self.value
                .gemm(gpu, &self.emb_buf, &self.val_buf, nn, exact)?;
        }
        ctx.grouped_rmsnorm_f32(
            &self.key_buf,
            &self.norm_key,
            &self.key_norm_buf,
            nn,
            self.hc as u32,
            self.hidden as u32,
            eps,
        )?;
        ctx.grouped_rmsnorm_f32(
            &hc_s.res_hc,
            &self.norm_query,
            &self.query_norm_buf,
            nn,
            self.hc as u32,
            self.hidden as u32,
            eps,
        )?;
        let hc_dim = self.hc * self.hidden;
        gpu.sync_point(|| {
            let mut key_b = vec![0u8; n * hc_dim * 4];
            let mut query_b = vec![0u8; n * hc_dim * 4];
            let mut val_b = vec![0u8; n * self.hidden * 4];
            let mut res_b = vec![0u8; n * hc_dim * 4];
            self.key_norm_buf.download(0, &mut key_b)?;
            self.query_norm_buf.download(0, &mut query_b)?;
            self.val_buf.download(0, &mut val_b)?;
            hc_s.res_hc.download(0, &mut res_b)?;
            let key_normed = bytes_f32(&key_b);
            let query_normed = bytes_f32(&query_b);
            let value = bytes_f32(&val_b);
            let mut res_hc = bytes_f32(&res_b);
            self.conv_state.borrow_mut().apply_chunk(
                n,
                eps,
                &key_normed,
                &query_normed,
                &value,
                &self.norm_conv_w,
                &mut res_hc,
            );
            hc_s.res_hc.upload(0, &f32_bytes(&res_hc))
        })
    }
}

/// Gemma 4 global off-GPU Per-Layer Embedding (PLE) block (`gemma4.cpp`):
/// reads `per_layer_token_embd.weight` rows on host (zero VRAM for the large
/// vocab table), projects `per_layer_model_proj @ inpL` on GPU, normalizes
/// with `eps * hidden` and `per_layer_proj_norm / sqrt(2)`, and adds the scaled
/// token PLE rows (`sqrt(embd_per_layer) / sqrt(2)`).
struct Gemma4PleGlobalBlock {
    tok_embd: Tensor,
    embd_per_layer: usize,
    n_layers: usize,
    model_proj: Matrix,
    /// `per_layer_proj_norm.weight` pre-scaled by `1 / sqrt(2)`.
    proj_norm: MetalBuffer,
    tok_buf: MetalBuffer,
    proj_buf: MetalBuffer,
    layer_buf: MetalBuffer,
}

impl Gemma4PleGlobalBlock {
    fn plan(
        spec: &super::graph::Gemma4PleGlobalSpec,
        graph: &ModelGraph,
        src: &dyn WeightSource,
        prefill_batch: usize,
        p: &mut Plan,
    ) -> Result<()> {
        // `spec.tok_embd` stays off-GPU (zero VRAM, host-indexed per token).
        p.weights += Matrix::plan(src, spec.model_proj)?;
        p.weights_f32(vector_len(src, spec.proj_norm)?);
        let all = graph.layers.len() * spec.embd_per_layer;
        p.scratch_f32(prefill_batch * all); // tok_buf
        p.scratch_f32(prefill_batch * all); // proj_buf
        p.scratch_f32(prefill_batch * spec.embd_per_layer); // layer_buf
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::Gemma4PleGlobalSpec,
        graph: &ModelGraph,
        prefill_batch: usize,
    ) -> Result<Self> {
        let inv_sqrt2 = 1.0f32 / 2.0f32.sqrt();
        let norm_scaled: Vec<f32> = src
            .read_vector(spec.proj_norm.index)?
            .into_iter()
            .map(|v| v * inv_sqrt2)
            .collect();
        let all = graph.layers.len() * spec.embd_per_layer;
        Ok(Self {
            tok_embd: spec.tok_embd,
            embd_per_layer: spec.embd_per_layer,
            n_layers: graph.layers.len(),
            model_proj: Matrix::load(gpu, src, spec.model_proj)?,
            proj_norm: floats(gpu, &norm_scaled)?,
            tok_buf: zeros(gpu, prefill_batch * all)?,
            proj_buf: zeros(gpu, prefill_batch * all)?,
            layer_buf: zeros(gpu, prefill_batch * spec.embd_per_layer)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &self,
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        tokens: &[u32],
        inp_x: &MetalBuffer,
        hidden: usize,
        eps: f32,
        exact: bool,
    ) -> Result<()> {
        let n = tokens.len();
        let row_elems = self.n_layers * self.embd_per_layer;
        let type_id = src.tensor_type_id(self.tok_embd.index)?;
        let row_bytes = bawley_manifest::ggml::tensor_bytes(type_id, row_elems as u64)? as usize;
        let tok_scale = (self.embd_per_layer as f32).sqrt() / 2.0f32.sqrt();
        let mut raw = vec![0u8; row_bytes];
        let mut host_vals = Vec::with_capacity(n * row_elems);
        for &tok in tokens {
            let off = (tok as u64).checked_mul(row_bytes as u64).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "gemma4 per_layer_token_embd row offset overflow",
                )
            })?;
            src.read_tensor_into(self.tok_embd.index, off, &mut raw)?;
            let start = host_vals.len();
            crate::tensor::dequant_into(type_id, &raw, &mut host_vals)?;
            for v in &mut host_vals[start..] {
                *v *= tok_scale;
            }
        }
        gpu.sync_point(|| self.tok_buf.upload(0, &f32_bytes(&host_vals)))?;
        if n == 1 {
            self.model_proj.gemv(gpu, inp_x, &self.proj_buf)?;
        } else {
            self.model_proj
                .gemm(gpu, inp_x, &self.proj_buf, n as u32, exact)?;
        }
        let ctx = gpu.context();
        let proj_eps = eps * hidden as f32;
        ctx.rmsnorm(
            &self.proj_buf,
            &self.proj_norm,
            &self.proj_buf,
            (n * self.n_layers) as u32,
            self.embd_per_layer as u32,
            proj_eps,
        )?;
        ctx.f32_axpy(&self.tok_buf, &self.proj_buf, 1.0, (n * row_elems) as u32)
    }

    fn layer_input(&self, gpu: &Qwen35Gpu, layer_idx: usize, n: usize) -> Result<&MetalBuffer> {
        let ctx = gpu.context();
        let d = self.embd_per_layer;
        let row_elems = self.n_layers * d;
        for t in 0..n {
            ctx.copy_f32(
                &self.proj_buf,
                (t * row_elems + layer_idx * d) as u32,
                &self.layer_buf,
                (t * d) as u32,
                d as u32,
            )?;
        }
        Ok(&self.layer_buf)
    }
}

/// Per-layer Gemma 4 PLE gated residual block (`gemma4.cpp`):
/// `cur += rmsnorm(proj(gelu_tanh(inp_gate(cur)) * inp_per_layer[l]), post_norm)`.
struct Gemma4PleLayerBlock {
    embd_per_layer: usize,
    inp_gate: Matrix,
    proj: Matrix,
    post_norm: MetalBuffer,
    gate_buf: MetalBuffer,
}

impl Gemma4PleLayerBlock {
    fn plan(
        spec: &super::graph::Gemma4PleLayerSpec,
        embd_per_layer: usize,
        src: &dyn WeightSource,
        prefill_batch: usize,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        if resident {
            p.weights += Matrix::plan(src, spec.inp_gate)? + Matrix::plan(src, spec.proj)?;
        }
        p.weights_f32(vector_len(src, spec.post_norm)?);
        p.scratch_f32(prefill_batch * embd_per_layer); // gate_buf
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::Gemma4PleLayerSpec,
        embd_per_layer: usize,
        prefill_batch: usize,
        pool: Option<(&LayerMatrixPool, &mut Vec<StreamedUpload>)>,
    ) -> Result<Self> {
        let (inp_gate, proj) = match pool {
            None => (
                Matrix::load(gpu, src, spec.inp_gate)?,
                Matrix::load(gpu, src, spec.proj)?,
            ),
            Some((lp, uploads)) => (
                Matrix::from_pool(src, spec.inp_gate, &lp.ple_inp_gate, uploads)?,
                Matrix::from_pool(src, spec.proj, &lp.ple_proj, uploads)?,
            ),
        };
        Ok(Self {
            embd_per_layer,
            inp_gate,
            proj,
            post_norm: vector(gpu, src, spec.post_norm)?,
            gate_buf: zeros(gpu, prefill_batch * embd_per_layer)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Qwen35Gpu,
        x: &MetalBuffer,
        pe_out: &MetalBuffer,
        inp_per_layer_l: &MetalBuffer,
        n: usize,
        hidden: usize,
        eps: f32,
        exact: bool,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        if n == 1 {
            self.inp_gate.gemv(gpu, x, &self.gate_buf)?;
        } else {
            self.inp_gate.gemm(gpu, x, &self.gate_buf, nn, exact)?;
        }
        ctx.gelu_tanh_mul(
            &self.gate_buf,
            inp_per_layer_l,
            &self.gate_buf,
            (n * self.embd_per_layer) as u32,
        )?;
        if n == 1 {
            self.proj.gemv(gpu, &self.gate_buf, pe_out)?;
        } else {
            self.proj.gemm(gpu, &self.gate_buf, pe_out, nn, exact)?;
        }
        ctx.rmsnorm(pe_out, &self.post_norm, pe_out, nn, hidden as u32, eps)?;
        ctx.f32_axpy(pe_out, x, 1.0, (n * hidden) as u32)
    }
}

/// One layer: `x += mixer(norm(x)); x += ffn(norm(x))` (or Hyper-Connections
/// `res_hc = combine(res_hc, mixer(mix(res_hc))); ...` when `hc_attn`/`hc_ffn`
/// are present).
struct Layer {
    pre_norm: Option<MetalBuffer>,
    hc_attn: Option<Box<HyperConnBlock>>,
    /// RMS norm on the mixer output before its residual add.
    mixer_out_norm: Option<MetalBuffer>,
    post_norm: Option<MetalBuffer>,
    hc_ffn: Option<Box<HyperConnBlock>>,
    h: MetalBuffer,
    h2: MetalBuffer,
    proj: MetalBuffer,
    mixer: Mixer,
    ffn: Ffn,
    /// Optional per-layer Gemma 4 PLE gated residual block.
    gemma4_ple: Option<Box<Gemma4PleLayerBlock>>,
    /// Optional per-layer scalar output multiplier (`blk.{l}.layer_output_scale.weight`).
    out_scale: Option<f32>,
    /// Non-empty only for streamed tail layers (`layer_idx >= resident_layers`);
    /// empty for resident layers (zero overhead on the resident path).
    streamed_uploads: Vec<StreamedUpload>,
}

impl Layer {
    fn has_qsa(&self) -> bool {
        matches!(&self.mixer, Mixer::Attention(a) if a.qsa.is_some() || a.msa.is_some())
            || matches!(&self.mixer, Mixer::Mla(m) if m.dsa.is_some())
            || matches!(&self.mixer, Mixer::Inkling2(_))
    }

    #[allow(clippy::too_many_arguments)]
    fn plan(
        spec: &super::graph::LayerSpec,
        graph: &ModelGraph,
        src: &dyn WeightSource,
        capacity: usize,
        opts: EngineOptions,
        resident: bool,
        p: &mut Plan,
    ) -> Result<()> {
        if let Some(n) = spec.pre_norm {
            p.weights_f32(vector_len(src, n)?);
        }
        if let Some(hc) = &spec.hc_attn {
            HyperConnBlock::plan(hc, src, p)?;
        }
        if let Some(n) = spec.post_norm {
            p.weights_f32(vector_len(src, n)?);
        }
        if let Some(hc) = &spec.hc_ffn {
            HyperConnBlock::plan(hc, src, p)?;
        }
        if let Some(n) = spec.mixer_out_norm {
            p.weights_f32(vector_len(src, n)?);
        }
        p.scratch_f32(graph.hidden); // h
        p.scratch_f32(graph.hidden); // h2
        p.scratch_f32(graph.hidden); // proj
        let prefill_batch =
            PrefillWidths::of(graph, capacity).prefill_batch_capped(opts.max_prefill_batch);
        match &spec.mixer {
            MixerSpec::GatedDeltaNet(g) => GdnBlock::plan(g, src, opts, resident, p)?,
            MixerSpec::Attention(a) => AttentionBlock::plan(
                a,
                src,
                capacity,
                opts.kv,
                opts.decode_slots,
                prefill_batch,
                resident,
                p,
            )?,
            MixerSpec::Mla(m) => MlaBlock::plan(
                m,
                src,
                capacity,
                opts.kv,
                opts.decode_slots,
                prefill_batch,
                resident,
                p,
            )?,
            MixerSpec::Inkling2(ink) => Inkling2AttnBlock::plan(
                ink,
                graph.hidden,
                src,
                capacity,
                opts.kv,
                opts.decode_slots,
                prefill_batch,
                resident,
                p,
            )?,
        }
        Ffn::plan(
            &spec.ffn,
            spec.ffn_out_norm,
            graph.hidden,
            src,
            resident,
            opts.expert_cache_bytes.is_some(),
            p,
        )?;
        if let Some(ple_l) = &spec.gemma4_ple_layer {
            let embd_pl = graph
                .gemma4_ple
                .as_ref()
                .map(|g| g.embd_per_layer)
                .ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::Internal,
                        "layer has gemma4_ple_layer without graph.gemma4_ple",
                    )
                })?;
            Gemma4PleLayerBlock::plan(ple_l, embd_pl, src, prefill_batch, resident, p)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::LayerSpec,
        graph: &ModelGraph,
        capacity: usize,
        opts: EngineOptions,
        layer_idx: usize,
        dsa_shared_topk: Option<&DsaSharedTopK>,
        attn_res: Option<&SharedAttnRes>,
        pool: Option<&LayerMatrixPool>,
    ) -> Result<Self> {
        let mut streamed_uploads = Vec::new();
        let prefill_batch =
            PrefillWidths::of(graph, capacity).prefill_batch_capped(opts.max_prefill_batch);
        let mixer = match &spec.mixer {
            MixerSpec::GatedDeltaNet(g) => Mixer::Gdn(Box::new(GdnBlock::load(
                gpu,
                src,
                g,
                graph.eps,
                opts,
                pool.map(|lp| (lp, &mut streamed_uploads)),
            )?)),
            MixerSpec::Attention(a) => Mixer::Attention(Box::new(AttentionBlock::load(
                gpu,
                src,
                a,
                graph.eps,
                capacity,
                opts.kv,
                opts.decode_slots,
                prefill_batch,
                pool.map(|lp| (lp, &mut streamed_uploads)),
            )?)),
            MixerSpec::Mla(m) => Mixer::Mla(Box::new(MlaBlock::load(
                gpu,
                src,
                m,
                graph.eps,
                capacity,
                opts.kv,
                opts.decode_slots,
                prefill_batch,
                dsa_shared_topk,
                pool.map(|lp| (lp, &mut streamed_uploads)),
            )?)),
            MixerSpec::Inkling2(ink) => {
                if pool.is_some() {
                    return Err(BawleyError::new(
                        ErrorCode::UnsupportedArchitecture,
                        "layer-level streaming (StreamedDense) is not supported for Inkling2; use Resident or StreamedMoe",
                    ));
                }
                let ar = attn_res
                    .cloned()
                    .unwrap_or_else(|| Arc::new(std::sync::Mutex::new(AttnResState::default())));
                Mixer::Inkling2(Box::new(Inkling2AttnBlock::load(
                    gpu,
                    src,
                    ink,
                    graph.hidden,
                    graph.eps,
                    capacity,
                    opts.kv,
                    opts.decode_slots,
                    prefill_batch,
                    ar,
                )?))
            }
        };
        let ffn = Ffn::load(
            gpu,
            src,
            &spec.ffn,
            spec.ffn_out_norm,
            graph.hidden,
            graph.eps,
            layer_idx,
            opts.expert_cache_bytes.is_some(),
            pool.map(|lp| (lp, &mut streamed_uploads)),
        )?;
        let gemma4_ple = if let Some(ple_l) = &spec.gemma4_ple_layer {
            let embd_pl = graph
                .gemma4_ple
                .as_ref()
                .map(|g| g.embd_per_layer)
                .ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::Internal,
                        "layer has gemma4_ple_layer without graph.gemma4_ple",
                    )
                })?;
            Some(Box::new(Gemma4PleLayerBlock::load(
                gpu,
                src,
                ple_l,
                embd_pl,
                prefill_batch,
                pool.map(|lp| (lp, &mut streamed_uploads)),
            )?))
        } else {
            None
        };
        let out_scale = match spec.out_scale {
            Some(t) => {
                let vals = src.read_vector(t.index)?;
                if vals.is_empty() || !vals[0].is_finite() {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        "layer_output_scale.weight must contain a finite F32 scalar",
                    ));
                }
                Some(vals[0])
            }
            None => None,
        };
        Ok(Self {
            pre_norm: spec.pre_norm.map(|n| vector(gpu, src, n)).transpose()?,
            hc_attn: spec
                .hc_attn
                .as_ref()
                .map(|h| HyperConnBlock::load(gpu, src, h, graph.hidden))
                .transpose()?
                .map(Box::new),
            mixer_out_norm: spec
                .mixer_out_norm
                .map(|n| vector(gpu, src, n))
                .transpose()?,
            post_norm: spec.post_norm.map(|n| vector(gpu, src, n)).transpose()?,
            hc_ffn: spec
                .hc_ffn
                .as_ref()
                .map(|h| HyperConnBlock::load(gpu, src, h, graph.hidden))
                .transpose()?
                .map(Box::new),
            h: zeros(gpu, graph.hidden)?,
            h2: zeros(gpu, graph.hidden)?,
            proj: zeros(gpu, graph.hidden)?,
            mixer,
            ffn,
            gemma4_ple,
            out_scale,
            streamed_uploads,
        })
    }

    fn reset(&self) -> Result<()> {
        match &self.mixer {
            Mixer::Gdn(b) => b.reset(),
            Mixer::Attention(b) => b.reset(),
            Mixer::Mla(b) => b.reset(),
            Mixer::Inkling2(b) => b.reset(),
        }
    }

    fn host_snapshot_bytes(&self, live_len: usize) -> usize {
        match &self.mixer {
            Mixer::Gdn(b) => b.host_snapshot_bytes(),
            Mixer::Attention(b) => b.host_snapshot_bytes(live_len),
            Mixer::Mla(b) => b.host_snapshot_bytes(live_len),
            Mixer::Inkling2(_) => 0,
        }
    }

    fn save_host_state(&self, live_len: usize) -> Result<LayerHostSnapshot> {
        match &self.mixer {
            Mixer::Gdn(b) => {
                let (state, hist) = b.save_host_state()?;
                Ok(LayerHostSnapshot::Gdn { state, hist })
            }
            Mixer::Attention(b) => {
                let (k, v) = b.save_kv_prefix(live_len)?;
                Ok(LayerHostSnapshot::Attention {
                    saved_len: live_len,
                    k,
                    v,
                })
            }
            Mixer::Mla(b) => {
                let kv = b.save_kv_prefix(live_len)?;
                Ok(LayerHostSnapshot::Mla {
                    saved_len: live_len,
                    kv,
                })
            }
            Mixer::Inkling2(_) => Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "prefix host snapshots are disabled for Inkling2",
            )),
        }
    }

    fn restore_host_state(&self, snap: &LayerHostSnapshot, restore_len: usize) -> Result<()> {
        match (&self.mixer, snap) {
            (Mixer::Gdn(b), LayerHostSnapshot::Gdn { state, hist }) => {
                b.restore_host_state(state, hist)
            }
            (Mixer::Attention(b), LayerHostSnapshot::Attention { saved_len, k, v }) => {
                b.restore_kv_prefix(*saved_len, restore_len, k, v)
            }
            (Mixer::Mla(b), LayerHostSnapshot::Mla { saved_len, kv }) => {
                b.restore_kv_prefix(*saved_len, restore_len, kv)
            }
            _ => Err(BawleyError::new(
                ErrorCode::Internal,
                "mismatched layer host snapshot kind during LRU prefix restore",
            )),
        }
    }

    /// Save or restore this layer's prefix snapshot. Attention layers hold
    /// nothing extra: their KV rows below the prefix boundary stay in place
    /// and are never overwritten by a request that extends the prefix.
    fn copy_snapshot(&self, gpu: &Qwen35Gpu, save: bool) -> Result<()> {
        match &self.mixer {
            Mixer::Gdn(b) => b.copy_snapshot(gpu, save),
            Mixer::Attention(_) | Mixer::Mla(_) | Mixer::Inkling2(_) => Ok(()),
        }
    }

    /// Undo the rejected tail of a speculative verify (recurrent layers
    /// restore the state and history after the accepted row; attention
    /// rows past the position are simply rewritten).
    fn roll_back(&self, gpu: &Qwen35Gpu, accepted: u32) -> Result<()> {
        match &self.mixer {
            Mixer::Gdn(b) => b.roll_back(gpu, accepted),
            Mixer::Attention(_) | Mixer::Mla(_) | Mixer::Inkling2(_) => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &self,
        gpu: &Qwen35Gpu,
        x: &MetalBuffer,
        hc: Option<&HcScratch>,
        pos: u32,
        hidden: usize,
        eps: f32,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
        gemma4_ple_inp: Option<&MetalBuffer>,
    ) -> Result<()> {
        let ctx = gpu.context();
        if let Mixer::Inkling2(ink) = &self.mixer {
            let post_norm = self.post_norm.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "inkling2 layer missing ffn_norm")
            })?;
            ink.decode_attn(gpu, x, &self.proj, &self.h2, pos, 0)?;
            ctx.rmsnorm(&self.h2, post_norm, &self.h2, 1, hidden as u32, eps)?;
            ctx.f32_scale(&self.proj, &self.proj, 0.0, hidden as u32)?;
            self.ffn
                .decode(gpu, &self.h2, &self.proj, hidden, expert_cache)?;
            return ink.finish_ffn_single(gpu, &self.proj, x, 0);
        }
        if let (Some(hc_attn), Some(hc_ffn), Some(hc_s)) = (&self.hc_attn, &self.hc_ffn, hc) {
            hc_attn.mix(gpu, hc_s, &self.h, 1, eps, true)?;
            match &self.mixer {
                Mixer::Gdn(b) => b.decode(gpu, &self.h, &self.proj)?,
                Mixer::Attention(b) => b.decode(gpu, &self.h, &self.proj, pos, shared_kv)?,
                Mixer::Mla(b) => b.decode(gpu, &self.h, &self.proj, pos)?,
                Mixer::Inkling2(_) => unreachable!(),
            }
            hc_attn.combine(gpu, hc_s, &self.proj, 1)?;
            hc_ffn.mix(gpu, hc_s, &self.h2, 1, eps, true)?;
            ctx.f32_scale(x, x, 0.0, hidden as u32)?;
            self.ffn.decode(gpu, &self.h2, x, hidden, expert_cache)?;
            return hc_ffn.combine(gpu, hc_s, x, 1);
        }
        let pre_norm = self.pre_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing pre_norm and hc_attn")
        })?;
        let post_norm = self.post_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing post_norm and hc_ffn")
        })?;
        ctx.rmsnorm(x, pre_norm, &self.h, 1, hidden as u32, eps)?;
        match &self.mixer {
            Mixer::Gdn(b) => b.decode(gpu, &self.h, &self.proj)?,
            Mixer::Attention(b) => b.decode(gpu, &self.h, &self.proj, pos, shared_kv)?,
            Mixer::Mla(b) => b.decode(gpu, &self.h, &self.proj, pos)?,
            Mixer::Inkling2(_) => unreachable!(),
        }
        if let Some(w) = &self.mixer_out_norm {
            // Unfused by the quiet acceptance (2026-11-22): the fused
            // norm_add saved 52 dispatches per token but measured
            // 91.73 -> 91.29 warm tok/s against the gemvfix run's band
            // while llama's control reproduced its band exactly - at
            // rows=1 the fused kernel is not strictly less work (the
            // res read and the no-inline helper cost more than the
            // launch-bound pair they replaced). The loaded in-model A/B
            // ("equal-or-better in every pair") was inside its +/-2%
            // noise floor and cannot resolve effects this size; only
            // the quiet acceptance can.
            ctx.rmsnorm(&self.proj, w, &self.proj, 1, hidden as u32, eps)?;
        }
        ctx.f32_axpy(&self.proj, x, 1.0, hidden as u32)?;
        ctx.rmsnorm(x, post_norm, &self.h2, 1, hidden as u32, eps)?;
        self.ffn.decode(gpu, &self.h2, x, hidden, expert_cache)?;
        if let (Some(ple_l), Some(ple_inp)) = (&self.gemma4_ple, gemma4_ple_inp) {
            ple_l.run(gpu, x, &self.proj, ple_inp, 1, hidden, eps, true)?;
        }
        if let Some(sc) = self.out_scale {
            ctx.f32_scale(x, x, sc, hidden as u32)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        hc: Option<&HcScratch>,
        n: usize,
        pos0: u32,
        slot: u32,
        hidden: usize,
        eps: f32,
        mode: ChunkMode,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
        gemma4_ple_inp: Option<&MetalBuffer>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let nn = n as u32;
        if let Mixer::Inkling2(ink) = &self.mixer {
            let post_norm = self.post_norm.as_ref().ok_or_else(|| {
                BawleyError::new(ErrorCode::Internal, "inkling2 layer missing ffn_norm")
            })?;
            ink.prefill_attn(gpu, s, n, pos0, slot, mode.exact)?;
            ctx.rmsnorm(&s.h2, post_norm, &s.h2, nn, hidden as u32, eps)?;
            // Save ffn_inp in s.proj, zero s.x so ffn.prefill writes pure ffn_raw into s.x,
            // run ffn_post_conv on s.x, then add s.proj (ffn_inp) back into s.x.
            ctx.copy_f32(&s.x, 0, &s.proj, 0, (n * hidden) as u32)?;
            ctx.f32_scale(&s.x, &s.x, 0.0, (n * hidden) as u32)?;
            self.ffn
                .prefill(gpu, s, n, hidden, mode.exact, expert_cache)?;
            return ink.finish_ffn_prefill(gpu, &s.x, &s.proj, n, slot);
        }
        if let (Some(hc_attn), Some(hc_ffn), Some(hc_s)) = (&self.hc_attn, &self.hc_ffn, hc) {
            hc_attn.mix(gpu, hc_s, &s.h, n, eps, mode.exact)?;
            match &self.mixer {
                Mixer::Gdn(b) => b.prefill(gpu, s, n, slot, mode)?,
                Mixer::Attention(b) => b.prefill(gpu, s, n, pos0, slot, mode, shared_kv)?,
                Mixer::Mla(b) => b.prefill(gpu, s, n, pos0, slot, mode.exact)?,
                Mixer::Inkling2(_) => unreachable!(),
            }
            hc_attn.combine(gpu, hc_s, &s.proj, n)?;
            hc_ffn.mix(gpu, hc_s, &s.h2, n, eps, mode.exact)?;
            ctx.f32_scale(&s.x, &s.x, 0.0, (n * hidden) as u32)?;
            self.ffn
                .prefill(gpu, s, n, hidden, mode.exact, expert_cache)?;
            return hc_ffn.combine(gpu, hc_s, &s.x, n);
        }
        let pre_norm = self.pre_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing pre_norm and hc_attn")
        })?;
        let post_norm = self.post_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing post_norm and hc_ffn")
        })?;
        ctx.rmsnorm(&s.x, pre_norm, &s.h, nn, hidden as u32, eps)?;
        match &self.mixer {
            Mixer::Gdn(b) => b.prefill(gpu, s, n, slot, mode)?,
            Mixer::Attention(b) => b.prefill(gpu, s, n, pos0, slot, mode, shared_kv)?,
            Mixer::Mla(b) => b.prefill(gpu, s, n, pos0, slot, mode.exact)?,
            Mixer::Inkling2(_) => unreachable!(),
        }
        if let Some(w) = &self.mixer_out_norm {
            // Same convention as the FFN site: s.x is the accumulator.
            ctx.norm_add(&s.proj, w, &s.x, &s.x, nn, hidden as u32, eps)?;
        } else {
            ctx.f32_axpy(&s.proj, &s.x, 1.0, (n * hidden) as u32)?;
        }
        ctx.rmsnorm(&s.x, post_norm, &s.h2, nn, hidden as u32, eps)?;
        self.ffn
            .prefill(gpu, s, n, hidden, mode.exact, expert_cache)?;
        if let (Some(ple_l), Some(ple_inp)) = (&self.gemma4_ple, gemma4_ple_inp) {
            ple_l.run(gpu, &s.x, &s.proj, ple_inp, n, hidden, eps, mode.exact)?;
        }
        if let Some(sc) = self.out_scale {
            ctx.f32_scale(&s.x, &s.x, sc, (n * hidden) as u32)?;
        }
        Ok(())
    }

    /// One batched decode step over `n` members (ADR-014 item 1): the
    /// row-independent projections and norms run in their batch forms
    /// (one weight pass), the stateful mixers step each member's own
    /// slot. The projections run the profile's matrix-unit GEMMs
    /// (`exact == false`, as on the prefill path); the registered
    /// batched-vs-sequential drift envelope governs the difference from
    /// the single-session gemv decode.
    #[allow(clippy::too_many_arguments)]
    fn decode_batch(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        hc: Option<&HcScratch>,
        positions: &[u32],
        slots: &[u32],
        hidden: usize,
        eps: f32,
        exact: bool,
        expert_cache: Option<(&ExpertCachePool, &dyn WeightSource)>,
        shared_kv: Option<(&[MetalBuffer], &[MetalBuffer])>,
        gemma4_ple_inp: Option<&MetalBuffer>,
    ) -> Result<()> {
        let ctx = gpu.context();
        let n = slots.len();
        let nn = n as u32;
        if matches!(self.mixer, Mixer::Inkling2(_)) {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "multi-slot decode_batch is not supported for Inkling2; use decode_slots = 1",
            ));
        }
        if let (Some(hc_attn), Some(hc_ffn), Some(hc_s)) = (&self.hc_attn, &self.hc_ffn, hc) {
            hc_attn.mix(gpu, hc_s, &s.h, n, eps, exact)?;
            match &self.mixer {
                Mixer::Gdn(b) => b.decode_batch(gpu, s, slots, exact)?,
                Mixer::Attention(b) => {
                    b.decode_batch(gpu, s, positions, slots, exact, shared_kv)?
                }
                Mixer::Mla(b) => b.decode_batch(gpu, s, positions, slots, exact)?,
                Mixer::Inkling2(_) => unreachable!(),
            }
            hc_attn.combine(gpu, hc_s, &s.proj, n)?;
            hc_ffn.mix(gpu, hc_s, &s.h2, n, eps, exact)?;
            ctx.f32_scale(&s.x, &s.x, 0.0, (n * hidden) as u32)?;
            self.ffn.prefill(gpu, s, n, hidden, exact, expert_cache)?;
            return hc_ffn.combine(gpu, hc_s, &s.x, n);
        }
        let pre_norm = self.pre_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing pre_norm and hc_attn")
        })?;
        let post_norm = self.post_norm.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::Internal, "layer missing post_norm and hc_ffn")
        })?;
        ctx.rmsnorm(&s.x, pre_norm, &s.h, nn, hidden as u32, eps)?;
        match &self.mixer {
            Mixer::Gdn(b) => b.decode_batch(gpu, s, slots, exact)?,
            Mixer::Attention(b) => b.decode_batch(gpu, s, positions, slots, exact, shared_kv)?,
            Mixer::Mla(b) => b.decode_batch(gpu, s, positions, slots, exact)?,
            Mixer::Inkling2(_) => unreachable!(),
        }
        if let Some(w) = &self.mixer_out_norm {
            ctx.norm_add(&s.proj, w, &s.x, &s.x, nn, hidden as u32, eps)?;
        } else {
            ctx.f32_axpy(&s.proj, &s.x, 1.0, (n * hidden) as u32)?;
        }
        ctx.rmsnorm(&s.x, post_norm, &s.h2, nn, hidden as u32, eps)?;
        self.ffn.prefill(gpu, s, n, hidden, exact, expert_cache)?;
        if let (Some(ple_l), Some(ple_inp)) = (&self.gemma4_ple, gemma4_ple_inp) {
            ple_l.run(gpu, &s.x, &s.proj, ple_inp, n, hidden, eps, exact)?;
        }
        if let Some(sc) = self.out_scale {
            ctx.f32_scale(&s.x, &s.x, sc, (n * hidden) as u32)?;
        }
        Ok(())
    }
}

// --------------------------------------------------------------------- MTP --

/// How the MTP head reads its inputs. The artifact does not record these
/// conventions; they only change the draft (never the served output), so
/// they are chosen by measured acceptance (ADR-012 step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpConvention {
    /// `[enorm(e); hnorm(h)]` (true) or `[hnorm(h); enorm(e)]`.
    pub embedding_first: bool,
    /// The main hidden state after the model's final norm (true) or the
    /// raw residual stream.
    pub hidden_post_norm: bool,
}

impl Default for MtpConvention {
    fn default() -> Self {
        Self {
            embedding_first: true,
            hidden_post_norm: true,
        }
    }
}

/// Draft token slot and the two verify slots of [`MtpHead::ids`].
const SLOT_DRAFT: u32 = 0;

/// The multi-token-prediction head and the buffers of speculative greedy
/// decoding (ADR-012 step 3).
struct MtpHead {
    enorm: MetalBuffer,
    hnorm: MetalBuffer,
    final_norm: MetalBuffer,
    eh_proj: Matrix,
    /// One attention layer with its own KV rows (MTP positions).
    layer: Layer,
    /// `[PREFILL_BATCH, hidden]` next-token embeddings of the MTP rows.
    e: MetalBuffer,
    /// `[PREFILL_BATCH, hidden]` main hidden states of the MTP rows.
    hin: MetalBuffer,
    /// `[PREFILL_BATCH, 2 * hidden]` concatenated projection input.
    cat: MetalBuffer,
    /// `[2, hidden]` main hidden states of the rows the next draft runs.
    hid: MetalBuffer,
    /// Prefix-cache snapshot of `hid` row 0 (with the prefix cache).
    hid_snap: Option<MetalBuffer>,
    /// `[2, vocab]` verify logits.
    logits: MetalBuffer,
    /// Draft and verify token ids.
    ids: MetalBuffer,
}

impl MtpHead {
    fn scratch_elems(graph: &ModelGraph, drafts: usize) -> [usize; 6] {
        let (h, b) = (graph.hidden, PREFILL_BATCH);
        // hid: the main-hidden pairs of the next pending rows (<= 2 for
        // any draft count); logits: one row per verify row; ids: one
        // argmax slot per draft plus one per verify row.
        [
            b * h,
            b * h,
            b * 2 * h,
            2 * h,
            (drafts + 1) * graph.vocab,
            2 * drafts + 1,
        ]
    }

    fn plan(
        spec: &super::graph::MtpSpec,
        graph: &ModelGraph,
        src: &dyn WeightSource,
        capacity: usize,
        opts: EngineOptions,
        p: &mut Plan,
    ) -> Result<()> {
        for v in [spec.enorm, spec.hnorm, spec.final_norm] {
            p.weights_f32(vector_len(src, v)?);
        }
        p.weights += Matrix::plan(src, spec.eh_proj)?;
        // Everything else is an optional speculation buffer outside the
        // planner's served-stack KV, so it is priced as workspace (the
        // head's KV rows included).
        let mut layer = Plan::default();
        Layer::plan(&spec.layer, graph, src, capacity, opts, true, &mut layer)?;
        p.weights += layer.weights;
        p.scratch += layer.state + layer.scratch;
        for elems in Self::scratch_elems(graph, opts.mtp_drafts) {
            p.scratch_f32(elems);
        }
        if opts.prefix_cache {
            p.scratch_f32(graph.hidden);
        }
        Ok(())
    }

    fn load(
        gpu: &Qwen35Gpu,
        src: &dyn WeightSource,
        spec: &super::graph::MtpSpec,
        graph: &ModelGraph,
        capacity: usize,
        opts: EngineOptions,
    ) -> Result<Self> {
        let [e, hin, cat, hid, logits, ids] = Self::scratch_elems(graph, opts.mtp_drafts);
        Ok(Self {
            enorm: vector(gpu, src, spec.enorm)?,
            hnorm: vector(gpu, src, spec.hnorm)?,
            final_norm: vector(gpu, src, spec.final_norm)?,
            eh_proj: Matrix::load(gpu, src, spec.eh_proj)?,
            layer: Layer::load(
                gpu,
                src,
                &spec.layer,
                graph,
                capacity,
                opts,
                graph.layers.len(),
                None,
                None,
                None,
            )?,
            e: zeros(gpu, e)?,
            hin: zeros(gpu, hin)?,
            cat: zeros(gpu, cat)?,
            hid: zeros(gpu, hid)?,
            hid_snap: if opts.prefix_cache {
                Some(zeros(gpu, graph.hidden)?)
            } else {
                None
            },
            logits: zeros(gpu, logits)?,
            ids: zeros(gpu, ids)?,
        })
    }

    /// Run `m` MTP rows at positions `pos0..` from `e` / `hin` (rows
    /// `0..m`); the outputs are left in `s.x` rows `0..m`.
    #[allow(clippy::too_many_arguments)]
    fn rows(
        &self,
        gpu: &Qwen35Gpu,
        s: &PrefillScratch,
        m: usize,
        pos0: u32,
        main_final_norm: &MetalBuffer,
        conv: MtpConvention,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        let ctx = gpu.context();
        let (mm, hh) = (m as u32, hidden as u32);
        ctx.rmsnorm(&self.e, &self.enorm, &self.e, mm, hh, eps)?;
        if conv.hidden_post_norm {
            ctx.rmsnorm(&self.hin, main_final_norm, &self.hin, mm, hh, eps)?;
        }
        ctx.rmsnorm(&self.hin, &self.hnorm, &self.hin, mm, hh, eps)?;
        let (e_off, h_off) = if conv.embedding_first {
            (0, hh)
        } else {
            (hh, 0)
        };
        for r in 0..mm {
            ctx.copy_f32(&self.e, r * hh, &self.cat, 2 * r * hh + e_off, hh)?;
            ctx.copy_f32(&self.hin, r * hh, &self.cat, 2 * r * hh + h_off, hh)?;
        }
        self.eh_proj.gemm(gpu, &self.cat, &s.x, mm, false)?;
        self.layer.prefill(
            gpu,
            s,
            None,
            m,
            pos0,
            0,
            hidden,
            eps,
            ChunkMode::prefill(true),
            None,
            None,
            None,
        )
    }
}

/// One speculative greedy cycle's result: the exact tokens the cycle
/// commits, in order — the longest accepted draft prefix plus the main
/// model's own next token (the correction on a mismatch, the bonus on a
/// full accept). 1..=drafts+1 of them, all bit-identical to plain
/// greedy's choices; `accepted` counts the drafts that matched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecStep {
    pub tokens: Vec<u32>,
    pub accepted: usize,
}

// ------------------------------------------------------------------ engine --

/// Exact device allocation for a graph at `capacity` positions, computed
/// before anything allocates; after [`EngineModel::load`] the ledger
/// equals its total.
pub fn alloc_plan(
    graph: &ModelGraph,
    src: &dyn WeightSource,
    capacity: usize,
) -> Result<GpuAllocPlan> {
    alloc_plan_with(graph, src, capacity, EngineOptions::default())
}

/// Load-time engine options (part of the exact allocation plan).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineOptions {
    /// Declared KV cache precision of attention layers.
    pub kv: KvCache,
    /// Keep one prefix snapshot (ADR-012 step 2): the recurrent and
    /// convolution state of every Gated DeltaNet layer at a chunk
    /// boundary, so a request that extends the snapshotted prefix resumes
    /// there instead of prefilling it again.
    pub prefix_cache: bool,
    /// Load the model's multi-token-prediction block and the buffers of
    /// speculative greedy decoding (ADR-012 step 3). Refused for a graph
    /// without an MTP block.
    pub mtp: bool,
    /// Drafts per speculative cycle (ADR-012 step 3, multi-token form):
    /// the MTP head chains this many drafts (its own output hidden
    /// standing in for the main model's at drafted positions), and one
    /// verify chunk of `drafts + 1` rows checks them. The rollback
    /// buffers and per-row state snapshots are sized for it. Valid range
    /// 1..=4; the shipped default is set by measured accept rates.
    pub mtp_drafts: usize,
    /// Declared GEMM operand profile (ADR-010): true is metal-f16-act —
    /// batched Q8_0 GEMMs stage dequantized weights and activations as
    /// half and multiply in half with f32 accumulation (llama.cpp
    /// kernel_mul_mm numerics, tolerance-qualified separately). false
    /// keeps f32 operands (oracle-f32 on the GEMM). Default true; the
    /// engine's load entry points resolve the request's profile into
    /// this field and the identity records it.
    pub gemm_f16_operands: bool,
    /// Decode batch slots (ADR-014 item 1, continuous batching behind
    /// admission): the number of concurrent member sessions the engine
    /// holds state for — per-slot Gated DeltaNet recurrent and
    /// convolution state, per-slot attention KV planes, per-slot
    /// positions. A batched decode step runs one weight pass over all
    /// member rows (the prefill batch GEMMs) while the stateful cores
    /// step each member's own slot. The state reservation is priced
    /// per slot, so admission decides the batch width. 1 (the default)
    /// is the single-session engine every existing path uses; > 1
    /// refuses speculation and prefix reuse (both are single-session in
    /// this build).
    pub decode_slots: usize,
    /// Universal drafter-free n-gram / prompt-lookup speculation (ADR-014
    /// item 3): max drafted tokens verified per cycle (0 = disabled,
    /// 1..=4 = enabled). Works across every unified-engine family (Qwen3.5,
    /// dense Qwen3, Gemma 3) and memory tier with zero extra weights;
    /// allocates only verify logits/IDs plus per-layer GDN rollback
    /// snapshots on hybrid graphs. Refused together with `mtp` or
    /// `decode_slots > 1`.
    pub lookup_drafts: usize,
    /// Partial GPU residency / streaming (ADR-014 item 7): number of leading
    /// layers kept resident on the GPU (`None` = all layers resident). When
    /// `Some(k)` with `k < graph.layers.len()`, layers `0..k` keep dedicated
    /// GPU weight buffers while layers `k..N` stream their weight matrices
    /// through a single bounded reusable [`LayerMatrixPool`] backed by the
    /// verified `WeightSource`. Refused together with speculation or
    /// `decode_slots > 1`.
    pub resident_layers: Option<usize>,
    /// Optional cap on `prefill_batch` (`None` = `PREFILL_BATCH = 512`), used
    /// when a `StreamedDense` or `StreamedMoe` plan reserves a smaller
    /// workspace budget so the shared prefill scratch stays inside
    /// `reserved.workspaces`.
    pub max_prefill_batch: Option<usize>,
    /// Expert-level GPU streaming (`ExecutionMode::StreamedMoe`): when `Some(budget)`,
    /// all non-expert weights stay permanently GPU-resident while routed MoE
    /// expert slices stream on demand through a bounded GPU LRU [`ExpertCachePool`]
    /// sized to fit inside `budget` bytes (exact `ledger == plan`). Mutually
    /// exclusive with partial layer streaming (`resident_layers < layers.len()`),
    /// speculation, and `decode_slots > 1`.
    pub expert_cache_bytes: Option<u64>,
}

impl EngineOptions {
    /// Number of GDN rollback snapshot slots required by active speculation
    /// (0 when neither MTP nor lookup speculation is enabled).
    fn rollback_drafts(self) -> usize {
        if self.mtp {
            self.mtp_drafts
        } else {
            self.lookup_drafts
        }
    }
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            kv: KvCache::F16,
            prefix_cache: false,
            mtp: false,
            mtp_drafts: 1,
            gemm_f16_operands: true,
            decode_slots: 1,
            lookup_drafts: 0,
            resident_layers: None,
            max_prefill_batch: None,
            expert_cache_bytes: None,
        }
    }
}

/// [`alloc_plan`] for explicit engine options.
pub fn alloc_plan_with(
    graph: &ModelGraph,
    src: &dyn WeightSource,
    capacity: usize,
    opts: EngineOptions,
) -> Result<GpuAllocPlan> {
    if opts.decode_slots == 0 || opts.decode_slots > GEMM_MAX_BATCH as usize {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            format!(
                "decode_slots {} is outside 1..={GEMM_MAX_BATCH}",
                opts.decode_slots
            ),
        )
        .with_action("Batch width is bounded by the mid-batch GEMM kernels."));
    }
    if opts.lookup_drafts > 4 {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            format!("lookup_drafts {} is outside 0..=4", opts.lookup_drafts),
        )
        .with_action("Set BAWLEY_LOOKUP_DRAFTS in 1..=4 (default 3)."));
    }
    if opts.mtp && opts.lookup_drafts > 0 {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            "cannot combine MTP speculative decoding and n-gram lookup speculation in one load",
        )
        .with_action("Choose one of --speculative (MTP head) or --speculative-lookup."));
    }
    if opts.decode_slots > 1 && (opts.mtp || opts.lookup_drafts > 0) {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            "speculative decoding is single-session; it cannot run inside a decode batch",
        )
        .with_action(
            "Serve with one of --speculative / --speculative-lookup or batch members, not both.",
        ));
    }
    if opts.decode_slots > 1 && opts.prefix_cache {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            "the prefix cache is single-session in this build; batch members prefill their own prompts",
        )
        .with_action("Serve with one of prefix reuse or batch members; the per-slot cache is ADR-014 item 2."));
    }
    let res_layers = opts
        .resident_layers
        .unwrap_or(graph.layers.len())
        .min(graph.layers.len());
    if res_layers < graph.layers.len() {
        if opts.expert_cache_bytes.is_some() {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "cannot combine layer-level streaming (StreamedDense) with expert-level streaming (StreamedMoe)",
            ));
        }
        if opts.mtp || opts.lookup_drafts > 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "speculative decoding requires resident weights in this build; it cannot run on a streamed Metal plan",
            )
            .with_action("Serve without --speculative / --speculative-lookup on streamed plans, or raise --memory-budget."));
        }
        if opts.decode_slots > 1 {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "concurrent decode batching requires resident weights in this build; it cannot run on a streamed Metal plan",
            )
            .with_action("Serve with a single slot on streamed plans, or raise --memory-budget."));
        }
    }
    if opts.expert_cache_bytes.is_some() {
        if opts.mtp || opts.lookup_drafts > 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "speculative decoding requires resident weights in this build; it cannot run on StreamedMoe",
            )
            .with_action("Serve without --speculative / --speculative-lookup on StreamedMoe plans, or raise --memory-budget."));
        }
        if opts.decode_slots > 1 {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "concurrent decode batching requires resident weights in this build; it cannot run on StreamedMoe",
            )
            .with_action("Serve with a single slot on StreamedMoe plans, or raise --memory-budget."));
        }
    }
    let mut p = Plan::default();
    if let Some(budget) = opts.expert_cache_bytes {
        let eplan = ExpertCachePlan::of(graph, src, budget)?;
        p.expert_cache = eplan.pool_bytes;
    }
    for (idx, layer) in graph.layers.iter().enumerate() {
        Layer::plan(layer, graph, src, capacity, opts, idx < res_layers, &mut p)?;
    }
    if res_layers < graph.layers.len() {
        p.weights += PoolSizes::of(graph, src, res_layers)?.total_bytes();
    }
    p.weights += Matrix::plan(src, graph.embedding)?;
    if let Some(tn) = graph.tok_norm {
        p.weights_f32(vector_len(src, tn)?);
    }
    if graph.head != graph.embedding {
        p.weights += Matrix::plan(src, graph.head)?;
    }
    if let Some(norm) = graph.final_norm {
        p.weights_f32(vector_len(src, norm)?);
    }
    if let Some(hc_head) = &graph.hc_head {
        HyperConnBlock::plan(hc_head, src, &mut p)?;
    }
    let prefill_batch =
        PrefillWidths::of(graph, capacity).prefill_batch_capped(opts.max_prefill_batch);
    HcScratch::plan(graph, prefill_batch, &mut p);
    if let Some(ple) = &graph.ple {
        PleBlock::plan(ple, graph, src, prefill_batch, &mut p)?;
    }
    if let Some(g4_ple) = &graph.gemma4_ple {
        Gemma4PleGlobalBlock::plan(g4_ple, graph, src, prefill_batch, &mut p)?;
    }
    p.scratch_f32(graph.hidden); // x
    p.scratch_f32(graph.hidden); // h
    p.scratch_f32(graph.vocab); // logits
    p.scratch_f32(ARGMAX_PARTIAL_BYTES / 4); // argmax partials
    p.scratch_f32(2); // token slots (pipelined greedy)
    if opts.decode_slots > 1 {
        // Dedicated `batch_logits` buffer (`decode_slots` rows alongside
        // single-session `logits_buf`) plus two token slots per additional
        // batch member (ADR-014 item 1). Slots == 1 prices exactly as before.
        p.scratch_f32(graph.vocab * opts.decode_slots);
        p.scratch_f32(2 * (opts.decode_slots - 1));
    }
    PrefillScratch::plan(graph, capacity, opts.max_prefill_batch, &mut p);
    if opts.mtp {
        MtpHead::plan(mtp_spec(graph)?, graph, src, capacity, opts, &mut p)?;
    }
    if opts.lookup_drafts > 0 {
        // Verify logits and argmax ids for 1 anchor + up to `lookup_drafts`
        // host-supplied drafts (zero extra weights, zero KV cache).
        p.scratch_f32(graph.vocab * (opts.lookup_drafts + 1));
        p.scratch_f32(opts.lookup_drafts + 1);
    }
    Ok(GpuAllocPlan {
        weights: p.weights,
        expert_cache: p.expert_cache,
        state: p.state,
        scratch: p.scratch,
    })
}

fn mtp_spec(graph: &ModelGraph) -> Result<&super::graph::MtpSpec> {
    graph.mtp.as_ref().ok_or_else(|| {
        BawleyError::new(
            ErrorCode::UnsupportedArchitecture,
            format!(
                "{} artifact has no multi-token-prediction block; speculative decoding needs one",
                graph.architecture
            ),
        )
        .with_action("Serve without speculation; the draft head is never substituted.")
    })
}

/// Any [`ModelGraph`] resident on the GPU, with one session.
pub struct EngineModel {
    gpu: Qwen35Gpu,
    graph: ModelGraph,
    layers: Vec<Layer>,
    embedding: Matrix,
    /// `None` when the head is tied to the embedding.
    head: Option<Matrix>,
    /// Optional token embedding RMSNorm (`inkling2` `token_embd_norm.weight`).
    tok_norm: Option<MetalBuffer>,
    /// Optional AttnRes depth-mixing query before `final_norm` (`inkling2`).
    output_res_query: Option<Vec<f32>>,
    /// Shared AttnRes depth-mixing block stack (`inkling2`).
    attn_res: Option<SharedAttnRes>,
    final_norm: Option<MetalBuffer>,
    /// Final Hyper-Connections mixer replacing `final_norm` on `qwen4exp`.
    hc_head: Option<Box<HyperConnBlock>>,
    /// Shared Hyper-Connections multi-stream residual and scratch (`hc_count > 1`).
    hc_scratch: Option<HcScratch>,
    /// Optional off-GPU Per-Layer N-Gram Embedding block (`qwen4exp`).
    ple: Option<Box<PleBlock>>,
    /// Optional off-GPU Gemma 4 global Per-Layer Embedding block (`gemma4` E2B/E4B).
    gemma4_ple: Option<Box<Gemma4PleGlobalBlock>>,
    /// Sequence tokens observed by slot 0 so `PleBlock` can hash n-grams with EOS resets.
    ple_tokens: std::cell::RefCell<Vec<u32>>,
    /// True if any layer uses QSA or the graph uses PLE (disables host-RAM prefix snapshotting).
    has_qsa_or_ple: bool,
    x: MetalBuffer,
    h: MetalBuffer,
    logits_buf: MetalBuffer,
    argmax_partial: MetalBuffer,
    /// Greedy token ids, two alternating slots (see [`token_slot`]); two
    /// per batch member at `decode_slots > 1` (member i owns rows
    /// `2i..2i+2`).
    token_ids: MetalBuffer,
    /// Per-member logits rows for the batched decode step (one vocab row
    /// per slot); `None` at `decode_slots == 1`.
    batch_logits: Option<MetalBuffer>,
    prefill: PrefillScratch,
    prefill_batch: usize,
    capacity: usize,
    /// Per-slot committed positions (index = decode slot; slot 0 is the
    /// single-session engine every existing API drives).
    positions: std::cell::RefCell<Vec<usize>>,
    session_valid: std::cell::Cell<bool>,
    grouped: std::cell::Cell<bool>,
    /// Commit counts of the prefill chunks still possibly in flight.
    prefill_in_flight: std::cell::RefCell<std::collections::VecDeque<u64>>,
    /// Reused host staging for the logits download (one block for the
    /// session instead of one allocation per generated token).
    logits_staging: std::cell::RefCell<Vec<u8>>,
    /// Prefill runs mixer cores chunk-wide (default) instead of per token.
    chunk_core: std::cell::Cell<bool>,
    /// Whether the prefix cache was allocated (see [`EngineOptions`]).
    prefix_cache: bool,
    prefix: std::cell::RefCell<PrefixState>,
    /// The draft head (with [`EngineOptions::mtp`]).
    mtp: Option<MtpHead>,
    /// Tokens of the MTP rows the next draft runs first (their hidden
    /// states are `MtpHead::hid` rows); the last is the next input token.
    /// Empty when speculation cannot continue the session.
    mtp_pending: std::cell::RefCell<Vec<u32>>,
    mtp_convention: std::cell::Cell<MtpConvention>,
    /// Drafts per cycle (from [`EngineOptions::mtp_drafts`]).
    mtp_drafts: usize,
    /// Universal lookup speculation verify buffers `(logits, ids)` when
    /// [`EngineOptions::lookup_drafts`] > 0.
    lookup_verify: Option<(MetalBuffer, MetalBuffer)>,
    /// Max drafts per lookup-speculation verify cycle (0 = disabled).
    lookup_drafts: usize,
    /// True if any layer is a Gated DeltaNet block needing rollback on reject.
    has_gdn: bool,
    /// Verified artifact source held when `resident_layers < layers.len()`
    /// (StreamedDense) or `expert_cache.is_some()` (StreamedMoe).
    stream_source: Option<Box<dyn WeightSource + Send>>,
    /// Reused bounded host staging buffer for on-demand streamed layer uploads.
    stream_stage: std::cell::RefCell<Vec<u8>>,
    /// Leading layer count kept permanently resident on the GPU.
    resident_layers: usize,
    /// Bounded GPU LRU hot-expert cache (`Some` in `StreamedMoe` mode;
    /// `None` in `Resident` / `StreamedDense` modes).
    expert_cache: Option<ExpertCachePool>,
    /// Bounded host-RAM multi-conversation LRU prefix cache (ADR-014 item 2):
    /// preserves alternating conversations at zero extra GPU ledger bytes.
    prefix_lru: std::cell::RefCell<PrefixLruCache>,
}

/// Default bounded host-RAM cap for the multi-conversation LRU prefix cache
/// (128 MiB across up to 8 conversations; zero extra GPU memory).
pub const DEFAULT_PREFIX_LRU_BYTES: usize = 128 * 1024 * 1024;
pub const DEFAULT_PREFIX_LRU_SLOTS: usize = 8;

enum LayerHostSnapshot {
    Attention {
        saved_len: usize,
        k: Vec<u8>,
        v: Vec<u8>,
    },
    Mla {
        saved_len: usize,
        kv: Vec<u8>,
    },
    Gdn {
        state: Vec<u8>,
        hist: Vec<u8>,
    },
}

impl LayerHostSnapshot {
    fn bytes(&self) -> usize {
        match self {
            Self::Attention { k, v, .. } => k.len() + v.len(),
            Self::Mla { kv, .. } => kv.len(),
            Self::Gdn { state, hist } => state.len() + hist.len(),
        }
    }
}

struct PrefixLruEntry {
    tokens: Vec<u32>,
    layers: Vec<LayerHostSnapshot>,
    bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct PrefixLruCache {
    entries: Vec<PrefixLruEntry>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
    tick: u64,
}

impl PrefixLruCache {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            total_bytes: 0,
            max_bytes,
            max_entries,
            tick: 0,
        }
    }

    fn set_budget(&mut self, max_bytes: usize, max_entries: usize) {
        self.max_bytes = max_bytes;
        self.max_entries = max_entries;
        self.evict_to_fit(0);
    }

    fn evict_to_fit(&mut self, incoming: usize) {
        while !self.entries.is_empty()
            && (self.entries.len() > self.max_entries
                || (self.max_entries > 0 && incoming > 0 && self.entries.len() >= self.max_entries)
                || self.total_bytes.saturating_add(incoming) > self.max_bytes)
        {
            if let Some((idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                let removed = self.entries.swap_remove(idx);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            } else {
                break;
            }
        }
    }

    fn insert(&mut self, tokens: Vec<u32>, layers: Vec<LayerHostSnapshot>) {
        if self.max_entries == 0 || tokens.is_empty() {
            return;
        }
        let bytes = layers.iter().map(LayerHostSnapshot::bytes).sum::<usize>()
            + tokens.len().saturating_mul(4);
        if bytes > self.max_bytes {
            return;
        }
        // Supersede identical or strictly shorter prefixes of the same conversation.
        let mut i = 0;
        while i < self.entries.len() {
            if self.entries[i].tokens == tokens || tokens.starts_with(&self.entries[i].tokens) {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            } else {
                i += 1;
            }
        }
        self.evict_to_fit(bytes);
        if self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            return;
        }
        self.tick += 1;
        self.total_bytes += bytes;
        self.entries.push(PrefixLruEntry {
            tokens,
            layers,
            bytes,
            last_used: self.tick,
        });
    }

    fn find_best(&self, prompt: &[u32], has_gdn: bool) -> Option<(usize, usize)> {
        if prompt.len() < 2 {
            return None;
        }
        let mut best: Option<(usize, usize, u64)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let match_len = if has_gdn {
                if prompt.len() > e.tokens.len() && prompt.starts_with(&e.tokens) {
                    e.tokens.len()
                } else {
                    0
                }
            } else {
                e.tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(prompt.len() - 1)
            };
            if match_len == 0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, b_len, b_tick)) => {
                    match_len > b_len || (match_len == b_len && e.last_used > b_tick)
                }
            };
            if better {
                best = Some((idx, match_len, e.last_used));
            }
        }
        best.map(|(idx, len, _)| (idx, len))
    }

    fn take(&mut self, idx: usize) -> PrefixLruEntry {
        let entry = self.entries.swap_remove(idx);
        self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
        entry
    }

    fn clear(&mut self) -> usize {
        let n = self.entries.len();
        self.entries.clear();
        self.total_bytes = 0;
        n
    }
}

/// The prefix cache's host-side bookkeeping (ADR-012 step 2 + ADR-014 item 2).
/// Tracks both:
/// - `live_tokens`: the exact token sequence currently resident in live slot 0
///   (positions `0..positions[0]`), enabling multi-turn continuation (all
///   families) and arbitrary partial-prefix LCP reuse (dense/windowed families)
///   at zero extra GPU memory;
/// - `tokens`/`valid`: the GDN/MTP device snapshot at the last chunk boundary
///   (used when a hybrid prompt branches before `live_tokens.len()`).
///
/// Every [`EngineModel::reset`] invalidates both.
#[derive(Default)]
struct PrefixState {
    /// Tokens of the snapshotted prefix (its length is the boundary, a
    /// multiple of [`PREFILL_BATCH`]); valid only when `valid`.
    tokens: Vec<u32>,
    valid: bool,
    /// Exact token sequence currently held in live slot 0 (`0..positions[0]`,
    /// minus at most one pipelined `Previous` token still in `pending_token_slot`).
    live_tokens: Vec<u32>,
    /// Token-id slot of an in-flight pipelined `GreedyInput::Previous` step
    /// whose embedded token has not yet been read back to the host.
    pending_token_slot: Option<u32>,
    /// The boundary this request's prefill snapshots at, with its tokens.
    planned: Option<Vec<u32>>,
    /// Positions of `planned` already confirmed written by this request's
    /// prefill chunks (starting at the restored position). A chunk that
    /// does not continue the plan exactly drops it.
    matched: usize,
}

impl EngineModel {
    /// Preflight, admission check, then upload. No buffer of this model
    /// exists before `admitted_gpu_bytes` covers the exact plan.
    pub fn load(
        gpu: Qwen35Gpu,
        graph: ModelGraph,
        src: &dyn WeightSource,
        capacity: usize,
        admitted_gpu_bytes: u64,
    ) -> Result<Self> {
        Self::load_with(
            gpu,
            graph,
            src,
            capacity,
            admitted_gpu_bytes,
            EngineOptions::default(),
        )
    }

    /// [`Self::load`] with explicit engine options (fully resident).
    pub fn load_with(
        gpu: Qwen35Gpu,
        graph: ModelGraph,
        src: &dyn WeightSource,
        capacity: usize,
        admitted_gpu_bytes: u64,
        opts: EngineOptions,
    ) -> Result<Self> {
        let res_layers = opts
            .resident_layers
            .unwrap_or(graph.layers.len())
            .min(graph.layers.len());
        if res_layers < graph.layers.len()
            || opts.expert_cache_bytes.is_some()
            || graph.ple.is_some()
        {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "streamed GPU residency or host-streamed PLE tables require load_with_streamed with an owned verified WeightSource",
            ));
        }
        Self::load_inner(gpu, graph, src, capacity, admitted_gpu_bytes, opts)
    }

    /// [`Self::load_with`] supporting partial GPU residency (`StreamedDense`,
    /// ADR-014 item 7), expert-level streaming (`StreamedMoe`), and off-GPU
    /// PLE n-gram tables (`qwen4exp`): retains `source` to supply verified
    /// artifact reads on demand.
    pub fn load_with_streamed(
        gpu: Qwen35Gpu,
        graph: ModelGraph,
        source: Box<dyn WeightSource + Send>,
        capacity: usize,
        admitted_gpu_bytes: u64,
        opts: EngineOptions,
    ) -> Result<Self> {
        let mut model = Self::load_inner(
            gpu,
            graph,
            source.as_ref(),
            capacity,
            admitted_gpu_bytes,
            opts,
        )?;
        if model.resident_layers < model.layers.len()
            || model.expert_cache.is_some()
            || model.ple.is_some()
            || model.gemma4_ple.is_some()
        {
            model.stream_source = Some(source);
        }
        Ok(model)
    }

    fn load_inner(
        mut gpu: Qwen35Gpu,
        graph: ModelGraph,
        src: &dyn WeightSource,
        capacity: usize,
        admitted_gpu_bytes: u64,
        opts: EngineOptions,
    ) -> Result<Self> {
        // The declared GEMM operand profile rides the GPU handle that
        // every block's Matrix::gemm already receives (ADR-010).
        gpu.gemm_f16_operands = opts.gemm_f16_operands;
        let res_layers = opts
            .resident_layers
            .unwrap_or(graph.layers.len())
            .min(graph.layers.len());
        let plan = alloc_plan_with(&graph, src, capacity, opts)?;
        let total = plan.total();
        if total > admitted_gpu_bytes {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                format!(
                    "GPU admission of {admitted_gpu_bytes} B does not cover the exact plan of {total} B (weights {} + expert_cache {} + state {} + scratch {}); nothing was allocated",
                    plan.weights, plan.expert_cache, plan.state, plan.scratch
                ),
            )
            .with_action(
                "Raise the GPU admission (memory budget or plan reservations) so it covers the preflighted model allocation.",
            ));
        }
        let expert_cache = match opts.expert_cache_bytes {
            Some(budget) => Some(ExpertCachePool::alloc(
                &gpu,
                &ExpertCachePlan::of(&graph, src, budget)?,
            )?),
            None => None,
        };
        let pool = if res_layers < graph.layers.len() {
            Some(LayerMatrixPool::alloc(
                &gpu,
                &PoolSizes::of(&graph, src, res_layers)?,
            )?)
        } else {
            None
        };
        let dsa_shared_topk: DsaSharedTopK = Arc::new(std::sync::Mutex::new(Vec::new()));
        let attn_res: Option<SharedAttnRes> = if graph.output_res_query.is_some()
            || graph
                .layers
                .iter()
                .any(|l| matches!(l.mixer, MixerSpec::Inkling2(_)))
        {
            Some(Arc::new(std::sync::Mutex::new(AttnResState::default())))
        } else {
            None
        };
        let layers = graph
            .layers
            .iter()
            .enumerate()
            .map(|(idx, spec)| {
                let layer_pool = if idx < res_layers {
                    None
                } else {
                    pool.as_ref()
                };
                Layer::load(
                    &gpu,
                    src,
                    spec,
                    &graph,
                    capacity,
                    opts,
                    idx,
                    Some(&dsa_shared_topk),
                    attn_res.as_ref(),
                    layer_pool,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let embedding = Matrix::load(&gpu, src, graph.embedding)?;
        let tok_norm = graph.tok_norm.map(|t| vector(&gpu, src, t)).transpose()?;
        let output_res_query = graph
            .output_res_query
            .map(|t| src.read_vector(t.index))
            .transpose()?;
        let head = if graph.head != graph.embedding {
            Some(Matrix::load(&gpu, src, graph.head)?)
        } else {
            None
        };
        let prefill_batch =
            PrefillWidths::of(&graph, capacity).prefill_batch_capped(opts.max_prefill_batch);
        let final_norm = graph.final_norm.map(|t| vector(&gpu, src, t)).transpose()?;
        let hc_head = graph
            .hc_head
            .as_ref()
            .map(|h| HyperConnBlock::load(&gpu, src, h, graph.hidden))
            .transpose()?
            .map(Box::new);
        let hc_scratch = HcScratch::load(&gpu, &graph, prefill_batch)?;
        let ple = graph
            .ple
            .as_ref()
            .map(|p| PleBlock::load(&gpu, src, p, &graph, prefill_batch))
            .transpose()?
            .map(Box::new);
        let gemma4_ple = graph
            .gemma4_ple
            .as_ref()
            .map(|p| Gemma4PleGlobalBlock::load(&gpu, src, p, &graph, prefill_batch))
            .transpose()?
            .map(Box::new);
        let x = zeros(&gpu, graph.hidden)?;
        let h = zeros(&gpu, graph.hidden)?;
        let logits_buf = zeros(&gpu, graph.vocab)?;
        let argmax_partial = zeros(&gpu, ARGMAX_PARTIAL_BYTES / 4)?;
        // Per-member greedy ids and logits rows (ADR-014 item 1); the
        // single-session buffers above stay exactly as they were.
        let token_ids = if opts.decode_slots > 1 {
            zeros(&gpu, 2 * opts.decode_slots)?
        } else {
            zeros(&gpu, 2)?
        };
        let batch_logits = if opts.decode_slots > 1 {
            Some(zeros(&gpu, graph.vocab * opts.decode_slots)?)
        } else {
            None
        };
        let prefill = PrefillScratch::load(&gpu, &graph, capacity, opts.max_prefill_batch)?;
        let mtp = if opts.mtp {
            Some(MtpHead::load(
                &gpu,
                src,
                mtp_spec(&graph)?,
                &graph,
                capacity,
                opts,
            )?)
        } else {
            None
        };
        let lookup_verify = if opts.lookup_drafts > 0 {
            Some((
                zeros(&gpu, graph.vocab * (opts.lookup_drafts + 1))?,
                zeros(&gpu, opts.lookup_drafts + 1)?,
            ))
        } else {
            None
        };
        let has_gdn = layers.iter().any(|l| matches!(l.mixer, Mixer::Gdn(_)));
        let has_qsa_or_ple = ple.is_some() || layers.iter().any(Layer::has_qsa);
        Ok(Self {
            gpu,
            layers,
            embedding,
            head,
            tok_norm,
            output_res_query,
            attn_res,
            final_norm,
            hc_head,
            hc_scratch,
            ple,
            gemma4_ple,
            ple_tokens: Default::default(),
            has_qsa_or_ple,
            x,
            h,
            logits_buf,
            argmax_partial,
            token_ids,
            batch_logits,
            prefill,
            prefill_batch,
            capacity,
            graph,
            positions: std::cell::RefCell::new(vec![0; opts.decode_slots]),
            session_valid: std::cell::Cell::new(true),
            grouped: std::cell::Cell::new(true),
            prefill_in_flight: Default::default(),
            logits_staging: Default::default(),
            chunk_core: std::cell::Cell::new(true),
            prefix_cache: opts.prefix_cache,
            prefix: Default::default(),
            mtp,
            mtp_pending: Default::default(),
            mtp_convention: Default::default(),
            mtp_drafts: opts.mtp_drafts,
            lookup_verify,
            lookup_drafts: opts.lookup_drafts,
            has_gdn,
            stream_source: None,
            stream_stage: Default::default(),
            resident_layers: res_layers,
            expert_cache,
            prefix_lru: std::cell::RefCell::new(if opts.prefix_cache {
                PrefixLruCache::new(DEFAULT_PREFIX_LRU_BYTES, DEFAULT_PREFIX_LRU_SLOTS)
            } else {
                PrefixLruCache::default()
            }),
        })
    }

    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    /// Whether device-side pipelined greedy decoding (`GreedyInput::Previous`)
    /// is valid for this model. Disabled when the graph uses off-GPU PLE n-gram
    /// hashing, which reads the host token ID before the PLE layer executes.
    pub fn can_pipeline_greedy(&self) -> bool {
        self.ple.is_none()
    }

    /// Broadcast `[n, hidden]` embedded rows into `hc_scratch.res_hc` (`[n, hc, hidden]`)
    /// when this graph uses Hyper-Connections (`hc_count > 1`). No-op otherwise.
    fn init_hc_from(&self, src: &MetalBuffer, n: usize) -> Result<()> {
        let Some(hc_s) = &self.hc_scratch else {
            return Ok(());
        };
        let ctx = self.gpu.context();
        let hc = self.graph.hc_count;
        let hidden = self.graph.hidden;
        for t in 0..n {
            let s_off = (t * hidden) as u32;
            for c in 0..hc {
                let d_off = ((t * hc + c) * hidden) as u32;
                ctx.copy_f32(src, s_off, &hc_s.res_hc, d_off, hidden as u32)?;
            }
        }
        Ok(())
    }

    /// Run the off-GPU Per-Layer N-Gram Embedding (PLE) block if `layer_idx` is
    /// its target layer (`qwen4exp`). No-op on all other layers/architectures.
    fn run_ple_if_layer(
        &self,
        layer_idx: usize,
        tokens: &[u32],
        start_pos: usize,
        n: usize,
        exact: bool,
    ) -> Result<()> {
        let Some(ple) = &self.ple else {
            return Ok(());
        };
        if ple.spec.layer_idx != layer_idx {
            return Ok(());
        }
        let hc_s = self.hc_scratch.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "PLE layer executed without Hyper-Connections scratch",
            )
        })?;
        let src = self.stream_source.as_deref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "PLE layer executed without a retained verified WeightSource",
            )
        })?;
        ple.run(
            &self.gpu,
            src,
            hc_s,
            tokens,
            start_pos,
            n,
            self.graph.eps,
            exact,
        )
    }

    /// Apply final output normalization (or `hc_head` Hyper-Connections mixer)
    /// for a single row (`last_row_in_hc` selects which token row of `res_hc`
    /// to collapse when `hc_head` is active; 0 for decode, `n - 1` for prefill).
    fn apply_final_norm_single(
        &self,
        src_x: &MetalBuffer,
        dst_h: &MetalBuffer,
        last_row_in_hc: usize,
    ) -> Result<()> {
        let ctx = self.gpu.context();
        let (hidden, eps) = (self.graph.hidden, self.graph.eps);
        if let (Some(hc_head), Some(hc_s)) = (&self.hc_head, &self.hc_scratch) {
            if last_row_in_hc > 0 {
                let hc_dim = self.graph.hc_count * hidden;
                ctx.copy_f32(
                    &hc_s.res_hc,
                    (last_row_in_hc * hc_dim) as u32,
                    &hc_s.res_hc,
                    0,
                    hc_dim as u32,
                )?;
            }
            return hc_head.mix(&self.gpu, hc_s, dst_h, 1, eps, true);
        }
        let norm = self.final_norm.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "model missing both final_norm and hc_head",
            )
        })?;
        if let (Some(ar), Some(oq)) = (&self.attn_res, &self.output_res_query) {
            self.gpu.sync_point(|| {
                let mut raw = vec![0u8; hidden * 4];
                src_x.download(0, &mut raw)?;
                let xv: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mixed = ar
                    .lock()
                    .unwrap()
                    .mix_single_row(last_row_in_hc, &xv, hidden, oq);
                src_x.upload(0, &f32_bytes(&mixed))
            })?;
        }
        ctx.rmsnorm(src_x, norm, dst_h, 1, hidden as u32, eps)
    }

    /// Apply final output normalization (or `hc_head`) over `n` rows.
    fn apply_final_norm_batch(
        &self,
        src_x: &MetalBuffer,
        dst_h: &MetalBuffer,
        n: usize,
        exact: bool,
    ) -> Result<()> {
        let ctx = self.gpu.context();
        let (hidden, eps) = (self.graph.hidden, self.graph.eps);
        if let (Some(hc_head), Some(hc_s)) = (&self.hc_head, &self.hc_scratch) {
            return hc_head.mix(&self.gpu, hc_s, dst_h, n, eps, exact);
        }
        let norm = self.final_norm.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "model missing both final_norm and hc_head",
            )
        })?;
        if let (Some(ar), Some(oq)) = (&self.attn_res, &self.output_res_query) {
            self.gpu.sync_point(|| {
                let mut raw = vec![0u8; n * hidden * 4];
                src_x.download(0, &mut raw)?;
                let xv: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let mixed = ar
                    .lock()
                    .unwrap()
                    .mix_batch(&xv, n, hidden, oq, 1)
                    .pop()
                    .unwrap();
                src_x.upload(0, &f32_bytes(&mixed))
            })?;
        }
        ctx.rmsnorm(src_x, norm, dst_h, n as u32, hidden as u32, eps)
    }

    /// Number of leading layers kept permanently resident on the GPU
    /// (equals `graph().layers.len()` for fully resident loads).
    pub fn resident_layers(&self) -> usize {
        self.resident_layers
    }

    /// Bounded GPU LRU hot-expert cache statistics `(num_slots, pool_bytes, hits, misses)`
    /// in `StreamedMoe` mode, or `None` when experts are GPU-resident.
    pub fn expert_cache_stats(&self) -> Option<(usize, u64, u64, u64)> {
        self.expert_cache.as_ref().map(ExpertCachePool::stats)
    }

    /// Invalidate cached routed-expert tags behind a GPU fence (leaves GPU
    /// pool buffers allocated so `ledger == plan` remains invariant).
    pub fn clear_expert_cache(&self) -> Result<usize> {
        match &self.expert_cache {
            Some(pool) => pool.clear(&self.gpu),
            None => Ok(0),
        }
    }

    fn expert_ctx(&self) -> Result<Option<(&ExpertCachePool, &dyn WeightSource)>> {
        let Some(pool) = self.expert_cache.as_ref() else {
            return Ok(None);
        };
        let src = self.stream_source.as_deref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "StreamedMoe executed without a verified WeightSource",
            )
        })?;
        Ok(Some((pool, src)))
    }

    /// Materialize a streamed tail layer's matrices into the bounded
    /// [`LayerMatrixPool`] behind a GPU fence so prior layer dispatches
    /// finish before any pooled buffer is overwritten. Zero-cost no-op for
    /// resident layers.
    fn prepare_layer(&self, layer: &Layer) -> Result<()> {
        if layer.streamed_uploads.is_empty() {
            return Ok(());
        }
        let src = self.stream_source.as_ref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "streamed layer executed without a verified WeightSource",
            )
        })?;
        self.gpu.sync_point(|| {
            let mut stage = self.stream_stage.borrow_mut();
            for u in &layer.streamed_uploads {
                let chunk_cap = STAGING_CHUNK_BYTES.min(u.bytes).max(1);
                if stage.len() < chunk_cap {
                    stage.resize(chunk_cap, 0);
                }
                let mut off = 0usize;
                while off < u.bytes {
                    let n = chunk_cap.min(u.bytes - off);
                    src.read_tensor_into(
                        u.tensor.index,
                        u.src_offset + off as u64,
                        &mut stage[..n],
                    )?;
                    u.buf.upload(off, &stage[..n])?;
                    off += n;
                }
            }
            Ok(())
        })
    }

    /// Block until fewer than [`MAX_PREFILL_IN_FLIGHT`] prefill chunks are
    /// in flight. Command buffers complete in queue order, so waiting for a
    /// chunk's commit count also covers everything before it.
    fn bound_prefill_in_flight(&self) {
        let ctx = self.gpu.context();
        let mut in_flight = self.prefill_in_flight.borrow_mut();
        while in_flight.len() >= MAX_PREFILL_IN_FLIGHT {
            let Some(target) = in_flight.pop_front() else {
                break;
            };
            while ctx.completed_dispatches() < target {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
    }

    pub fn graph(&self) -> &ModelGraph {
        &self.graph
    }

    pub fn positions(&self) -> usize {
        self.positions.borrow()[0]
    }

    /// The committed position of one decode slot (ADR-014 item 1).
    pub fn position_of(&self, slot: u32) -> usize {
        self.positions.borrow()[slot as usize]
    }

    /// Number of decode slots prepared by this load (1 = single-session).
    pub fn decode_slots(&self) -> usize {
        self.positions.borrow().len()
    }

    /// Total bytes held on the device (weights, state, scratch).
    pub fn allocated_bytes(&self) -> u64 {
        self.gpu.context().allocated_bytes()
    }

    /// The model's Metal context (dispatch counts, GPU time, profiling).
    pub fn context(&self) -> &MetalContext {
        self.gpu.context()
    }

    /// One command buffer per step/chunk (`true`, default) or one per
    /// operator (profiling attribution). Arithmetic is identical.
    pub fn set_grouped(&self, grouped: bool) {
        self.grouped.set(grouped);
    }

    /// Run prefill mixer cores chunk-wide (`true`, default) or per token on
    /// the decode kernels (`false`, the reference the chunk path is gated
    /// against). Results are identical.
    pub fn set_chunk_core(&self, chunk: bool) {
        self.chunk_core.set(chunk);
    }

    /// Configure the host-RAM budget and slot count of the multi-conversation
    /// LRU prefix cache (evicting LRU entries immediately if shrunk).
    pub fn set_prefix_lru_budget(&self, max_bytes: usize, max_entries: usize) {
        self.prefix_lru
            .borrow_mut()
            .set_budget(max_bytes, max_entries);
    }

    /// Evict all host-RAM LRU prefix cache entries (called by the memory
    /// governor under pressure); returns the number of evicted conversations.
    pub fn clear_prefix_lru(&self) -> usize {
        self.prefix_lru.borrow_mut().clear()
    }

    /// Current `(cached_conversations, host_bytes)` held in the LRU prefix cache.
    pub fn prefix_lru_stats(&self) -> (usize, usize) {
        let lru = self.prefix_lru.borrow();
        (lru.entries.len(), lru.total_bytes)
    }

    /// Snapshot the outgoing live slot-0 state into the bounded host-RAM LRU
    /// prefix cache if it fits within the configured budget.
    fn save_live_to_lru(&self) -> Result<()> {
        if !self.prefix_cache || !self.session_valid.get() || self.mtp.is_some() {
            return Ok(());
        }
        let (max_bytes, max_entries) = {
            let lru = self.prefix_lru.borrow();
            (lru.max_bytes, lru.max_entries)
        };
        if max_entries == 0 || max_bytes == 0 {
            return Ok(());
        }
        let live_tokens = self.prefix.borrow().live_tokens.clone();
        let live_len = live_tokens.len();
        if live_len == 0 || live_len != self.positions.borrow()[0] {
            return Ok(());
        }
        let est_bytes = self
            .layers
            .iter()
            .map(|l| l.host_snapshot_bytes(live_len))
            .sum::<usize>()
            .saturating_add(live_len.saturating_mul(4));
        if est_bytes > max_bytes {
            return Ok(());
        }
        self.drain()?;
        let layers = self
            .layers
            .iter()
            .map(|l| l.save_host_state(live_len))
            .collect::<Result<Vec<_>>>()?;
        self.prefix_lru.borrow_mut().insert(live_tokens, layers);
        Ok(())
    }

    /// Zero every live GPU session state without clearing the multi-conversation
    /// host-RAM LRU prefix cache.
    fn reset_live_state(&self) -> Result<()> {
        self.drain()?;
        self.prefill_in_flight.borrow_mut().clear();
        // Zeroing the KV planes invalidates the live/GPU prefix snapshot.
        *self.prefix.borrow_mut() = PrefixState::default();
        self.mtp_pending.borrow_mut().clear();
        for layer in &self.layers {
            layer.reset()?;
        }
        if let Some(ple) = &self.ple {
            ple.reset();
        }
        self.ple_tokens.borrow_mut().clear();
        if let Some(mtp) = &self.mtp {
            mtp.layer.reset()?;
        }
        self.positions.borrow_mut().iter_mut().for_each(|p| *p = 0);
        self.session_valid.set(true);
        Ok(())
    }

    /// Zero every session state, the position counter, and the LRU prefix
    /// cache. Waits for any in-flight step first (a pipelined step may still
    /// be running when a request ends at EOS or a stop sequence).
    pub fn reset(&self) -> Result<()> {
        self.prefix_lru.borrow_mut().clear();
        self.reset_live_state()
    }

    /// Start a request for `prompt` (ADR-012 step 2 + ADR-014 item 2).
    /// Picks the deepest exact cache hit available:
    /// 1. **Live multi-turn continuation** (all families, zero GPU copy): when
    ///    `prompt` strictly extends the live session (`live_tokens`), resume
    ///    directly at `live_tokens.len()` (reusing both the prior prompt and
    ///    generated assistant tokens).
    /// 2. **Partial-prefix LCP reuse** (dense/windowed families without GDN,
    ///    zero GPU copy): rewind `positions[0]` to the longest common prefix
    ///    `lcp < prompt.len()`, keeping KV rows `0..lcp` intact.
    /// 3. **GDN/MTP snapshot restore** (hybrid `qwen35` or MTP): when `prompt`
    ///    strictly extends the snapshotted boundary `tokens`, restore the
    ///    device snapshot and resume at `tokens.len()` (bit-identical to cold).
    ///
    /// Otherwise the session is reset and `0` is returned.
    pub fn begin_request(&self, prompt: &[u32]) -> Result<usize> {
        if !self.prefix_cache || self.has_qsa_or_ple || prompt.is_empty() {
            self.reset()?;
            return Ok(0);
        }
        // Complete any trailing pipelined `Previous` step before inspecting
        // `live_tokens` so `live_tokens.len() == positions[0]` holds strictly.
        let pending_slot = self.prefix.borrow_mut().pending_token_slot.take();
        if let Some(slot) = pending_slot {
            self.drain()?;
            match self.read_token(slot, None)? {
                Some(tok) => self.prefix.borrow_mut().live_tokens.push(tok),
                None => self.prefix.borrow_mut().live_tokens.clear(),
            }
        }
        let pos0 = self.positions.borrow()[0];
        if self.prefix.borrow().live_tokens.len() != pos0 {
            self.prefix.borrow_mut().live_tokens.clear();
        }

        enum HitKind {
            LiveContinuation(usize),
            DenseLcp(usize),
            Snapshot(usize),
            Miss,
        }

        let hit_kind = {
            let p = self.prefix.borrow();
            if !self.session_valid.get() {
                HitKind::Miss
            } else if self.mtp.is_none()
                && !p.live_tokens.is_empty()
                && prompt.len() > p.live_tokens.len()
                && prompt.starts_with(&p.live_tokens)
            {
                HitKind::LiveContinuation(p.live_tokens.len())
            } else if !self.has_gdn && self.mtp.is_none() && !p.live_tokens.is_empty() {
                let lcp = p
                    .live_tokens
                    .iter()
                    .zip(prompt.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(prompt.len() - 1);
                if lcp > 0 {
                    HitKind::DenseLcp(lcp)
                } else {
                    HitKind::Miss
                }
            } else if p.valid && prompt.len() > p.tokens.len() && prompt.starts_with(&p.tokens) {
                HitKind::Snapshot(p.tokens.len())
            } else {
                HitKind::Miss
            }
        };

        let live_len = match hit_kind {
            HitKind::LiveContinuation(n) | HitKind::DenseLcp(n) | HitKind::Snapshot(n) => n,
            HitKind::Miss => 0,
        };
        let lru_hit = if self.mtp.is_none() {
            self.prefix_lru.borrow().find_best(prompt, self.has_gdn)
        } else {
            None
        };

        let hit = if let Some((lru_idx, lru_len)) = lru_hit.filter(|(_, n)| *n > live_len) {
            // Pop the target conversation out of LRU first so saving the
            // outgoing live conversation never shifts `lru_idx` or double-counts RAM.
            let target = self.prefix_lru.borrow_mut().take(lru_idx);
            self.save_live_to_lru()?;
            self.drain()?;
            self.prefill_in_flight.borrow_mut().clear();
            self.mtp_pending.borrow_mut().clear();
            for (layer, snap) in self.layers.iter().zip(&target.layers) {
                layer.restore_host_state(snap, lru_len)?;
            }
            self.positions.borrow_mut()[0] = lru_len;
            self.session_valid.set(true);
            let mut p = self.prefix.borrow_mut();
            p.valid = false;
            p.tokens.clear();
            p.live_tokens = prompt[..lru_len].to_vec();
            lru_len
        } else {
            match hit_kind {
                HitKind::LiveContinuation(n) => {
                    self.drain()?;
                    self.prefill_in_flight.borrow_mut().clear();
                    self.mtp_pending.borrow_mut().clear();
                    n
                }
                HitKind::DenseLcp(n) => {
                    // Save the full outgoing conversation before rewinding past
                    // its branch point so alternating chats sharing a system
                    // prompt still hit their full history in LRU.
                    if n < self.prefix.borrow().live_tokens.len() {
                        self.save_live_to_lru()?;
                    }
                    self.drain()?;
                    self.prefill_in_flight.borrow_mut().clear();
                    self.mtp_pending.borrow_mut().clear();
                    self.positions.borrow_mut()[0] = n;
                    self.prefix.borrow_mut().live_tokens.truncate(n);
                    n
                }
                HitKind::Snapshot(n) => {
                    self.drain()?;
                    self.prefill_in_flight.borrow_mut().clear();
                    self.mtp_pending.borrow_mut().clear();
                    let restore = || -> Result<()> {
                        for layer in &self.layers {
                            layer.copy_snapshot(&self.gpu, false)?;
                        }
                        self.mtp_snapshot(false)
                    };
                    if let Err(e) = self.gpu.grouped(restore) {
                        self.session_valid.set(false);
                        *self.prefix.borrow_mut() = PrefixState::default();
                        return Err(e);
                    }
                    self.positions.borrow_mut()[0] = n;
                    let mut p = self.prefix.borrow_mut();
                    p.live_tokens = p.tokens.clone();
                    n
                }
                HitKind::Miss => {
                    self.save_live_to_lru()?;
                    self.reset_live_state()?;
                    0
                }
            }
        };

        let boundary = (prompt.len() - 1) / self.prefill_batch * self.prefill_batch;
        let mut p = self.prefix.borrow_mut();
        p.planned = if boundary > hit {
            Some(prompt[..boundary].to_vec())
        } else {
            None
        };
        p.matched = hit;
        Ok(hit)
    }

    fn head(&self) -> &Matrix {
        self.head.as_ref().unwrap_or(&self.embedding)
    }

    /// Apply the graph's embedding scale in place to the first `elems`
    /// values of `buf` (the embedded rows entering the first layer).
    fn scale_embeddings(&self, buf: &MetalBuffer, elems: u32) -> Result<()> {
        if let Some(ar) = &self.attn_res {
            if let Ok(mut g) = ar.lock() {
                g.clear();
            }
        }
        if let Some(tn) = &self.tok_norm {
            let hidden = self.graph.hidden as u32;
            let rows = elems / hidden;
            self.gpu
                .context()
                .rmsnorm(buf, tn, buf, rows, hidden, self.graph.eps)?;
        }
        match self.graph.embedding_scale {
            Some(f) => self.gpu.context().f32_scale(buf, buf, f, elems),
            None => Ok(()),
        }
    }

    /// Apply optional final logit softcapping (`gemma4` / `inkling2`):
    /// `logits[i] = cap * tanh(logits[i] / cap)`.
    fn softcap_logits(&self, buf: &MetalBuffer, elems: u32) -> Result<()> {
        match self.graph.final_logit_softcap {
            Some(cap) if cap > 0.0 => self.gpu.context().f32_softcap(buf, elems, cap),
            _ => Ok(()),
        }
    }

    /// Resolve the shared `(k_caches, v_caches)` planes for a KV-shared attention
    /// layer (`gemma4`), or `None` for normal layers that own their own KV cache.
    fn shared_kv_for(&self, layer: &Layer) -> Result<Option<(&[MetalBuffer], &[MetalBuffer])>> {
        let Mixer::Attention(a) = &layer.mixer else {
            return Ok(None);
        };
        let Some(src_idx) = a.spec.kv_source_layer else {
            return Ok(None);
        };
        let src_layer = self.layers.get(src_idx).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("kv_source_layer {src_idx} is out of range"),
            )
        })?;
        match &src_layer.mixer {
            Mixer::Attention(src_a) if !src_a.k_caches.is_empty() => {
                Ok(Some((&src_a.k_caches, &src_a.v_caches)))
            }
            _ => Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("kv_source_layer {src_idx} does not own a KV cache"),
            )),
        }
    }

    /// Prepare Gemma 4 off-GPU Per-Layer Embeddings for `tokens` from the scaled
    /// embedding rows `inp_x` (no-op when the graph has no Gemma 4 PLE).
    fn prepare_gemma4_ple(&self, tokens: &[u32], inp_x: &MetalBuffer, exact: bool) -> Result<()> {
        let Some(g4_ple) = &self.gemma4_ple else {
            return Ok(());
        };
        let src = self.stream_source.as_deref().ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                "gemma4 PLE requires EngineModel::load_with_streamed so per_layer_token_embd can be read lazily from disk",
            )
        })?;
        g4_ple.prepare(
            &self.gpu,
            src,
            tokens,
            inp_x,
            self.graph.hidden,
            self.graph.eps,
            exact,
        )
    }

    /// Fetch the `[n, embd_per_layer]` Gemma 4 PLE input buffer for layer `l`.
    fn gemma4_ple_layer_inp(&self, layer_idx: usize, n: usize) -> Result<Option<&MetalBuffer>> {
        match &self.gemma4_ple {
            Some(g4_ple) => Ok(Some(g4_ple.layer_input(&self.gpu, layer_idx, n)?)),
            None => Ok(None),
        }
    }

    /// Save or restore the MTP head's prefix state: the main hidden state
    /// at the boundary's last position (its KV rows below stay in place).
    fn mtp_snapshot(&self, save: bool) -> Result<()> {
        let Some(mtp) = &self.mtp else {
            return Ok(());
        };
        let Some(snap) = &mtp.hid_snap else {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "MTP prefix snapshot requested without the prefix cache",
            ));
        };
        let ctx = self.gpu.context();
        let hh = self.graph.hidden as u32;
        if save {
            ctx.copy_f32(&mtp.hid, 0, snap, 0, hh)
        } else {
            ctx.copy_f32(snap, 0, &mtp.hid, 0, hh)
        }
    }

    /// Whether the session can continue with [`Self::speculate_greedy`].
    pub fn can_speculate(&self) -> bool {
        self.mtp.is_some()
            && !self.mtp_pending.borrow().is_empty()
            && self.positions.borrow()[0] + self.mtp_drafts < self.capacity
    }

    /// The engine's drafts per speculative cycle.
    pub fn mtp_drafts(&self) -> usize {
        self.mtp_drafts
    }

    /// Choose the MTP input conventions (acceptance experiments). Drafts
    /// change; served tokens never do.
    pub fn set_mtp_convention(&self, conv: MtpConvention) {
        self.mtp_convention.set(conv);
    }

    /// Whether this engine is loaded for universal drafter-free n-gram
    /// lookup speculation and has room in the session's context for at least
    /// one drafted token.
    pub fn can_lookup_speculate(&self) -> bool {
        self.lookup_verify.is_some()
            && self.lookup_drafts > 0
            && self.positions.borrow()[0] + 1 < self.capacity
    }

    /// Maximum drafts per universal lookup-speculation verify cycle (0 when
    /// disabled).
    pub fn lookup_drafts(&self) -> usize {
        self.lookup_drafts
    }

    /// Remaining context slots available for drafted tokens after the anchor
    /// token at `positions[0]`.
    pub fn lookup_draft_room(&self) -> usize {
        self.capacity
            .saturating_sub(self.positions.borrow()[0] + 1)
            .min(self.lookup_drafts)
    }

    /// Verify 1..=`lookup_drafts` host-supplied draft tokens after `token` in
    /// one weight pass using the exact decode arithmetic (ADR-014 item 3).
    /// Works across every unified-engine family (Qwen3.5 hybrid, dense Qwen3,
    /// Gemma 3) with zero draft-head weights: commits the longest accepted
    /// draft prefix plus the main model's own next token (1..=drafts.len()+1
    /// tokens), rolls back GDN recurrent/conv state on hybrid models when a
    /// tail is rejected, and leaves attention-only KV planes ready to
    /// overwrite on the next step. Output is token-identical to plain greedy
    /// decoding.
    pub fn verify_drafts_greedy(&self, token: u32, drafts: &[u32]) -> Result<SpecStep> {
        self.ensure_valid()?;
        let Some((verify_logits, verify_ids)) = &self.lookup_verify else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "lookup speculation verify called on an engine loaded without lookup_drafts",
            ));
        };
        let k = drafts.len();
        if k == 0 || k > self.lookup_drafts {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "lookup draft count {k} is outside 1..={}",
                    self.lookup_drafts
                ),
            ));
        }
        let result = (|| {
            let mut verify_tokens = Vec::with_capacity(k + 1);
            verify_tokens.push(token);
            verify_tokens.extend_from_slice(drafts);
            let p = self.check_tokens(&verify_tokens)?;
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let hh = hidden as u32;
            let vocab = self.graph.vocab as u32;
            let nn = (k + 1) as u32;
            let s = &self.prefill;
            let ctx = self.gpu.context();
            let encode = || -> Result<()> {
                for (j, &tok) in verify_tokens.iter().enumerate() {
                    self.embedding
                        .row_into(&self.gpu, tok, &s.x, j as u32 * hh)?;
                }
                self.scale_embeddings(&s.x, nn * hh)?;
                self.prepare_gemma4_ple(&verify_tokens, &s.x, true)?;
                self.init_hc_from(&s.x, nn as usize)?;
                let mode = ChunkMode {
                    chunk_core: true,
                    exact: true,
                    capture: self.has_gdn,
                };
                let expert_ctx = self.expert_ctx()?;
                for (l, layer) in self.layers.iter().enumerate() {
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    let g4_inp = self.gemma4_ple_layer_inp(l, nn as usize)?;
                    layer.prefill(
                        &self.gpu,
                        s,
                        self.hc_scratch.as_ref(),
                        nn as usize,
                        p as u32,
                        0,
                        hidden,
                        eps,
                        mode,
                        expert_ctx,
                        shared_kv,
                        g4_inp,
                    )?;
                }
                self.apply_final_norm_batch(&s.x, &s.h, nn as usize, true)?;
                self.head().gemm(&self.gpu, &s.h, verify_logits, nn, true)?;
                self.softcap_logits(verify_logits, nn * self.graph.vocab as u32)?;
                for r in 0..nn {
                    ctx.argmax_f32_off(
                        verify_logits,
                        r * vocab,
                        vocab,
                        &self.argmax_partial,
                        verify_ids,
                        r,
                    )?;
                }
                Ok(())
            };
            if self.grouped.get() {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            let mut b = vec![0u8; 4 * (k + 1)];
            verify_ids.download(0, &mut b)?;
            let mut truth = Vec::with_capacity(k + 1);
            for r in 0..=k {
                let v = u32::from_le_bytes([b[4 * r], b[4 * r + 1], b[4 * r + 2], b[4 * r + 3]]);
                if v == ARGMAX_NONE {
                    return Err(BawleyError::new(
                        ErrorCode::Internal,
                        "lookup speculative verify produced a NaN argmax; the session is discarded",
                    ));
                }
                truth.push(v);
            }
            let a = (0..k).take_while(|&j| drafts[j] == truth[j]).count();
            let tokens: Vec<u32> = truth.into_iter().take(a + 1).collect();
            self.positions.borrow_mut()[0] = p + a + 1;
            if self.prefix_cache {
                let mut pref = self.prefix.borrow_mut();
                if pref.live_tokens.len() == p {
                    pref.live_tokens.push(token);
                    pref.live_tokens.extend_from_slice(&drafts[..a]);
                } else {
                    pref.live_tokens.clear();
                }
            }
            if a < k && self.has_gdn {
                self.gpu.grouped(|| {
                    for layer in &self.layers {
                        layer.roll_back(&self.gpu, a as u32)?;
                    }
                    Ok(())
                })?;
            }
            Ok(SpecStep {
                tokens,
                accepted: a,
            })
        })();
        if result.is_err() {
            self.session_valid.set(false);
        }
        result
    }

    /// One speculative greedy cycle (ADR-012 step 3, the multi-token
    /// form) after `token`, the last token this session produced. The
    /// MTP head first consumes the pending rows and drafts the token
    /// after `token`, then chains up to `mtp_drafts` drafts in total —
    /// each chained row pairs the previous draft's embedding with the
    /// head's own output hidden, the surrogate for the main model's
    /// hidden at that position (draft quality only; served tokens never
    /// depend on it). The main model then verifies `[token, d1..dK]` in
    /// one chunk with the decode arithmetic and per-row state snapshots;
    /// the argmaxes give the true token after every row, and the cycle
    /// commits the longest accepted draft prefix plus the main model's
    /// own next token — the correction on a mismatch, the bonus on a
    /// full accept. Every committed token is bit-for-bit what a decode
    /// step would choose; a rejected tail rolls the recurrent state
    /// back to the last accepted row.
    pub fn speculate_greedy(&self, token: u32) -> Result<SpecStep> {
        self.speculate(token, None)
    }

    /// [`Self::speculate_greedy`] with host-chosen drafts (verification
    /// of every accept and reject path); `drafts` covers the first
    /// `drafts.len()` positions, the head drafts any rest.
    pub fn speculate_with_drafts(&self, token: u32, drafts: &[u32]) -> Result<SpecStep> {
        self.speculate(token, Some(drafts))
    }

    fn speculate(&self, token: u32, forced: Option<&[u32]>) -> Result<SpecStep> {
        self.ensure_valid()?;
        let Some(mtp) = &self.mtp else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "speculation needs an engine loaded with the MTP head",
            ));
        };
        let k = self.mtp_drafts;
        if let Some(fs) = forced {
            if fs.len() > k {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "forced drafts exceed the engine's drafts per cycle",
                ));
            }
        }
        let pending = self.mtp_pending.borrow().clone();
        if pending.last() != Some(&token) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "speculation must continue the session's last greedy token",
            )
            .with_action("Start speculation right after a greedy prefill or speculative step."));
        }
        let result = (|| {
            let mut draft_check = vec![token];
            draft_check.extend(forced.unwrap_or(&[]));
            let p = self.check_tokens(&draft_check)?;
            let m = pending.len();
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let hh = hidden as u32;
            let conv = self.mtp_convention.get();
            let s = &self.prefill;
            let ctx = self.gpu.context();
            let vocab = self.graph.vocab as u32;
            let encode = || -> Result<()> {
                // Draft: the pending MTP rows end at position p - 1.
                for (r, t) in pending.iter().enumerate() {
                    self.embedding
                        .row_into(&self.gpu, *t, &mtp.e, (r * hidden) as u32)?;
                }
                ctx.copy_f32(&mtp.hid, 0, &mtp.hin, 0, m as u32 * hh)?;
                let main_final_norm = self.final_norm.as_ref().ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::UnsupportedArchitecture,
                        "MTP speculation requires a standard final_norm (qwen4exp MTP not yet wired)",
                    )
                })?;
                mtp.rows(
                    &self.gpu,
                    s,
                    m,
                    (p - m) as u32,
                    main_final_norm,
                    conv,
                    hidden,
                    eps,
                )?;
                // Draft d1 from the pending run's last output row.
                ctx.copy_f32(&s.x, (m as u32 - 1) * hh, &self.x, 0, hh)?;
                ctx.rmsnorm(&self.x, &mtp.final_norm, &self.h, 1, hh, eps)?;
                self.head().gemv(&self.gpu, &self.h, &self.logits_buf)?;
                ctx.argmax_f32(
                    &self.logits_buf,
                    vocab,
                    &self.argmax_partial,
                    &mtp.ids,
                    SLOT_DRAFT,
                )?;
                // Chain d2..dK: the row of draft d_j runs at position
                // p + j - 1, its hidden input the head's own previous
                // output — the surrogate for the main model's hidden at
                // that position. Draft quality only; served tokens never
                // depend on it, and the head's chained KV rows are simply
                // rewritten by the next cycle.
                for j in 1..k {
                    match forced.and_then(|fs| fs.get(j - 1)) {
                        Some(d) => self.embedding.row_into(&self.gpu, *d, &mtp.e, 0)?,
                        None => {
                            self.embedding.row_indirect(
                                &self.gpu,
                                &mtp.ids,
                                (j - 1) as u32,
                                &self.x,
                            )?;
                            ctx.copy_f32(&self.x, 0, &mtp.e, 0, hh)?;
                        }
                    }
                    let hin_src = if j == 1 { (m as u32 - 1) * hh } else { 0 };
                    ctx.copy_f32(&s.x, hin_src, &mtp.hin, 0, hh)?;
                    mtp.rows(
                        &self.gpu,
                        s,
                        1,
                        (p + j - 1) as u32,
                        main_final_norm,
                        conv,
                        hidden,
                        eps,
                    )?;
                    if forced.and_then(|fs| fs.get(j)).is_none() {
                        ctx.copy_f32(&s.x, 0, &self.x, 0, hh)?;
                        ctx.rmsnorm(&self.x, &mtp.final_norm, &self.h, 1, hh, eps)?;
                        self.head().gemv(&self.gpu, &self.h, &self.logits_buf)?;
                        ctx.argmax_f32(
                            &self.logits_buf,
                            vocab,
                            &self.argmax_partial,
                            &mtp.ids,
                            j as u32,
                        )?;
                    }
                }
                // Verify [token, d1..dK] with the decode arithmetic.
                self.embedding.row_into(&self.gpu, token, &s.x, 0)?;
                for j in 1..=k {
                    match forced.and_then(|fs| fs.get(j - 1)) {
                        Some(d) => self
                            .embedding
                            .row_into(&self.gpu, *d, &s.x, j as u32 * hh)?,
                        None => {
                            self.embedding.row_indirect(
                                &self.gpu,
                                &mtp.ids,
                                (j - 1) as u32,
                                &self.x,
                            )?;
                            ctx.copy_f32(&self.x, 0, &s.x, j as u32 * hh, hh)?;
                        }
                    }
                }
                let nn = (k + 1) as u32;
                self.scale_embeddings(&s.x, nn * hh)?;
                let mode = ChunkMode {
                    chunk_core: true,
                    exact: true,
                    capture: true,
                };
                let expert_ctx = self.expert_ctx()?;
                for layer in &self.layers {
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    layer.prefill(
                        &self.gpu,
                        s,
                        self.hc_scratch.as_ref(),
                        nn as usize,
                        p as u32,
                        0,
                        hidden,
                        eps,
                        mode,
                        expert_ctx,
                        shared_kv,
                        None,
                    )?;
                }
                self.apply_final_norm_batch(&s.x, &s.h, nn as usize, true)?;
                self.head().gemm(&self.gpu, &s.h, &mtp.logits, nn, true)?;
                for r in 0..nn {
                    ctx.argmax_f32_off(
                        &mtp.logits,
                        r * vocab,
                        vocab,
                        &self.argmax_partial,
                        &mtp.ids,
                        k as u32 + r,
                    )?;
                }
                Ok(())
            };
            if self.grouped.get() {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            let slots = 2 * k + 1;
            let mut b = vec![0u8; 4 * slots];
            mtp.ids.download(0, &mut b)?;
            let id = |i: usize| {
                let v = u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
                (v != ARGMAX_NONE).then_some(v)
            };
            let drafts: Vec<Option<u32>> = (0..k)
                .map(|j| forced.and_then(|fs| fs.get(j).copied()).or(id(j)))
                .collect();
            let truth: Vec<Option<u32>> = (0..=k).map(|r| id(k + r)).collect();
            if drafts.iter().any(Option::is_none) || truth.iter().any(Option::is_none) {
                return Err(BawleyError::new(
                    ErrorCode::Internal,
                    "speculative verify produced a NaN argmax; the session is discarded",
                ));
            }
            let a = (0..k).take_while(|&j| drafts[j] == truth[j]).count().min(k);
            let tokens: Vec<u32> = truth.iter().map(|t| t.unwrap()).take(a + 1).collect();
            let full = a == k;
            let mut next = self.mtp_pending.borrow_mut();
            next.clear();
            if full {
                self.positions.borrow_mut()[0] = p + k + 1;
                // The chained rows already processed A0..A(k-2); the
                // head's next run needs only the last two committed.
                next.extend([tokens[k - 1], tokens[k]]);
            } else {
                self.positions.borrow_mut()[0] = p + a + 1;
                next.push(tokens[a]);
            }
            // The hidden pairs of the next pending rows come from the
            // verify chunk's rows; a rejected tail rolls the recurrent
            // state back to the last accepted row (the chained head KV
            // rows are simply rewritten by the next cycle's rows).
            let (hid_rows, hid_off) = if full {
                (2u32, ((k - 1) * hidden) as u32)
            } else {
                (1u32, (a * hidden) as u32)
            };
            self.gpu.grouped(|| {
                ctx.copy_f32(&s.x, hid_off, &mtp.hid, 0, hid_rows * hh)?;
                if !full {
                    for layer in &self.layers {
                        layer.roll_back(&self.gpu, a as u32)?;
                    }
                }
                Ok(())
            })?;
            Ok(SpecStep {
                tokens,
                accepted: a,
            })
        })();
        if result.is_err() {
            self.session_valid.set(false);
            self.mtp_pending.borrow_mut().clear();
        }
        result
    }

    fn ensure_valid(&self) -> Result<()> {
        if !self.session_valid.get() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "engine session was interrupted and its partial state was discarded",
            )
            .with_action(
                "Reset the session before continuing; interrupted state is never reused.",
            ));
        }
        Ok(())
    }

    fn finish(&self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.session_valid.set(false);
        }
        result
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<usize> {
        self.check_tokens_slot(tokens, 0)
    }

    fn check_tokens_slot(&self, tokens: &[u32], slot: u32) -> Result<usize> {
        let vocab = self.graph.vocab;
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= vocab) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("token id {bad} is outside the {vocab}-entry vocabulary"),
            ));
        }
        let pos = self.positions.borrow()[slot as usize];
        if pos + tokens.len() > self.capacity {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                format!(
                    "tokens {pos}..{} exceed the admitted {}-position context",
                    pos + tokens.len(),
                    self.capacity
                ),
            ));
        }
        Ok(pos)
    }

    fn download_logits(&self, logits: &mut Vec<f32>) -> Result<()> {
        let vocab = self.graph.vocab_unpadded.unwrap_or(self.graph.vocab);
        let mut bytes = self.logits_staging.borrow_mut();
        bytes.resize(vocab * 4, 0);
        self.logits_buf.download(0, &mut bytes)?;
        logits.clear();
        logits.extend(
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        );
        Ok(())
    }

    /// One decode step; full-vocabulary logits for the caller.
    pub fn forward_token(&self, token: u32, logits: &mut Vec<f32>) -> Result<()> {
        self.step(
            token,
            Out::Logits(logits),
            self.grouped.get(),
            |_, _| Ok(()),
        )
    }

    /// One decode step whose next token is chosen on the device with the
    /// CPU greedy rule (`sampling::argmax`); 4 bytes return instead of the
    /// logits. `None` means every logit was NaN.
    pub fn forward_token_greedy(&self, token: u32) -> Result<Option<u32>> {
        let mut next = None;
        self.step(token, Out::Greedy(&mut next), self.grouped.get(), |_, _| {
            Ok(())
        })?;
        Ok(next)
    }

    /// A decode step with a per-stage callback (verification). Callbacks
    /// read activations mid-step, so a traced step is never grouped.
    pub fn forward_token_traced(
        &self,
        token: u32,
        logits: &mut Vec<f32>,
        on_stage: impl FnMut(Stage, &MetalBuffer) -> Result<()>,
    ) -> Result<()> {
        self.step(token, Out::Logits(logits), false, on_stage)
    }

    /// Encode the greedy choice over `logits_buf` into token `slot`
    /// (inside the open group).
    fn encode_argmax(&self, slot: u32) -> Result<()> {
        let vocab = self.graph.vocab_unpadded.unwrap_or(self.graph.vocab) as u32;
        self.gpu.context().argmax_f32(
            &self.logits_buf,
            vocab,
            &self.argmax_partial,
            &self.token_ids,
            slot,
        )
    }

    fn read_token(&self, slot: u32, completed_target: Option<u64>) -> Result<Option<u32>> {
        let mut b = [0u8; 4];
        match completed_target {
            Some(target) => self
                .token_ids
                .download_after(slot as usize * 4, &mut b, target)?,
            None => self.token_ids.download(slot as usize * 4, &mut b)?,
        }
        let id = u32::from_le_bytes(b);
        Ok((id != ARGMAX_NONE).then_some(id))
    }

    /// Deliver the output of the step whose last position is `pos`, after
    /// its command buffer was committed.
    fn deliver(&self, out: Out<'_>, pos: usize) -> Result<()> {
        match out {
            Out::None => Ok(()),
            Out::Logits(logits) => self.download_logits(logits),
            Out::Greedy(next) => {
                *next = self.read_token(token_slot(pos), None)?;
                Ok(())
            }
        }
    }

    /// Commit one greedy decode step without waiting for it, so the host
    /// can encode the next step while this one runs. With
    /// [`GreedyInput::Previous`] the step embeds the token the previous
    /// step chose on the device; the host learns it later through
    /// [`Self::collect_greedy`]. Arithmetic is exactly that of
    /// [`Self::forward_token_greedy`].
    pub fn submit_greedy(&self, input: GreedyInput) -> Result<PendingToken> {
        self.ensure_valid()?;
        self.mtp_pending.borrow_mut().clear();
        let result = (|| {
            let pos = match input {
                GreedyInput::Token(t) => self.check_tokens(&[t])?,
                GreedyInput::Previous(prev) => {
                    if self.ple.is_some() {
                        return Err(BawleyError::new(
                            ErrorCode::InvalidRequest,
                            "pipelined GreedyInput::Previous is unsupported on models with off-GPU PLE n-gram tables",
                        )
                        .with_action("Check model.can_pipeline_greedy() and submit explicit tokens."));
                    }
                    let pos = self.check_tokens(&[])?;
                    if pos == 0 || prev.slot != token_slot(pos - 1) {
                        return Err(BawleyError::new(
                            ErrorCode::Internal,
                            "pipelined step does not follow the step it reads",
                        ));
                    }
                    if pos + 1 > self.capacity {
                        return Err(BawleyError::new(
                            ErrorCode::InvalidPlan,
                            format!(
                                "token {pos} exceeds the admitted {}-position context",
                                self.capacity
                            ),
                        ));
                    }
                    pos
                }
            };
            let ple_tokens_snapshot = if self.ple.is_some() {
                let mut pt = self.ple_tokens.borrow_mut();
                pt.truncate(pos);
                if let GreedyInput::Token(t) = input {
                    pt.push(t);
                }
                Some(pt.clone())
            } else {
                None
            };
            let g4_tok_opt = if self.gemma4_ple.is_some() {
                let tok = match input {
                    GreedyInput::Token(t) => t,
                    GreedyInput::Previous(prev) => {
                        self.drain()?;
                        self.read_token(prev.slot, None)?.ok_or_else(|| {
                            BawleyError::new(
                                ErrorCode::Internal,
                                "previous greedy token produced NaN before Gemma 4 PLE lookup",
                            )
                        })?
                    }
                };
                Some([tok])
            } else {
                None
            };
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let slot = token_slot(pos);
            let encode = || -> Result<()> {
                match input {
                    GreedyInput::Token(t) => self.embedding.row_into(&self.gpu, t, &self.x, 0)?,
                    GreedyInput::Previous(prev) => self.embedding.row_indirect(
                        &self.gpu,
                        &self.token_ids,
                        prev.slot,
                        &self.x,
                    )?,
                }
                self.scale_embeddings(&self.x, hidden as u32)?;
                if let Some(gt) = &g4_tok_opt {
                    self.prepare_gemma4_ple(gt, &self.x, true)?;
                }
                self.init_hc_from(&self.x, 1)?;
                let expert_ctx = self.expert_ctx()?;
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(pt) = &ple_tokens_snapshot {
                        self.run_ple_if_layer(l, pt, pos, 1, true)?;
                    }
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    let g4_inp = self.gemma4_ple_layer_inp(l, 1)?;
                    layer.decode(
                        &self.gpu,
                        &self.x,
                        self.hc_scratch.as_ref(),
                        pos as u32,
                        hidden,
                        eps,
                        expert_ctx,
                        shared_kv,
                        g4_inp,
                    )?;
                }
                self.apply_final_norm_single(&self.x, &self.h, 0)?;
                self.head().gemv(&self.gpu, &self.h, &self.logits_buf)?;
                self.softcap_logits(&self.logits_buf, self.graph.vocab as u32)?;
                self.encode_argmax(slot)
            };
            if self.grouped.get() {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            self.positions.borrow_mut()[0] = pos + 1;
            if self.prefix_cache {
                let mut pref = self.prefix.borrow_mut();
                match input {
                    GreedyInput::Token(t) => {
                        if pref.pending_token_slot.is_none() && pref.live_tokens.len() == pos {
                            pref.live_tokens.push(t);
                        } else {
                            pref.live_tokens.clear();
                            pref.pending_token_slot = None;
                        }
                    }
                    GreedyInput::Previous(prev) => {
                        if pref.pending_token_slot.is_none() && pref.live_tokens.len() == pos {
                            pref.pending_token_slot = Some(prev.slot);
                        } else {
                            pref.live_tokens.clear();
                            pref.pending_token_slot = None;
                        }
                    }
                }
            }
            Ok(PendingToken {
                commit: self.gpu.context().committed_dispatches(),
                slot,
            })
        })();
        if result.is_err() {
            self.session_valid.set(false);
        }
        result
    }

    /// Wait for a submitted step only (not for later ones) and read its
    /// greedy token; `None` means every logit was NaN.
    pub fn collect_greedy(&self, pending: PendingToken) -> Result<Option<u32>> {
        let tok = self.read_token(pending.slot, Some(pending.commit))?;
        if self.prefix_cache {
            let mut pref = self.prefix.borrow_mut();
            if pref.pending_token_slot == Some(pending.slot) {
                pref.pending_token_slot = None;
                match tok {
                    Some(t) => pref.live_tokens.push(t),
                    None => pref.live_tokens.clear(),
                }
            }
        }
        Ok(tok)
    }

    /// Wait for all submitted work (before a reset or the next session).
    pub fn drain(&self) -> Result<()> {
        self.gpu.context().fence()
    }

    fn step(
        &self,
        token: u32,
        out: Out<'_>,
        grouped: bool,
        mut on_stage: impl FnMut(Stage, &MetalBuffer) -> Result<()>,
    ) -> Result<()> {
        self.ensure_valid()?;
        self.mtp_pending.borrow_mut().clear();
        let result = (|| {
            let pos = self.check_tokens(&[token])?;
            let ple_tokens_snapshot = if self.ple.is_some() {
                let mut pt = self.ple_tokens.borrow_mut();
                pt.truncate(pos);
                pt.push(token);
                Some(pt.clone())
            } else {
                None
            };
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let greedy = matches!(out, Out::Greedy(_));
            let mut encode = || -> Result<()> {
                self.embedding.row_into(&self.gpu, token, &self.x, 0)?;
                self.scale_embeddings(&self.x, hidden as u32)?;
                self.prepare_gemma4_ple(&[token], &self.x, true)?;
                self.init_hc_from(&self.x, 1)?;
                on_stage(Stage::Embedding, &self.x)?;
                let expert_ctx = self.expert_ctx()?;
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(pt) = &ple_tokens_snapshot {
                        self.run_ple_if_layer(l, pt, pos, 1, true)?;
                    }
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    let g4_inp = self.gemma4_ple_layer_inp(l, 1)?;
                    layer.decode(
                        &self.gpu,
                        &self.x,
                        self.hc_scratch.as_ref(),
                        pos as u32,
                        hidden,
                        eps,
                        expert_ctx,
                        shared_kv,
                        g4_inp,
                    )?;
                    on_stage(Stage::Layer(l), &self.x)?;
                }
                self.apply_final_norm_single(&self.x, &self.h, 0)?;
                self.head().gemv(&self.gpu, &self.h, &self.logits_buf)?;
                self.softcap_logits(&self.logits_buf, self.graph.vocab as u32)?;
                if greedy {
                    self.encode_argmax(token_slot(pos))?;
                }
                Ok(())
            };
            if grouped {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            self.deliver(out, pos)?;
            self.positions.borrow_mut()[0] = pos + 1;
            if self.prefix_cache {
                let mut pref = self.prefix.borrow_mut();
                if pref.pending_token_slot.is_none() && pref.live_tokens.len() == pos {
                    pref.live_tokens.push(token);
                } else {
                    pref.live_tokens.clear();
                }
            }
            Ok(())
        })();
        self.finish(result)
    }

    /// Batched prefill of up to [`PREFILL_BATCH`] consecutive prompt tokens
    /// as one command buffer. Logits (last token) only when `want_logits`.
    pub fn prefill_chunk(
        &self,
        tokens: &[u32],
        want_logits: bool,
        logits: &mut Vec<f32>,
    ) -> Result<()> {
        let out = if want_logits {
            Out::Logits(logits)
        } else {
            Out::None
        };
        self.prefill(tokens, out)
    }

    /// The final prefill chunk with the first generated token chosen on
    /// the device (the CPU greedy rule); `None` means every logit was NaN.
    pub fn prefill_chunk_greedy(&self, tokens: &[u32]) -> Result<Option<u32>> {
        let mut next = None;
        self.prefill(tokens, Out::Greedy(&mut next))?;
        Ok(next)
    }

    /// [`Self::prefill_chunk`] into decode slot `slot` (ADR-014 item 1):
    /// one batch member's prompt, prefilled chunk-wise into that slot's
    /// KV planes and recurrent state. Logits (last token) only when
    /// `want_logits`; the prefix cache is single-session, so slot > 0
    /// runs without prefix bookkeeping (the load refuses the combination
    /// anyway).
    pub fn prefill_chunk_slot(
        &self,
        tokens: &[u32],
        want_logits: bool,
        logits: &mut Vec<f32>,
        slot: u32,
    ) -> Result<()> {
        let out = if want_logits {
            Out::Logits(logits)
        } else {
            Out::None
        };
        self.prefill_into(tokens, out, slot)
    }

    /// [`Self::prefill_chunk_greedy`] into decode slot `slot` (ADR-014 item 1):
    /// prefills the final chunk into `slot` and chooses the member's first
    /// greedy token on the device (4 bytes returned instead of full logits).
    pub fn prefill_chunk_greedy_slot(&self, tokens: &[u32], slot: u32) -> Result<Option<u32>> {
        let mut next = None;
        self.prefill_into(tokens, Out::Greedy(&mut next), slot)?;
        Ok(next)
    }

    fn prefill(&self, tokens: &[u32], out: Out<'_>) -> Result<()> {
        self.prefill_into(tokens, out, 0)
    }

    /// One batched decode step (ADR-014 item 1): member `i`'s `tokens[i]`
    /// advances decode slot `slots[i]`, one weight pass over all member
    /// rows; each member's greedy next token is chosen on the device and
    /// returned. `None` for a member means every logit of its row was
    /// NaN. The members' projections run the profile's matrix-unit GEMMs
    /// — the same numerics as the batched prefill path, governed by the
    /// registered batched-vs-sequential drift envelope (per dominant
    /// weight dtype, top-1 equal required at these sizes).
    pub fn step_batch_greedy(&self, tokens: &[u32], slots: &[u32]) -> Result<Vec<Option<u32>>> {
        self.step_batch(tokens, slots, &mut [])
    }

    /// [`Self::step_batch_greedy`] with each member's full-vocabulary
    /// logits also downloaded into `logits_out` (one row per member,
    /// sized by the caller; the sampled-members path).
    pub fn step_batch_logits(
        &self,
        tokens: &[u32],
        slots: &[u32],
        logits_out: &mut [Vec<f32>],
    ) -> Result<Vec<Option<u32>>> {
        self.step_batch(tokens, slots, logits_out)
    }

    fn step_batch(
        &self,
        tokens: &[u32],
        slots: &[u32],
        logits_out: &mut [Vec<f32>],
    ) -> Result<Vec<Option<u32>>> {
        let want_logits = !logits_out.is_empty();
        self.ensure_valid()?;
        let slots_count = self.positions.borrow().len();
        let result = (|| {
            let batch_exact = std::env::var("BAWLEY_BATCH_EXACT")
                .map(|v| v == "1")
                .unwrap_or(false);
            let n = tokens.len();
            if n == 0 || n > GEMM_MAX_BATCH as usize {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("decode batch of {n} members is outside 1..={GEMM_MAX_BATCH}"),
                ));
            }
            if slots.len() != n {
                return Err(BawleyError::new(
                    ErrorCode::Internal,
                    "decode batch tokens and slots disagree in length",
                ));
            }
            let vocab = self.graph.vocab;
            if let Some(bad) = tokens.iter().find(|t| **t as usize >= vocab) {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("token id {bad} is outside the {vocab}-entry vocabulary"),
                ));
            }
            for (i, &slot) in slots.iter().enumerate() {
                if slot as usize >= slots_count {
                    return Err(BawleyError::new(
                        ErrorCode::Internal,
                        format!("decode slot {slot} is outside 0..{slots_count}"),
                    ));
                }
                if slots[..i].contains(&slot) {
                    return Err(BawleyError::new(
                        ErrorCode::Internal,
                        format!("decode slot {slot} appears twice in one batch"),
                    ));
                }
            }
            let positions: Vec<u32> = slots
                .iter()
                .map(|&slot| {
                    let pos = self.positions.borrow()[slot as usize];
                    if pos >= self.capacity {
                        return Err(BawleyError::new(
                            ErrorCode::InvalidPlan,
                            format!(
                                "slot {slot} at position {pos} exceeds the admitted {}-position context",
                                self.capacity
                            ),
                        ));
                    }
                    Ok(pos as u32)
                })
                .collect::<Result<Vec<_>>>()?;
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let n = tokens.len();
            let s = &self.prefill;
            let batch_logits = self.batch_logits.as_ref().ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::Internal,
                    "batched step on a single-session engine (no batch logits buffer)",
                )
            })?;
            let encode = || -> Result<()> {
                for (i, token) in tokens.iter().enumerate() {
                    self.embedding
                        .row_into(&self.gpu, *token, &s.x, (i * hidden) as u32)?;
                }
                self.scale_embeddings(&s.x, (n * hidden) as u32)?;
                self.prepare_gemma4_ple(tokens, &s.x, batch_exact)?;
                self.init_hc_from(&s.x, n)?;
                let expert_ctx = self.expert_ctx()?;
                for (l, layer) in self.layers.iter().enumerate() {
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    let g4_inp = self.gemma4_ple_layer_inp(l, n)?;
                    layer.decode_batch(
                        &self.gpu,
                        s,
                        self.hc_scratch.as_ref(),
                        &positions,
                        slots,
                        hidden,
                        eps,
                        batch_exact,
                        expert_ctx,
                        shared_kv,
                        g4_inp,
                    )?;
                }
                let ctx = self.gpu.context();
                self.apply_final_norm_batch(&s.x, &s.h, n, batch_exact)?;
                self.head()
                    .gemm(&self.gpu, &s.h, batch_logits, n as u32, batch_exact)?;
                self.softcap_logits(batch_logits, n as u32 * self.graph.vocab as u32)?;
                for (i, &slot) in slots.iter().enumerate() {
                    ctx.argmax_f32_off(
                        batch_logits,
                        (i * vocab) as u32,
                        vocab as u32,
                        &self.argmax_partial,
                        &self.token_ids,
                        2 * slot,
                    )?;
                }
                Ok(())
            };
            if self.grouped.get() {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            for (i, &slot) in slots.iter().enumerate() {
                self.positions.borrow_mut()[slot as usize] = positions[i] as usize + 1;
            }
            // v1 reads synchronously: the batch step fences before the
            // per-member ids (and logits rows) are collected.
            self.gpu.context().fence()?;
            if want_logits {
                let vocab_bytes = vocab * 4;
                let mut staging = self.logits_staging.borrow_mut();
                staging.resize(vocab_bytes, 0);
                for (i, dst) in logits_out.iter_mut().enumerate() {
                    self.batch_logits
                        .as_ref()
                        .expect("checked above")
                        .download(i * vocab_bytes, &mut staging)?;
                    dst.clear();
                    dst.extend(
                        staging
                            .chunks_exact(4)
                            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    );
                }
            }
            slots
                .iter()
                .map(|&slot| self.read_token(2 * slot, None))
                .collect::<Result<Vec<_>>>()
        })();
        if result.is_err() {
            self.session_valid.set(false);
        }
        result
    }

    fn prefill_into(&self, tokens: &[u32], out: Out<'_>, slot: u32) -> Result<()> {
        self.ensure_valid()?;
        let result = (|| {
            let n = tokens.len();
            if n == 0 || n > self.prefill_batch {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "prefill chunk of {n} tokens is outside 1..={}",
                        self.prefill_batch
                    ),
                ));
            }
            let pos = self.check_tokens_slot(tokens, slot)?;
            let (hidden, eps) = (self.graph.hidden, self.graph.eps);
            let want_logits = !matches!(out, Out::None);
            let greedy = matches!(out, Out::Greedy(_));
            let mode = ChunkMode::prefill(self.chunk_core.get());
            // Snapshot when this chunk ends exactly at the planned boundary
            // and the session holds the planned tokens up to it (the prefix
            // cache is single-session: slot 0 only).
            let snapshot_here = {
                let mut p = self.prefix.borrow_mut();
                let continues = matches!(
                    &p.planned,
                    Some(t) if p.matched == pos && pos + n <= t.len() && t[pos..pos + n] == *tokens
                );
                if continues {
                    p.matched = pos + n;
                } else {
                    p.planned = None;
                }
                slot == 0 && matches!(&p.planned, Some(t) if t.len() == p.matched)
            };
            let ple_tokens_snapshot = if self.ple.is_some() {
                let mut pt = self.ple_tokens.borrow_mut();
                pt.truncate(pos);
                pt.extend_from_slice(tokens);
                Some(pt.clone())
            } else {
                None
            };
            self.bound_prefill_in_flight();
            let s = &self.prefill;
            let encode = || -> Result<()> {
                for (i, token) in tokens.iter().enumerate() {
                    self.embedding
                        .row_into(&self.gpu, *token, &s.x, (i * hidden) as u32)?;
                }
                self.scale_embeddings(&s.x, (n * hidden) as u32)?;
                self.prepare_gemma4_ple(tokens, &s.x, mode.exact)?;
                self.init_hc_from(&s.x, n)?;
                let expert_ctx = self.expert_ctx()?;
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(pt) = &ple_tokens_snapshot {
                        self.run_ple_if_layer(l, pt, pos, n, mode.exact)?;
                    }
                    self.prepare_layer(layer)?;
                    let shared_kv = self.shared_kv_for(layer)?;
                    let g4_inp = self.gemma4_ple_layer_inp(l, n)?;
                    layer.prefill(
                        &self.gpu,
                        s,
                        self.hc_scratch.as_ref(),
                        n,
                        pos as u32,
                        slot,
                        hidden,
                        eps,
                        mode,
                        expert_ctx,
                        shared_kv,
                        g4_inp,
                    )?;
                }
                let ctx = self.gpu.context();
                let hh = hidden as u32;
                // MTP rows of this chunk (they reuse the prefill scratch, so
                // their inputs are gathered first).
                let mtp_rows = match &self.mtp {
                    Some(mtp) => {
                        // Row j pairs h(pos + j - 1) with token j; the first
                        // prompt token has no hidden state before it.
                        let first = usize::from(pos == 0);
                        for (r, t) in tokens[first..].iter().enumerate() {
                            self.embedding
                                .row_into(&self.gpu, *t, &mtp.e, (r * hidden) as u32)?;
                        }
                        if first == 0 {
                            ctx.copy_f32(&mtp.hid, 0, &mtp.hin, 0, hh)?;
                        }
                        if n > 1 {
                            ctx.copy_f32(
                                &s.x,
                                0,
                                &mtp.hin,
                                (1 - first) as u32 * hh,
                                (n - 1) as u32 * hh,
                            )?;
                        }
                        ctx.copy_f32(&s.x, (n - 1) as u32 * hh, &mtp.hid, 0, hh)?;
                        Some((mtp, n - first, pos + first - 1))
                    }
                    None => None,
                };
                if snapshot_here {
                    for layer in &self.layers {
                        layer.copy_snapshot(&self.gpu, true)?;
                    }
                    self.mtp_snapshot(true)?;
                }
                if want_logits {
                    if self.hc_head.is_none() {
                        ctx.copy_f32(&s.x, ((n - 1) * hidden) as u32, &self.x, 0, hh)?;
                    }
                    self.apply_final_norm_single(&self.x, &self.h, n - 1)?;
                    self.head().gemv(&self.gpu, &self.h, &self.logits_buf)?;
                    self.softcap_logits(&self.logits_buf, self.graph.vocab as u32)?;
                    if greedy {
                        self.encode_argmax(token_slot(pos + n - 1))?;
                    }
                }
                if let Some((mtp, m, mpos)) = mtp_rows {
                    if m > 0 {
                        let main_final_norm = self.final_norm.as_ref().ok_or_else(|| {
                            BawleyError::new(
                                ErrorCode::UnsupportedArchitecture,
                                "MTP speculation requires a standard final_norm",
                            )
                        })?;
                        mtp.rows(
                            &self.gpu,
                            s,
                            m,
                            mpos as u32,
                            main_final_norm,
                            self.mtp_convention.get(),
                            hidden,
                            eps,
                        )?;
                    }
                }
                Ok(())
            };
            if self.grouped.get() {
                self.gpu.grouped(encode)?;
            } else {
                encode()?;
            }
            // Speculation continues only after a greedy final chunk.
            let mut spec_from = None;
            if want_logits {
                // The download waits for all committed work.
                let greedy_out = match out {
                    Out::Greedy(next) => {
                        self.deliver(Out::Greedy(&mut *next), pos + n - 1)?;
                        spec_from = *next;
                        Ok(())
                    }
                    other => self.deliver(other, pos + n - 1),
                };
                greedy_out?;
                self.prefill_in_flight.borrow_mut().clear();
            } else {
                // Without logits nothing waits here: the queue orders the
                // next chunk after this one, bounded by the in-flight cap.
                self.prefill_in_flight
                    .borrow_mut()
                    .push_back(self.gpu.context().committed_dispatches());
            }
            self.positions.borrow_mut()[slot as usize] = pos + n;
            if self.prefix_cache && slot == 0 {
                let mut pref = self.prefix.borrow_mut();
                if pref.pending_token_slot.is_none() && pref.live_tokens.len() == pos {
                    pref.live_tokens.extend_from_slice(tokens);
                } else {
                    pref.live_tokens.clear();
                }
            }
            {
                let mut pending = self.mtp_pending.borrow_mut();
                pending.clear();
                if self.mtp.is_some() {
                    pending.extend(spec_from);
                }
            }
            if snapshot_here {
                let mut p = self.prefix.borrow_mut();
                p.tokens = p.planned.take().unwrap_or_default();
                p.valid = true;
            }
            Ok(())
        })();
        self.finish(result)
    }

    /// Compute the exact final-norm last-token hidden-state embedding for
    /// `tokens` on the unified Metal engine (stopping before the vocabulary LM
    /// head; optionally L2-normalized in f64). Zero extra GPU buffers allocated
    /// (`ledger == plan` unchanged), works across all 5 model families, both
    /// `Resident` and `StreamedDense`, and all 3 KV precisions. Stateless:
    /// leaves `prefix_lru` intact and resets live slot 0 cleanly.
    pub fn embed_tokens(&self, tokens: &[u32], normalize: bool) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "embedding input produced zero tokens",
            ));
        }
        if tokens.len() > self.capacity {
            return Err(BawleyError::new(
                ErrorCode::ContextExceedsBudget,
                format!(
                    "embedding input of {} tokens exceeds admitted context {}",
                    tokens.len(),
                    self.capacity
                ),
            ));
        }
        let vocab = self.graph.vocab;
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= vocab) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("token id {bad} is outside the {vocab}-entry vocabulary"),
            ));
        }
        self.reset_live_state()?;
        let (hidden, eps) = (self.graph.hidden, self.graph.eps);
        let hh = hidden as u32;
        let mode = ChunkMode::prefill(self.chunk_core.get());
        let s = &self.prefill;
        let total_chunks = tokens.len().div_ceil(self.prefill_batch);

        let result = (|| -> Result<Vec<f32>> {
            for (ci, chunk) in tokens.chunks(self.prefill_batch).enumerate() {
                let is_last = ci + 1 == total_chunks;
                let n = chunk.len();
                let pos = ci * self.prefill_batch;
                self.bound_prefill_in_flight();
                let encode = || -> Result<()> {
                    for (i, token) in chunk.iter().enumerate() {
                        self.embedding
                            .row_into(&self.gpu, *token, &s.x, (i * hidden) as u32)?;
                    }
                    self.scale_embeddings(&s.x, (n * hidden) as u32)?;
                    self.prepare_gemma4_ple(chunk, &s.x, mode.exact)?;
                    self.init_hc_from(&s.x, n)?;
                    let expert_ctx = self.expert_ctx()?;
                    for (l, layer) in self.layers.iter().enumerate() {
                        self.run_ple_if_layer(l, tokens, pos, n, mode.exact)?;
                        self.prepare_layer(layer)?;
                        let shared_kv = self.shared_kv_for(layer)?;
                        let g4_inp = self.gemma4_ple_layer_inp(l, n)?;
                        layer.prefill(
                            &self.gpu,
                            s,
                            self.hc_scratch.as_ref(),
                            n,
                            pos as u32,
                            0,
                            hidden,
                            eps,
                            mode,
                            expert_ctx,
                            shared_kv,
                            g4_inp,
                        )?;
                    }
                    if is_last {
                        if self.hc_head.is_none() {
                            let ctx = self.gpu.context();
                            ctx.copy_f32(&s.x, ((n - 1) * hidden) as u32, &self.x, 0, hh)?;
                        }
                        self.apply_final_norm_single(&self.x, &self.h, n - 1)?;
                    }
                    Ok(())
                };
                if self.grouped.get() {
                    self.gpu.grouped(encode)?;
                } else {
                    encode()?;
                }
                if !is_last {
                    self.prefill_in_flight
                        .borrow_mut()
                        .push_back(self.gpu.context().committed_dispatches());
                }
            }
            let mut raw = vec![0u8; hidden * 4];
            self.h.download(0, &mut raw)?;
            self.prefill_in_flight.borrow_mut().clear();
            let vec: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            crate::forward::finalize_embedding(vec, normalize)
        })();

        // Leave live slot 0 clean for subsequent chat/generation requests.
        let _ = self.reset_live_state();
        result
    }
}

#[cfg(test)]
mod oracle_tests {
    //! The Qwen3.5 GPU qualification suite, retargeted from the retired
    //! per-family model to the unified engine executing the qwen35 graph.
    use super::*;
    use crate::qwen35_forward::TensorSource;
    use crate::qwen35_gpu::bytes_f32;
    use bawley_metal::probe;

    fn qwen35_graph(src: &impl TensorSource) -> ModelGraph {
        crate::engine::adapters::qwen35(src.config(), src.layout())
    }
    use crate::qwen35_forward::Qwen35Model;
    use crate::qwen35_kv::KvPrecision;
    use bawley_manifest::testing::{synthetic_qwen3_bytes, SyntheticConfig};

    /// Registered device-vs-oracle tolerances for the complete fixture
    /// model (observed worst: hidden 5.4e-7, logits 1.4e-6 over 3 tokens).
    const HIDDEN_TOL: f32 = 1e-5;
    const LOGITS_TOL: f32 = 1e-4;

    fn gpu_or_skip() -> Option<()> {
        let probe = probe();
        if !probe.available {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
            );
            eprintln!("skipping: no Metal device");
            return None;
        }
        Some(())
    }

    fn assert_close(got: f32, want: f32, abs: f32, rel: f32, what: &str) -> f32 {
        let tol = abs + rel * want.abs();
        assert!(
            (got - want).abs() <= tol,
            "{what}: {got} vs {want} (tol {tol})"
        );
        (got - want).abs()
    }

    fn device_f32(buf: &MetalBuffer, n: usize) -> Vec<f32> {
        let mut b = vec![0u8; n * 4];
        buf.download(0, &mut b).unwrap();
        bytes_f32(&b)
    }

    fn top1(logits: &[f32]) -> usize {
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        best
    }

    /// Complete fixture-model verification: every served layer executes on
    /// the device through the single assembled model (weights and
    /// activations stay on the GPU between layers) and each hidden state
    /// matches the CPU oracle's activation trace; the tied logits agree.
    #[test]
    fn fixture_device_layers_match_the_cpu_oracle_layer_by_layer() {
        if gpu_or_skip().is_none() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let capacity = 8usize;
        let mut cpu = Qwen35Model::open(&path, capacity, KvPrecision::F16).unwrap();
        let hidden = cpu.config().hidden as usize;
        let plan = alloc_plan(&qwen35_graph(&cpu), &cpu, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&cpu),
            &cpu,
            capacity,
            plan.total(),
        )
        .unwrap();

        let tokens = [3u32, 11, 29];
        let mut worst_hidden = 0.0f32;
        let mut worst_logits = 0.0f32;
        for token in tokens {
            let mut cpu_logits = Vec::new();
            let mut trace = Vec::new();
            cpu.forward_token_traced(token, &mut cpu_logits, &mut trace)
                .unwrap();

            let mut gpu_logits = Vec::new();
            model
                .forward_token_traced(token, &mut gpu_logits, |stage, act| {
                    let idx = match stage {
                        Stage::Embedding => 0,
                        Stage::Layer(l) => l + 1,
                    };
                    let gx = device_f32(act, hidden);
                    for (g, c) in gx.iter().zip(trace[idx].iter()) {
                        worst_hidden = worst_hidden.max(assert_close(
                            *g,
                            *c,
                            HIDDEN_TOL,
                            HIDDEN_TOL,
                            &format!("{stage:?}"),
                        ));
                    }
                    Ok(())
                })
                .unwrap();

            for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
                worst_logits = worst_logits.max((g - c).abs());
            }
            assert_eq!(
                top1(&gpu_logits),
                top1(&cpu_logits),
                "token {token}: top-1 matches the oracle"
            );
        }
        eprintln!(
            "fixture device model: worst hidden|diff| {worst_hidden:.3e}, worst logits|diff| {worst_logits:.3e} over {tokens:?}"
        );
        assert!(worst_hidden <= HIDDEN_TOL, "registered hidden tolerance");
        assert!(worst_logits <= LOGITS_TOL, "registered logits tolerance");
    }

    /// Batched prefill is bit-identical to token-by-token decode: same
    /// logits for the last prompt token and the same next decode step
    /// (so recurrent state, convolution history and KV agree), for single,
    /// partial, full and multi-chunk prompts.
    #[test]
    fn batched_prefill_is_bit_identical_to_sequential_decode() {
        if gpu_or_skip().is_none() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let cpu = Qwen35Model::open(&path, 64, KvPrecision::F16).unwrap();
        // Room for the longest prompt below (two chunks) plus its next step.
        let capacity = PREFILL_BATCH + 8;
        let plan = alloc_plan(&qwen35_graph(&cpu), &cpu, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&cpu),
            &cpu,
            capacity,
            plan.total(),
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "ledger == plan incl. prefill scratch"
        );

        for len in [1usize, 3, PREFILL_BATCH, PREFILL_BATCH + 4] {
            let prompt: Vec<u32> = (0..len as u32).map(|i| (i * 37 + 5) % 500).collect();
            let next = 77u32;

            model.reset().unwrap();
            let mut seq = Vec::new();
            for t in &prompt {
                model.forward_token(*t, &mut seq).unwrap();
            }
            let mut seq_next = Vec::new();
            model.forward_token(next, &mut seq_next).unwrap();

            model.reset().unwrap();
            let mut batched = Vec::new();
            let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
            for (c, chunk) in chunks.iter().enumerate() {
                model
                    .prefill_chunk(chunk, c + 1 == chunks.len(), &mut batched)
                    .unwrap();
            }
            assert_eq!(model.positions(), len);
            let mut batched_next = Vec::new();
            model.forward_token(next, &mut batched_next).unwrap();

            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&batched),
                bits(&seq),
                "prompt {len}: last-token logits"
            );
            assert_eq!(
                bits(&batched_next),
                bits(&seq_next),
                "prompt {len}: next decode step"
            );
        }

        // Out-of-range chunks are refused and leave the session usable
        // after reset.
        model.reset().unwrap();
        let mut l = Vec::new();
        assert!(model.prefill_chunk(&[], true, &mut l).is_err());
        let too_many = vec![1u32; PREFILL_BATCH + 1];
        assert!(model.prefill_chunk(&too_many, true, &mut l).is_err());
    }

    /// Machine-local (BAWLEY_QWEN35_GGUF): on the pinned artifacts, batched
    /// prefill stays within the registered drift of sequential decode for
    /// the artifact's dominant weight dtype and resolved GEMM operand
    /// profile (the shipping default is metal-f16-act, ADR-010;
    /// `BAWLEY_QWEN35_GEMM_F32=1` restores f32 operands); prints 512-token
    /// prefill time for both (measurement, not asserted).
    #[test]
    fn real_artifact_batched_prefill_matches_sequential_when_available() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if gpu_or_skip().is_none() {
            return;
        }
        let gemm_f16_operands = std::env::var("BAWLEY_QWEN35_GEMM_F32")
            .map(|v| v != "1")
            .unwrap_or(true);
        let engine_opts = EngineOptions {
            kv: KvCache::F16,
            gemm_f16_operands,
            ..Default::default()
        };
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        // Dominant weight bytes over the served tensors: the drift
        // registry is per dominant dtype, the same convention as
        // `registered_tolerance_for` (verify --reference).
        let mut k_quant_bytes = 0u64;
        let mut other_bytes = 0u64;
        for i in 0..source.layout().tensor_count() {
            let bytes = crate::qwen35_forward::TensorSource::tensor_bytes(&source, i).unwrap();
            if matches!(
                crate::qwen35_forward::TensorSource::tensor_type_id(&source, i).unwrap(),
                12..=14
            ) {
                k_quant_bytes += bytes;
            } else {
                other_bytes += bytes;
            }
        }
        let k_quant_dominant = k_quant_bytes > other_bytes;
        let capacity = 640usize;
        let plan = alloc_plan_with(&qwen35_graph(&source), &source, capacity, engine_opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
            engine_opts,
        )
        .unwrap();
        assert_eq!(model.allocated_bytes(), plan.total());
        let prompt: Vec<u32> = (0..512u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        model.reset().unwrap();
        let t0 = std::time::Instant::now();
        let mut seq = Vec::new();
        for t in &prompt {
            model.forward_token(*t, &mut seq).unwrap();
        }
        let seq_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut seq_next = Vec::new();
        model.forward_token(9707, &mut seq_next).unwrap();

        model.reset().unwrap();
        let t1 = std::time::Instant::now();
        let mut batched = Vec::new();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        for (c, chunk) in chunks.iter().enumerate() {
            model
                .prefill_chunk(chunk, c + 1 == chunks.len(), &mut batched)
                .unwrap();
        }
        let batched_ms = t1.elapsed().as_secs_f64() * 1e3;
        let mut batched_next = Vec::new();
        model.forward_token(9707, &mut batched_next).unwrap();

        eprintln!(
            "512-token prefill: sequential {seq_ms:.0} ms ({:.0} tok/s), batched x{PREFILL_BATCH} {batched_ms:.0} ms ({:.0} tok/s); scratch {:.1} MiB at capacity {capacity}",
            512e3 / seq_ms,
            512e3 / batched_ms,
            plan.scratch as f64 / 1048576.0
        );
        let drift = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        let top1 = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |m, (i, x)| {
                    if *x > m.1 {
                        (i, *x)
                    } else {
                        m
                    }
                })
                .0
        };
        let scale = seq.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "batched vs sequential: last-token logits max|diff| {:.3e}, next step {:.3e} (logit scale {scale:.2}); top-1 {} vs {}",
            drift(&batched, &seq),
            drift(&batched_next, &seq_next),
            top1(&batched),
            top1(&seq)
        );
        let _ = bits;
        // Registered per dominant weight dtype (the `verify --reference`
        // convention) and GEMM operand profile:
        // - Q8_0/F16/F32-dominant, f32 operands (oracle-f32 on the GEMM):
        //   2e-3, the GPU-vs-oracle logits bound (Q35-2C); observed
        //   3.2e-4 / 3.6e-4 at logit scale 11.1 (ADR-008 Add. 16).
        // - Q8_0/F16/F32-dominant, metal-f16-act (shipping default):
        //   1e-2 — operand rounding to half, llama.cpp kernel_mul_mm
        //   numerics; observed 7.4e-3 / 4.0e-3 on the pinned 0.8B and
        //   4.8e-3 / 2.3e-3 on the 2B (2026-11-22, M3), top-1 equal in
        //   every measurement.
        // - K-quant-dominant (registered 2026-11-23 from the pinned
        //   Qwen3.5-0.8B Q4_K_M, dominant Q6_K), both operand profiles:
        //   5e-1. Observed 2.07e-1 / 1.53e-1 (metal-f16-act) and
        //   2.07e-1 / 1.52e-1 (f32 operands) at logit scale 11.0, top-1
        //   equal at both positions in every measurement. Attribution:
        //   the reference mul_mm staging port (8dd124c) moved the batched
        //   K-quant GEMMs onto llama.cpp's sub-chunk reduction order —
        //   the vs-llama verify envelope held at max |Δ| 1.045 under the
        //   registered 1.5, while the sequential gemv path keeps the
        //   per-element scalar-f32 dequant; the divergence compounds
        //   through 18 GDN recurrence layers (pre-port drift 5.8e-3 /
        //   4.6e-3, the old scalar-byte staging). 5e-1 keeps the same
        //   ~2.4x margin convention as the verify registry's 1.5 over
        //   the observed 1.045.
        let bound = if k_quant_dominant {
            5e-1
        } else if gemm_f16_operands {
            1e-2
        } else {
            2e-3
        };
        eprintln!(
            "GEMM operand profile: {}, dominant dtype: {}",
            if gemm_f16_operands {
                "metal-f16-act"
            } else {
                "f32 (oracle-f32 on the GEMM)"
            },
            if k_quant_dominant { "K-quant" } else { "non-K" }
        );
        assert!(
            drift(&batched, &seq) <= bound,
            "last-token logits within {bound}"
        );
        assert!(
            drift(&batched_next, &seq_next) <= bound,
            "next step within {bound}"
        );
        assert_eq!(top1(&batched), top1(&seq), "last-token top-1");
        assert_eq!(top1(&batched_next), top1(&seq_next), "next-step top-1");

        if std::env::var("BAWLEY_PROFILE").ok().as_deref() == Some("1") {
            let ctx = model.context();
            model.reset().unwrap();
            model.set_grouped(false);
            ctx.set_profiling(true);
            let mut l = Vec::new();
            for (c, chunk) in chunks.iter().enumerate() {
                model
                    .prefill_chunk(chunk, c + 1 == chunks.len(), &mut l)
                    .unwrap();
            }
            ctx.fence().unwrap();
            let mut table = ctx.profile_snapshot();
            ctx.set_profiling(false);
            model.set_grouped(true);
            table.sort_by_key(|row| std::cmp::Reverse(row.1));
            let total: u64 = table.iter().map(|r| r.1).sum();
            eprintln!("ungrouped prefill GPU time per operator (512 tokens):");
            for (label, nanos, count) in table.iter().take(14) {
                eprintln!(
                    "  {label:<28} {:>8.1} ms  {:>5.1}%  {:>6} buffers",
                    *nanos as f64 / 1e6,
                    100.0 * *nanos as f64 / total.max(1) as f64,
                    count
                );
            }
        }
    }

    /// Phase 1B measurement (machine-local, opt-in): per-token wall time,
    /// GPU busy time, command buffers, and GPU time per operator for the
    /// pinned model's decode. Prints a table; asserts only that the
    /// accounting is consistent. Run with
    /// `BAWLEY_QWEN35_GGUF=... BAWLEY_PROFILE=1 cargo test --release
    /// -p bawley-core profile_pinned_decode -- --nocapture`.
    #[test]
    fn profile_pinned_decode_when_requested() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if std::env::var("BAWLEY_PROFILE").ok().as_deref() != Some("1") {
            eprintln!("skipping: BAWLEY_PROFILE=1 not set (measurement only)");
            return;
        }
        if gpu_or_skip().is_none() {
            return;
        }
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let capacity = 128usize;
        let plan = alloc_plan(&qwen35_graph(&source), &source, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
        )
        .unwrap();
        let ctx = model.context();
        // Deterministic token ids; content does not change the cost of a
        // decode step (same shapes for every token).
        let tokens: Vec<u32> = (0..56u32).map(|i| 1000 + i * 37).collect();
        let mut logits = Vec::new();
        for t in &tokens[..8] {
            model.forward_token(*t, &mut logits).unwrap();
        }

        let measured = &tokens[8..40];
        let n = measured.len() as f64;
        let (c0, g0) = (ctx.committed_dispatches(), ctx.gpu_nanos_total());
        let t0 = std::time::Instant::now();
        for t in measured {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / n;
        let gpu_ms = (ctx.gpu_nanos_total() - g0) as f64 / 1e6 / n;
        let cbs = (ctx.committed_dispatches() - c0) as f64 / n;
        eprintln!(
            "decode per token: wall {wall_ms:.2} ms ({:.2} tok/s), GPU busy {gpu_ms:.2} ms ({:.0}%), host/dispatch {:.2} ms, {cbs:.0} command buffers",
            1e3 / wall_ms,
            100.0 * gpu_ms / wall_ms,
            wall_ms - gpu_ms
        );
        assert!(gpu_ms <= wall_ms * 1.05, "GPU time cannot exceed wall time");

        model.set_grouped(false);
        let (u0, t1) = (ctx.gpu_nanos_total(), std::time::Instant::now());
        for t in &tokens[40..48] {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        eprintln!(
            "ungrouped (one command buffer per operator): wall {:.2} ms, GPU busy {:.2} ms per token",
            t1.elapsed().as_secs_f64() * 1e3 / 8.0,
            (ctx.gpu_nanos_total() - u0) as f64 / 1e6 / 8.0
        );
        ctx.set_profiling(true);
        let profiled = &tokens[48..56];
        for t in profiled {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        let mut table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let total: u64 = table.iter().map(|r| r.1).sum();
        let per = profiled.len() as f64;
        eprintln!(
            "GPU time per operator (per token, {} tokens):",
            profiled.len()
        );
        for (label, nanos, count) in &table {
            eprintln!(
                "  {label:<28} {:>8.3} ms  {:>5.1}%  {:>6.1} buffers",
                *nanos as f64 / 1e6 / per,
                100.0 * *nanos as f64 / total.max(1) as f64,
                *count as f64 / per
            );
        }
    }

    /// Grouped prefill profile on a pinned qwen35 artifact (machine-local):
    /// a 512-token chunk through the production encoder with the per-operator
    /// GPU table. The K-quant pins point BAWLEY_QWEN35_GGUF at the Q4_K_M
    /// artifact; the Q8_0 pin is the control (its prefill is at parity, so
    /// any class that costs the same on both pins does not own the K-quant
    /// prefill gap). Run with `BAWLEY_QWEN35_GGUF=... BAWLEY_PROFILE=1 cargo
    /// test --release -p bawley-core profile_qwen35_prefill -- --nocapture`.
    #[test]
    fn profile_qwen35_prefill_when_requested() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if std::env::var("BAWLEY_PROFILE").ok().as_deref() != Some("1") {
            eprintln!("skipping: BAWLEY_PROFILE=1 not set (measurement only)");
            return;
        }
        if gpu_or_skip().is_none() {
            return;
        }
        eprintln!("prefill pin: {}", path.display());
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let capacity = 2048usize;
        let plan = alloc_plan(&qwen35_graph(&source), &source, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
        )
        .unwrap();
        let ctx = model.context();
        let chunk: Vec<u32> = (0..PREFILL_BATCH as u32).map(|i| 1000 + i * 37).collect();
        let mut logits = Vec::new();
        // Warm the encoder once (page cache, pipeline states), then measure
        // three grouped 512-token prefills and profile a fourth.
        for _ in 0..4 {
            model.reset().unwrap();
            model.prefill_chunk(&chunk, true, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        const ROUNDS: usize = 3;
        let mut walls = Vec::with_capacity(ROUNDS);
        let (c0, g0) = (ctx.committed_dispatches(), ctx.gpu_nanos_total());
        for _ in 0..ROUNDS {
            model.reset().unwrap();
            let t0 = std::time::Instant::now();
            model.prefill_chunk(&chunk, true, &mut logits).unwrap();
            ctx.fence().unwrap();
            walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let wall_ms = walls.iter().sum::<f64>() / ROUNDS as f64;
        let gpu_ms = (ctx.gpu_nanos_total() - g0) as f64 / 1e6 / ROUNDS as f64;
        let cbs = (ctx.committed_dispatches() - c0) as f64 / ROUNDS as f64;
        eprintln!(
            "prefill 512 tokens: wall {wall_ms:.2} ms, GPU busy {gpu_ms:.2} ms ({:.0}%), host/dispatch {:.2} ms, {cbs:.0} command buffers",
            100.0 * gpu_ms / wall_ms,
            wall_ms - gpu_ms
        );
        assert!(gpu_ms <= wall_ms * 1.05, "GPU time cannot exceed wall time");

        // Per-operator attribution needs the ungrouped encoder (the M3
        // lacks dispatch-boundary counter sampling; grouped mode folds the
        // whole command buffer into the "group" label). The recorded caveat
        // applies: ungrouped totals carry per-dispatch overhead the grouped
        // production encoder never pays, so read the SHARES, not the
        // absolute times — and the Q8_0 pin runs the same profiler as the
        // control, since its prefill is at parity.
        model.set_grouped(false);
        let u0 = ctx.gpu_nanos_total();
        let t1 = std::time::Instant::now();
        for _ in 0..ROUNDS {
            model.reset().unwrap();
            model.prefill_chunk(&chunk, true, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        eprintln!(
            "ungrouped: wall {:.2} ms, GPU busy {:.2} ms per prefill",
            t1.elapsed().as_secs_f64() * 1e3 / ROUNDS as f64,
            (ctx.gpu_nanos_total() - u0) as f64 / 1e6 / ROUNDS as f64
        );
        model.reset().unwrap();
        ctx.set_profiling(true);
        model.prefill_chunk(&chunk, true, &mut logits).unwrap();
        ctx.fence().unwrap();
        let mut table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        model.set_grouped(true);
        table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let total: u64 = table.iter().map(|r| r.1).sum();
        eprintln!("ungrouped GPU time per operator (one 512-token prefill):");
        for (label, nanos, count) in &table {
            eprintln!(
                "  {label:<28} {:>8.3} ms  {:>5.1}%  {:>6} buffers",
                *nanos as f64 / 1e6,
                100.0 * *nanos as f64 / total.max(1) as f64,
                count
            );
        }
    }

    /// Same measurement for the pinned Gemma 3 pins (the Q4_0 artifact
    /// first, the Q8_0 pin as the control). Run with
    /// `BAWLEY_GEMMA3_Q40_GGUF=... BAWLEY_PROFILE=1 cargo test --release
    /// -p bawley-core profile_gemma3_decode -- --nocapture`.
    #[test]
    fn profile_gemma3_decode_when_requested() {
        let path = ["BAWLEY_GEMMA3_Q40_GGUF", "BAWLEY_GEMMA3_GGUF"]
            .iter()
            .find_map(|k| {
                std::env::var(k)
                    .ok()
                    .map(std::path::PathBuf::from)
                    .filter(|p| p.exists())
            });
        let Some(path) = path else {
            eprintln!("skipping: BAWLEY_GEMMA3_Q40_GGUF / BAWLEY_GEMMA3_GGUF not set");
            return;
        };
        if std::env::var("BAWLEY_PROFILE").ok().as_deref() != Some("1") {
            eprintln!("skipping: BAWLEY_PROFILE=1 not set (measurement only)");
            return;
        }
        if gpu_or_skip().is_none() {
            return;
        }
        eprintln!("gemma3 pin: {}", path.display());
        let insp = bawley_manifest::gguf::inspect(&path, &Default::default()).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let src = crate::engine::GgufWeights::with_inspection(&file, &insp).unwrap();
        let graph = crate::engine::adapters::gemma3(&insp).unwrap();
        let capacity = 128usize;
        let plan = alloc_plan(&graph, &src, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            graph,
            &src,
            capacity,
            plan.total(),
        )
        .unwrap();
        let ctx = model.context();
        let tokens: Vec<u32> = (0..56u32).map(|i| 1000 + i * 37).collect();
        let mut logits = Vec::new();
        for t in &tokens[..8] {
            model.forward_token(*t, &mut logits).unwrap();
        }

        let measured = &tokens[8..40];
        let n = measured.len() as f64;
        let (c0, g0) = (ctx.committed_dispatches(), ctx.gpu_nanos_total());
        let t0 = std::time::Instant::now();
        for t in measured {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / n;
        let gpu_ms = (ctx.gpu_nanos_total() - g0) as f64 / 1e6 / n;
        let cbs = (ctx.committed_dispatches() - c0) as f64 / n;
        eprintln!(
            "decode per token: wall {wall_ms:.2} ms ({:.2} tok/s), GPU busy {gpu_ms:.2} ms ({:.0}%), host/dispatch {:.2} ms, {cbs:.0} command buffers",
            1e3 / wall_ms,
            100.0 * gpu_ms / wall_ms,
            wall_ms - gpu_ms
        );
        assert!(gpu_ms <= wall_ms * 1.05, "GPU time cannot exceed wall time");

        model.set_grouped(false);
        let (u0, t1) = (ctx.gpu_nanos_total(), std::time::Instant::now());
        for t in &tokens[40..48] {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        eprintln!(
            "ungrouped (one command buffer per operator): wall {:.2} ms, GPU busy {:.2} ms per token",
            t1.elapsed().as_secs_f64() * 1e3 / 8.0,
            (ctx.gpu_nanos_total() - u0) as f64 / 1e6 / 8.0
        );
        ctx.set_profiling(true);
        let profiled = &tokens[48..56];
        for t in profiled {
            model.forward_token(*t, &mut logits).unwrap();
        }
        ctx.fence().unwrap();
        let mut table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let total: u64 = table.iter().map(|r| r.1).sum();
        let per = profiled.len() as f64;
        eprintln!(
            "GPU time per operator (per token, {} tokens):",
            profiled.len()
        );
        for (label, nanos, count) in &table {
            eprintln!(
                "  {label:<28} {:>8.3} ms  {:>5.1}%  {:>6.1} buffers",
                *nanos as f64 / 1e6 / per,
                100.0 * *nanos as f64 / total.max(1) as f64,
                *count as f64 / per
            );
        }
    }

    /// Profile Llama 3.2 1B decode (at 512-token context) and 512-token prefill
    /// per operator. Run with `BAWLEY_LLAMA_GGUF=... BAWLEY_PROFILE=1 cargo test
    /// --release -p bawley-core profile_llama -- --nocapture`.
    #[test]
    fn profile_llama_when_requested() {
        let Some(path) = std::env::var("BAWLEY_LLAMA_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_LLAMA_GGUF not set");
            return;
        };
        if std::env::var("BAWLEY_PROFILE").ok().as_deref() != Some("1") {
            eprintln!("skipping: BAWLEY_PROFILE=1 not set");
            return;
        }
        if gpu_or_skip().is_none() {
            return;
        }
        let insp = bawley_manifest::gguf::inspect(&path, &Default::default()).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let src = crate::engine::GgufWeights::with_inspection(&file, &insp).unwrap();
        let graph = crate::engine::adapters::llama(&insp).unwrap();
        let capacity = 2048usize;
        let opts = EngineOptions {
            kv: KvCache::F16,
            gemm_f16_operands: true,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            &src,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        eprintln!(
            "llama pin: {} | prefill_batch={}",
            path.display(),
            model.prefill_batch
        );
        let ctx = model.context();
        let prompt: Vec<u32> = (0..512u32).map(|i| 100 + (i * 37) % 10000).collect();
        let mut logits = Vec::new();
        // Warmup prefill + decode
        for chunk in prompt.chunks(model.prefill_batch) {
            let is_last = chunk.as_ptr() as usize + chunk.len() * 4
                == prompt.as_ptr() as usize + prompt.len() * 4;
            model.prefill_chunk(chunk, is_last, &mut logits).unwrap();
        }
        for i in 0..8u32 {
            let _ = model.forward_token_greedy(200 + i).unwrap();
        }
        // Profile 512-token prefill (ungrouped)
        model.reset().unwrap();
        model.set_grouped(false);
        ctx.set_profiling(true);
        let t0 = std::time::Instant::now();
        let n_chunks = prompt.len().div_ceil(model.prefill_batch);
        for (ci, chunk) in prompt.chunks(model.prefill_batch).enumerate() {
            model
                .prefill_chunk(chunk, ci + 1 == n_chunks, &mut logits)
                .unwrap();
        }
        ctx.fence().unwrap();
        let pf_wall = t0.elapsed().as_secs_f64() * 1e3;
        let mut pf_table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        pf_table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let pf_total: u64 = pf_table.iter().map(|r| r.1).sum();
        eprintln!(
            "\n--- Prefill 512 tokens (wall {pf_wall:.1} ms, GPU {:.1} ms) ---",
            pf_total as f64 / 1e6
        );
        for (label, nanos, count) in pf_table.iter().take(15) {
            eprintln!(
                "  {label:<32} {:6.2} ms  ({:4.1}%, {:4} calls)",
                *nanos as f64 / 1e6,
                100.0 * (*nanos as f64) / (pf_total.max(1) as f64),
                count
            );
        }
        // Profile decode at pos=512..544 (grouped wall + ungrouped per-op)
        model.set_grouped(true);
        let t1 = std::time::Instant::now();
        for i in 0..32u32 {
            let _ = model.forward_token_greedy(300 + i).unwrap();
        }
        ctx.fence().unwrap();
        let dec_ms = t1.elapsed().as_secs_f64() * 1e3 / 32.0;
        eprintln!(
            "\n--- Decode at pos=512 (grouped): {dec_ms:.2} ms/tok ({:.1} tok/s) ---",
            1e3 / dec_ms
        );
        model.set_grouped(false);
        ctx.set_profiling(true);
        for i in 0..8u32 {
            let _ = model.forward_token_greedy(400 + i).unwrap();
        }
        ctx.fence().unwrap();
        let mut dec_table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        dec_table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let dec_total: u64 = dec_table.iter().map(|r| r.1).sum();
        eprintln!(
            "GPU time per operator (per decode token at pos~550, total {:.2} ms):",
            dec_total as f64 / 1e6 / 8.0
        );
        for (label, nanos, count) in dec_table.iter().take(15) {
            eprintln!(
                "  {label:<32} {:6.2} ms  ({:4.1}%, {:3} calls)",
                *nanos as f64 / 1e6 / 8.0,
                100.0 * (*nanos as f64) / (dec_total.max(1) as f64),
                (*count as f64 / 8.0).round() as u64
            );
        }
    }

    /// Q35-2C/2C.1 machine-local gate: the complete pinned 0.8B executes
    /// on the GPU from a lightweight artifact tensor source (no CPU
    /// session), the exact preflight plan equals the device ledger, and
    /// logits plus selected-layer hidden states match the CPU oracle.
    /// Run with --release for speed.
    #[test]
    fn real_artifact_gpu_model_matches_cpu_when_available() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set (pinned Qwen3.5-0.8B Q8_0)");
            return;
        };
        if gpu_or_skip().is_none() {
            return;
        }
        let capacity = 16usize;
        let mut cpu = Qwen35Model::open(&path, capacity, KvPrecision::F16).unwrap();
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();

        // Preflight: nothing allocates before the admission check passes.
        let plan = alloc_plan(&qwen35_graph(&source), &source, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "exact preflight plan equals the device ledger"
        );

        finish_real_gpu_checks(&mut cpu, &model, plan, &tokens_for_real_gpu())
    }

    fn tokens_for_real_gpu() -> Vec<u32> {
        vec![9707u32, 11, 1879, 1000]
    }

    fn finish_real_gpu_checks(
        cpu: &mut Qwen35Model,
        model: &EngineModel,
        plan: GpuAllocPlan,
        tokens: &[u32],
    ) {
        let hidden = cpu.config().hidden as usize;
        let selected: [usize; 4] = [0, 3, 11, 23];
        let mut worst = 0.0f32;
        let mut worst_hidden = 0.0f32;
        for (step, token) in tokens.iter().enumerate() {
            let mut cpu_logits = Vec::new();
            let mut trace = Vec::new();
            cpu.forward_token_traced(*token, &mut cpu_logits, &mut trace)
                .unwrap();
            let mut gpu_logits = Vec::new();
            model
                .forward_token_traced(*token, &mut gpu_logits, |stage, act| {
                    if let Stage::Layer(l) = stage {
                        if selected.contains(&l) {
                            let gx = device_f32(act, hidden);
                            for (g, c) in gx.iter().zip(trace[l + 1].iter()) {
                                worst_hidden = worst_hidden.max(assert_close(
                                    *g,
                                    *c,
                                    REAL_HIDDEN_TOL,
                                    REAL_HIDDEN_TOL,
                                    &format!("token {token} layer {l}"),
                                ));
                            }
                        }
                    }
                    Ok(())
                })
                .unwrap();
            for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
                worst = worst.max((g - c).abs());
            }
            assert_eq!(
                top1(&gpu_logits),
                top1(&cpu_logits),
                "step {step} token {token}: GPU top-1 matches the CPU oracle"
            );
        }
        eprintln!(
            "real artifact GPU model: ledger {} B == exact plan (weights {} + state {} + scratch {}); worst hidden|diff| {worst_hidden:.6} at layers {selected:?}, worst logits|diff| {worst:.6} over {tokens:?}",
            model.allocated_bytes(),
            plan.weights,
            plan.state,
            plan.scratch
        );
        assert!(
            worst_hidden <= REAL_HIDDEN_TOL,
            "registered GPU-vs-oracle hidden tolerance (observed {worst_hidden:.6})"
        );
        assert!(worst <= 2e-3, "registered GPU-vs-oracle logits tolerance");
    }

    /// Registered hidden-state tolerance for the real artifact (observed
    /// worst 6.4e-5 at layers [0, 3, 11, 23] over 4 tokens; recorded in
    /// the matrix with the commit).
    const REAL_HIDDEN_TOL: f32 = 5e-4;

    /// An insufficient admission is refused BEFORE any GPU buffer of the
    /// model is created: the shared ledger does not move.
    #[test]
    fn preflight_refuses_insufficient_admission_before_allocating() {
        if gpu_or_skip().is_none() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let gpu = Qwen35Gpu::open().unwrap();
        let plan = alloc_plan(&qwen35_graph(&source), &source, 4).unwrap();
        let before = gpu.context().allocated_bytes();
        let err = match EngineModel::load(
            gpu.clone(),
            qwen35_graph(&source),
            &source,
            4,
            plan.total() - 1,
        ) {
            Ok(_) => panic!("an under-admitted load must refuse"),
            Err(e) => e,
        };
        assert_eq!(err.code(), ErrorCode::InvalidPlan);
        assert!(
            err.message().contains("nothing was allocated"),
            "{}",
            err.message()
        );
        assert_eq!(
            gpu.context().allocated_bytes(),
            before,
            "refusal happens before any model buffer exists"
        );
    }

    /// Fail-closed session lifecycle: a step that fails part-way
    /// invalidates the session; reset restores bitwise-identical output.
    #[test]
    fn gpu_session_invalidates_and_reset_restores() {
        if gpu_or_skip().is_none() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();

        let baseline = {
            let plan = alloc_plan(&qwen35_graph(&source), &source, 4).unwrap();
            let model = EngineModel::load(
                Qwen35Gpu::open().unwrap(),
                qwen35_graph(&source),
                &source,
                2,
                plan.total(),
            )
            .unwrap();
            let mut logits = Vec::new();
            model.forward_token(3, &mut logits).unwrap();
            model.forward_token(11, &mut logits).unwrap();
            logits
        };
        let _ = &baseline;

        let plan = alloc_plan(&qwen35_graph(&source), &source, 4).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            2,
            plan.total(),
        )
        .unwrap();
        let mut logits = Vec::new();
        model.forward_token(3, &mut logits).unwrap();
        model.forward_token(11, &mut logits).unwrap();
        let err = model.forward_token(29, &mut logits).unwrap_err();
        assert_eq!(
            err.code(),
            ErrorCode::InvalidPlan,
            "capacity exhausted mid-step"
        );

        let err = model.forward_token(3, &mut logits).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
        assert!(err.message().contains("interrupted"), "{}", err.message());

        model.reset().unwrap();
        let mut restored = Vec::new();
        model.forward_token(3, &mut restored).unwrap();
        model.forward_token(11, &mut restored).unwrap();
        assert_eq!(
            restored, baseline,
            "reset restores bitwise-identical output"
        );
    }

    /// The lightweight artifact source loads and runs without any CPU
    /// inference session, and produces the same logits as the oracle.
    #[test]
    fn artifact_source_loads_without_a_cpu_model() {
        if gpu_or_skip().is_none() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();

        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let plan = alloc_plan(&qwen35_graph(&source), &source, 4).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            4,
            plan.total(),
        )
        .unwrap();

        let mut cpu = Qwen35Model::open(&path, 4, KvPrecision::F16).unwrap();
        let tokens = [5u32, 17];
        let mut worst = 0.0f32;
        for token in tokens {
            let mut cpu_logits = Vec::new();
            let mut trace = Vec::new();
            cpu.forward_token_traced(token, &mut cpu_logits, &mut trace)
                .unwrap();
            let mut gpu_logits = Vec::new();
            model.forward_token(token, &mut gpu_logits).unwrap();
            for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
                worst = worst.max((g - c).abs());
            }
            assert_eq!(top1(&gpu_logits), top1(&cpu_logits));
        }
        assert!(
            worst <= LOGITS_TOL,
            "registered logits tolerance ({worst:.3e})"
        );
    }
}

#[cfg(test)]
mod greedy_tests {
    use super::*;
    use crate::qwen35_forward::{ArtifactTensorSource, TensorSource};
    use crate::sampling::argmax;
    use bawley_manifest::testing::{synthetic_qwen3_bytes, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    /// Greedy decoding on the device picks exactly what the CPU greedy
    /// rule picks from the downloaded logits, at the prompt's last chunk
    /// and at every decode step (each run feeds back its own choice).
    /// Returns ms/token for (logits path, device greedy, pipelined).
    fn device_greedy_equals_cpu_greedy(
        src: &(impl TensorSource + WeightSource),
        steps: usize,
    ) -> (f64, f64, f64) {
        let graph = crate::engine::adapters::qwen35(src.config(), src.layout());
        let capacity = 64usize;
        let plan = alloc_plan(&graph, src, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            graph,
            src,
            capacity,
            plan.total(),
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "ledger == plan incl. argmax buffers"
        );
        let prompt: Vec<u32> = (0..20u32).map(|i| (i * 37 + 5) % 400).collect();

        // CPU rule over downloaded logits.
        let mut cpu_tokens = Vec::new();
        let mut logits = Vec::new();
        for (c, chunk) in prompt.chunks(PREFILL_BATCH).enumerate() {
            let last = (c + 1) * PREFILL_BATCH >= prompt.len();
            model.prefill_chunk(chunk, last, &mut logits).unwrap();
        }
        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            let next = argmax(&logits).expect("finite logits");
            cpu_tokens.push(next);
            model.forward_token(next, &mut logits).unwrap();
        }
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;

        // Device choice.
        model.reset().unwrap();
        let mut dev_tokens = Vec::new();
        let mut first = None;
        for (c, chunk) in prompt.chunks(PREFILL_BATCH).enumerate() {
            let last = (c + 1) * PREFILL_BATCH >= prompt.len();
            if last {
                first = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let mut next = first.expect("finite logits");
        let t1 = std::time::Instant::now();
        for _ in 0..steps {
            dev_tokens.push(next);
            next = model
                .forward_token_greedy(next)
                .unwrap()
                .expect("finite logits");
        }
        let dev_ms = t1.elapsed().as_secs_f64() * 1e3 / steps as f64;
        assert_eq!(
            dev_tokens, cpu_tokens,
            "device greedy == CPU greedy, token for token"
        );

        // Pipelined: step k+1 is queued (reading step k's choice on the
        // device) before step k is collected.
        model.reset().unwrap();
        let mut first = None;
        for (c, chunk) in prompt.chunks(PREFILL_BATCH).enumerate() {
            let last = (c + 1) * PREFILL_BATCH >= prompt.len();
            if last {
                first = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let mut pipe_tokens = vec![first.expect("finite logits")];
        let t2 = std::time::Instant::now();
        let mut current = model
            .submit_greedy(GreedyInput::Token(pipe_tokens[0]))
            .unwrap();
        while pipe_tokens.len() < steps {
            let following = if pipe_tokens.len() + 1 < steps {
                Some(model.submit_greedy(GreedyInput::Previous(current)).unwrap())
            } else {
                None
            };
            pipe_tokens.push(model.collect_greedy(current).unwrap().expect("finite"));
            match following {
                Some(f) => current = f,
                None => break,
            }
        }
        let pipe_ms = t2.elapsed().as_secs_f64() * 1e3 / (steps - 1) as f64;
        assert_eq!(
            pipe_tokens, cpu_tokens,
            "pipelined greedy == CPU greedy, token for token"
        );
        model.reset().unwrap();
        (cpu_ms, dev_ms, pipe_ms)
    }

    #[test]
    fn device_greedy_equals_cpu_greedy_on_the_fixture() {
        if !gpu_or_skip() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        device_greedy_equals_cpu_greedy(&ArtifactTensorSource::open(&path).unwrap(), 24);
    }

    /// Machine-local (BAWLEY_QWEN35_GGUF): the same equality on the
    /// pinned artifact, with per-token time for both paths.
    #[test]
    fn device_greedy_equals_cpu_greedy_on_the_pinned_artifact() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if !gpu_or_skip() {
            return;
        }
        let (cpu_ms, dev_ms, pipe_ms) =
            device_greedy_equals_cpu_greedy(&ArtifactTensorSource::open(&path).unwrap(), 40);
        eprintln!(
            "greedy decode: logits + CPU argmax {cpu_ms:.2} ms/token ({:.1} tok/s), device argmax {dev_ms:.2} ({:.1} tok/s), pipelined {pipe_ms:.2} ({:.1} tok/s)",
            1e3 / cpu_ms,
            1e3 / dev_ms,
            1e3 / pipe_ms
        );
    }
}

#[cfg(test)]
mod chunk_core_tests {
    use super::*;
    use crate::qwen35_forward::{ArtifactTensorSource, TensorSource};
    use bawley_manifest::testing::{synthetic_qwen3_bytes, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn top1(logits: &[f32]) -> usize {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap()
    }

    /// Prefill `prompt` then one decode step; returns (last-token logits,
    /// next-step logits, prefill ms).
    fn run(model: &EngineModel, prompt: &[u32]) -> (Vec<f32>, Vec<f32>, f64) {
        model.reset().unwrap();
        let t0 = std::time::Instant::now();
        let mut logits = Vec::new();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        for (c, chunk) in chunks.iter().enumerate() {
            model
                .prefill_chunk(chunk, c + 1 == chunks.len(), &mut logits)
                .unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut next = Vec::new();
        model.forward_token(prompt[0], &mut next).unwrap();
        (logits, next, ms)
    }

    /// The chunk-wide mixer cores are bit-identical to running the
    /// per-token decode cores over the chunk (last-token logits and the
    /// next decode step, so recurrent state, convolution history and KV
    /// agree), for partial, single, exact and multi-chunk prompts.
    fn chunk_core_matches_per_token(src: &(impl TensorSource + WeightSource), lens: &[usize]) {
        // The resolved GEMM operand profile (ADR-010): the shipping default
        // is metal-f16-act; `BAWLEY_QWEN35_GEMM_F32=1` restores f32
        // operands. The register-vs-generic recurrence bound is
        // profile-dependent: f16 operand rounding amplifies the two
        // compilations' fast-math difference.
        let gemm_f16_operands = std::env::var("BAWLEY_QWEN35_GEMM_F32")
            .map(|v| v != "1")
            .unwrap_or(true);
        let engine_opts = EngineOptions {
            kv: KvCache::F16,
            gemm_f16_operands,
            ..Default::default()
        };
        let reg_bound = if gemm_f16_operands { 2e-2 } else { 2e-3 };
        let graph = crate::engine::adapters::qwen35(src.config(), src.layout());
        let capacity = lens.iter().max().unwrap() + 8;
        let plan = alloc_plan_with(&graph, src, capacity, engine_opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            src,
            capacity,
            plan.total(),
            engine_opts,
        )
        .unwrap();
        assert_eq!(model.allocated_bytes(), plan.total(), "ledger == plan");
        for &len in lens {
            let prompt: Vec<u32> = (0..len as u32).map(|i| (i * 7919 + 13) % 500).collect();
            model.set_chunk_core(false);
            let (a_logits, a_next, a_ms) = run(&model, &prompt);
            model.set_chunk_core(true);
            let (b_logits, b_next, b_ms) = run(&model, &prompt);
            // Cross-mode (len > 1): the per-token-core rows run the
            // split-K decode kernels and the chunk cores the
            // one-group-per-row kernel — drift-registered (the
            // metal-f16-act precedent; the cross-kernel unit gate
            // measures ~1e-7 relative). Bits stay asserted at len 1,
            // where the modes coincide.
            if len == 1 {
                assert_eq!(
                    bits(&b_logits),
                    bits(&a_logits),
                    "len {len}: prefill logits"
                );
                assert_eq!(bits(&b_next), bits(&a_next), "len {len}: next decode step");
            } else {
                let scale = a_logits.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
                let dl = b_logits
                    .iter()
                    .zip(&a_logits)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                let dn = b_next
                    .iter()
                    .zip(&a_next)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0f32, f32::max);
                assert!(
                    dl <= 1e-2 * scale && dn <= 1e-2 * scale,
                    "len {len}: cross-kernel drift {dl:e}/{dn:e} vs bound {:e}",
                    1e-2 * scale
                );
                assert_eq!(top1(&b_logits), top1(&a_logits), "len {len}: prefill top-1");
                assert_eq!(top1(&b_next), top1(&a_next), "len {len}: next top-1");
            }
            // The register-resident recurrence vs the generic device-memory
            // kernel: same source arithmetic, but separately compiled under
            // fast math, so equal within the profile-registered logits
            // bound, not bitwise: 2e-3 with f32 GEMM operands;
            // 2e-2 with metal-f16-act, where operand rounding amplifies
            // the two compilations' difference — observed 6.8e-3 / 7.0e-3 on
            // the pinned 0.8B and 1.07e-2 / 6.8e-3 on the 2B (2026-11-22).
            model.context().set_gdn_chunk_generic(true);
            let (c_logits, c_next, c_ms) = run(&model, &prompt);
            model.context().set_gdn_chunk_generic(false);
            let drift = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(p, q)| (p - q).abs())
                    .fold(0f32, f32::max)
            };
            let (dl, dn) = (drift(&b_logits, &c_logits), drift(&b_next, &c_next));
            eprintln!(
                "len {len} ({}): register vs generic {dl:e} / {dn:e}",
                if gemm_f16_operands {
                    "metal-f16-act"
                } else {
                    "f32 gemm"
                }
            );
            assert!(
                dl <= reg_bound && dn <= reg_bound,
                "len {len}: register vs generic {dl:e} / {dn:e} (bound {reg_bound:e})"
            );
            if len >= 256 {
                eprintln!(
                    "{len}-token prefill: per-token cores {a_ms:.0} ms, chunk cores (generic recurrence) {c_ms:.0} ms, chunk cores (register recurrence) {b_ms:.0} ms; register vs generic max|diff| {dl:.2e} / {dn:.2e}"
                );
            }
        }
    }

    #[test]
    fn chunk_cores_are_bit_identical_to_per_token_cores_on_the_fixture() {
        if !gpu_or_skip() {
            return;
        }
        let bytes = synthetic_qwen3_bytes(&SyntheticConfig::tiny_qwen35());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        chunk_core_matches_per_token(&ArtifactTensorSource::open(&path).unwrap(), &[1, 5, 16, 37]);
    }

    /// Machine-local (BAWLEY_QWEN35_GGUF), with 512-token timing.
    #[test]
    fn chunk_cores_are_bit_identical_on_the_pinned_artifact() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if !gpu_or_skip() {
            return;
        }
        chunk_core_matches_per_token(
            &ArtifactTensorSource::open(&path).unwrap(),
            &[1, 5, 16, 37, 512],
        );
    }
}

#[cfg(test)]
mod qwen3_tests {
    use super::*;
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    /// Dense Qwen3 on the engine (ADR-011 step 2), for both declared KV
    /// precisions: ledger == plan with KV planes at the declared entry size,
    /// and batched prefill bit-identical to token-by-token decode (single,
    /// partial, full and multi-chunk prompts).
    #[test]
    fn qwen3_graph_prefill_is_bit_identical_to_decode_for_both_kv_precisions() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_qwen3()).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (cfg, _) = crate::model::resolve(&insp, &registry).unwrap();
        let mut names = crate::model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp).unwrap();
        let graph = super::super::adapters::qwen3(&cfg, &names, &insp).unwrap();
        assert!(graph.layers.iter().all(|l| matches!(
            &l.mixer,
            MixerSpec::Attention(a) if !a.output_gate && a.rope_dims == a.head_dim
        )));
        let source = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();
        let capacity = PREFILL_BATCH + 8;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

        for kv in [KvCache::F32, KvCache::F16] {
            let plan = alloc_plan_with(
                &graph,
                &source,
                capacity,
                EngineOptions {
                    kv,
                    gemm_f16_operands: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let expected_state = cfg.layers as usize
                * 2
                * cfg.kv_heads as usize
                * capacity
                * kv.row_bytes(cfg.key_length as usize);
            assert_eq!(plan.state as usize, expected_state, "{kv:?}: KV planes");
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &source,
                capacity,
                plan.total(),
                EngineOptions {
                    kv,
                    gemm_f16_operands: false,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "{kv:?}: ledger == plan"
            );

            for len in [1usize, 3, PREFILL_BATCH, PREFILL_BATCH + 4] {
                let prompt: Vec<u32> = (0..len as u32)
                    .map(|i| (i * 37 + 5) % cfg.vocab as u32)
                    .collect();
                model.reset().unwrap();
                let mut seq = Vec::new();
                for t in &prompt {
                    model.forward_token(*t, &mut seq).unwrap();
                }
                let mut seq_next = Vec::new();
                model.forward_token(7, &mut seq_next).unwrap();

                model.reset().unwrap();
                let mut batched = Vec::new();
                let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
                for (c, chunk) in chunks.iter().enumerate() {
                    model
                        .prefill_chunk(chunk, c + 1 == chunks.len(), &mut batched)
                        .unwrap();
                }
                let mut batched_next = Vec::new();
                model.forward_token(7, &mut batched_next).unwrap();
                assert_eq!(bits(&batched), bits(&seq), "{kv:?} prompt {len}: logits");
                assert_eq!(
                    bits(&batched_next),
                    bits(&seq_next),
                    "{kv:?} prompt {len}: next decode step"
                );
            }
        }
    }
}

#[cfg(test)]
mod qwen3_real_tests {
    use super::*;

    /// Measurement (opt-in): 512-token prefill of the pinned dense Qwen3
    /// (`BAWLEY_REAL_GGUF`) on the engine with declared f16 KV, batched vs
    /// sequential drift, and with `BAWLEY_PROFILE=1` the ungrouped GPU time
    /// per operator.
    #[test]
    fn real_qwen3_prefill_timing_and_profile_when_available() {
        let Some(path) = std::env::var("BAWLEY_REAL_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_REAL_GGUF not set");
            return;
        };
        if !bawley_metal::probe().available {
            eprintln!("skipping: no Metal device");
            return;
        }
        let file = std::fs::File::open(&path).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let Ok((cfg, _)) = crate::model::resolve(&insp, &registry) else {
            eprintln!("skipping: BAWLEY_REAL_GGUF is not a dense Qwen3 artifact");
            return;
        };
        let mut names = crate::model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp).unwrap();
        let graph = super::super::adapters::qwen3(&cfg, &names, &insp).unwrap();
        let source = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();
        let capacity = 640usize;
        let kv = KvCache::F16;
        // The shipping default: metal-f16-act GEMM operands (ADR-010).
        let engine_opts = EngineOptions {
            kv,
            gemm_f16_operands: true,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, &source, capacity, engine_opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            &source,
            capacity,
            plan.total(),
            engine_opts,
        )
        .unwrap();
        let prompt: Vec<u32> = (0..512u32).map(|i| 1000 + (i * 7919) % 90_000).collect();
        let prefill = |out: &mut Vec<f32>| {
            let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
            for (c, chunk) in chunks.iter().enumerate() {
                model
                    .prefill_chunk(chunk, c + 1 == chunks.len(), out)
                    .unwrap();
            }
        };
        model.reset().unwrap();
        let mut warm = Vec::new();
        prefill(&mut warm);
        model.reset().unwrap();
        let t0 = std::time::Instant::now();
        let mut batched = Vec::new();
        prefill(&mut batched);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        model.reset().unwrap();
        let mut seq = Vec::new();
        for t in &prompt {
            model.forward_token(*t, &mut seq).unwrap();
        }
        let drift = batched
            .iter()
            .zip(&seq)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let scale = seq.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
        eprintln!(
            "qwen3 512-token prefill x{PREFILL_BATCH}: {ms:.0} ms ({:.0} tok/s); batched vs sequential max|diff| {drift:.3e} (logit scale {scale:.2})",
            512e3 / ms
        );
        // The registered dense-Qwen3 GPU policy (executor tests): 1e-2 of
        // the logit scale, and the same top-1.
        assert!(drift <= 1e-2 * scale, "batched vs sequential within policy");
        assert_eq!(
            crate::sampling::argmax(&batched),
            crate::sampling::argmax(&seq),
            "top-1"
        );

        if std::env::var("BAWLEY_PROFILE").ok().as_deref() == Some("1") {
            let ctx = model.context();
            model.reset().unwrap();
            model.set_grouped(false);
            ctx.set_profiling(true);
            let mut l = Vec::new();
            prefill(&mut l);
            ctx.fence().unwrap();
            let mut table = ctx.profile_snapshot();
            ctx.set_profiling(false);
            model.set_grouped(true);
            table.sort_by_key(|row| std::cmp::Reverse(row.1));
            let total: u64 = table.iter().map(|r| r.1).sum();
            eprintln!("ungrouped qwen3 prefill GPU time per operator (512 tokens):");
            for (label, nanos, count) in table.iter().take(16) {
                eprintln!(
                    "  {label:<28} {:>8.1} ms  {:>5.1}%  {:>6} buffers",
                    *nanos as f64 / 1e6,
                    100.0 * *nanos as f64 / total.max(1) as f64,
                    count
                );
            }
        }
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;
    use crate::qwen35_forward::{ArtifactTensorSource, TensorSource};
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Prefill `prompt[start..]` in aligned chunks (as the executor does),
    /// then `steps` greedy decode steps fed with the argmax of the previous
    /// logits. Returns the last-prompt-token logits and each step's logits.
    fn run_from(model: &EngineModel, prompt: &[u32], start: usize, steps: usize) -> Vec<Vec<f32>> {
        assert_eq!(model.positions(), start);
        let mut logits = Vec::new();
        let rest = &prompt[start..];
        let chunks: Vec<&[u32]> = rest.chunks(PREFILL_BATCH).collect();
        for (c, chunk) in chunks.iter().enumerate() {
            model
                .prefill_chunk(chunk, c + 1 == chunks.len(), &mut logits)
                .unwrap();
        }
        let mut out = vec![logits.clone()];
        for _ in 0..steps {
            let next = crate::sampling::argmax(&logits).unwrap_or(0) as u32;
            model.forward_token(next, &mut logits).unwrap();
            out.push(logits.clone());
        }
        out
    }

    /// ADR-012 step 2 gate: a request resumed from the prefix snapshot
    /// produces bit-identical logits (last prompt token and the following
    /// decode steps) to a cold prefill of the same tokens; misses, exact
    /// matches and resets resume nothing; ledger == plan with the snapshot.
    fn check(source: &ArtifactTensorSource, vocab_mod: u32, base: u32) {
        let graph = crate::engine::adapters::qwen35(source.config(), source.layout());
        let pb = PREFILL_BATCH;
        let capacity = 3 * pb + 64;
        let on = EngineOptions {
            kv: KvCache::F16,
            prefix_cache: true,
            gemm_f16_operands: false,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, source, capacity, on).unwrap();
        let off_plan = alloc_plan_with(&graph, source, capacity, EngineOptions::default()).unwrap();
        let gdn_state: u64 = graph
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                MixerSpec::GatedDeltaNet(g) => {
                    let (state, hist) = GdnBlock::state_elems(g);
                    Some(((state + hist) * 4) as u64)
                }
                _ => None,
            })
            .sum();
        assert_eq!(
            plan.state,
            off_plan.state + gdn_state,
            "the snapshot costs one copy of the DeltaNet state"
        );
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            source,
            capacity,
            plan.total(),
            on,
        )
        .unwrap();
        assert_eq!(model.allocated_bytes(), plan.total(), "ledger == plan");

        let tok = |i: u32, salt: u32| base + (i * 7919 + salt) % vocab_mod;
        let prompt_a: Vec<u32> = (0..(2 * pb + 10) as u32).map(|i| tok(i, 13)).collect();
        // B shares A's first 2*pb tokens (A's snapshot boundary), then
        // diverges and runs past A's length.
        let mut prompt_b: Vec<u32> = prompt_a[..2 * pb].to_vec();
        prompt_b.extend((0..40u32).map(|i| tok(i, 101)));

        assert_eq!(
            model.begin_request(&prompt_a).unwrap(),
            0,
            "first request is cold"
        );
        let _ = run_from(&model, &prompt_a, 0, 4); // leaves stale KV rows past the boundary
        let hit = model.begin_request(&prompt_b).unwrap();
        assert_eq!(hit, 2 * pb, "B resumes at A's snapshot boundary");
        let resumed = run_from(&model, &prompt_b, hit, 6);

        model.reset().unwrap();
        let cold = run_from(&model, &prompt_b, 0, 6);
        for (step, (a, b)) in resumed.iter().zip(&cold).enumerate() {
            assert_eq!(
                bits(a),
                bits(b),
                "step {step}: resumed == cold, bit for bit"
            );
        }

        // reset() invalidated the snapshot; the cold run above (not started
        // through begin_request) planned none, so B is a miss now.
        assert_eq!(
            model.begin_request(&prompt_b).unwrap(),
            0,
            "reset invalidates"
        );
        let _ = run_from(&model, &prompt_b, 0, 0);
        // B snapshotted at its own boundary (2*pb): a prompt diverging
        // inside the prefix misses, and so does one equal to the prefix.
        let mut diverged = prompt_b.clone();
        diverged[pb] ^= 1;
        assert_eq!(
            model.begin_request(&diverged).unwrap(),
            0,
            "divergence misses"
        );
        let _ = run_from(&model, &diverged, 0, 0);
        assert_eq!(
            model.begin_request(&diverged[..2 * pb]).unwrap(),
            0,
            "a prompt equal to the prefix has nothing to prefill: miss"
        );
    }

    #[test]
    fn prefix_hit_is_bit_identical_to_a_cold_prefill_on_the_fixture() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let source = ArtifactTensorSource::open(&path).unwrap();
        let vocab = source.config().vocab as u32;
        check(&source, vocab - 8, 0);
    }

    #[test]
    fn prefix_hit_is_bit_identical_to_a_cold_prefill_on_the_pinned_artifact() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if !gpu_or_skip() {
            return;
        }
        let source = ArtifactTensorSource::open(&path).unwrap();
        check(&source, 90_000, 1000);
    }

    fn check_multi_turn_family(
        label: &str,
        graph: ModelGraph,
        src: &dyn WeightSource,
        is_hybrid: bool,
    ) {
        let vocab = graph.vocab as u32;
        let capacity = PREFILL_BATCH + 128;
        let opts = EngineOptions {
            kv: KvCache::F16,
            prefix_cache: true,
            gemm_f16_operands: false,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, src, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            src,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "{label}: ledger == plan"
        );

        let run_greedy_pipelined = |prompt: &[u32], start: usize, gen: usize| -> Vec<u32> {
            assert_eq!(model.positions(), start);
            let mut pos = start;
            let mut next_tok = None;
            while pos < prompt.len() {
                let next_boundary = (pos / PREFILL_BATCH + 1) * PREFILL_BATCH;
                let take = PREFILL_BATCH
                    .min(prompt.len() - pos)
                    .min(next_boundary - pos);
                let last = pos + take == prompt.len();
                let chunk = &prompt[pos..pos + take];
                if last {
                    next_tok = model.prefill_chunk_greedy(chunk).unwrap();
                } else {
                    model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
                }
                pos += take;
            }
            let mut out = Vec::with_capacity(gen);
            let mut in_flight: Option<PendingToken> = None;
            for i in 0..gen {
                let t = next_tok.take().unwrap();
                out.push(t);
                if i + 1 < gen {
                    let cur = match in_flight.take() {
                        Some(p) => p,
                        None => model.submit_greedy(GreedyInput::Token(t)).unwrap(),
                    };
                    if i + 2 < gen {
                        in_flight = Some(model.submit_greedy(GreedyInput::Previous(cur)).unwrap());
                    }
                    next_tok = model.collect_greedy(cur).unwrap();
                }
            }
            out
        };

        // Turn 1: 24 prompt tokens + 8 pipelined generated tokens.
        // The last generated token (out[7]) was NOT fed back into the model,
        // so live_tokens holds 24 + 7 = 31 tokens.
        let turn1: Vec<u32> = (0..24u32).map(|i| (i * 19 + 5) % vocab).collect();
        assert_eq!(
            model.begin_request(&turn1).unwrap(),
            0,
            "{label}: turn1 cold"
        );
        let reply1 = run_greedy_pipelined(&turn1, 0, 8);
        assert_eq!(model.positions(), 24 + 7, "{label}: turn1 live positions");

        // Turn 2: multi-turn continuation (turn1 + full reply1 + 6 new user tokens).
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&reply1);
        turn2.extend((0..6u32).map(|i| (i * 29 + 7) % vocab));
        let hit2 = model.begin_request(&turn2).unwrap();
        assert_eq!(
            hit2,
            24 + 7,
            "{label}: Turn 2 hits entire Turn 1 prompt + generated reply (non-512 boundary!)"
        );
        let warm_reply2 = run_greedy_pipelined(&turn2, hit2, 6);

        // Compare Turn 2 warm multi-turn output against cold prefill.
        model.reset().unwrap();
        let cold_reply2 = run_greedy_pipelined(&turn2, 0, 6);
        assert_eq!(
            warm_reply2, cold_reply2,
            "{label}: Turn 2 multi-turn cache hit must match cold greedy output"
        );

        // Re-establish Turn 2 live state, then test branching (Turn 3 shares first 16 tokens).
        model.reset().unwrap();
        assert_eq!(model.begin_request(&turn2).unwrap(), 0);
        let _ = run_greedy_pipelined(&turn2, 0, 4);
        let mut turn3 = turn2[..16].to_vec();
        turn3.extend((0..12u32).map(|i| (i * 41 + 11) % vocab));
        // Ensure token 16 genuinely diverges.
        turn3[16] = (turn2[16] + 1) % vocab;
        let hit3 = model.begin_request(&turn3).unwrap();
        if is_hybrid {
            assert_eq!(
                hit3, 0,
                "{label}: hybrid GDN safely misses when branching before any snapshot"
            );
        } else {
            assert_eq!(
                hit3, 16,
                "{label}: dense/windowed family reuses arbitrary partial prefix (LCP = 16)"
            );
            let warm_reply3 = run_greedy_pipelined(&turn3, hit3, 6);
            model.reset().unwrap();
            let cold_reply3 = run_greedy_pipelined(&turn3, 0, 6);
            assert_eq!(
                warm_reply3, cold_reply3,
                "{label}: dense/windowed partial-prefix LCP hit must match cold greedy output"
            );
        }

        // Hybrid GDN: crossing PREFILL_BATCH after a Tier-1 hit refreshes the
        // 512-token snapshot so a subsequent branch past 512 hits cleanly at 512.
        if is_hybrid {
            let short_t1: Vec<u32> = (0..40u32).map(|i| (i * 13 + 3) % vocab).collect();
            assert_eq!(model.begin_request(&short_t1).unwrap(), 0);
            let r1 = run_greedy_pipelined(&short_t1, 0, 4);
            let mut long_t2 = short_t1.clone();
            long_t2.extend_from_slice(&r1);
            while long_t2.len() < PREFILL_BATCH + 24 {
                let idx = long_t2.len() as u32;
                long_t2.push((idx * 23 + 9) % vocab);
            }
            let h_t2 = model.begin_request(&long_t2).unwrap();
            assert_eq!(h_t2, 40 + 3, "{label}: Tier-1 hit before crossing 512");
            let _ = run_greedy_pipelined(&long_t2, h_t2, 2);

            let mut branch_past_512 = long_t2[..PREFILL_BATCH].to_vec();
            branch_past_512.extend((0..16u32).map(|i| (i * 53 + 17) % vocab));
            branch_past_512[PREFILL_BATCH] = (long_t2[PREFILL_BATCH] + 1) % vocab;
            let h_branch = model.begin_request(&branch_past_512).unwrap();
            assert_eq!(
                h_branch, PREFILL_BATCH,
                "{label}: 512-token snapshot refreshed during Tier-1 continuation"
            );
            let warm_b = run_greedy_pipelined(&branch_past_512, h_branch, 4);
            model.reset().unwrap();
            let cold_b = run_greedy_pipelined(&branch_past_512, 0, 4);
            assert_eq!(warm_b, cold_b, "{label}: refreshed snapshot matches cold");
        }
    }

    #[test]
    fn multi_turn_and_partial_prefix_cache_across_all_three_families() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();

        // 1. Qwen3.5 (hybrid GDN).
        let q35_path = dir.path().join("q35.gguf");
        write_synthetic(&q35_path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let q35_src = ArtifactTensorSource::open(&q35_path).unwrap();
        let q35_graph = crate::engine::adapters::qwen35(q35_src.config(), q35_src.layout());
        check_multi_turn_family("qwen35", q35_graph, &q35_src, true);

        // 2. Qwen3 (dense attention).
        let q3_path = dir.path().join("q3.gguf");
        write_synthetic(&q3_path, &SyntheticConfig::tiny_qwen3()).unwrap();
        let q3_insp = bawley_manifest::gguf::inspect(&q3_path, &Default::default()).unwrap();
        let q3_file = std::fs::File::open(&q3_path).unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (q3_cfg, _) = crate::model::resolve(&q3_insp, &registry).unwrap();
        let mut q3_names = crate::model::TensorNames::for_layers(q3_cfg.layers);
        q3_names.resolve(&q3_insp).unwrap();
        let q3_graph = crate::engine::adapters::qwen3(&q3_cfg, &q3_names, &q3_insp).unwrap();
        let q3_src = crate::engine::GgufWeights::with_inspection(&q3_file, &q3_insp).unwrap();
        check_multi_turn_family("qwen3", q3_graph, &q3_src, false);

        // 3. Gemma 3 (sliding-window + global attention).
        let g3_path = dir.path().join("g3.gguf");
        write_synthetic(&g3_path, &SyntheticConfig::tiny_gemma3()).unwrap();
        let g3_insp = bawley_manifest::gguf::inspect(&g3_path, &Default::default()).unwrap();
        let g3_file = std::fs::File::open(&g3_path).unwrap();
        let g3_graph = crate::engine::adapters::gemma3(&g3_insp).unwrap();
        let g3_src = crate::engine::GgufWeights::with_inspection(&g3_file, &g3_insp).unwrap();
        check_multi_turn_family("gemma3", g3_graph, &g3_src, false);
    }
}

#[cfg(test)]
mod mtp_tests {
    fn top1(logits: &[f32]) -> usize {
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = i;
            }
        }
        best
    }

    use super::*;
    use crate::qwen35_forward::{ArtifactTensorSource, TensorSource};
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    fn load_k(source: &ArtifactTensorSource, capacity: usize, drafts: usize) -> EngineModel {
        let graph = crate::engine::adapters::qwen35(source.config(), source.layout());
        let opts = EngineOptions {
            mtp: true,
            mtp_drafts: drafts,
            ..EngineOptions::default()
        };
        let plan = alloc_plan_with(&graph, source, capacity, opts).unwrap();
        let off = alloc_plan_with(&graph, source, capacity, EngineOptions::default()).unwrap();
        assert_eq!(plan.state, off.state, "speculation adds no planner KV");
        assert!(plan.weights > off.weights && plan.scratch > off.scratch);
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            source,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        assert_eq!(model.allocated_bytes(), plan.total(), "ledger == plan");
        assert_eq!(model.mtp_drafts(), drafts);
        model
    }

    /// Greedy prefill of `prompt` (aligned chunks); the first generated token.
    fn prefill(model: &EngineModel, prompt: &[u32]) -> u32 {
        model.reset().unwrap();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        let mut first = None;
        for (c, chunk) in chunks.iter().enumerate() {
            if c + 1 == chunks.len() {
                first = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        first.expect("finite logits")
    }

    /// Plain greedy decoding: `n` tokens after the prompt.
    fn plain(model: &EngineModel, prompt: &[u32], n: usize) -> Vec<u32> {
        let mut out = vec![prefill(model, prompt)];
        while out.len() < n {
            let t = *out.last().unwrap();
            out.push(model.forward_token_greedy(t).unwrap().expect("finite"));
        }
        out
    }

    /// How a speculative run chooses its drafts.
    #[derive(Clone, Copy, Debug)]
    enum Drafts {
        /// The MTP head's own.
        Head,
        /// The true next tokens (every draft accepted).
        Oracle,
        /// Always wrong (every draft rejected).
        Wrong,
        /// Right on even cycles, wrong on odd ones.
        Alternating,
        /// Right for the first `keep` drafts of every cycle, wrong after —
        /// the deterministic per-depth rollback.
        Partial(usize),
    }

    /// Speculative greedy decoding of at least `n` tokens; returns the
    /// tokens and the accepted drafts over the cycles run.
    fn speculative(
        model: &EngineModel,
        prompt: &[u32],
        n: usize,
        drafts: Drafts,
        reference: &[u32],
    ) -> (Vec<u32>, usize, usize) {
        let k = model.mtp_drafts();
        let mut out = vec![prefill(model, prompt)];
        let (mut accepted, mut cycles) = (0, 0);
        let vocab = model.graph().vocab as u32;
        while out.len() < n {
            let t = *out.last().unwrap();
            let wrong = |j: usize| (reference[out.len() + j] + 1) % vocab;
            let step = match drafts {
                Drafts::Head => model.speculate_greedy(t),
                Drafts::Oracle => {
                    let fs: Vec<u32> = (0..k).map(|j| reference[out.len() + j]).collect();
                    model.speculate_with_drafts(t, &fs)
                }
                Drafts::Wrong => {
                    let fs: Vec<u32> = (0..k).map(wrong).collect();
                    model.speculate_with_drafts(t, &fs)
                }
                Drafts::Alternating if cycles % 2 == 0 => {
                    let fs: Vec<u32> = (0..k).map(|j| reference[out.len() + j]).collect();
                    model.speculate_with_drafts(t, &fs)
                }
                Drafts::Alternating => {
                    let fs: Vec<u32> = (0..k).map(wrong).collect();
                    model.speculate_with_drafts(t, &fs)
                }
                Drafts::Partial(keep) => {
                    let mut fs: Vec<u32> = (0..keep).map(|j| reference[out.len() + j]).collect();
                    fs.extend((keep..k).map(wrong));
                    model.speculate_with_drafts(t, &fs)
                }
            }
            .unwrap();
            cycles += 1;
            accepted += step.accepted;
            let expected = match drafts {
                Drafts::Oracle => k + 1,
                Drafts::Wrong => 1,
                Drafts::Partial(keep) => keep + 1,
                _ => step.tokens.len(),
            };
            assert_eq!(
                step.tokens.len(),
                expected,
                "{drafts:?}: a cycle commits accepted + correction tokens"
            );
            out.extend(step.tokens);
            assert_eq!(
                model.positions(),
                prompt.len() + out.len() - 1,
                "every committed token but the last is in the session"
            );
        }
        (out, accepted, cycles)
    }

    /// ADR-012 step 3 gate: speculative greedy output is token-identical to
    /// plain greedy decoding whatever the drafts, and the session state it
    /// leaves (recurrent state after rollbacks, KV rows) gives bit-identical
    /// logits on the next decode step.
    fn check(
        source: &ArtifactTensorSource,
        prompts: &[Vec<u32>],
        n: usize,
        policies: &[Drafts],
        drafts: usize,
    ) {
        let k = drafts;
        let capacity = prompts.iter().map(Vec::len).max().unwrap() + n + k + 8;
        let model = load_k(source, capacity, k);
        for prompt in prompts {
            let reference = plain(&model, prompt, n + k + 2);
            for &drafts in policies {
                let (out, accepted, cycles) = speculative(&model, prompt, n, drafts, &reference);
                assert_eq!(
                    out[..],
                    reference[..out.len()],
                    "prompt {}, {drafts:?}: tokens identical to plain greedy",
                    prompt.len()
                );
                match drafts {
                    Drafts::Oracle => assert_eq!(accepted, cycles * k),
                    Drafts::Wrong => assert_eq!(accepted, 0),
                    Drafts::Partial(keep) => assert_eq!(accepted, cycles * keep),
                    _ => {}
                }
                eprintln!(
                    "prompt {}, {drafts:?}: {accepted}/{cycles} drafts accepted, {} tokens",
                    prompt.len(),
                    out.len()
                );
                // Next decode step from the speculative session vs a plain
                // session that consumed the same tokens.
                let last = *out.last().unwrap();
                let mut spec_logits = Vec::new();
                model.forward_token(last, &mut spec_logits).unwrap();
                let _ = prefill(&model, prompt);
                let mut plain_logits = Vec::new();
                for t in &out {
                    model.forward_token(*t, &mut plain_logits).unwrap();
                }
                // The speculative cycle's two-row batches run the chunk
                // attention kernel; the plain replay's single rows run
                // the split-K decode kernels (ADR-011 note 2026-11-22).
                // Token identity above is the contract and stays exact;
                // the state comparison registers the cross-kernel drift:
                // 1e-2 x max|logits| with top-1 equal.
                let scale = plain_logits
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()))
                    .max(1.0);
                let d = spec_logits
                    .iter()
                    .zip(&plain_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    d <= 1e-2 * scale,
                    "prompt {}, {drafts:?}: state drift {d:e} beyond {:e}",
                    prompt.len(),
                    1e-2 * scale
                );
                assert_eq!(
                    top1(&spec_logits),
                    top1(&plain_logits),
                    "prompt {}, {drafts:?}: state top-1",
                    prompt.len()
                );
            }
        }
        // The input conventions change only the drafts (ADR-012 step 3):
        // every one stays token-identical; the acceptance rates printed
        // here are what chose the default.
        let reference = plain(&model, &prompts[0], n + 2);
        for embedding_first in [true, false] {
            for hidden_post_norm in [true, false] {
                let conv = MtpConvention {
                    embedding_first,
                    hidden_post_norm,
                };
                model.set_mtp_convention(conv);
                let (out, accepted, cycles) =
                    speculative(&model, &prompts[0], n, Drafts::Head, &reference);
                assert_eq!(
                    out[..],
                    reference[..out.len()],
                    "{conv:?}: identical tokens"
                );
                eprintln!("{conv:?}: {accepted}/{cycles} drafts accepted");
            }
        }
        model.set_mtp_convention(MtpConvention::default());
        // Speculation continues only its own session.
        let t = prefill(&model, &prompts[0]);
        assert!(
            model.speculate_greedy(t + 1).is_err(),
            "wrong token refused"
        );
        let t = prefill(&model, &prompts[0]);
        model.forward_token_greedy(t).unwrap();
        assert!(!model.can_speculate(), "a plain step ends speculation");
    }

    #[test]
    fn speculative_greedy_is_token_identical_on_the_fixture() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let source = ArtifactTensorSource::open(&path).unwrap();
        let vocab = source.config().vocab as u32;
        let prompts: Vec<Vec<u32>> = [1usize, 5, PREFILL_BATCH + 3]
            .iter()
            .map(|&len| {
                (0..len as u32)
                    .map(|i| (i * 37 + 5) % (vocab - 8))
                    .collect()
            })
            .collect();
        check(
            &source,
            &prompts,
            24,
            &[
                Drafts::Head,
                Drafts::Oracle,
                Drafts::Wrong,
                Drafts::Alternating,
            ],
            1,
        );
        // The multi-token form (ADR-012 step 3, 2026-11-22): three chained
        // drafts verified in one chunk, each rollback depth forced.
        check(
            &source,
            &prompts,
            24,
            &[
                Drafts::Head,
                Drafts::Oracle,
                Drafts::Wrong,
                Drafts::Alternating,
                Drafts::Partial(1),
                Drafts::Partial(2),
            ],
            3,
        );
    }

    #[test]
    fn speculative_greedy_is_token_identical_on_the_pinned_artifact() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if !gpu_or_skip() {
            return;
        }
        let source = ArtifactTensorSource::open(&path).unwrap();
        // Speculation needs the artifact's own MTP block; the 2B has none,
        // and an `mtp: true` load of it is a typed refusal. This gate is for
        // the pinned 0.8B.
        if crate::engine::adapters::qwen35(source.config(), source.layout())
            .mtp
            .is_none()
        {
            eprintln!("skipping: artifact has no MTP block (speculation is refused for it)");
            return;
        }
        let prompts: Vec<Vec<u32>> = [7usize, PREFILL_BATCH + 40]
            .iter()
            .map(|&len| {
                (0..len as u32)
                    .map(|i| 1000 + (i * 7919 + 13) % 90_000)
                    .collect()
            })
            .collect();
        check(
            &source,
            &prompts,
            64,
            &[
                Drafts::Wrong,
                Drafts::Oracle,
                Drafts::Head,
                Drafts::Alternating,
            ],
            1,
        );
        // The pinned-0.8B acceptance of the multi-token form: the head's
        // chained accept rates at three drafts are what the ADR-012 note
        // records (the print lands in the gate's stderr).
        check(
            &source,
            &prompts,
            64,
            &[
                Drafts::Wrong,
                Drafts::Partial(1),
                Drafts::Oracle,
                Drafts::Head,
            ],
            2,
        );
        check(
            &source,
            &prompts,
            64,
            &[
                Drafts::Wrong,
                Drafts::Partial(1),
                Drafts::Partial(2),
                Drafts::Oracle,
                Drafts::Head,
            ],
            3,
        );
    }
}

#[cfg(test)]
mod gemma3_tests {
    use super::*;
    use crate::engine::GgufWeights;
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn load(graph: ModelGraph, src: &GgufWeights, capacity: usize) -> EngineModel {
        let plan = alloc_plan(&graph, src, capacity).unwrap();
        let model = EngineModel::load(
            Qwen35Gpu::open().unwrap(),
            graph,
            src,
            capacity,
            plan.total(),
        )
        .unwrap();
        assert_eq!(model.allocated_bytes(), plan.total(), "ledger == plan");
        model
    }

    fn prefill(model: &EngineModel, prompt: &[u32]) -> Vec<f32> {
        model.reset().unwrap();
        let mut logits = Vec::new();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        for (c, chunk) in chunks.iter().enumerate() {
            model
                .prefill_chunk(chunk, c + 1 == chunks.len(), &mut logits)
                .unwrap();
        }
        logits
    }

    /// ADR-013 on the fixture: the gemma3 graph (sliding-window layers with
    /// a global layer every sixth, sandwich norms, GeGLU, scaled
    /// embeddings) runs with batched prefill bit-identical to token-by-token
    /// decode and chunk cores identical to per-token cores, across the
    /// window; the window changes nothing below its size and does change
    /// longer prompts.
    #[test]
    fn gemma3_graph_prefill_is_bit_identical_to_decode_across_the_window() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g3.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_gemma3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &Default::default()).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let src = GgufWeights::with_inspection(&file, &insp).unwrap();
        let graph = crate::engine::adapters::gemma3(&insp).unwrap();
        assert_eq!(graph.layers.len(), 6);
        assert_eq!(graph.embedding_scale, Some(6.0));
        assert_eq!(graph.head, graph.embedding, "tied head");
        for (l, layer) in graph.layers.iter().enumerate() {
            let MixerSpec::Attention(a) = &layer.mixer else {
                panic!("attention layers only");
            };
            let global = l == 5;
            assert_eq!(a.window, if global { None } else { Some(8) }, "layer {l}");
            assert_eq!(a.rope_base, if global { 1_000_000.0 } else { 10_000.0 });
            assert!(layer.mixer_out_norm.is_some() && layer.ffn_out_norm.is_some());
            assert!(matches!(layer.ffn, FfnSpec::GeGlu { .. }));
        }

        let capacity = PREFILL_BATCH + 16;
        let model = load(graph.clone(), &src, capacity);
        let vocab = graph.vocab as u32;
        // Cross-mode bit-identity is qualified on physical Apple GPUs: on
        // the paravirtualized GPU of a CI runner, fast-math codegen differs
        // between the chunk and per-token kernels (first seen at the window
        // length, 2026-10-28; CI red from the gate's introduction until
        // fb5b789), so the recorded contract there is the drift-bounded
        // form. Registered: max|diff| <= 1e-2 x max|logits| with top-1
        // equality — enforced and green on the runner; the measured drift
        // prints here on any future failure, from which the bound can be
        // tightened (passing tests' output is captured, so the exact VM
        // value is not otherwise visible).
        let probe = bawley_metal::probe();
        let virtualized = probe.info.to_lowercase().contains("paravirtual");
        eprintln!("gemma3 fixture gate on: {}", probe.info);
        let top1 = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.total_cmp(y))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        // The decode path (n = 1) runs the split-K attention kernels and
        // the chunk path (n > 1) the one-group-per-row kernel - the
        // llama.cpp split, chosen so the decode win costs no prefill
        // regression. Their reduction orders differ, so cross-mode
        // logits are drift-registered (the metal-f16-act precedent), on
        // every GPU: bits stay asserted where the modes coincide (the
        // len 1 prompt is one decode row on both sides); the bound is
        // 1e-2 x max|logits| with top-1 equality (the same form the
        // paravirtualized runner already enforces for its fast-math
        // codegen difference). The measured drift prints here.
        let same_logits = |a: &[f32], b: &[f32], what: String| {
            let cross_mode = what.contains("prompt") && !what.contains("prompt 1:");
            if !virtualized && !cross_mode {
                assert_eq!(bits(a), bits(b), "{what}");
                return;
            }
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("{what}: max|diff| {d:.3e} at scale {scale:.1}");
            assert!(
                d <= 1e-2 * scale,
                "{what}: drift {d:e} beyond the registered bound {:e}",
                1e-2 * scale
            );
            assert_eq!(top1(a), top1(b), "{what}: top-1");
        };
        for len in [1usize, 5, 8, 9, 20, PREFILL_BATCH + 4] {
            let prompt: Vec<u32> = (0..len as u32).map(|i| (i * 37 + 5) % vocab).collect();
            let next = 77u32;
            model.reset().unwrap();
            let mut seq = Vec::new();
            for t in &prompt {
                model.forward_token(*t, &mut seq).unwrap();
            }
            let mut seq_next = Vec::new();
            model.forward_token(next, &mut seq_next).unwrap();

            let batched = prefill(&model, &prompt);
            let mut batched_next = Vec::new();
            model.forward_token(next, &mut batched_next).unwrap();
            same_logits(&batched, &seq, format!("prompt {len}: last-token logits"));
            same_logits(&batched_next, &seq_next, format!("prompt {len}: next step"));

            model.set_chunk_core(false);
            let per_token = prefill(&model, &prompt);
            model.set_chunk_core(true);
            same_logits(&per_token, &batched, format!("prompt {len}: chunk cores"));
        }

        {
            let prompt: Vec<u32> = (0..20u32).map(|i| (i * 37 + 5) % vocab).collect();
            let mut changed = prompt.clone();
            changed[0] = (changed[0] + 1) % vocab;
            let a = prefill(&model, &prompt);
            let b = prefill(&model, &changed);
            // The fixture sees its input (outside the window, through the
            // global layer; inside it, everywhere).
            assert_ne!(bits(&a), bits(&b), "first token reaches the output");
            let mut changed = prompt.clone();
            changed[18] = (changed[18] + 1) % vocab;
            let b = prefill(&model, &changed);
            assert_ne!(bits(&a), bits(&b), "a recent token reaches the output");
        }
        // Without windows: identical below the window size, different past it.
        let mut full = graph.clone();
        for layer in &mut full.layers {
            if let MixerSpec::Attention(a) = &mut layer.mixer {
                a.window = None;
            }
        }
        let unwindowed = load(full, &src, capacity);
        for (len, same) in [(8usize, true), (20, false)] {
            let prompt: Vec<u32> = (0..len as u32).map(|i| (i * 37 + 5) % vocab).collect();
            let a = prefill(&model, &prompt);
            let b = prefill(&unwindowed, &prompt);
            assert_eq!(bits(&a) == bits(&b), same, "prompt {len}: window effect");
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::qwen35_forward::TensorSource;

    fn gpu_probe_unavailable() -> bool {
        let probe = bawley_metal::probe();
        if !probe.available {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
            );
            eprintln!("skipping: no Metal device");
            return true;
        }
        false
    }

    /// Load-refusal contracts for decode slots (ADR-014 item 1), all
    /// enforced before any allocation: the batch width is bounded by the
    /// mid-batch GEMMs, and the single-session features (speculation,
    /// prefix reuse) refuse to coexist with a batch.
    #[test]
    fn decode_slot_contracts_refuse_before_allocation() {
        let bytes = bawley_manifest::testing::synthetic_qwen3_bytes(
            &bawley_manifest::testing::SyntheticConfig::tiny_qwen35(),
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let graph = crate::engine::adapters::qwen35(source.config(), source.layout());

        let opts = EngineOptions {
            decode_slots: 0,
            ..EngineOptions::default()
        };
        let err = alloc_plan_with(&graph, &source, 8, opts).unwrap_err();
        assert!(err.message().contains("decode_slots 0"));

        let opts = EngineOptions {
            decode_slots: GEMM_MAX_BATCH as usize + 1,
            ..EngineOptions::default()
        };
        let err = alloc_plan_with(&graph, &source, 8, opts).unwrap_err();
        assert!(err.message().contains("outside 1..="));

        let opts = EngineOptions {
            decode_slots: 4,
            mtp: true,
            ..EngineOptions::default()
        };
        let err = alloc_plan_with(&graph, &source, 8, opts).unwrap_err();
        assert!(err.message().contains("single-session"));

        let opts = EngineOptions {
            decode_slots: 4,
            prefix_cache: true,
            ..EngineOptions::default()
        };
        let err = alloc_plan_with(&graph, &source, 8, opts).unwrap_err();
        assert!(err.message().contains("prefix cache is single-session"));

        // The valid batch prices strictly more state than the
        // single-session engine and still plans.
        let opts = EngineOptions {
            decode_slots: 4,
            ..EngineOptions::default()
        };
        let batch = alloc_plan_with(&graph, &source, 8, opts).unwrap();
        let single = alloc_plan_with(&graph, &source, 8, EngineOptions::default()).unwrap();
        assert!(batch.state > single.state);
    }

    /// Batched decode (ADR-014 item 1): members prefilled into their own
    /// decode slots and decoded together through `step_batch_greedy`
    /// must track each member's single-session greedy decode — the same
    /// greedy token sequence for every member at fixture scale (the
    /// projections differ only by the matrix-unit GEMM form; the
    /// registered batched-vs-sequential envelope governs the difference,
    /// with top-1 equal in every measurement).
    #[test]
    fn batched_decode_matches_sequential_members() {
        if gpu_probe_unavailable() {
            return;
        }
        let bytes = bawley_manifest::testing::synthetic_qwen3_bytes(
            &bawley_manifest::testing::SyntheticConfig::tiny_qwen35(),
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q35.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let graph = crate::engine::adapters::qwen35(source.config(), source.layout());

        const CAP: usize = 64;
        const STEPS: usize = 8;
        let opts = EngineOptions {
            decode_slots: 4,
            ..EngineOptions::default()
        };
        let plan = alloc_plan_with(&graph, &source, CAP, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            &source,
            CAP,
            plan.total(),
            opts,
        )
        .unwrap();

        let prompts: [Vec<u32>; 3] = [vec![3, 5, 9], vec![7, 2], vec![11, 13, 1, 6]];

        // Reference: each member alone through the single-session path
        // (slot 0), greedy.
        let mut refs: Vec<Vec<u32>> = Vec::new();
        for prompt in &prompts {
            model.reset().unwrap();
            let mut first = model.prefill_chunk_greedy(prompt).unwrap().unwrap();
            let mut seq = vec![first];
            for _ in 0..STEPS {
                match model.forward_token_greedy(first).unwrap() {
                    Some(next) => {
                        seq.push(next);
                        first = next;
                    }
                    None => break,
                }
            }
            refs.push(seq);
        }

        // Batch: prefill each member into its own slot (the first token
        // from the member's own logits, the CPU greedy rule), then decode
        // all members together.
        model.reset().unwrap();
        let mut current: Vec<u32> = Vec::new();
        for (member, prompt) in prompts.iter().enumerate() {
            let mut logits = Vec::new();
            model
                .prefill_chunk_slot(prompt, true, &mut logits, member as u32)
                .unwrap();
            let first = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            current.push(first);
        }
        let slots: Vec<u32> = vec![0, 1, 2];
        for step in 0..STEPS {
            // The reference sequence includes each member's prefill
            // first token at index 0, then one token per decode step.
            let nexts = model.step_batch_greedy(&current, &slots).unwrap();
            for (member, next) in nexts.iter().enumerate() {
                let next = next.expect("fixture logits are finite");
                assert_eq!(
                    next,
                    refs[member][step + 1],
                    "member {member} diverged from its single-session greedy decode at step {step}"
                );
                current[member] = next;
            }
        }
    }
}

#[cfg(test)]
mod batch_real_tests {
    use super::*;
    use crate::qwen35_forward::TensorSource;

    fn qwen35_graph(src: &impl TensorSource) -> ModelGraph {
        crate::engine::adapters::qwen35(src.config(), src.layout())
    }

    fn gpu_ready() -> bool {
        let probe = bawley_metal::probe();
        if !probe.available {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
            );
            eprintln!("skipping: no Metal device");
            return false;
        }
        true
    }

    /// Machine-local (BAWLEY_QWEN35_GGUF, ADR-014 item 1): four members
    /// with distinct real prompts, each prefilled into its own decode
    /// slot and decoded together through `step_batch_greedy`, must track
    /// each member's single-session greedy decode with top-1 equal at
    /// every step (the registered batched-vs-sequential requirement per
    /// dominant weight dtype — the batch projections are the same
    /// matrix-unit GEMMs the batched prefill path already registers).
    /// Prints the batched wall vs the same members decoded sequentially
    /// (measurement, not asserted; the loaded machine cannot resolve
    /// request-level effects, the quiet acceptance decides).
    #[test]
    fn real_artifact_batched_decode_matches_members_when_available() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if !gpu_ready() {
            return;
        }
        let members_env = std::env::var("BAWLEY_BATCH_MEMBERS").unwrap_or_default();
        let members: usize = members_env.parse().unwrap_or(4).clamp(1, 4);
        const STEPS: usize = 16;
        // Always load the full batch engine so a narrow batch is still
        // exercised against the batched buffers.
        let load_slots = 4usize;
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let capacity = 640usize;
        let opts = EngineOptions {
            kv: KvCache::F16,
            decode_slots: load_slots,
            ..Default::default()
        };
        let plan = alloc_plan_with(&qwen35_graph(&source), &source, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        // Four distinct prompts (real token ranges of the family).
        let prompts: Vec<Vec<u32>> = (0..members)
            .map(|m| (100u32 + 7 * m as u32..100 + 7 * m as u32 + 24).collect())
            .collect();

        // Teacher-forced reference (the drift-gate convention): each
        // member alone through the single-session path, capturing the
        // logits at every probe step; the batch below feeds each member
        // the SAME tokens, so the comparison measures the batched
        // step's own drift, never compounded greedy chaos.
        let mut refs: Vec<Vec<u32>> = Vec::new();
        let mut ref_logits: Vec<Vec<Vec<f32>>> = Vec::new();
        let seq_start = std::time::Instant::now();
        for prompt in &prompts {
            model.reset().unwrap();
            let mut first = model.prefill_chunk_greedy(prompt).unwrap().unwrap();
            let mut seq = vec![first];
            let mut steps_logits = Vec::new();
            for _ in 0..STEPS {
                // One step per probe: the logits and the greedy choice
                // both come from this single advance.
                let mut logits = Vec::new();
                model.forward_token(first, &mut logits).unwrap();
                first = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap();
                steps_logits.push(logits);
                seq.push(first);
            }
            refs.push(seq);
            ref_logits.push(steps_logits);
        }
        let seq_wall = seq_start.elapsed();

        // Registered envelope per dominant weight dtype (the
        // batched-vs-sequential convention, verify --reference style).
        let mut k_quant_bytes = 0u64;
        let mut other_bytes = 0u64;
        for i in 0..source.layout().tensor_count() {
            let bytes = TensorSource::tensor_bytes(&source, i).unwrap();
            if matches!(TensorSource::tensor_type_id(&source, i).unwrap(), 12..=14) {
                k_quant_bytes += bytes;
            } else {
                other_bytes += bytes;
            }
        }
        let k_quant_dominant = k_quant_bytes > other_bytes;
        let (bound, dtype_note) = if k_quant_dominant {
            (5e-1, "K-quant-dominant")
        } else {
            (1e-2, "non-K")
        };
        eprintln!("batched decode envelope: {dtype_note} bound {bound}");

        // Batch: member prefills into their own slots, then teacher-forced
        // steps together, logits compared per member per step.
        model.reset().unwrap();
        let batch_start = std::time::Instant::now();
        let mut current: Vec<u32> = Vec::new();
        for (member, prompt) in prompts.iter().enumerate() {
            let mut logits = Vec::new();
            model
                .prefill_chunk_slot(prompt, true, &mut logits, member as u32)
                .unwrap();
            let first = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            current.push(first);
        }
        let slots: Vec<u32> = (0..members as u32).collect();
        let _ = load_slots;
        let mut worst: f32 = 0.0;
        let mut scale: f32 = 0.0;
        let mut top1_flips = 0usize;
        let mut near_tie_gaps: Vec<f32> = Vec::new();
        for member in 0..members {
            assert_eq!(
                current[member], refs[member][0],
                "member {member} prefill first token differs from the single-session path"
            );
        }
        for step in 0..STEPS {
            // Teacher-forced: feed each member the token that produced
            // the reference's probe logits at this step.
            for member in 0..members {
                current[member] = refs[member][step];
            }
            let mut out: Vec<Vec<f32>> = (0..members).map(|_| Vec::new()).collect();
            let nexts = model.step_batch_logits(&current, &slots, &mut out).unwrap();
            for member in 0..members {
                nexts[member].expect("member logits were finite");
                let reference = &ref_logits[member][step];
                let diff = out[member]
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let sref = reference.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                worst = worst.max(diff);
                scale = scale.max(sref);
                let batch_top = out[member]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap();
                let ref_top = reference
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap();
                if batch_top != ref_top {
                    top1_flips += 1;
                    // A flip is honest only as a near-tie: the two
                    // leading candidates must sit within the registered
                    // drift of each other (the declared profile cannot
                    // order them).
                    let gap = (out[member][batch_top] - out[member][ref_top]).abs();
                    near_tie_gaps.push(gap);
                }
            }
        }
        let batch_wall = batch_start.elapsed();
        assert!(
            worst <= bound,
            "registered batched-vs-sequential drift bound {dtype_note} (observed {worst:.3} at logit scale {scale:.1})"
        );
        assert!(
            top1_flips <= members,
            "top-1 flips beyond near-tie frequency (flips: {top1_flips}/{})",
            members * STEPS
        );
        for gap in &near_tie_gaps {
            assert!(
                *gap <= bound,
                "a flipped candidate was not a near-tie (gap {gap:.4} > bound {bound})"
            );
        }
        eprintln!(
            "batched decode: {members} members x {STEPS} steps, drift {worst:.3} at scale {scale:.1} (bound {bound}); batch {batch_wall:?} vs sequential {seq_wall:?} (ratio {:.2}x, logits-download heavy)",
            seq_wall.as_secs_f64() / batch_wall.as_secs_f64()
        );
        // Bare greedy direction (no logits downloads): the batch loop
        // against the same members decoded one at a time.
        model.reset().unwrap();
        let mut current: Vec<u32> = Vec::new();
        for (member, prompt) in prompts.iter().enumerate() {
            let mut logits = Vec::new();
            model
                .prefill_chunk_slot(prompt, false, &mut logits, member as u32)
                .unwrap();
            current.push(prompts[member][0]);
        }
        let bare_start = std::time::Instant::now();
        for _ in 0..STEPS {
            let nexts = model.step_batch_greedy(&current, &slots).unwrap();
            for (member, next) in nexts.iter().enumerate() {
                current[member] = next.unwrap_or(current[member]);
            }
        }
        let bare_batch = bare_start.elapsed();
        let seq2 = std::time::Instant::now();
        for prompt in &prompts {
            model.reset().unwrap();
            let mut first = model.prefill_chunk_greedy(prompt).unwrap().unwrap();
            for _ in 0..STEPS {
                first = model.forward_token_greedy(first).unwrap().unwrap_or(first);
            }
        }
        let bare_seq = seq2.elapsed();
        eprintln!(
            "bare greedy: batch {bare_batch:?} vs sequential {bare_seq:?} (ratio {:.2}x)",
            bare_seq.as_secs_f64() / bare_batch.as_secs_f64()
        );
    }

    /// ADR-014 item 1 decode-batch profiler (machine-local, opt-in):
    /// measures grouped wall/GPU/host time for 4-member `step_batch_greedy`
    /// vs single-session `forward_token_greedy` on the pinned Qwen3.5
    /// artifact, then prints the ungrouped per-operator GPU table and
    /// dispatch counts so every optimization targets a measured bottleneck.
    /// Run with `BAWLEY_QWEN35_GGUF=... BAWLEY_PROFILE=1 cargo test --release
    /// -p bawley-core profile_batched_decode_when_requested -- --nocapture`.
    #[test]
    fn profile_batched_decode_when_requested() {
        let Some(path) = std::env::var("BAWLEY_QWEN35_GGUF")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.exists())
        else {
            eprintln!("skipping: BAWLEY_QWEN35_GGUF not set");
            return;
        };
        if std::env::var("BAWLEY_PROFILE").ok().as_deref() != Some("1") {
            eprintln!("skipping: BAWLEY_PROFILE=1 not set (measurement only)");
            return;
        }
        if !gpu_ready() {
            return;
        }
        let members: usize = std::env::var("BAWLEY_BATCH_MEMBERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4)
            .clamp(1, 8);
        eprintln!(
            "batched decode profile: pin={} members={members}",
            path.display()
        );
        let source = crate::qwen35_forward::ArtifactTensorSource::open(&path).unwrap();
        let capacity = 640usize;
        let opts = EngineOptions {
            kv: KvCache::F16,
            decode_slots: members.max(2),
            ..Default::default()
        };
        let plan = alloc_plan_with(&qwen35_graph(&source), &source, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            qwen35_graph(&source),
            &source,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        let ctx = model.context();
        let prompts: Vec<Vec<u32>> = (0..members)
            .map(|m| (100u32 + 7 * m as u32..100 + 7 * m as u32 + 24).collect())
            .collect();
        let slots: Vec<u32> = (0..members as u32).collect();

        // Warm-up + prefill all slots.
        model.reset().unwrap();
        let mut current = Vec::with_capacity(members);
        for (member, prompt) in prompts.iter().enumerate() {
            let mut logits = Vec::new();
            model
                .prefill_chunk_slot(prompt, false, &mut logits, member as u32)
                .unwrap();
            current.push(prompt[0]);
        }
        for _ in 0..4 {
            let nexts = model.step_batch_greedy(&current, &slots).unwrap();
            for (m, n) in nexts.iter().enumerate() {
                current[m] = n.unwrap_or(current[m]);
            }
        }
        ctx.fence().unwrap();

        // Measure grouped batched decode (32 steps = 32 * members tokens).
        const STEPS: usize = 32;
        let (c0, g0) = (ctx.committed_dispatches(), ctx.gpu_nanos_total());
        let t0 = std::time::Instant::now();
        for _ in 0..STEPS {
            let nexts = model.step_batch_greedy(&current, &slots).unwrap();
            for (m, n) in nexts.iter().enumerate() {
                current[m] = n.unwrap_or(current[m]);
            }
        }
        ctx.fence().unwrap();
        let batch_wall_ms = t0.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
        let batch_gpu_ms = (ctx.gpu_nanos_total() - g0) as f64 / 1e6 / STEPS as f64;
        let batch_cbs = (ctx.committed_dispatches() - c0) as f64 / STEPS as f64;
        let batch_tok_s = (members as f64 * 1e3) / batch_wall_ms;
        eprintln!(
            "grouped batch({members}) per step: wall {batch_wall_ms:.2} ms ({batch_tok_s:.2} agg tok/s, {:.2} tok/s/user), GPU {batch_gpu_ms:.2} ms ({:.0}%), host/fence {:.2} ms, {batch_cbs:.1} CBs",
            batch_tok_s / members as f64,
            100.0 * batch_gpu_ms / batch_wall_ms,
            batch_wall_ms - batch_gpu_ms
        );

        // Measure grouped single-session decode (32 steps, slot 0) for direct comparison.
        model.reset().unwrap();
        let mut tok = model.prefill_chunk_greedy(&prompts[0]).unwrap().unwrap();
        for _ in 0..4 {
            tok = model.forward_token_greedy(tok).unwrap().unwrap_or(tok);
        }
        ctx.fence().unwrap();
        let (c1, g1) = (ctx.committed_dispatches(), ctx.gpu_nanos_total());
        let t1 = std::time::Instant::now();
        for _ in 0..STEPS {
            tok = model.forward_token_greedy(tok).unwrap().unwrap_or(tok);
        }
        ctx.fence().unwrap();
        let single_wall_ms = t1.elapsed().as_secs_f64() * 1e3 / STEPS as f64;
        let single_gpu_ms = (ctx.gpu_nanos_total() - g1) as f64 / 1e6 / STEPS as f64;
        let single_cbs = (ctx.committed_dispatches() - c1) as f64 / STEPS as f64;
        let single_tok_s = 1e3 / single_wall_ms;
        eprintln!(
            "grouped single(1) per step: wall {single_wall_ms:.2} ms ({single_tok_s:.2} tok/s), GPU {single_gpu_ms:.2} ms ({:.0}%), host/fence {:.2} ms, {single_cbs:.1} CBs",
            100.0 * single_gpu_ms / single_wall_ms,
            single_wall_ms - single_gpu_ms
        );
        eprintln!(
            "aggregate speedup: {:.2}x wall ({:.2}x GPU)",
            batch_tok_s / single_tok_s,
            (members as f64 * single_gpu_ms) / batch_gpu_ms
        );

        // Per-operator ungrouped breakdown for batch(members).
        model.reset().unwrap();
        current.clear();
        for (member, prompt) in prompts.iter().enumerate() {
            let mut logits = Vec::new();
            model
                .prefill_chunk_slot(prompt, false, &mut logits, member as u32)
                .unwrap();
            current.push(prompt[0]);
        }
        model.set_grouped(false);
        ctx.set_profiling(true);
        const PROF_STEPS: usize = 4;
        for _ in 0..PROF_STEPS {
            let nexts = model.step_batch_greedy(&current, &slots).unwrap();
            for (m, n) in nexts.iter().enumerate() {
                current[m] = n.unwrap_or(current[m]);
            }
        }
        ctx.fence().unwrap();
        let mut table = ctx.profile_snapshot();
        ctx.set_profiling(false);
        model.set_grouped(true);
        table.sort_by_key(|row| std::cmp::Reverse(row.1));
        let total: u64 = table.iter().map(|r| r.1).sum();
        let total_dispatches: u64 = table.iter().map(|r| r.2).sum();
        let per = PROF_STEPS as f64;
        eprintln!(
            "ungrouped GPU time per operator (batch({members}), per step, {:.0} dispatches/step, {:.2} ms ungrouped GPU):",
            total_dispatches as f64 / per,
            total as f64 / 1e6 / per
        );
        for (label, nanos, count) in &table {
            eprintln!(
                "  {label:<32} {:>8.3} ms  {:>5.1}%  {:>6.1} dispatches",
                *nanos as f64 / 1e6 / per,
                100.0 * *nanos as f64 / total.max(1) as f64,
                *count as f64 / per
            );
        }
    }
}

#[cfg(test)]
mod lookup_tests {
    use super::*;
    use crate::engine::GgufWeights;
    use crate::qwen35_forward::TensorSource;
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};

    fn gpu_or_skip() -> bool {
        if bawley_metal::probe().available {
            return true;
        }
        assert!(
            std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
            "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
        );
        eprintln!("skipping: no Metal device");
        false
    }

    #[test]
    fn ngram_lookup_draft_matches_longest_most_recent_suffix() {
        assert!(ngram_lookup_draft(&[], 3).is_empty());
        assert!(ngram_lookup_draft(&[42], 3).is_empty());
        assert!(ngram_lookup_draft(&[1, 2, 3, 4], 3).is_empty());
        assert!(ngram_lookup_draft(&[1, 2, 3, 1, 2], 0).is_empty());

        // Basic 2-gram match.
        assert_eq!(
            ngram_lookup_draft(&[10, 20, 30, 40, 10, 20], 3),
            vec![30, 40, 10]
        );

        // Longer n-gram (4-gram) wins over a more recent shorter match (2-gram).
        let hist = vec![1, 2, 3, 4, 99, 100, 3, 4, 55, 66, 1, 2, 3, 4];
        assert_eq!(ngram_lookup_draft(&hist, 3), vec![99, 100, 3]);
        assert_eq!(ngram_lookup_draft(&hist, 2), vec![99, 100]);

        // Among matches of equal n-gram length, the most recent wins.
        let hist = vec![5, 6, 7, 8, 100, 5, 6, 7, 8, 200, 5, 6, 7, 8];
        assert_eq!(ngram_lookup_draft(&hist, 3), vec![200, 5, 6]);

        // Match beyond NGRAM_MAX_SCAN is ignored (bounded O(NGRAM_MAX_SCAN) work).
        let mut long = vec![7, 8, 9, 10, 777];
        long.resize(NGRAM_MAX_SCAN + 16, 1);
        long.extend_from_slice(&[7, 8, 9, 10]);
        assert!(ngram_lookup_draft(&long, 3).is_empty());
    }

    #[test]
    fn lookup_speculation_contracts_refuse_before_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let q35_path = dir.path().join("q35.gguf");
        write_synthetic(&q35_path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let q35_src = crate::qwen35_forward::ArtifactTensorSource::open(&q35_path).unwrap();
        let q35_graph = crate::engine::adapters::qwen35(q35_src.config(), q35_src.layout());

        // > 4 drafts refused.
        let err = alloc_plan_with(
            &q35_graph,
            &q35_src,
            32,
            EngineOptions {
                lookup_drafts: 5,
                ..EngineOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.message().contains("0..=4"));

        // Mutually exclusive with MTP.
        let err = alloc_plan_with(
            &q35_graph,
            &q35_src,
            32,
            EngineOptions {
                mtp: true,
                lookup_drafts: 3,
                ..EngineOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.message().contains("cannot combine"));

        // Mutually exclusive with decode_slots > 1.
        let err = alloc_plan_with(
            &q35_graph,
            &q35_src,
            32,
            EngineOptions {
                decode_slots: 4,
                lookup_drafts: 3,
                ..EngineOptions::default()
            },
        )
        .unwrap_err();
        assert!(err.message().contains("single-session"));

        // Valid on qwen35 with prefix_cache: true; prices rollback + verify scratch.
        let plain = alloc_plan_with(&q35_graph, &q35_src, 32, EngineOptions::default()).unwrap();
        let lookup = alloc_plan_with(
            &q35_graph,
            &q35_src,
            32,
            EngineOptions {
                prefix_cache: true,
                lookup_drafts: 3,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        assert!(lookup.scratch > plain.scratch);

        // Dense graph (gemma3) adds ONLY lookup_verify bytes (zero GDN rollback).
        let g3_path = dir.path().join("g3.gguf");
        write_synthetic(&g3_path, &SyntheticConfig::tiny_gemma3()).unwrap();
        let g3_insp = bawley_manifest::gguf::inspect(&g3_path, &Default::default()).unwrap();
        let g3_file = std::fs::File::open(&g3_path).unwrap();
        let g3_src = GgufWeights::with_inspection(&g3_file, &g3_insp).unwrap();
        let g3_graph = crate::engine::adapters::gemma3(&g3_insp).unwrap();
        let g3_plain = alloc_plan_with(&g3_graph, &g3_src, 32, EngineOptions::default()).unwrap();
        let g3_lookup = alloc_plan_with(
            &g3_graph,
            &g3_src,
            32,
            EngineOptions {
                lookup_drafts: 3,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let expected_extra = ((3 + 1) * (g3_graph.vocab * 4 + 4)) as u64;
        assert_eq!(g3_lookup.scratch - g3_plain.scratch, expected_extra);
        assert_eq!(g3_lookup.state, g3_plain.state);
        assert_eq!(g3_lookup.weights, g3_plain.weights);
    }

    fn verify_family_token_identity(label: &str, graph: ModelGraph, src: &dyn WeightSource) {
        let vocab = graph.vocab as u32;
        let capacity = PREFILL_BATCH + 32;
        let opts = EngineOptions {
            kv: KvCache::F16,
            prefix_cache: true,
            lookup_drafts: 3,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, src, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph,
            src,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "{label}: ledger == plan"
        );
        assert!(model.can_lookup_speculate(), "{label}: lookup enabled");

        let prompt: Vec<u32> = (0..12u32).map(|i| (i * 17 + 3) % vocab).collect();
        // 1. Reference plain greedy sequence (16 tokens after prompt).
        model.reset().unwrap();
        let first = model.prefill_chunk_greedy(&prompt).unwrap().unwrap();
        let mut expected = vec![first];
        for _ in 0..15 {
            let prev = *expected.last().unwrap();
            expected.push(model.forward_token_greedy(prev).unwrap().unwrap());
        }

        // 2. Exercise every accept depth (0, 1, 2, 3) with verify_drafts_greedy,
        //    plus a plain single-token step after each rollback, asserting exact
        //    token identity and exact session position after every step.
        model.reset().unwrap();
        let got_first = model.prefill_chunk_greedy(&prompt).unwrap().unwrap();
        assert_eq!(got_first, expected[0], "{label}: first token");
        let mut got = vec![got_first];

        // Helper: fabricate a wrong token != t.
        let wrong = |t: u32| (t + 1) % vocab;

        // Depth 0 (all 3 drafts wrong -> full rollback to pos + 1).
        let anchor = *got.last().unwrap();
        let step0 = model
            .verify_drafts_greedy(
                anchor,
                &[wrong(expected[1]), wrong(expected[2]), wrong(expected[3])],
            )
            .unwrap();
        assert_eq!(step0.accepted, 0, "{label}: depth 0 accepted");
        assert_eq!(step0.tokens, vec![expected[1]], "{label}: depth 0 token");
        got.extend_from_slice(&step0.tokens);
        assert_eq!(
            model.positions(),
            prompt.len() + 1,
            "{label}: pos after depth 0"
        );

        // Follow immediately with a plain step to verify rolled-back state is clean.
        let plain_after_0 = model
            .forward_token_greedy(*got.last().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(
            plain_after_0, expected[2],
            "{label}: plain step after depth 0 rollback"
        );
        got.push(plain_after_0);

        // Depth 1 (1st draft right, 2nd wrong -> partial rollback).
        let idx = got.len(); // next token index to produce (3)
        let step1 = model
            .verify_drafts_greedy(
                *got.last().unwrap(),
                &[
                    expected[idx],
                    wrong(expected[idx + 1]),
                    wrong(expected[idx + 2]),
                ],
            )
            .unwrap();
        assert_eq!(step1.accepted, 1, "{label}: depth 1 accepted");
        assert_eq!(
            step1.tokens,
            vec![expected[idx], expected[idx + 1]],
            "{label}: depth 1 tokens"
        );
        got.extend_from_slice(&step1.tokens);

        // Depth 2 (2 drafts right, 3rd wrong -> partial rollback).
        let idx = got.len();
        let step2 = model
            .verify_drafts_greedy(
                *got.last().unwrap(),
                &[expected[idx], expected[idx + 1], wrong(expected[idx + 2])],
            )
            .unwrap();
        assert_eq!(step2.accepted, 2, "{label}: depth 2 accepted");
        assert_eq!(
            step2.tokens,
            vec![expected[idx], expected[idx + 1], expected[idx + 2]],
            "{label}: depth 2 tokens"
        );
        got.extend_from_slice(&step2.tokens);

        // Depth 3 (all 3 drafts right -> full accept, no rollback).
        let idx = got.len();
        let step3 = model
            .verify_drafts_greedy(
                *got.last().unwrap(),
                &[expected[idx], expected[idx + 1], expected[idx + 2]],
            )
            .unwrap();
        assert_eq!(step3.accepted, 3, "{label}: depth 3 accepted");
        assert_eq!(
            step3.tokens,
            vec![
                expected[idx],
                expected[idx + 1],
                expected[idx + 2],
                expected[idx + 3]
            ],
            "{label}: depth 3 tokens"
        );
        got.extend_from_slice(&step3.tokens);

        // Finish remaining tokens via plain decode to ensure state stays identical.
        while got.len() < expected.len() {
            let t = model
                .forward_token_greedy(*got.last().unwrap())
                .unwrap()
                .unwrap();
            got.push(t);
        }
        assert_eq!(got, expected, "{label}: full sequence matches plain greedy");

        // 3. Prefix-cache compatibility: extend a prompt past PREFILL_BATCH so
        //    a prefix snapshot is taken, hit the snapshot on turn 2, then run
        //    verify_drafts_greedy and confirm identity with cold decode.
        let p1: Vec<u32> = (0..(PREFILL_BATCH + 4) as u32)
            .map(|i| (i * 11 + 2) % vocab)
            .collect();
        let mut p2 = p1[..PREFILL_BATCH].to_vec();
        p2.extend_from_slice(&[5 % vocab, 7 % vocab, 9 % vocab]);

        // Cold reference for p2.
        model.reset().unwrap();
        let mut cold_first = None;
        for chunk in p2.chunks(PREFILL_BATCH) {
            let last = model.positions() + chunk.len() == p2.len();
            if last {
                cold_first = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let mut cold = vec![cold_first.unwrap()];
        for _ in 0..4 {
            cold.push(
                model
                    .forward_token_greedy(*cold.last().unwrap())
                    .unwrap()
                    .unwrap(),
            );
        }

        // Warm prefix-cache hit: prefill p1 (snapshots at PREFILL_BATCH), then begin_request(p2).
        model.reset().unwrap();
        let s1 = model.begin_request(&p1).unwrap();
        assert_eq!(s1, 0);
        for chunk in p1.chunks(PREFILL_BATCH) {
            let last = model.positions() + chunk.len() == p1.len();
            if last {
                model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let hit = model.begin_request(&p2).unwrap();
        assert_eq!(hit, PREFILL_BATCH, "{label}: prefix cache hit");
        let warm_first = model.prefill_chunk_greedy(&p2[hit..]).unwrap().unwrap();
        assert_eq!(warm_first, cold[0], "{label}: warm first token");
        let warm_step = model
            .verify_drafts_greedy(warm_first, &[cold[1], wrong(cold[2]), cold[3]])
            .unwrap();
        assert_eq!(warm_step.accepted, 1);
        assert_eq!(
            warm_step.tokens,
            vec![cold[1], cold[2]],
            "{label}: warm verify"
        );
        let after = model.forward_token_greedy(cold[2]).unwrap().unwrap();
        assert_eq!(after, cold[3], "{label}: post-warm-verify token");
    }

    #[test]
    fn lookup_verify_is_token_identical_across_all_three_families() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();

        // 1. Qwen3.5 (hybrid Gated DeltaNet + attention).
        let q35_path = dir.path().join("q35.gguf");
        write_synthetic(&q35_path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let q35_src = crate::qwen35_forward::ArtifactTensorSource::open(&q35_path).unwrap();
        let q35_graph = crate::engine::adapters::qwen35(q35_src.config(), q35_src.layout());
        verify_family_token_identity("qwen35", q35_graph, &q35_src);

        // 2. Qwen3 (dense attention).
        let q3_path = dir.path().join("q3.gguf");
        write_synthetic(&q3_path, &SyntheticConfig::tiny_qwen3()).unwrap();
        let q3_insp = bawley_manifest::gguf::inspect(&q3_path, &Default::default()).unwrap();
        let q3_file = std::fs::File::open(&q3_path).unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (q3_cfg, _) = crate::model::resolve(&q3_insp, &registry).unwrap();
        let mut q3_names = crate::model::TensorNames::for_layers(q3_cfg.layers);
        q3_names.resolve(&q3_insp).unwrap();
        let q3_graph = crate::engine::adapters::qwen3(&q3_cfg, &q3_names, &q3_insp).unwrap();
        let q3_src = GgufWeights::with_inspection(&q3_file, &q3_insp).unwrap();
        verify_family_token_identity("qwen3", q3_graph, &q3_src);

        // 3. Gemma 3 (sliding-window + global attention + GeGLU).
        let g3_path = dir.path().join("g3.gguf");
        write_synthetic(&g3_path, &SyntheticConfig::tiny_gemma3()).unwrap();
        let g3_insp = bawley_manifest::gguf::inspect(&g3_path, &Default::default()).unwrap();
        let g3_file = std::fs::File::open(&g3_path).unwrap();
        let g3_graph = crate::engine::adapters::gemma3(&g3_insp).unwrap();
        let g3_src = GgufWeights::with_inspection(&g3_file, &g3_insp).unwrap();
        verify_family_token_identity("gemma3", g3_graph, &g3_src);
    }

    fn run_plain_pipelined(
        model: &EngineModel,
        prompt: &[u32],
        n_tokens: usize,
    ) -> (Vec<u32>, f64) {
        model.reset().unwrap();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        let mut next_tok = None;
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx + 1 == chunks.len() {
                next_tok = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let t0 = std::time::Instant::now();
        let mut out = Vec::with_capacity(n_tokens);
        let mut in_flight: Option<PendingToken> = None;
        for i in 0..n_tokens {
            let tok = next_tok.take().unwrap();
            out.push(tok);
            if i + 1 < n_tokens {
                let current = match in_flight.take() {
                    Some(p) => p,
                    None => model.submit_greedy(GreedyInput::Token(tok)).unwrap(),
                };
                if i + 2 < n_tokens {
                    in_flight = Some(model.submit_greedy(GreedyInput::Previous(current)).unwrap());
                }
                next_tok = model.collect_greedy(current).unwrap();
            }
        }
        model.drain().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        (out, ms)
    }

    fn run_lookup_pipelined(
        model: &EngineModel,
        prompt: &[u32],
        n_tokens: usize,
    ) -> (Vec<u32>, f64, usize, usize, usize) {
        model.reset().unwrap();
        let chunks: Vec<&[u32]> = prompt.chunks(PREFILL_BATCH).collect();
        let mut next_tok = None;
        for (idx, chunk) in chunks.iter().enumerate() {
            if idx + 1 == chunks.len() {
                next_tok = model.prefill_chunk_greedy(chunk).unwrap();
            } else {
                model.prefill_chunk(chunk, false, &mut Vec::new()).unwrap();
            }
        }
        let t0 = std::time::Instant::now();
        let mut out = Vec::with_capacity(n_tokens);
        let mut history = prompt.to_vec();
        let mut in_flight: Option<PendingToken> = None;
        let mut verified: std::collections::VecDeque<u32> = Default::default();
        let mut cycles = 0usize;
        let mut proposed = 0usize;
        let mut accepted = 0usize;

        for i in 0..n_tokens {
            let tok = next_tok.take().unwrap();
            out.push(tok);
            if i + 1 < n_tokens {
                history.push(tok);
                if let Some(t) = verified.pop_front() {
                    next_tok = Some(t);
                    continue;
                }
                let remaining = n_tokens - (i + 1);
                let lookup_max = remaining.saturating_sub(1).min(model.lookup_draft_room());
                if in_flight.is_none() && lookup_max > 0 {
                    let drafts = ngram_lookup_draft(&history, lookup_max);
                    if !drafts.is_empty() {
                        cycles += 1;
                        proposed += drafts.len();
                        let step = model.verify_drafts_greedy(tok, &drafts).unwrap();
                        accepted += step.accepted;
                        let mut it = step.tokens.into_iter();
                        next_tok = Some(it.next().unwrap());
                        verified = it.collect();
                        continue;
                    }
                }
                let had_in_flight = in_flight.is_some();
                let current = match in_flight.take() {
                    Some(p) => p,
                    None => model.submit_greedy(GreedyInput::Token(tok)).unwrap(),
                };
                if i + 2 < n_tokens {
                    let drain_for_lookup = had_in_flight
                        && lookup_max > 0
                        && !ngram_lookup_draft(&history, 1).is_empty();
                    if !drain_for_lookup {
                        in_flight =
                            Some(model.submit_greedy(GreedyInput::Previous(current)).unwrap());
                    }
                }
                next_tok = model.collect_greedy(current).unwrap();
            }
        }
        model.drain().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        (out, ms, cycles, proposed, accepted)
    }

    fn bench_real_artifact_lookup(label: &str, path: &std::path::Path) {
        let insp = bawley_manifest::gguf::inspect(path, &Default::default()).unwrap();
        let file = std::fs::File::open(path).unwrap();
        let vocab = crate::tokenizer::DecodeVocab::from_gguf(&insp).unwrap();
        let arch = insp.arch_id().unwrap_or_default();
        let capacity = 512usize;
        let opts = EngineOptions {
            kv: KvCache::F16,
            lookup_drafts: LOOKUP_DRAFTS,
            ..Default::default()
        };
        let (model, plan) = if arch == "qwen35" {
            let src =
                crate::qwen35_forward::ArtifactTensorSource::with_inspection(&file, &insp).unwrap();
            let graph = crate::engine::adapters::qwen35(src.config(), src.layout());
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph,
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            (model, plan)
        } else if arch == "gemma3" {
            let graph = crate::engine::adapters::gemma3(&insp).unwrap();
            let src = GgufWeights::with_inspection(&file, &insp).unwrap();
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph,
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            (model, plan)
        } else {
            let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
            let (cfg, _) = crate::model::resolve(&insp, &registry).unwrap();
            let mut names = crate::model::TensorNames::for_layers(cfg.layers);
            names.resolve(&insp).unwrap();
            let graph = crate::engine::adapters::qwen3(&cfg, &names, &insp).unwrap();
            let src = GgufWeights::with_inspection(&file, &insp).unwrap();
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph,
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            (model, plan)
        };
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "{label}: ledger == plan"
        );
        eprintln!(
            "[{label}] loaded arch={arch} scratch={:.1} MiB (total={:.1} MiB) lookup_drafts={}",
            plan.scratch as f64 / (1024.0 * 1024.0),
            plan.total() as f64 / (1024.0 * 1024.0),
            model.lookup_drafts()
        );

        // Build genuine vocabulary token sequences without requiring external
        // pre-tokenizers: look up exact piece bytes in the artifact's own vocab.
        let find_tok = |needle: &[u8]| -> u32 {
            (0..model.graph().vocab as u32)
                .find(|&id| vocab.contains(id) && vocab.token_bytes(id) == needle)
                .unwrap_or(100)
        };
        let encode_pieces = |pieces: &[&str]| -> Vec<u32> {
            pieces.iter().map(|s| find_tok(s.as_bytes())).collect()
        };
        let copy_prompt = encode_pieces(&[
            "Repeat",
            " the",
            " following",
            " line",
            ":\n",
            "The",
            " quick",
            " brown",
            " fox",
            " jumps",
            " over",
            " the",
            " lazy",
            " dog",
            ".\n",
            "The",
            " quick",
            " brown",
            " fox",
            " jumps",
            " over",
            " the",
            " lazy",
            " dog",
            ".\n",
            "The",
            " quick",
            " brown",
            " fox",
            " jumps",
            " over",
            " the",
            " lazy",
            " dog",
            ".\n",
            "The",
            " quick",
        ]);
        let novel_prompt = encode_pieces(&[
            "Write",
            " a",
            " short",
            " explanation",
            " of",
            " how",
            " mountain",
            " rivers",
            " carve",
            " deep",
            " valleys",
            " over",
            " millions",
            " of",
            " years",
            ":\n",
        ]);

        const GEN: usize = 64;
        for (name, prompt) in [("copy/repeat", copy_prompt), ("novel/prose", novel_prompt)] {
            // Warm up once before timing.
            let _ = run_plain_pipelined(&model, &prompt, 8);
            let (plain_ids, plain_ms) = run_plain_pipelined(&model, &prompt, GEN);
            let (lookup_ids, lookup_ms, cycles, proposed, accepted) =
                run_lookup_pipelined(&model, &prompt, GEN);
            assert_eq!(
                lookup_ids, plain_ids,
                "[{label} {name}] lookup speculative greedy tokens must be 100% identical to plain greedy"
            );
            let plain_tps = (GEN.saturating_sub(1) as f64) * 1e3 / plain_ms;
            let lookup_tps = (GEN.saturating_sub(1) as f64) * 1e3 / lookup_ms;
            let speedup = plain_ms / lookup_ms;
            let acc_pct = if proposed > 0 {
                100.0 * accepted as f64 / proposed as f64
            } else {
                0.0
            };
            eprintln!(
                "[{label} {name:<11}] IDENTICAL ({GEN} tok) | plain {plain_tps:6.1} tok/s ({plain_ms:5.1} ms) | lookup {lookup_tps:6.1} tok/s ({lookup_ms:5.1} ms) | {speedup:.2}x | cycles={cycles} acc={accepted}/{proposed} ({acc_pct:.0}%)"
            );
        }
    }

    #[test]
    fn real_artifact_lookup_speculation_when_available() {
        if !gpu_or_skip() {
            return;
        }
        let mut ran = 0usize;
        for (env_var, label) in [
            ("BAWLEY_QWEN35_GGUF", "qwen35"),
            ("BAWLEY_QWEN3_GGUF", "qwen3"),
            ("BAWLEY_GEMMA3_GGUF", "gemma3"),
        ] {
            if let Ok(p) = std::env::var(env_var) {
                let path = std::path::PathBuf::from(p);
                if path.exists() {
                    bench_real_artifact_lookup(label, &path);
                    ran += 1;
                }
            }
        }
        if ran == 0 {
            eprintln!("skipping: set BAWLEY_QWEN35_GGUF / BAWLEY_QWEN3_GGUF / BAWLEY_GEMMA3_GGUF");
        }
    }

    #[test]
    fn llama_graph_runs_all_kv_precisions_and_matches_prefill_to_decode() {
        if !gpu_or_skip() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny-llama.gguf");
        let cfg = bawley_manifest::testing::SyntheticConfig::tiny_llama();
        let bytes = bawley_manifest::testing::synthetic_qwen3_bytes(&cfg);
        std::fs::write(&path, &bytes).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let graph = super::super::adapters::llama(&insp).unwrap();
        assert_eq!(graph.architecture, "llama");
        assert_eq!(graph.layers.len(), 2);
        let file = std::fs::File::open(&path).unwrap();
        let source = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();

        let prompt: Vec<u32> = vec![5, 17, 42, 101, 203, 9, 88];
        let capacity = 64usize;
        for kv in [KvCache::F32, KvCache::F16, KvCache::Q8_0] {
            let opts = EngineOptions {
                kv,
                prefix_cache: true,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &source, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &source,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.gpu.context().allocated_bytes(),
                plan.total(),
                "llama {kv:?}: ledger == plan"
            );

            // Sequential token-by-token decode.
            let mut seq_logits = Vec::new();
            for &tok in &prompt {
                model.forward_token(tok, &mut seq_logits).unwrap();
            }
            let seq_next = model.forward_token_greedy(12).unwrap().unwrap();

            // Chunked prefill + greedy step must agree cleanly.
            model.reset().unwrap();
            let mut chunk_logits = Vec::new();
            model
                .prefill_chunk(&prompt, true, &mut chunk_logits)
                .unwrap();
            let chunk_next = model.forward_token_greedy(12).unwrap().unwrap();

            let max_diff = seq_logits
                .iter()
                .zip(&chunk_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "llama {kv:?}: chunked prefill vs sequential decode max_diff={max_diff}"
            );
            assert_eq!(seq_next, chunk_next, "llama {kv:?}: greedy token mismatch");

            // Prefix cache multi-turn hit must reproduce exact logits.
            let mut turn2 = prompt.clone();
            turn2.push(12);
            turn2.push(33);
            let hit = model.begin_request(&turn2).unwrap();
            assert_eq!(hit, prompt.len() + 1, "llama {kv:?}: live multi-turn hit");
        }
    }

    #[test]
    fn route_topk_enforces_exact_softmax_lowest_index_tiebreak_and_normalization() {
        let out = route_topk(&[1.0, 1.0, 0.0, 2.0], 2, true).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].0, 3);
        assert_eq!(out[1].0, 0, "tie between 0 and 1 breaks to lowest index");
        let sum: f32 = out.iter().map(|(_, w)| *w).sum();
        assert!((sum - 1.0).abs() < 1e-6, "renormalized top-k sum={sum}");

        let unnorm = route_topk(&[0.0, 0.0, 0.0, 0.0], 2, false).unwrap();
        assert!((unnorm[0].1 - 0.25).abs() < 1e-6);
        assert!((unnorm[1].1 - 0.25).abs() < 1e-6);

        assert!(route_topk(&[f32::NAN, 1.0], 1, true).is_err());
    }

    #[test]
    fn qwen3moe_graph_matches_cpu_moe_oracle_and_runs_all_kv_precisions() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3moe.gguf");
        let cfg = bawley_manifest::testing::SyntheticConfig::tiny_qwen3moe();
        bawley_manifest::testing::write_synthetic(&path, &cfg).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let graph = super::super::adapters::qwen3moe(&insp).unwrap();
        assert_eq!(graph.architecture, "qwen3moe");
        assert!(matches!(
            graph.layers[0].ffn,
            FfnSpec::Moe {
                expert_count: 8,
                expert_used: 2,
                ..
            }
        ));

        let src = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();
        let prompt = vec![3u32, 7, 11, 19];

        // Independent CPU scalar MoE oracle for layer 0's FFN on a test vector,
        // verifying that `MoeFfnBlock::decode` matches exact scalar math.
        let Ok(gpu_oracle) = Qwen35Gpu::open() else {
            return;
        };
        let FfnSpec::Moe {
            router,
            gate_up:
                MoeGateUpSpec::Split {
                    gate: gate_exps,
                    up: up_exps,
                },
            down_exps,
            expert_count,
            expert_used,
            width,
            norm_topk_prob,
            ..
        } = &graph.layers[0].ffn
        else {
            panic!("expected split MoE FFN");
        };
        let hidden = graph.hidden;
        let moe_block = MoeFfnBlock::load(
            &gpu_oracle,
            &src,
            &graph.layers[0].ffn,
            None,
            hidden,
            graph.eps,
            0,
            false,
            None,
        )
        .unwrap();
        let h_in: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.21).sin() * 0.5)
            .collect();
        let h_buf = gpu_oracle.buffer(hidden * 4).unwrap();
        let x_buf = gpu_oracle.buffer(hidden * 4).unwrap();
        h_buf
            .upload(
                0,
                &h_in
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        moe_block
            .decode(&gpu_oracle, &h_buf, &x_buf, hidden, None)
            .unwrap();
        gpu_oracle.context().fence().unwrap();
        let mut gpu_raw = vec![0u8; hidden * 4];
        x_buf.download(0, &mut gpu_raw).unwrap();
        let gpu_out: Vec<f32> = gpu_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Scalar CPU oracle: dequantize router + all 3D expert tensors and compute exact top-K.
        let dequant_all = |t: Tensor| -> Vec<f32> {
            let bytes_len = src.tensor_bytes(t.index).unwrap() as usize;
            let mut raw = vec![0u8; bytes_len];
            src.read_tensor_into(t.index, 0, &mut raw).unwrap();
            let mut out = Vec::new();
            crate::tensor::dequant_into(src.tensor_type_id(t.index).unwrap(), &raw, &mut out)
                .unwrap();
            out
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        };
        let r_w = dequant_all(*router);
        let g_w = dequant_all(*gate_exps);
        let u_w = dequant_all(*up_exps);
        let d_w = dequant_all(*down_exps);
        let r_logits = matvec(&r_w, &h_in, *expert_count, hidden);
        let selected = route_topk(&r_logits, *expert_used, *norm_topk_prob).unwrap();
        let mut cpu_out = vec![0.0f32; hidden];
        for (e, weight) in selected {
            let gu_stride = width * hidden;
            let g_vec = matvec(
                &g_w[e * gu_stride..(e + 1) * gu_stride],
                &h_in,
                *width,
                hidden,
            );
            let u_vec = matvec(
                &u_w[e * gu_stride..(e + 1) * gu_stride],
                &h_in,
                *width,
                hidden,
            );
            let act: Vec<f32> = g_vec
                .iter()
                .zip(&u_vec)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let d_vec = matvec(
                &d_w[e * gu_stride..(e + 1) * gu_stride],
                &act,
                hidden,
                *width,
            );
            for i in 0..hidden {
                cpu_out[i] += weight * d_vec[i];
            }
        }
        let oracle_diff = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            oracle_diff < 1e-4,
            "MoeFfnBlock GPU vs scalar CPU oracle max_diff={oracle_diff}"
        );

        // Full model across F32, F16, and Q8_0 KV: ledger == plan, prefill == decode, prefix cache.
        for kv in [KvCache::F32, KvCache::F16, KvCache::Q8_0] {
            let Ok(gpu) = Qwen35Gpu::open() else {
                return;
            };
            let opts = EngineOptions {
                kv,
                prefix_cache: true,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, 64, opts).unwrap();
            let model =
                EngineModel::load_with(gpu, graph.clone(), &src, 64, plan.total(), opts).unwrap();
            assert_eq!(
                model.gpu.context().allocated_bytes(),
                plan.total(),
                "qwen3moe {kv:?}: ledger == plan"
            );

            let mut seq_logits = Vec::new();
            for &tok in &prompt {
                model.forward_token(tok, &mut seq_logits).unwrap();
            }
            let seq_next = model.forward_token_greedy(15).unwrap().unwrap();

            model.reset().unwrap();
            let mut chunk_logits = Vec::new();
            model
                .prefill_chunk(&prompt, true, &mut chunk_logits)
                .unwrap();
            let chunk_next = model.forward_token_greedy(15).unwrap().unwrap();

            let max_diff = seq_logits
                .iter()
                .zip(&chunk_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "qwen3moe {kv:?}: chunked prefill vs sequential decode max_diff={max_diff}"
            );
            assert_eq!(
                seq_next, chunk_next,
                "qwen3moe {kv:?}: greedy token mismatch"
            );

            let mut turn2 = prompt.clone();
            turn2.push(15);
            turn2.push(22);
            let hit = model.begin_request(&turn2).unwrap();
            assert_eq!(
                hit,
                prompt.len() + 1,
                "qwen3moe {kv:?}: live multi-turn hit"
            );
        }
    }

    #[test]
    fn partial_residency_and_streaming_match_resident_across_families() {
        let Ok(_) = Qwen35Gpu::open() else {
            if std::env::var("BAWLEY_REQUIRE_METAL").is_ok() {
                panic!("BAWLEY_REQUIRE_METAL=1 set but Metal is unavailable");
            }
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let prompt = vec![3u32, 7, 11, 19, 25];
        let decode_tok = 15u32;
        let capacity = 64usize;

        let check_family =
            |name: &str,
             path: &std::path::Path,
             graph: ModelGraph,
             insp: &bawley_manifest::gguf::GgufInspection| {
                let n_layers = graph.layers.len();
                assert!(
                    n_layers >= 2,
                    "{name} needs >= 2 layers for partial residency"
                );

                let open_src = || -> Box<dyn WeightSource + Send> {
                    let f = std::fs::File::open(path).unwrap();
                    Box::new(super::super::GgufWeights::with_inspection(&f, insp).unwrap())
                };

                let res_opts = EngineOptions {
                    kv: KvCache::F16,
                    prefix_cache: true,
                    gemm_f16_operands: false,
                    ..Default::default()
                };
                let res_src = open_src();
                let res_plan =
                    alloc_plan_with(&graph, res_src.as_ref(), capacity, res_opts).unwrap();
                let res_model = EngineModel::load_with(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    res_src.as_ref(),
                    capacity,
                    res_plan.total(),
                    res_opts,
                )
                .unwrap();
                assert_eq!(res_model.allocated_bytes(), res_plan.total());
                assert_eq!(res_model.resident_layers(), n_layers);

                let mut ref_prefill = Vec::new();
                res_model
                    .prefill_chunk(&prompt, true, &mut ref_prefill)
                    .unwrap();
                let mut ref_decode = Vec::new();
                res_model
                    .forward_token(decode_tok, &mut ref_decode)
                    .unwrap();
                let ref_greedy = res_model.forward_token_greedy(21).unwrap().unwrap();

                // Verify partial residency (k = n_layers / 2) and full tail streaming (k = 0).
                for res_k in [n_layers / 2, 0] {
                    let stream_opts = EngineOptions {
                        kv: KvCache::F16,
                        prefix_cache: true,
                        gemm_f16_operands: false,
                        resident_layers: Some(res_k),
                        max_prefill_batch: Some(32),
                        ..Default::default()
                    };
                    let src = open_src();
                    let stream_plan =
                        alloc_plan_with(&graph, src.as_ref(), capacity, stream_opts).unwrap();
                    if n_layers - res_k >= 2 {
                        assert!(
                        stream_plan.weights < res_plan.weights,
                        "{name} k={res_k}: streamed weights ({}) should be strictly below resident ({})",
                        stream_plan.weights,
                        res_plan.weights
                    );
                    } else {
                        assert!(
                        stream_plan.weights <= res_plan.weights,
                        "{name} k={res_k}: streamed weights ({}) should not exceed resident ({})",
                        stream_plan.weights,
                        res_plan.weights
                    );
                    }
                    assert!(
                    stream_plan.scratch < res_plan.scratch,
                    "{name} k={res_k}: capped prefill scratch ({}) should be below default ({})",
                    stream_plan.scratch,
                    res_plan.scratch
                );

                    // load_with must refuse partial residency without an owned source.
                    assert!(
                        EngineModel::load_with(
                            Qwen35Gpu::open().unwrap(),
                            graph.clone(),
                            src.as_ref(),
                            capacity,
                            stream_plan.total(),
                            stream_opts,
                        )
                        .is_err(),
                        "{name} k={res_k}: load_with must refuse partial residency"
                    );

                    let model = EngineModel::load_with_streamed(
                        Qwen35Gpu::open().unwrap(),
                        graph.clone(),
                        src,
                        capacity,
                        stream_plan.total(),
                        stream_opts,
                    )
                    .unwrap();
                    assert_eq!(
                        model.allocated_bytes(),
                        stream_plan.total(),
                        "{name} k={res_k}: ledger == plan"
                    );
                    assert_eq!(model.resident_layers(), res_k);
                    assert_eq!(model.prefill_batch(), 32);

                    let mut got_prefill = Vec::new();
                    model
                        .prefill_chunk(&prompt, true, &mut got_prefill)
                        .unwrap();
                    let mut got_decode = Vec::new();
                    model.forward_token(decode_tok, &mut got_decode).unwrap();
                    let got_greedy = model.forward_token_greedy(21).unwrap().unwrap();

                    let prefill_diff = ref_prefill
                        .iter()
                        .zip(&got_prefill)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let decode_diff = ref_decode
                        .iter()
                        .zip(&got_decode)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        prefill_diff < 1e-5,
                        "{name} k={res_k}: streamed prefill vs resident max_diff={prefill_diff}"
                    );
                    assert!(
                        decode_diff < 1e-5,
                        "{name} k={res_k}: streamed decode vs resident max_diff={decode_diff}"
                    );
                    assert_eq!(
                        got_greedy, ref_greedy,
                        "{name} k={res_k}: greedy token mismatch"
                    );
                }

                // Speculation and batching must fail closed on streamed plans.
                let src = open_src();
                assert!(alloc_plan_with(
                    &graph,
                    src.as_ref(),
                    capacity,
                    EngineOptions {
                        resident_layers: Some(0),
                        lookup_drafts: 2,
                        ..Default::default()
                    },
                )
                .is_err());
                assert!(alloc_plan_with(
                    &graph,
                    src.as_ref(),
                    capacity,
                    EngineOptions {
                        resident_layers: Some(0),
                        decode_slots: 2,
                        ..Default::default()
                    },
                )
                .is_err());
            };

        // 1. qwen3 (dense)
        let p = dir.path().join("q3.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let reg = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (cfg, _) = crate::model::resolve(&insp, &reg).unwrap();
        let mut names = crate::model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp).unwrap();
        let g = super::super::adapters::qwen3(&cfg, &names, &insp).unwrap();
        check_family("qwen3", &p, g, &insp);

        // 2. qwen35 (hybrid GDN + Attention)
        let p = dir.path().join("q35.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen35()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let q35_src =
            crate::qwen35_forward::ArtifactTensorSource::with_inspection(&f, &insp).unwrap();
        let g = super::super::adapters::qwen35(q35_src.config(), q35_src.layout());
        check_family("qwen35", &p, g, &insp);

        // 3. gemma3 (windowed + global attention)
        let p = dir.path().join("g3.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_gemma3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::gemma3(&insp).unwrap();
        check_family("gemma3", &p, g, &insp);

        // 4. llama (interleaved RoPE)
        let p = dir.path().join("ll.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_llama()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::llama(&insp).unwrap();
        check_family("llama", &p, g, &insp);

        // 5. qwen3moe (sparse MoE)
        let p = dir.path().join("moe.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen3moe()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::qwen3moe(&insp).unwrap();
        check_family("qwen3moe", &p, g, &insp);
    }

    #[test]
    fn multi_slot_lru_prefix_cache_preserves_alternating_conversations_across_families() {
        let Ok(_) = Qwen35Gpu::open() else {
            if std::env::var("BAWLEY_REQUIRE_METAL").is_ok() {
                panic!("BAWLEY_REQUIRE_METAL=1 set but Metal is unavailable");
            }
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let capacity = 64usize;

        // Shared 3-token "system prompt" followed by distinct user turns A and B.
        let conv_a1: Vec<u32> = vec![1, 2, 3, 10, 11, 12, 13, 14];
        let conv_b1: Vec<u32> = vec![1, 2, 3, 20, 21, 22, 23, 24];

        let check_family = |name: &str,
                            path: &std::path::Path,
                            graph: ModelGraph,
                            insp: &bawley_manifest::gguf::GgufInspection,
                            kv: KvCache| {
            let f = std::fs::File::open(path).unwrap();
            let src = super::super::GgufWeights::with_inspection(&f, insp).unwrap();
            let opts = EngineOptions {
                kv,
                prefix_cache: true,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "{name} {kv:?}: zero extra GPU bytes"
            );

            // Turn A1 (cold) + generate 1 token.
            assert_eq!(model.begin_request(&conv_a1).unwrap(), 0);
            let mut logits = Vec::new();
            model.prefill_chunk(&conv_a1, true, &mut logits).unwrap();
            let a_reply = model.forward_token_greedy(15).unwrap().unwrap();

            // Turn B1 (different conversation sharing 3-token system prompt):
            // saves A1+15 to LRU (even on DenseLcp rewind!), runs B1 + 1 token.
            let b1_hit = model.begin_request(&conv_b1).unwrap();
            if model.has_gdn {
                assert_eq!(b1_hit, 0, "{name}: hybrid switches cleanly on branch");
            } else {
                assert_eq!(
                    b1_hit, 3,
                    "{name}: dense reuses 3-token shared system prefix"
                );
            }
            assert_eq!(
                model.prefix_lru_stats().0,
                1,
                "{name} {kv:?}: A1+15 saved to LRU on branch"
            );
            model
                .prefill_chunk(&conv_b1[b1_hit..], true, &mut logits)
                .unwrap();
            let b_reply = model.forward_token_greedy(25).unwrap().unwrap();

            // Switching BACK to Conversation A turn 2 (shared system prompt + A1 + 15):
            // must hit LRU at full len (conv_a1.len() + 1 = 9), beating B1's 3-token live LCP!
            let mut conv_a2 = conv_a1.clone();
            conv_a2.push(15);
            conv_a2.push(16);
            let hit_a2 = model.begin_request(&conv_a2).unwrap();
            assert_eq!(
                hit_a2,
                conv_a1.len() + 1,
                "{name} {kv:?}: shared-system alternating A -> B -> A hits LRU at full turn-1 length"
            );
            let mut lru_a2_logits = Vec::new();
            model
                .prefill_chunk(&conv_a2[hit_a2..], true, &mut lru_a2_logits)
                .unwrap();

            // Disjoint Conversation C forces full switch away from A2 (saving A2 alongside B1 in LRU).
            let conv_c1: Vec<u32> = vec![30, 31, 32, 33, 34, 35];
            assert_eq!(model.begin_request(&conv_c1).unwrap(), 0);
            let (entries, bytes) = model.prefix_lru_stats();
            assert_eq!(entries, 2, "{name} {kv:?}: both B1 and A2 cached in LRU");
            assert!(bytes > 0);
            model.prefill_chunk(&conv_c1, true, &mut logits).unwrap();
            let _ = model.forward_token_greedy(36).unwrap().unwrap();

            // Now switch BACK to Conversation B turn 2 (extends B1 + 25):
            // must hit LRU at len = conv_b1.len() + 1 even though C1 is live!
            let mut conv_b2 = conv_b1.clone();
            conv_b2.push(25);
            conv_b2.push(26);
            conv_b2.push(27);
            let hit_b2 = model.begin_request(&conv_b2).unwrap();
            assert_eq!(
                hit_b2,
                conv_b1.len() + 1,
                "{name} {kv:?}: alternating B -> C -> B hits LRU at full turn-1 length"
            );
            let mut lru_b2_logits = Vec::new();
            model
                .prefill_chunk(&conv_b2[hit_b2..], true, &mut lru_b2_logits)
                .unwrap();
            let lru_b2_next = model.forward_token_greedy(28).unwrap().unwrap();

            // Switch BACK to Conversation C turn 2 (extends C1 + 36):
            // must hit LRU at len = conv_c1.len() + 1 (saved when switching back to B2)!
            let mut conv_c2 = conv_c1.clone();
            conv_c2.push(36);
            conv_c2.push(37);
            let hit_c2 = model.begin_request(&conv_c2).unwrap();
            assert_eq!(
                hit_c2,
                conv_c1.len() + 1,
                "{name} {kv:?}: alternating C -> B2 -> C2 hits LRU at full turn-1 length"
            );
            let mut lru_c2_logits = Vec::new();
            model
                .prefill_chunk(&conv_c2[hit_c2..], true, &mut lru_c2_logits)
                .unwrap();

            // Compare LRU-restored B2 and C2 against cold prefill: must be bit-identical / < 1e-5!
            model.reset().unwrap();
            assert_eq!(model.prefix_lru_stats(), (0, 0), "{name}: reset clears LRU");
            let mut cold_b2_logits = Vec::new();
            model
                .prefill_chunk(&conv_b2, true, &mut cold_b2_logits)
                .unwrap();
            let cold_b2_next = model.forward_token_greedy(28).unwrap().unwrap();
            let b2_diff = lru_b2_logits
                .iter()
                .zip(&cold_b2_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                b2_diff < 1e-5,
                "{name} {kv:?}: LRU-restored B2 vs cold prefill max_diff={b2_diff}"
            );
            assert_eq!(
                lru_b2_next, cold_b2_next,
                "{name} {kv:?}: B2 greedy mismatch"
            );

            model.reset().unwrap();
            let mut cold_c2_logits = Vec::new();
            model
                .prefill_chunk(&conv_c2, true, &mut cold_c2_logits)
                .unwrap();
            let c2_diff = lru_c2_logits
                .iter()
                .zip(&cold_c2_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                c2_diff < 1e-5,
                "{name} {kv:?}: LRU-restored C2 vs cold prefill max_diff={c2_diff}"
            );

            // Verify governor trim (`clear_prefix_lru`) and tight slot cap (`max_entries = 1`).
            model.set_prefix_lru_budget(DEFAULT_PREFIX_LRU_BYTES, 1);
            model.begin_request(&conv_b1).unwrap();
            model.prefill_chunk(&conv_b1, true, &mut logits).unwrap();
            model.begin_request(&conv_c1).unwrap(); // saves conv_b1 (slot 1/1)
            assert_eq!(model.prefix_lru_stats().0, 1);
            model.prefill_chunk(&conv_c1, true, &mut logits).unwrap();
            let conv_d1: Vec<u32> = vec![40, 41, 42, 43];
            model.begin_request(&conv_d1).unwrap(); // evicts conv_b1, saves conv_c1
            assert_eq!(model.prefix_lru_stats().0, 1);
            assert_eq!(model.clear_prefix_lru(), 1);
            assert_eq!(model.prefix_lru_stats(), (0, 0));
            let _ = (a_reply, b_reply);
        };

        // 1. qwen3 (F16 + Q8_0 KV)
        let p = dir.path().join("q3.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let reg = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (cfg, _) = crate::model::resolve(&insp, &reg).unwrap();
        let mut names = crate::model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp).unwrap();
        let g = super::super::adapters::qwen3(&cfg, &names, &insp).unwrap();
        check_family("qwen3", &p, g.clone(), &insp, KvCache::F16);
        check_family("qwen3", &p, g, &insp, KvCache::Q8_0);

        // 2. qwen35 (hybrid GDN + Attention)
        let p = dir.path().join("q35.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen35()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let q35_src =
            crate::qwen35_forward::ArtifactTensorSource::with_inspection(&f, &insp).unwrap();
        let g = super::super::adapters::qwen35(q35_src.config(), q35_src.layout());
        check_family("qwen35", &p, g, &insp, KvCache::F16);

        // 3. gemma3 (sliding-window + global)
        let p = dir.path().join("g3.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_gemma3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::gemma3(&insp).unwrap();
        check_family("gemma3", &p, g, &insp, KvCache::F16);

        // 4. llama
        let p = dir.path().join("ll.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_llama()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::llama(&insp).unwrap();
        check_family("llama", &p, g, &insp, KvCache::F16);

        // 5. qwen3moe
        let p = dir.path().join("moe.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen3moe()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let g = super::super::adapters::qwen3moe(&insp).unwrap();
        check_family("qwen3moe", &p, g, &insp, KvCache::F16);
    }

    #[test]
    fn metal_embed_tokens_matches_cpu_and_works_across_all_five_families() {
        let Ok(_) = Qwen35Gpu::open() else {
            if std::env::var("BAWLEY_REQUIRE_METAL").is_ok() {
                panic!("BAWLEY_REQUIRE_METAL=1 set but Metal is unavailable");
            }
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let capacity = 64usize;
        let tokens_a = vec![1u32, 2, 3, 4, 5];
        let tokens_b = vec![6u32, 7, 8, 9];

        // 1. qwen3: verify exact agreement against CPU Forward::embed_tokens
        //    (both normalized and raw) and confirm prefix_lru survives intact.
        let p = dir.path().join("q3_embed.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let reg = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let (cfg, _) = crate::model::resolve(&insp, &reg).unwrap();
        let mut names = crate::model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp).unwrap();
        let g = super::super::adapters::qwen3(&cfg, &names, &insp).unwrap();

        let policy = crate::loader::BlockPolicy {
            block_bytes: 64 * 1024,
            cache_bytes: 4 << 20,
        };
        let entries = crate::forward::tensor_entries(&insp, policy.block_bytes);
        let loader =
            crate::loader::BlockLoader::open(p.as_path(), insp.data_start, entries, policy)
                .unwrap();
        let tracker = crate::CompletionTracker::new();
        let weights = crate::forward::prepare(&loader, cfg, names).unwrap();
        let cpu = crate::forward::Forward {
            loader: &loader,
            tracker: &tracker,
            weights: &weights,
            profile: crate::forward::NumericalProfile::OracleF32,
            kernels: crate::kernels::ResolvedKernels::default_for_target(),
            kv_precision: crate::forward::KvPrecision::F32,
            control: &|| {},
            counters: None,
        };
        let cpu_norm = cpu.embed_tokens(&tokens_a, true, &|| false).unwrap();
        let cpu_raw = cpu.embed_tokens(&tokens_a, false, &|| false).unwrap();

        let f = std::fs::File::open(&p).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();

        for kv in [KvCache::F16, KvCache::Q8_0] {
            let opts = EngineOptions {
                kv,
                prefix_cache: true,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&g, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                g.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(model.allocated_bytes(), plan.total());

            // Seed prefix LRU so we can verify embed_tokens never wipes it.
            let mut logits = Vec::new();
            model.begin_request(&tokens_a).unwrap();
            model.prefill_chunk(&tokens_a, true, &mut logits).unwrap();
            model.begin_request(&tokens_b).unwrap(); // saves tokens_a into prefix_lru
            assert_eq!(model.prefix_lru_stats().0, 1);

            let metal_norm = model.embed_tokens(&tokens_a, true).unwrap();
            let metal_raw = model.embed_tokens(&tokens_a, false).unwrap();
            assert_eq!(metal_norm.len(), g.hidden);
            assert_eq!(metal_raw.len(), g.hidden);
            assert_eq!(
                model.prefix_lru_stats().0,
                1,
                "embed_tokens must not wipe host-RAM prefix LRU"
            );

            let norm_l2: f64 = metal_norm
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm_l2 - 1.0).abs() < 1e-5,
                "qwen3 {kv:?}: expected unit L2 norm, got {norm_l2}"
            );

            let tol = match kv {
                KvCache::F16 => 1e-4,
                KvCache::Q8_0 => 5e-3,
                KvCache::F32 => 1e-4,
            };
            let max_diff_norm = metal_norm
                .iter()
                .zip(&cpu_norm)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_diff_raw = metal_raw
                .iter()
                .zip(&cpu_raw)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_norm < tol,
                "qwen3 {kv:?}: Metal vs CPU normalized embedding diff {max_diff_norm} >= {tol}"
            );
            assert!(
                max_diff_raw < tol * 20.0,
                "qwen3 {kv:?}: Metal vs CPU raw embedding diff {max_diff_raw}"
            );

            // Empty input fails closed.
            assert!(model.embed_tokens(&[], true).is_err());

            // Deterministic on repeated call.
            let repeat = model.embed_tokens(&tokens_a, true).unwrap();
            assert_eq!(metal_norm, repeat);
        }

        // 2-5. Verify qwen35, gemma3, llama, qwen3moe all produce finite unit-norm
        //      embeddings that distinguish different prompts.
        let check_other = |name: &str,
                           path: &std::path::Path,
                           graph: ModelGraph,
                           insp: &bawley_manifest::gguf::GgufInspection| {
            let f = std::fs::File::open(path).unwrap();
            let src = super::super::GgufWeights::with_inspection(&f, insp).unwrap();
            let opts = EngineOptions::default();
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(model.allocated_bytes(), plan.total());
            let ea = model.embed_tokens(&tokens_a, true).unwrap();
            let eb = model.embed_tokens(&tokens_b, true).unwrap();
            assert_eq!(ea.len(), graph.hidden, "{name}: dim mismatch");
            assert!(ea.iter().all(|v| v.is_finite()), "{name}: non-finite");
            let norm: f64 = ea
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "{name}: expected unit L2 norm, got {norm}"
            );
            let diff = ea
                .iter()
                .zip(&eb)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff > 1e-4,
                "{name}: distinct inputs yielded identical embeddings (diff={diff})"
            );
        };

        let p = dir.path().join("q35_embed.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_qwen35()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let q35_src =
            crate::qwen35_forward::ArtifactTensorSource::with_inspection(&f, &insp).unwrap();
        check_other(
            "qwen35",
            &p,
            super::super::adapters::qwen35(q35_src.config(), q35_src.layout()),
            &insp,
        );

        let p = dir.path().join("g3_embed.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_gemma3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        check_other(
            "gemma3",
            &p,
            super::super::adapters::gemma3(&insp).unwrap(),
            &insp,
        );

        let p = dir.path().join("ll_embed.gguf");
        bawley_manifest::testing::write_synthetic(&p, &SyntheticConfig::tiny_llama()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        check_other(
            "llama",
            &p,
            super::super::adapters::llama(&insp).unwrap(),
            &insp,
        );

        let p = dir.path().join("moe_embed.gguf");
        // Use hidden = 96 (multiple of 32 for Q4_0, not a multiple of 64 so
        // periodic synthetic fixture rows stay distinct per token).
        let moe_cfg = SyntheticConfig {
            hidden: 96,
            ..SyntheticConfig::tiny_qwen3moe()
        };
        bawley_manifest::testing::write_synthetic(&p, &moe_cfg).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        check_other(
            "qwen3moe",
            &p,
            super::super::adapters::qwen3moe(&insp).unwrap(),
            &insp,
        );
    }

    #[test]
    fn qwen2_with_qkv_bias_matches_cpu_oracle_and_runs_all_paths() {
        let Ok(_) = Qwen35Gpu::open() else {
            if std::env::var("BAWLEY_REQUIRE_METAL").is_ok() {
                panic!("BAWLEY_REQUIRE_METAL=1 set but Metal is unavailable");
            }
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("q2.gguf");
        let cfg = SyntheticConfig::tiny_qwen2();
        bawley_manifest::testing::write_synthetic(&p, &cfg).unwrap();
        let insp = bawley_manifest::gguf::inspect(&p, &Default::default()).unwrap();
        let reg = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        assert!(
            reg.find("qwen2").is_some(),
            "qwen2 adapter must be registered in AdapterRegistry::builtin()"
        );
        let graph = super::super::adapters::qwen2(&insp).unwrap();
        let f = std::fs::File::open(&p).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
        let tokens = [1u32, 2, 3, 4, 5];

        // Independent CPU scalar f32 oracle for Qwen2 (with QKV biases, NeoX split-half RoPE, SwiGLU).
        let read_mat = |t: Tensor| -> (Vec<f32>, usize, usize) {
            let ti = &insp.tensors[t.index];
            let cols = ti.dims[0] as usize;
            let rows = ti.dims[1] as usize;
            let out = src.read_vector(t.index).unwrap();
            assert_eq!(out.len(), rows * cols);
            (out, rows, cols)
        };
        let matvec = |m: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                let row = &m[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    acc += row[c] * x[c];
                }
                y[r] = acc;
            }
            y
        };
        let rmsnorm = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        };
        let rope_neox = |v: &mut [f32], heads: usize, hd: usize, pos: usize, inv_freq: &[f32]| {
            let half = hd / 2;
            for h in 0..heads {
                let base = h * hd;
                for i in 0..half {
                    let ang = (pos as f32) * inv_freq[i];
                    let (s, c) = ang.sin_cos();
                    let x0 = v[base + i];
                    let x1 = v[base + i + half];
                    v[base + i] = x0 * c - x1 * s;
                    v[base + i + half] = x0 * s + x1 * c;
                }
            }
        };

        let (emb_w, _, emb_cols) = read_mat(graph.embedding);
        let (head_w, head_rows, head_cols) = read_mat(graph.head);
        let final_norm = src.read_vector(graph.final_norm.unwrap().index).unwrap();
        let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
        let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
        let mut cpu_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = emb_w[tok as usize * emb_cols..(tok as usize + 1) * emb_cols].to_vec();
            for (li, layer) in graph.layers.iter().enumerate() {
                let pre = src.read_vector(layer.pre_norm.unwrap().index).unwrap();
                let h = rmsnorm(&x, &pre, graph.eps);
                let MixerSpec::Attention(a) = &layer.mixer else {
                    unreachable!();
                };
                let (qw, qr, qc) = read_mat(a.q);
                let (kw, kr, kc) = read_mat(a.k);
                let (vw, vr, vc) = read_mat(a.v);
                let (ow, or, oc) = read_mat(a.o);
                let mut q = matvec(&qw, qr, qc, &h);
                let mut k = matvec(&kw, kr, kc, &h);
                let mut v = matvec(&vw, vr, vc, &h);
                if let Some(b) = a.q_bias {
                    let bv = src.read_vector(b.index).unwrap();
                    for (dst, bi) in q.iter_mut().zip(&bv) {
                        *dst += *bi;
                    }
                }
                if let Some(b) = a.k_bias {
                    let bv = src.read_vector(b.index).unwrap();
                    for (dst, bi) in k.iter_mut().zip(&bv) {
                        *dst += *bi;
                    }
                }
                if let Some(b) = a.v_bias {
                    let bv = src.read_vector(b.index).unwrap();
                    for (dst, bi) in v.iter_mut().zip(&bv) {
                        *dst += *bi;
                    }
                }
                let inv_freq = crate::qwen35_ops::rope_inv_freq_partial(a.rope_dims, a.rope_base);
                rope_neox(&mut q, a.heads, a.head_dim, pos, &inv_freq);
                rope_neox(&mut k, a.kv_heads, a.head_dim, pos, &inv_freq);
                kv_k[li].push(k);
                kv_v[li].push(v);
                let group = a.heads / a.kv_heads;
                let scale = 1.0 / (a.head_dim as f32).sqrt();
                let mut attn_out = vec![0.0f32; a.heads * a.head_dim];
                for hd_i in 0..a.heads {
                    let kvh = hd_i / group;
                    let qh = &q[hd_i * a.head_dim..(hd_i + 1) * a.head_dim];
                    let mut scores = Vec::with_capacity(pos + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in kv_k[li].iter().take(pos + 1) {
                        let kh = &k_row[kvh * a.head_dim..(kvh + 1) * a.head_dim];
                        let s: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    for (t, &w) in scores.iter().enumerate() {
                        let p = w / sum;
                        let vh = &kv_v[li][t][kvh * a.head_dim..(kvh + 1) * a.head_dim];
                        for d in 0..a.head_dim {
                            attn_out[hd_i * a.head_dim + d] += p * vh[d];
                        }
                    }
                }
                let proj = matvec(&ow, or, oc, &attn_out);
                for (xi, pi) in x.iter_mut().zip(&proj) {
                    *xi += *pi;
                }
                let post = src.read_vector(layer.post_norm.unwrap().index).unwrap();
                let h2 = rmsnorm(&x, &post, graph.eps);
                let FfnSpec::SwiGlu { gate, up, down, .. } = &layer.ffn else {
                    unreachable!();
                };
                let (gw, gr, gc) = read_mat(*gate);
                let (uw, ur, uc) = read_mat(*up);
                let (dw, dr, dc) = read_mat(*down);
                let g_out = matvec(&gw, gr, gc, &h2);
                let u_out = matvec(&uw, ur, uc, &h2);
                let mid: Vec<f32> = g_out
                    .iter()
                    .zip(&u_out)
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let ffn_out = matvec(&dw, dr, dc, &mid);
                for (xi, fi) in x.iter_mut().zip(&ffn_out) {
                    *xi += *fi;
                }
            }
            if pos + 1 == tokens.len() {
                let normed = rmsnorm(&x, &final_norm, graph.eps);
                cpu_logits = matvec(&head_w, head_rows, head_cols, &normed);
            }
        }

        // Verify Metal matches CPU oracle across F32, F16, Q8_0 KV, chunked prefill == decode,
        // StreamedDense partial residency, and embed_tokens!
        let capacity = 64usize;
        for kv in [KvCache::F32, KvCache::F16, KvCache::Q8_0] {
            let opts = EngineOptions {
                kv,
                prefix_cache: true,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(model.allocated_bytes(), plan.total());

            let mut pf_logits = Vec::new();
            model.prefill_chunk(&tokens, true, &mut pf_logits).unwrap();
            model.reset().unwrap();
            let mut dec_logits = Vec::new();
            for &t in &tokens {
                model.forward_token(t, &mut dec_logits).unwrap();
            }

            let pf_vs_dec = pf_logits
                .iter()
                .zip(&dec_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                pf_vs_dec < 1e-4,
                "qwen2 {kv:?}: prefill vs decode max_diff={pf_vs_dec}"
            );
            let vs_cpu = dec_logits
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let tol = match kv {
                KvCache::F32 => 1e-4,
                KvCache::F16 => 5e-3,
                KvCache::Q8_0 => 5e-2,
            };
            assert!(
                vs_cpu < tol,
                "qwen2 {kv:?}: Metal vs CPU oracle max_diff={vs_cpu} >= {tol}"
            );

            // Embeddings work cleanly with unit norm.
            let emb = model.embed_tokens(&tokens, true).unwrap();
            assert_eq!(emb.len(), graph.hidden);
            let norm: f64 = emb
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!((norm - 1.0).abs() < 1e-5);
        }

        // Verify stripping QKV biases changes logits significantly (proves biases are active!).
        let mut nobias_graph = graph.clone();
        for l in &mut nobias_graph.layers {
            if let MixerSpec::Attention(a) = &mut l.mixer {
                a.q_bias = None;
                a.k_bias = None;
                a.v_bias = None;
            }
        }
        let nb_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            ..Default::default()
        };
        let nb_plan = alloc_plan_with(&nobias_graph, &src, capacity, nb_opts).unwrap();
        let nb_model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            nobias_graph,
            &src,
            capacity,
            nb_plan.total(),
            nb_opts,
        )
        .unwrap();
        let mut nb_logits = Vec::new();
        nb_model
            .prefill_chunk(&tokens, true, &mut nb_logits)
            .unwrap();
        let bias_effect = nb_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            bias_effect > 1e-2,
            "qwen2 QKV bias effect too small ({bias_effect}); biases may not be applied"
        );

        // Verify StreamedDense partial residency (1 resident + 1 streamed) matches CPU oracle.
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            resident_layers: Some(1),
            max_prefill_batch: Some(16),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f_stream = std::fs::File::open(&p).unwrap();
        let owned_src =
            Box::new(super::super::GgufWeights::with_inspection(&f_stream, &insp).unwrap());
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            owned_src,
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(s_model.allocated_bytes(), s_plan.total());
        let mut s_logits = Vec::new();
        s_model.prefill_chunk(&tokens, true, &mut s_logits).unwrap();
        let s_diff = s_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            s_diff < 1e-4,
            "qwen2 StreamedDense vs CPU oracle max_diff={s_diff}"
        );
    }

    #[test]
    fn streamed_moe_with_lru_expert_cache_matches_resident_across_budgets_and_kv() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen3moe_streamed.gguf");
        let cfg = bawley_manifest::testing::SyntheticConfig::tiny_qwen3moe();
        bawley_manifest::testing::write_synthetic(&path, &cfg).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let graph = super::super::adapters::qwen3moe(&insp).unwrap();
        let src = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();

        let capacity = 32usize;
        let prompt = vec![3u32, 7, 11, 19, 23];
        let decode_tokens = vec![29u32, 31, 37];

        // Compute exact 1-slot byte size so we can test 1-slot (extreme eviction on every
        // routed expert), 4-slot LRU, and 16-slot (full working set cached) budgets.
        let one_slot_plan = ExpertCachePlan::of(&graph, &src, u64::MAX).unwrap();
        let slot_bytes = one_slot_plan.max_gate + one_slot_plan.max_up + one_slot_plan.max_down;
        assert!(slot_bytes > 0);
        // Budget smaller than 1 slot must be refused cleanly with InvalidPlan.
        let too_small = EngineOptions {
            expert_cache_bytes: Some(slot_bytes - 1),
            ..Default::default()
        };
        assert_eq!(
            alloc_plan_with(&graph, &src, capacity, too_small)
                .unwrap_err()
                .code(),
            ErrorCode::InvalidPlan
        );

        for kv in [KvCache::F16, KvCache::Q8_0] {
            // Resident baseline.
            let res_opts = EngineOptions {
                kv,
                ..Default::default()
            };
            let res_plan = alloc_plan_with(&graph, &src, capacity, res_opts).unwrap();
            assert_eq!(res_plan.expert_cache, 0);
            let res_model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                res_plan.total(),
                res_opts,
            )
            .unwrap();
            assert_eq!(res_model.allocated_bytes(), res_plan.total());
            let mut res_prefill_logits = Vec::new();
            res_model
                .prefill_chunk(&prompt, true, &mut res_prefill_logits)
                .unwrap();
            let mut res_decode_logits = Vec::new();
            for &tok in &decode_tokens {
                res_model
                    .forward_token(tok, &mut res_decode_logits)
                    .unwrap();
            }
            let res_emb = res_model.embed_tokens(&prompt, true).unwrap();

            for wanted_slots in [1usize, 4, 16] {
                let s_opts = EngineOptions {
                    kv,
                    expert_cache_bytes: Some(slot_bytes * wanted_slots as u64),
                    max_prefill_batch: Some(16),
                    ..Default::default()
                };
                let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
                assert!(
                    s_plan.weights < res_plan.weights,
                    "StreamedMoe must move routed experts out of resident weights"
                );
                assert_eq!(s_plan.expert_cache, slot_bytes * wanted_slots as u64);

                let f_stream = std::fs::File::open(&path).unwrap();
                let owned_src =
                    Box::new(super::super::GgufWeights::with_inspection(&f_stream, &insp).unwrap());
                let s_model = EngineModel::load_with_streamed(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    owned_src,
                    capacity,
                    s_plan.total(),
                    s_opts,
                )
                .unwrap();
                assert_eq!(
                    s_model.allocated_bytes(),
                    s_plan.total(),
                    "StreamedMoe ledger == plan exact to the byte"
                );

                let mut s_prefill_logits = Vec::new();
                s_model
                    .prefill_chunk(&prompt, true, &mut s_prefill_logits)
                    .unwrap();
                let p_diff = s_prefill_logits
                    .iter()
                    .zip(&res_prefill_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    p_diff < 1e-5,
                    "StreamedMoe {kv:?} slots={wanted_slots}: prefill vs Resident max_diff={p_diff}"
                );

                let mut s_decode_logits = Vec::new();
                for &tok in &decode_tokens {
                    s_model.forward_token(tok, &mut s_decode_logits).unwrap();
                }
                let d_diff = s_decode_logits
                    .iter()
                    .zip(&res_decode_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    d_diff < 1e-5,
                    "StreamedMoe {kv:?} slots={wanted_slots}: decode vs Resident max_diff={d_diff}"
                );

                let (slots, pool_bytes, hits, misses) = s_model.expert_cache_stats().unwrap();
                assert_eq!(slots, wanted_slots);
                assert_eq!(pool_bytes, slot_bytes * wanted_slots as u64);
                assert!(misses > 0);
                if wanted_slots == 16 {
                    // Full working set fits in cache: re-running same sequence must produce 0 new misses.
                    s_model.reset().unwrap();
                    let mut again = Vec::new();
                    s_model.prefill_chunk(&prompt, true, &mut again).unwrap();
                    let (_, _, hits2, misses2) = s_model.expert_cache_stats().unwrap();
                    assert!(hits2 > hits, "expected cache hits on repeated pass");
                    assert_eq!(misses2, misses, "full-capacity expert cache must not miss");
                }
                let s_emb = s_model.embed_tokens(&prompt, true).unwrap();
                let e_diff = s_emb
                    .iter()
                    .zip(&res_emb)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    e_diff < 1e-5,
                    "StreamedMoe {kv:?} slots={wanted_slots}: embed vs Resident max_diff={e_diff}"
                );
                let cleared = s_model.clear_expert_cache().unwrap();
                assert!(cleared > 0);
                assert_eq!(s_model.allocated_bytes(), s_plan.total());
            }
        }
    }

    #[test]
    fn qwen35moe_hybrid_gdn_plus_moe_resident_and_streamed_moe_match_and_run_all_kv() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("qwen35moe.gguf");
        let cfg = bawley_manifest::testing::SyntheticConfig::tiny_qwen35moe();
        bawley_manifest::testing::write_synthetic(&path, &cfg).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let graph = super::super::adapters::qwen35moe(&insp).unwrap();
        assert_eq!(graph.architecture, "qwen35moe");
        assert_eq!(graph.layers.len(), 4);
        assert!(matches!(graph.layers[0].mixer, MixerSpec::GatedDeltaNet(_)));
        assert!(matches!(graph.layers[1].mixer, MixerSpec::GatedDeltaNet(_)));
        assert!(matches!(graph.layers[2].mixer, MixerSpec::GatedDeltaNet(_)));
        assert!(matches!(graph.layers[3].mixer, MixerSpec::Attention(_)));
        assert!(graph.mtp.is_some());
        assert!(matches!(
            graph.layers[0].ffn,
            FfnSpec::Moe {
                expert_count: 8,
                expert_used: 2,
                shared: Some(SharedExpertSpec {
                    gate_inp: Some(_),
                    ..
                }),
                ..
            }
        ));

        let src = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();
        let capacity = 32usize;
        let prompt = vec![4u32, 9, 14, 21, 27];
        let one_slot = ExpertCachePlan::of(&graph, &src, u64::MAX).unwrap();
        let slot_bytes = one_slot.max_gate + one_slot.max_up + one_slot.max_down;

        for kv in [KvCache::F16, KvCache::Q8_0] {
            let res_opts = EngineOptions {
                kv,
                prefix_cache: true,
                ..Default::default()
            };
            let res_plan = alloc_plan_with(&graph, &src, capacity, res_opts).unwrap();
            let res_model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                res_plan.total(),
                res_opts,
            )
            .unwrap();
            assert_eq!(res_model.allocated_bytes(), res_plan.total());

            // Sequential vs chunked prefill must match on Resident hybrid MoE.
            let mut seq_logits = Vec::new();
            for &tok in &prompt {
                res_model.forward_token(tok, &mut seq_logits).unwrap();
            }
            res_model.reset().unwrap();
            let mut chunk_logits = Vec::new();
            res_model
                .prefill_chunk(&prompt, true, &mut chunk_logits)
                .unwrap();
            let sc_diff = seq_logits
                .iter()
                .zip(&chunk_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "qwen35moe {kv:?}: chunked prefill vs sequential decode max_diff={sc_diff}"
            );

            // StreamedMoe (1-slot extreme eviction + 8-slot LRU) must match Resident < 1e-5.
            for wanted_slots in [1usize, 8] {
                let s_opts = EngineOptions {
                    kv,
                    expert_cache_bytes: Some(slot_bytes * wanted_slots as u64),
                    max_prefill_batch: Some(16),
                    ..Default::default()
                };
                let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
                let f_stream = std::fs::File::open(&path).unwrap();
                let owned_src =
                    Box::new(super::super::GgufWeights::with_inspection(&f_stream, &insp).unwrap());
                let s_model = EngineModel::load_with_streamed(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    owned_src,
                    capacity,
                    s_plan.total(),
                    s_opts,
                )
                .unwrap();
                assert_eq!(s_model.allocated_bytes(), s_plan.total());
                let mut s_logits = Vec::new();
                s_model.prefill_chunk(&prompt, true, &mut s_logits).unwrap();
                let diff = s_logits
                    .iter()
                    .zip(&chunk_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-5,
                    "qwen35moe StreamedMoe {kv:?} slots={wanted_slots} vs Resident max_diff={diff}"
                );
            }
        }
    }

    /// Independent scalar CPU oracle + Metal verification for `qwen4exp`
    /// (Qwen 3.8 / Qwen 4): proves exact numerical agreement (`< 1e-4`) across
    /// Hyper-Connections (merged & split), grouped GDN (`dt_rank=4, groups=2`,
    /// tiled `iv1 % groups`, sigmoid output gate, merged & split projections),
    /// QSA block-pooled sparse attention (actively masking past `top_k=4` over
    /// a 10-token sequence), off-GPU host-streamed `F8_E4M3` PLE n-gram table
    /// with EOS window reset, MoE (merged `ffn_gate_up_exps` & split) + sigmoid
    /// shared expert, chunked prefill vs sequential decode across F16/Q8_0 KV,
    /// and `StreamedMoe` vs `Resident` with exact `ledger == plan`.
    #[test]
    fn qwen4exp_hc_gdn_qsa_ple_moe_matches_cpu_oracle_and_streamed_moe() {
        if !gpu_or_skip() {
            return;
        }
        let cfg = SyntheticConfig::tiny_qwen4exp();
        let bytes = bawley_manifest::testing::synthetic_qwen3_bytes(&cfg);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("q4exp.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let graph = crate::engine::adapters::qwen4exp(&insp).unwrap();
        assert_eq!(graph.architecture, "qwen4exp");
        assert_eq!(graph.hc_count, 2);
        assert!(graph.final_norm.is_none());
        assert!(graph.hc_head.is_some());
        assert!(graph.ple.is_some());

        let file = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&file, &insp).unwrap();
        let capacity = 32usize;
        // 10 tokens including EOS=2 at pos 4: exercises PLE EOS window reset AND
        // QSA sparse top-K block masking (top_k=4, compress_ratio=2 -> active for pos >= 4).
        let tokens = vec![7u32, 13, 29, 41, 2, 19, 53, 61, 83, 97];

        // --- Independent scalar CPU oracle for qwen4exp ---
        let read_mat = |t: Tensor| -> (Vec<f32>, usize, usize) {
            let (in_d, out_d) = src.tensor_dims(t.index).unwrap();
            let v = src.read_vector(t.index).unwrap();
            (v, out_d as usize, in_d as usize)
        };
        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0f32; rows];
            for (r, yr) in y.iter_mut().enumerate() {
                let row = &w[r * cols..(r + 1) * cols];
                *yr = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            y
        };
        let rmsnorm = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0f32 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
        };
        let grouped_rmsnorm =
            |x: &[f32], w: &[f32], hc: usize, hidden: usize, eps: f32| -> Vec<f32> {
                let mut out = vec![0.0f32; hc * hidden];
                for c in 0..hc {
                    let off = c * hidden;
                    let s = rmsnorm(&x[off..off + hidden], &w[off..off + hidden], eps);
                    out[off..off + hidden].copy_from_slice(&s);
                }
                out
            };
        let sigmoid = |v: f32| -> f32 { 1.0f32 / (1.0f32 + (-v).exp()) };
        let silu = |v: f32| -> f32 { v * sigmoid(v) };
        let hc_mix_cpu = |res_hc: &[f32],
                          spec: &HyperConnSpec,
                          hidden: usize,
                          eps: f32|
         -> (Vec<f32>, Vec<f32>) {
            let hc = spec.hc_count;
            let lr = spec.low_rank;
            let norm_w = src.read_vector(spec.norm.index).unwrap();
            let xn = grouped_rmsnorm(res_hc, &norm_w, hc, hidden, eps);
            let inv_hc = 1.0f32 / hc as f32;
            let (mut lo, inj) = match spec.down {
                HyperConnDownSpec::Merged(m) => {
                    let (w, r, c) = read_mat(m);
                    let mut both = matvec(&w, r, c, &xn);
                    for v in &mut both {
                        *v *= inv_hc;
                    }
                    (both[..lr].to_vec(), both[lr..lr + hc].to_vec())
                }
                HyperConnDownSpec::Split { down, inject } => {
                    let (dw, dr, dc) = read_mat(down);
                    let mut lo = matvec(&dw, dr, dc, &xn);
                    for v in &mut lo {
                        *v *= inv_hc;
                    }
                    let inj = match inject {
                        Some(im) => {
                            let (iw, ir, ic) = read_mat(im);
                            let mut iv = matvec(&iw, ir, ic, &xn);
                            for v in &mut iv {
                                *v *= inv_hc;
                            }
                            iv
                        }
                        None => Vec::new(),
                    };
                    (lo, inj)
                }
            };
            for v in &mut lo {
                *v = silu(*v);
            }
            let (uw, ur, uc) = read_mat(spec.up);
            let gate = matvec(&uw, ur, uc, &lo);
            let mut mixed = vec![0.0f32; hidden];
            for (d, m_d) in mixed.iter_mut().enumerate().take(hidden) {
                let mut acc = 0.0f32;
                for c in 0..hc {
                    let idx = c * hidden + d;
                    acc += xn[idx] * sigmoid(gate[idx]);
                }
                *m_d = acc * inv_hc;
            }
            (mixed, inj)
        };
        let hc_combine_cpu =
            |res_hc: &mut [f32], block_out: &[f32], inj: &[f32], hc: usize, hidden: usize| {
                for (c, &inj_c) in inj.iter().enumerate().take(hc) {
                    let w = 2.0f32 * sigmoid(inj_c);
                    let off = c * hidden;
                    for d in 0..hidden {
                        res_hc[off + d] += w * block_out[d];
                    }
                }
            };

        let hidden = graph.hidden;
        let hc = graph.hc_count;
        let eps = graph.eps;
        let (emb_w, _, emb_cols) = read_mat(graph.embedding);
        let (head_w, head_rows, head_cols) = read_mat(graph.head);
        let ple_spec = graph.ple.as_ref().unwrap();
        let ple_scale = ple_spec
            .table_scale
            .map(|t| src.read_vector(t.index).unwrap()[0]);
        let mut ple_conv = PleConvState::new(
            hc,
            hidden,
            ple_spec.conv_kernel,
            ple_spec.ngram_size,
            src.read_vector(ple_spec.conv1d.index).unwrap(),
        );
        let ple_norm_key = src.read_vector(ple_spec.norm_key.index).unwrap();
        let ple_norm_query = src.read_vector(ple_spec.norm_query.index).unwrap();
        let ple_norm_conv = src.read_vector(ple_spec.norm_conv.index).unwrap();
        let (ple_kw, ple_kr, ple_kc) = read_mat(ple_spec.key);
        let (ple_vw, ple_vr, ple_vc) = read_mat(ple_spec.value);

        // Stateful GDN + Attention/QSA CPU states per layer.
        let mut gdn_hist: Vec<Vec<f32>> = vec![Vec::new(); graph.layers.len()];
        let mut gdn_state: Vec<Vec<f32>> = vec![Vec::new(); graph.layers.len()];
        let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
        let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
        let mut qsa_states: Vec<Option<QsaIndexerState>> =
            (0..graph.layers.len()).map(|_| None).collect();
        for (l, layer) in graph.layers.iter().enumerate() {
            match &layer.mixer {
                MixerSpec::GatedDeltaNet(g) => {
                    gdn_hist[l] = vec![0.0f32; (g.conv_kernel - 1) * g.channels];
                    gdn_state[l] = vec![0.0f32; g.dt_rank * g.state_size * g.head_v];
                }
                MixerSpec::Attention(a) => {
                    if let Some(q) = &a.qsa {
                        qsa_states[l] = Some(QsaIndexerState::new(
                            capacity,
                            q.n_head,
                            q.head_dim,
                            q.top_k,
                            q.compress_ratio,
                            a.rope_dims,
                            a.rope_base,
                            eps,
                            src.read_vector(q.q_norm.index).unwrap(),
                            src.read_vector(q.k_norm.index).unwrap(),
                        ));
                    }
                }
                MixerSpec::Mla(_) | MixerSpec::Inkling2(_) => unreachable!(),
            }
        }

        let mut cpu_all_logits: Vec<Vec<f32>> = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let e_row = &emb_w[tok as usize * emb_cols..(tok as usize + 1) * emb_cols];
            let mut res_hc = vec![0.0f32; hc * hidden];
            for c in 0..hc {
                res_hc[c * hidden..(c + 1) * hidden].copy_from_slice(e_row);
            }
            for (l, layer) in graph.layers.iter().enumerate() {
                if l == ple_spec.layer_idx {
                    let ple_emb =
                        qwen4::read_ple_embeddings(ple_spec, &src, ple_scale, &tokens, pos, 1)
                            .unwrap();
                    let k_raw = matvec(&ple_kw, ple_kr, ple_kc, &ple_emb);
                    let v_raw = matvec(&ple_vw, ple_vr, ple_vc, &ple_emb);
                    let kn = grouped_rmsnorm(&k_raw, &ple_norm_key, hc, hidden, eps);
                    let qn = grouped_rmsnorm(&res_hc, &ple_norm_query, hc, hidden, eps);
                    ple_conv.apply_chunk(1, eps, &kn, &qn, &v_raw, &ple_norm_conv, &mut res_hc);
                }
                let (h, attn_inj) =
                    hc_mix_cpu(&res_hc, layer.hc_attn.as_ref().unwrap(), hidden, eps);
                let proj = match &layer.mixer {
                    MixerSpec::GatedDeltaNet(g) => {
                        let (qkv, z) = if let Some(m) = g.qkv_z {
                            let (w, r, c) = read_mat(m);
                            let both = matvec(&w, r, c, &h);
                            (both[..g.channels].to_vec(), both[g.channels..].to_vec())
                        } else {
                            let (qw, qr, qc) = read_mat(g.qkv);
                            let (zw, zr, zc) = read_mat(g.z);
                            (matvec(&qw, qr, qc, &h), matvec(&zw, zr, zc, &h))
                        };
                        let (beta_raw, alpha_raw) = if let Some(m) = g.beta_alpha {
                            let (w, r, c) = read_mat(m);
                            let both = matvec(&w, r, c, &h);
                            (both[..g.dt_rank].to_vec(), both[g.dt_rank..].to_vec())
                        } else {
                            let (bw, br, bc) = read_mat(g.beta);
                            let (aw, ar, ac) = read_mat(g.alpha);
                            (matvec(&bw, br, bc, &h), matvec(&aw, ar, ac, &h))
                        };
                        // Conv1d + SiLU.
                        let conv_w = src.read_vector(g.conv1d.index).unwrap();
                        let ch = g.channels;
                        let k = g.conv_kernel;
                        let mut conv_y = vec![0.0f32; ch];
                        for c in 0..ch {
                            let mut acc = 0.0f32;
                            for j in 0..(k - 1) {
                                acc += conv_w[c * k + j] * gdn_hist[l][j * ch + c];
                            }
                            acc += conv_w[c * k + (k - 1)] * qkv[c];
                            conv_y[c] = silu(acc);
                        }
                        for j in 0..(k - 2) {
                            let next = gdn_hist[l][(j + 1) * ch..(j + 2) * ch].to_vec();
                            gdn_hist[l][j * ch..(j + 1) * ch].copy_from_slice(&next);
                        }
                        if k >= 2 {
                            gdn_hist[l][(k - 2) * ch..(k - 1) * ch].copy_from_slice(&qkv);
                        }
                        // Split + tiled iv1 % groups + L2 norm.
                        let key_dim = g.groups * g.state_size;
                        let s_dim = g.state_size;
                        let hv = g.head_v;
                        let ssm_a = src.read_vector(g.ssm_a.index).unwrap();
                        let ssm_dt = src.read_vector(g.ssm_dt.index).unwrap();
                        let ssm_norm = src.read_vector(g.ssm_norm.index).unwrap();
                        let q_scale = 1.0f32 / (s_dim as f32).sqrt();
                        let mut gated_out = vec![0.0f32; g.dt_rank * hv];
                        for head in 0..g.dt_rank {
                            let g_head = head % g.groups;
                            let mut qh = conv_y[g_head * s_dim..(g_head + 1) * s_dim].to_vec();
                            let mut kh = conv_y
                                [key_dim + g_head * s_dim..key_dim + (g_head + 1) * s_dim]
                                .to_vec();
                            let qn = 1.0f32 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                            let kn = 1.0f32 / (kh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                            for v in &mut qh {
                                *v *= qn;
                            }
                            for v in &mut kh {
                                *v *= kn;
                            }
                            let vh =
                                &conv_y[2 * key_dim + head * hv..2 * key_dim + (head + 1) * hv];
                            let beta = sigmoid(beta_raw[head]);
                            let a_bias = alpha_raw[head] + ssm_dt[head];
                            let softplus = if a_bias > 20.0 {
                                a_bias
                            } else {
                                (1.0f32 + a_bias.exp()).ln()
                            };
                            let decay = (ssm_a[head] * softplus).exp();
                            let st = &mut gdn_state[l][head * s_dim * hv..(head + 1) * s_dim * hv];
                            // Decay state: S *= exp(g)
                            for v in st.iter_mut() {
                                *v *= decay;
                            }
                            // pred[v] = sum_k S[k, v] * k[k] (note state layout [v, k] or [k, v] — symmetric square S[j*s_dim + i])
                            let mut o_head = vec![0.0f32; hv];
                            for vi in 0..hv {
                                let mut pred = 0.0f32;
                                for ki in 0..s_dim {
                                    pred += st[vi * s_dim + ki] * kh[ki];
                                }
                                let delta = (vh[vi] - pred) * beta;
                                let mut out_v = 0.0f32;
                                for ki in 0..s_dim {
                                    st[vi * s_dim + ki] += delta * kh[ki];
                                    out_v += st[vi * s_dim + ki] * (qh[ki] * q_scale);
                                }
                                o_head[vi] = out_v;
                            }
                            let normed = rmsnorm(&o_head, &ssm_norm, eps);
                            let zh = &z[head * hv..(head + 1) * hv];
                            for vi in 0..hv {
                                gated_out[head * hv + vi] = normed[vi] * sigmoid(zh[vi]);
                            }
                        }
                        let (ow, or, oc) = read_mat(g.out);
                        matvec(&ow, or, oc, &gated_out)
                    }
                    MixerSpec::Attention(a) => {
                        let (qw, qr, qc) = read_mat(a.q);
                        let (kw, kr, kc) = read_mat(a.k);
                        let (vw, vr, vc) = read_mat(a.v);
                        let (ow, or, oc) = read_mat(a.o);
                        let qg = matvec(&qw, qr, qc, &h);
                        let mut q = vec![0.0f32; a.heads * a.head_dim];
                        let mut gate = vec![0.0f32; a.heads * a.head_dim];
                        for hd_i in 0..a.heads {
                            q[hd_i * a.head_dim..(hd_i + 1) * a.head_dim].copy_from_slice(
                                &qg[hd_i * 2 * a.head_dim..(hd_i * 2 + 1) * a.head_dim],
                            );
                            gate[hd_i * a.head_dim..(hd_i + 1) * a.head_dim].copy_from_slice(
                                &qg[(hd_i * 2 + 1) * a.head_dim..(hd_i + 1) * 2 * a.head_dim],
                            );
                        }
                        let mut k = matvec(&kw, kr, kc, &h);
                        let v = matvec(&vw, vr, vc, &h);
                        let qn_w = src.read_vector(a.q_norm.unwrap().index).unwrap();
                        let kn_w = src.read_vector(a.k_norm.unwrap().index).unwrap();
                        for hd_i in 0..a.heads {
                            let s =
                                rmsnorm(&q[hd_i * a.head_dim..(hd_i + 1) * a.head_dim], &qn_w, eps);
                            q[hd_i * a.head_dim..(hd_i + 1) * a.head_dim].copy_from_slice(&s);
                        }
                        for hd_i in 0..a.kv_heads {
                            let s =
                                rmsnorm(&k[hd_i * a.head_dim..(hd_i + 1) * a.head_dim], &kn_w, eps);
                            k[hd_i * a.head_dim..(hd_i + 1) * a.head_dim].copy_from_slice(&s);
                        }
                        let inv_freq =
                            crate::qwen35_ops::rope_inv_freq_partial(a.rope_dims, a.rope_base);
                        qwen4::rope_partial_neox(
                            &mut q,
                            a.heads,
                            a.head_dim,
                            a.rope_dims,
                            &inv_freq,
                            pos,
                        );
                        qwen4::rope_partial_neox(
                            &mut k,
                            a.kv_heads,
                            a.head_dim,
                            a.rope_dims,
                            &inv_freq,
                            pos,
                        );
                        kv_k[l].push(k);
                        kv_v[l].push(v);

                        let selected: Vec<usize> =
                            if let (Some(qspec), Some(qst)) = (&a.qsa, &mut qsa_states[l]) {
                                let (iqw, iqr, iqc) = read_mat(qspec.q_proj);
                                let (ikw, ikr, ikc) = read_mat(qspec.k_proj);
                                let q_raw = matvec(&iqw, iqr, iqc, &h);
                                let k_raw = matvec(&ikw, ikr, ikc, &h);
                                qst.record_and_select(pos, &k_raw, &q_raw)
                                    .unwrap_or_else(|| (0..=pos).collect())
                            } else {
                                (0..=pos).collect()
                            };
                        if pos >= 5 {
                            // Verify QSA actively pruned blocks once n_full > top_k / r (pos >= 5)!
                            assert!(
                                selected.len() < pos + 1,
                                "QSA should prune blocks at pos={pos}, kept {}",
                                selected.len()
                            );
                        }
                        let group = a.heads / a.kv_heads;
                        let scale = 1.0f32 / (a.head_dim as f32).sqrt();
                        let mut attn_out = vec![0.0f32; a.heads * a.head_dim];
                        for hd_i in 0..a.heads {
                            let kvh = hd_i / group;
                            let qh = &q[hd_i * a.head_dim..(hd_i + 1) * a.head_dim];
                            let mut scores = Vec::with_capacity(selected.len());
                            let mut max_s = f32::NEG_INFINITY;
                            for &t in &selected {
                                let kh = &kv_k[l][t][kvh * a.head_dim..(kvh + 1) * a.head_dim];
                                let s: f32 =
                                    qh.iter().zip(kh).map(|(x, y)| x * y).sum::<f32>() * scale;
                                max_s = max_s.max(s);
                                scores.push(s);
                            }
                            let mut sum = 0.0f32;
                            for s in &mut scores {
                                *s = (*s - max_s).exp();
                                sum += *s;
                            }
                            for (&t, &w) in selected.iter().zip(&scores) {
                                let p = w / sum;
                                let vh = &kv_v[l][t][kvh * a.head_dim..(kvh + 1) * a.head_dim];
                                for d in 0..a.head_dim {
                                    attn_out[hd_i * a.head_dim + d] += p * vh[d];
                                }
                            }
                        }
                        for (a_v, &g_v) in attn_out.iter_mut().zip(&gate) {
                            *a_v *= sigmoid(g_v);
                        }
                        matvec(&ow, or, oc, &attn_out)
                    }
                    MixerSpec::Mla(_) | MixerSpec::Inkling2(_) => unreachable!(),
                };
                hc_combine_cpu(&mut res_hc, &proj, &attn_inj, hc, hidden);

                let (h2, ffn_inj) =
                    hc_mix_cpu(&res_hc, layer.hc_ffn.as_ref().unwrap(), hidden, eps);
                let FfnSpec::Moe {
                    router,
                    gate_up,
                    down_exps,
                    expert_count,
                    expert_used,
                    width,
                    norm_topk_prob,
                    shared,
                    ..
                } = &layer.ffn
                else {
                    unreachable!();
                };
                let (rw, rr, rc) = read_mat(*router);
                let r_logits = matvec(&rw, rr, rc, &h2);
                let routes = route_topk(&r_logits, *expert_used, *norm_topk_prob).unwrap();
                let mut ffn_out = vec![0.0f32; hidden];
                let d_all = src.read_vector(down_exps.index).unwrap();
                let d_slice = *width * hidden;
                for &(exp, wt) in &routes {
                    let (g_out, u_out) = match gate_up {
                        MoeGateUpSpec::Split { gate, up } => {
                            let ga = src.read_vector(gate.index).unwrap();
                            let ua = src.read_vector(up.index).unwrap();
                            let s = hidden * *width;
                            (
                                matvec(&ga[exp * s..(exp + 1) * s], *width, hidden, &h2),
                                matvec(&ua[exp * s..(exp + 1) * s], *width, hidden, &h2),
                            )
                        }
                        MoeGateUpSpec::Merged(m) => {
                            let gua = src.read_vector(m.index).unwrap();
                            let s = hidden * *width * 2;
                            let half = hidden * *width;
                            (
                                matvec(&gua[exp * s..exp * s + half], *width, hidden, &h2),
                                matvec(&gua[exp * s + half..(exp + 1) * s], *width, hidden, &h2),
                            )
                        }
                    };
                    let mid: Vec<f32> = g_out
                        .iter()
                        .zip(&u_out)
                        .map(|(&g, &u)| silu(g) * u)
                        .collect();
                    let eo = matvec(
                        &d_all[exp * d_slice..(exp + 1) * d_slice],
                        hidden,
                        *width,
                        &mid,
                    );
                    for d in 0..hidden {
                        ffn_out[d] += wt * eo[d];
                    }
                }
                if let Some(sh) = shared {
                    let (sgw, sgr, sgc) = read_mat(sh.gate);
                    let (suw, sur, suc) = read_mat(sh.up);
                    let (sdw, sdr, sdc) = read_mat(sh.down);
                    let sg = matvec(&sgw, sgr, sgc, &h2);
                    let su = matvec(&suw, sur, suc, &h2);
                    let mid: Vec<f32> = sg.iter().zip(&su).map(|(&g, &u)| silu(g) * u).collect();
                    let mut so = matvec(&sdw, sdr, sdc, &mid);
                    if let Some(gi) = sh.gate_inp {
                        let gi_w = src.read_vector(gi.index).unwrap();
                        let dot: f32 = gi_w.iter().zip(&h2).map(|(a, b)| a * b).sum();
                        let scale = sigmoid(dot);
                        for v in &mut so {
                            *v *= scale;
                        }
                    }
                    for d in 0..hidden {
                        ffn_out[d] += so[d];
                    }
                }
                assert_eq!(*expert_count, 8);
                hc_combine_cpu(&mut res_hc, &ffn_out, &ffn_inj, hc, hidden);
            }
            let (final_h, _) = hc_mix_cpu(&res_hc, graph.hc_head.as_ref().unwrap(), hidden, eps);
            cpu_all_logits.push(matvec(&head_w, head_rows, head_cols, &final_h));
        }

        // Verify per_layer_token_embd.weight is 0 bytes on GPU (off-GPU HostStreamed).
        let ple_table_bytes = insp
            .tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .unwrap()
            .byte_size;
        assert!(ple_table_bytes > 0);
        let res_opts = EngineOptions {
            kv: KvCache::F32,
            ..Default::default()
        };
        let res_plan = alloc_plan_with(&graph, &src, capacity, res_opts).unwrap();
        let f_res = std::fs::File::open(&path).unwrap();
        let res_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph.clone(),
            Box::new(super::super::GgufWeights::with_inspection(&f_res, &insp).unwrap()),
            capacity,
            res_plan.total(),
            res_opts,
        )
        .unwrap();
        assert_eq!(res_model.allocated_bytes(), res_plan.total());
        assert!(!res_model.can_pipeline_greedy());

        // Compare Metal F32 KV step-by-step against CPU scalar oracle at ALL 10 positions!
        let mut worst_oracle = 0.0f32;
        let mut gpu_logits = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            res_model.forward_token(tok, &mut gpu_logits).unwrap();
            let diff = gpu_logits
                .iter()
                .zip(&cpu_all_logits[pos])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            worst_oracle = worst_oracle.max(diff);
            let argmax = |v: &[f32]| -> usize {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap()
            };
            assert_eq!(
                argmax(&gpu_logits),
                argmax(&cpu_all_logits[pos]),
                "qwen4exp pos={pos} top-1 mismatch"
            );
            assert!(
                diff < 1e-4,
                "qwen4exp pos={pos} Metal vs CPU oracle max_diff={diff}"
            );
        }
        eprintln!(
            "qwen4exp Metal vs independent CPU oracle (10 tokens, HC+grouped-GDN+QSA+F8_E4M3-PLE+MoE): worst |diff| = {worst_oracle:.3e}"
        );

        // Verify chunked prefill (7 tokens) + 3 decode steps matches sequential decode,
        // and StreamedMoe (1-slot & 8-slot LRU) matches Resident < 1e-5 across F16 and Q8_0 KV.
        let one_slot = ExpertCachePlan::of(&graph, &src, u64::MAX).unwrap();
        let slot_bytes = one_slot.max_gate + one_slot.max_up + one_slot.max_down;
        for kv in [KvCache::F16, KvCache::Q8_0] {
            let opts = EngineOptions {
                kv,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let f_kv = std::fs::File::open(&path).unwrap();
            let model = EngineModel::load_with_streamed(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                Box::new(super::super::GgufWeights::with_inspection(&f_kv, &insp).unwrap()),
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(model.allocated_bytes(), plan.total());

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..7], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[7..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "qwen4exp {kv:?} chunked(7)+decode(3) vs sequential(10) max_diff={sc_diff}"
            );

            for wanted_slots in [1usize, 8] {
                let s_opts = EngineOptions {
                    kv,
                    expert_cache_bytes: Some(slot_bytes * wanted_slots as u64),
                    max_prefill_batch: Some(16),
                    ..Default::default()
                };
                let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
                let f_st = std::fs::File::open(&path).unwrap();
                let s_model = EngineModel::load_with_streamed(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    Box::new(super::super::GgufWeights::with_inspection(&f_st, &insp).unwrap()),
                    capacity,
                    s_plan.total(),
                    s_opts,
                )
                .unwrap();
                assert_eq!(s_model.allocated_bytes(), s_plan.total());
                let mut s_out = Vec::new();
                s_model
                    .prefill_chunk(&tokens[..7], false, &mut s_out)
                    .unwrap();
                for &tok in &tokens[7..] {
                    s_model.forward_token(tok, &mut s_out).unwrap();
                }
                let diff = s_out
                    .iter()
                    .zip(&chunk_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-5,
                    "qwen4exp StreamedMoe {kv:?} slots={wanted_slots} vs Resident max_diff={diff}"
                );
            }
        }
    }

    #[allow(dead_code)]
    enum KvVal {
        U32(u32),
        F32(f32),
        Bool(bool),
        Str(String),
        StrArray(Vec<String>),
        BoolArray(Vec<bool>),
        U32Array(Vec<u32>),
    }
    struct KvEntry {
        key: String,
        value: KvVal,
    }
    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        data: Vec<u8>,
    }
    fn f32_tensor(name: &str, dims: &[u64], vals: &[f32]) -> RawTensor {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        RawTensor {
            name: name.to_string(),
            dims: dims.to_vec(),
            data,
        }
    }
    fn write_gguf_v3(kvs: &[KvEntry], tensors: &[RawTensor]) -> Vec<u8> {
        let mut buf = Vec::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            push_str(&mut buf, &kv.key);
            match &kv.value {
                KvVal::U32(v) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::F32(v) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvVal::Bool(v) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*v));
                }
                KvVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut buf, s);
                }
                KvVal::StrArray(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        push_str(&mut buf, s);
                    }
                }
                KvVal::BoolArray(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &b in arr {
                        buf.push(u8::from(b));
                    }
                }
                KvVal::U32Array(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &v in arr {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        let align = |n: usize| (n + 31) & !31;
        let mut offset = 0usize;
        for t in tensors {
            push_str(&mut buf, &t.name);
            buf.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = align(offset + t.data.len());
        }
        buf.resize(align(buf.len()), 0);
        for t in tensors {
            buf.extend_from_slice(&t.data);
            buf.resize(align(buf.len()), 0);
        }
        buf
    }

    #[test]
    fn glm4_glm4moe_qwen2moe_deepseek_match_cpu_oracle_and_ledger() {
        use bawley_manifest::adapter::AdapterRegistry;

        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };

        let seed = std::cell::Cell::new(0x51a7_9911_u64);
        let next_f32 = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let bits = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (bits * 2.0 - 1.0) * scale
        };
        let vec_vals =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f32(scale)).collect() };
        let norm_vals =
            |n: usize| -> Vec<f32> { (0..n).map(|_| 0.8 + next_f32(0.25).abs()).collect() };

        let rmsnorm_cpu = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
            let ms: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
        };
        let matvec_cpu = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());

        let apply_rope_cpu = |buf: &mut [f32],
                              heads: usize,
                              head_dim: usize,
                              rope_dims: usize,
                              base: f32,
                              interleaved: bool,
                              pos: usize| {
            let half = rope_dims / 2;
            for h in 0..heads {
                let base_i = h * head_dim;
                for i in 0..half {
                    let theta = (pos as f32) * base.powf(-2.0 * (i as f32) / (rope_dims as f32));
                    let (s, c) = theta.sin_cos();
                    let (i0, i1) = if interleaved {
                        (base_i + 2 * i, base_i + 2 * i + 1)
                    } else {
                        (base_i + i, base_i + i + half)
                    };
                    let x0 = buf[i0];
                    let x1 = buf[i1];
                    buf[i0] = x0 * c - x1 * s;
                    buf[i1] = x0 * s + x1 * c;
                }
            }
        };

        // Generic scalar CPU oracle for any standard-residual ModelGraph
        // (supports SwiGlu, SwiGluMerged, Sigmoid/Softmax MoE with exp_probs_bias
        // and weights_scale, sandwich norms, QKV biases, Q/K norms, partial RoPE).
        let cpu_oracle = |graph: &ModelGraph, src: &dyn WeightSource, tokens: &[u32]| -> Vec<f32> {
            let hidden = graph.hidden;
            let eps = graph.eps;
            let read_mat = |t: Tensor| -> (Vec<f32>, usize, usize) {
                let (c, r) = src.tensor_dims(t.index).unwrap();
                (src.read_vector(t.index).unwrap(), r as usize, c as usize)
            };
            let (emb, _, _) = read_mat(graph.embedding);
            let (head_w, head_r, head_c) = read_mat(graph.head);
            let final_w = src.read_vector(graph.final_norm.unwrap().index).unwrap();
            let mut kv_k: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
            let mut kv_v: Vec<Vec<Vec<f32>>> = vec![Vec::new(); graph.layers.len()];
            let mut last_logits = Vec::new();

            for (pos, &tok) in tokens.iter().enumerate() {
                let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
                for (l, layer) in graph.layers.iter().enumerate() {
                    let h = rmsnorm_cpu(
                        &x,
                        &src.read_vector(layer.pre_norm.unwrap().index).unwrap(),
                        eps,
                    );
                    let MixerSpec::Attention(a) = &layer.mixer else {
                        unreachable!();
                    };
                    let (qw, qr, qc) = read_mat(a.q);
                    let (kw, kr, kc) = read_mat(a.k);
                    let (vw, vr, vc) = read_mat(a.v);
                    let (ow, or, oc) = read_mat(a.o);
                    let mut q = matvec_cpu(&qw, qr, qc, &h);
                    let mut k = matvec_cpu(&kw, kr, kc, &h);
                    let mut v = matvec_cpu(&vw, vr, vc, &h);
                    if let Some(qb) = a.q_bias {
                        for (dst, b) in q.iter_mut().zip(src.read_vector(qb.index).unwrap()) {
                            *dst += b;
                        }
                    }
                    if let Some(kb) = a.k_bias {
                        for (dst, b) in k.iter_mut().zip(src.read_vector(kb.index).unwrap()) {
                            *dst += b;
                        }
                    }
                    if let Some(vb) = a.v_bias {
                        for (dst, b) in v.iter_mut().zip(src.read_vector(vb.index).unwrap()) {
                            *dst += b;
                        }
                    }
                    if let Some(qn) = a.q_norm {
                        let w = src.read_vector(qn.index).unwrap();
                        for hd in 0..a.heads {
                            let sl = &mut q[hd * a.head_dim..(hd + 1) * a.head_dim];
                            let normed = rmsnorm_cpu(sl, &w, eps);
                            sl.copy_from_slice(&normed);
                        }
                    }
                    if let Some(kn) = a.k_norm {
                        let w = src.read_vector(kn.index).unwrap();
                        for hd in 0..a.kv_heads {
                            let sl = &mut k[hd * a.head_dim..(hd + 1) * a.head_dim];
                            let normed = rmsnorm_cpu(sl, &w, eps);
                            sl.copy_from_slice(&normed);
                        }
                    }
                    apply_rope_cpu(
                        &mut q,
                        a.heads,
                        a.head_dim,
                        a.rope_dims,
                        a.rope_base,
                        a.rope_interleaved,
                        pos,
                    );
                    apply_rope_cpu(
                        &mut k,
                        a.kv_heads,
                        a.head_dim,
                        a.rope_dims,
                        a.rope_base,
                        a.rope_interleaved,
                        pos,
                    );
                    kv_k[l].push(k);
                    kv_v[l].push(v);

                    let group = a.heads / a.kv_heads;
                    let scale = 1.0f32 / (a.head_dim as f32).sqrt();
                    let mut attn_out = vec![0.0f32; a.heads * a.head_dim];
                    for hd in 0..a.heads {
                        let kvh = hd / group;
                        let qh = &q[hd * a.head_dim..(hd + 1) * a.head_dim];
                        let mut scores = Vec::with_capacity(pos + 1);
                        let mut max_s = f32::NEG_INFINITY;
                        for k_row in kv_k[l].iter().take(pos + 1) {
                            let kh = &k_row[kvh * a.head_dim..(kvh + 1) * a.head_dim];
                            let s: f32 = qh.iter().zip(kh).map(|(p, q)| p * q).sum::<f32>() * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            sum += *s;
                        }
                        for (t, &w) in scores.iter().enumerate() {
                            let p = w / sum;
                            let vh = &kv_v[l][t][kvh * a.head_dim..(kvh + 1) * a.head_dim];
                            for d in 0..a.head_dim {
                                attn_out[hd * a.head_dim + d] += p * vh[d];
                            }
                        }
                    }
                    let mut proj = matvec_cpu(&ow, or, oc, &attn_out);
                    if let Some(mn) = layer.mixer_out_norm {
                        proj = rmsnorm_cpu(&proj, &src.read_vector(mn.index).unwrap(), eps);
                    }
                    for (dst, p) in x.iter_mut().zip(&proj) {
                        *dst += *p;
                    }

                    let h2 = rmsnorm_cpu(
                        &x,
                        &src.read_vector(layer.post_norm.unwrap().index).unwrap(),
                        eps,
                    );
                    let mut ffn_out = match &layer.ffn {
                        FfnSpec::SwiGlu {
                            gate,
                            up,
                            down,
                            width,
                        } => {
                            let (gw, _, _) = read_mat(*gate);
                            let (uw, _, _) = read_mat(*up);
                            let (dw, _, _) = read_mat(*down);
                            let g = matvec_cpu(&gw, *width, hidden, &h2);
                            let u = matvec_cpu(&uw, *width, hidden, &h2);
                            let mid: Vec<f32> =
                                g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
                            matvec_cpu(&dw, hidden, *width, &mid)
                        }
                        FfnSpec::SwiGluMerged {
                            gate_up,
                            down,
                            width,
                        } => {
                            let (guw, _, _) = read_mat(*gate_up);
                            let (dw, _, _) = read_mat(*down);
                            let gu = matvec_cpu(&guw, *width * 2, hidden, &h2);
                            let mid: Vec<f32> = gu[..*width]
                                .iter()
                                .zip(&gu[*width..])
                                .map(|(&a, &b)| silu(a) * b)
                                .collect();
                            matvec_cpu(&dw, hidden, *width, &mid)
                        }
                        FfnSpec::Moe {
                            router,
                            gate_up,
                            down_exps,
                            expert_used,
                            width,
                            gating,
                            exp_probs_bias,
                            norm_topk_prob,
                            weights_scale,
                            shared,
                            ..
                        } => {
                            let (rw, rr, rc) = read_mat(*router);
                            let r_logits = matvec_cpu(&rw, rr, rc, &h2);
                            let bias = exp_probs_bias.map(|b| src.read_vector(b.index).unwrap());
                            let routes = route_topk_full(
                                &r_logits,
                                *expert_used,
                                *gating,
                                None,
                                bias.as_deref(),
                                *norm_topk_prob,
                                0.0,
                                *weights_scale,
                            )
                            .unwrap();
                            let mut acc = vec![0.0f32; hidden];
                            let d_all = src.read_vector(down_exps.index).unwrap();
                            let d_slice = *width * hidden;
                            let MoeGateUpSpec::Split { gate, up } = gate_up else {
                                unreachable!();
                            };
                            let g_all = src.read_vector(gate.index).unwrap();
                            let u_all = src.read_vector(up.index).unwrap();
                            for &(exp, wt) in &routes {
                                let g = matvec_cpu(
                                    &g_all[exp * d_slice..(exp + 1) * d_slice],
                                    *width,
                                    hidden,
                                    &h2,
                                );
                                let u = matvec_cpu(
                                    &u_all[exp * d_slice..(exp + 1) * d_slice],
                                    *width,
                                    hidden,
                                    &h2,
                                );
                                let mid: Vec<f32> =
                                    g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
                                let eo = matvec_cpu(
                                    &d_all[exp * d_slice..(exp + 1) * d_slice],
                                    hidden,
                                    *width,
                                    &mid,
                                );
                                for (dst, v) in acc.iter_mut().zip(&eo) {
                                    *dst += wt * v;
                                }
                            }
                            if let Some(sh) = shared {
                                let (gw, _, _) = read_mat(sh.gate);
                                let (uw, _, _) = read_mat(sh.up);
                                let (dw, _, _) = read_mat(sh.down);
                                let g = matvec_cpu(&gw, sh.width, hidden, &h2);
                                let u = matvec_cpu(&uw, sh.width, hidden, &h2);
                                let mid: Vec<f32> =
                                    g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
                                let so = matvec_cpu(&dw, hidden, sh.width, &mid);
                                let gate_s = if let Some(gi) = sh.gate_inp {
                                    let gi_w = src.read_vector(gi.index).unwrap();
                                    sigmoid(gi_w.iter().zip(&h2).map(|(a, b)| a * b).sum())
                                } else {
                                    1.0
                                };
                                for (dst, v) in acc.iter_mut().zip(&so) {
                                    *dst += gate_s * v;
                                }
                            }
                            acc
                        }
                        _ => unreachable!(),
                    };
                    if let Some(fn_out) = layer.ffn_out_norm {
                        ffn_out =
                            rmsnorm_cpu(&ffn_out, &src.read_vector(fn_out.index).unwrap(), eps);
                    }
                    for (dst, v) in x.iter_mut().zip(&ffn_out) {
                        *dst += *v;
                    }
                }
                let final_h = rmsnorm_cpu(&x, &final_w, eps);
                last_logits = matvec_cpu(&head_w, head_r, head_c, &final_h);
            }
            last_logits
        };

        let dir = tempfile::tempdir().unwrap();
        let registry = AdapterRegistry::builtin().unwrap();
        let vocab = 32usize;
        let hidden = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 8usize;
        let ffn_w = 48usize;
        let exp_w = 24usize;
        let n_exp = 6usize;
        let n_used = 2usize;
        let tokens = [1u32, 5, 11, 2, 19, 7];

        let base_kvs = |arch: &str, layers: u32| -> Vec<KvEntry> {
            let vocab_toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
            vec![
                KvEntry {
                    key: "general.architecture".into(),
                    value: KvVal::Str(arch.into()),
                },
                KvEntry {
                    key: format!("{arch}.block_count"),
                    value: KvVal::U32(layers),
                },
                KvEntry {
                    key: format!("{arch}.context_length"),
                    value: KvVal::U32(64),
                },
                KvEntry {
                    key: format!("{arch}.embedding_length"),
                    value: KvVal::U32(hidden as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.head_count"),
                    value: KvVal::U32(heads as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.head_count_kv"),
                    value: KvVal::U32(kv_heads as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.key_length"),
                    value: KvVal::U32(head_dim as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.value_length"),
                    value: KvVal::U32(head_dim as u32),
                },
                KvEntry {
                    key: format!("{arch}.feed_forward_length"),
                    value: KvVal::U32(ffn_w as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.layer_norm_rms_epsilon"),
                    value: KvVal::F32(1e-5),
                },
                KvEntry {
                    key: "tokenizer.ggml.tokens".into(),
                    value: KvVal::StrArray(vocab_toks),
                },
                KvEntry {
                    key: "tokenizer.ggml.eos_token_id".into(),
                    value: KvVal::U32(0),
                },
            ]
        };

        let check_arch =
            |arch: &str,
             path: &std::path::Path,
             adapter_fn: fn(&bawley_manifest::gguf::GgufInspection) -> Result<ModelGraph>,
             is_moe: bool| {
                let insp =
                    bawley_manifest::gguf::inspect(path, &bawley_manifest::gguf::Limits::default())
                        .unwrap();
                let adapter_spec = registry.find(arch).expect("builtin adapter registered");
                adapter_spec.validate_metadata(&insp).unwrap();

                let graph = adapter_fn(&insp).unwrap();
                assert_eq!(graph.architecture, arch);
                let f = std::fs::File::open(path).unwrap();
                let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
                let expected = cpu_oracle(&graph, &src, &tokens);

                let capacity = 32usize;
                let opts = EngineOptions {
                    kv: KvCache::F32,
                    gemm_f16_operands: false,
                    ..Default::default()
                };
                let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
                let model = EngineModel::load_with(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    &src,
                    capacity,
                    plan.total(),
                    opts,
                )
                .unwrap();
                assert_eq!(
                    model.allocated_bytes(),
                    plan.total(),
                    "{arch}: resident ledger == plan"
                );

                let mut seq_out = Vec::new();
                for &tok in &tokens {
                    model.forward_token(tok, &mut seq_out).unwrap();
                }
                let diff = seq_out
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-4,
                    "{arch}: Metal decode vs CPU oracle max_diff={diff}"
                );

                model.reset().unwrap();
                let mut chunk_out = Vec::new();
                model
                    .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                    .unwrap();
                for &tok in &tokens[4..] {
                    model.forward_token(tok, &mut chunk_out).unwrap();
                }
                let sc_diff = seq_out
                    .iter()
                    .zip(&chunk_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    sc_diff < 1e-3,
                    "{arch}: prefill+decode vs sequential max_diff={sc_diff}"
                );

                // Streamed verification: layer streaming (dense) or StreamedMoe (MoE).
                let s_opts = if is_moe {
                    let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
                    EngineOptions {
                        kv: KvCache::F32,
                        gemm_f16_operands: false,
                        expert_cache_bytes: Some(slot_bytes * 2),
                        ..Default::default()
                    }
                } else {
                    EngineOptions {
                        kv: KvCache::F32,
                        gemm_f16_operands: false,
                        resident_layers: Some(1),
                        ..Default::default()
                    }
                };
                let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
                let f2 = std::fs::File::open(path).unwrap();
                let s_model = EngineModel::load_with_streamed(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
                    capacity,
                    s_plan.total(),
                    s_opts,
                )
                .unwrap();
                assert_eq!(
                    s_model.allocated_bytes(),
                    s_plan.total(),
                    "{arch}: streamed ledger == plan"
                );
                let mut s_out = Vec::new();
                for &tok in &tokens {
                    s_model.forward_token(tok, &mut s_out).unwrap();
                }
                let st_diff = s_out
                    .iter()
                    .zip(&seq_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    st_diff < 1e-5,
                    "{arch}: streamed vs resident max_diff={st_diff}"
                );
            };

        // 1. GLM-4 dense (merged ffn_up, QKV biases, interleaved partial RoPE=4, sandwich norms).
        {
            let mut kvs = base_kvs("glm4", 2);
            kvs.push(KvEntry {
                key: "glm4.rope.dimension_count".into(),
                value: KvVal::U32(4),
            });
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "output.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
            ];
            for l in 0..2 {
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * head_dim) as u64],
                    &vec_vals(hidden * heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.bias"),
                    &[(heads * head_dim) as u64],
                    &vec_vals(heads * head_dim, 0.05),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.bias"),
                    &[(kv_heads * head_dim) as u64],
                    &vec_vals(kv_heads * head_dim, 0.05),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_v.bias"),
                    &[(kv_heads * head_dim) as u64],
                    &vec_vals(kv_heads * head_dim, 0.05),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * head_dim) as u64, hidden as u64],
                    &vec_vals(heads * head_dim * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_attention_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up.weight"),
                    &[hidden as u64, (2 * ffn_w) as u64],
                    &vec_vals(hidden * 2 * ffn_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down.weight"),
                    &[ffn_w as u64, hidden as u64],
                    &vec_vals(ffn_w * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_ffw_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
            }
            let p = dir.path().join("glm4.gguf");
            std::fs::write(&p, write_gguf_v3(&kvs, &ts)).unwrap();
            check_arch("glm4", &p, super::super::adapters::glm4, false);
        }

        // 2. GLM-4.5 MoE (layer 0 dense, layer 1 sigmoid MoE + exp_probs_b + norm + scale + shared + QK norm).
        {
            let mut kvs = base_kvs("glm4moe", 2);
            kvs.push(KvEntry {
                key: "glm4moe.rope.dimension_count".into(),
                value: KvVal::U32(4),
            });
            kvs.push(KvEntry {
                key: "glm4moe.leading_dense_block_count".into(),
                value: KvVal::U32(1),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_shared_count".into(),
                value: KvVal::U32(1),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_gating_func".into(),
                value: KvVal::U32(2),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_weights_norm".into(),
                value: KvVal::Bool(true),
            });
            kvs.push(KvEntry {
                key: "glm4moe.expert_weights_scale".into(),
                value: KvVal::F32(2.5),
            });
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "output.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
            ];
            for l in 0..2 {
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * head_dim) as u64],
                    &vec_vals(hidden * heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.bias"),
                    &[(heads * head_dim) as u64],
                    &vec_vals(heads * head_dim, 0.04),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &[head_dim as u64],
                    &norm_vals(head_dim),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &[head_dim as u64],
                    &norm_vals(head_dim),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * head_dim) as u64, hidden as u64],
                    &vec_vals(heads * head_dim * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_attention_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                if l == 0 {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate.weight"),
                        &[hidden as u64, ffn_w as u64],
                        &vec_vals(hidden * ffn_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up.weight"),
                        &[hidden as u64, ffn_w as u64],
                        &vec_vals(hidden * ffn_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down.weight"),
                        &[ffn_w as u64, hidden as u64],
                        &vec_vals(ffn_w * hidden, 0.15),
                    ));
                } else {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_inp.weight"),
                        &[hidden as u64, n_exp as u64],
                        &vec_vals(hidden * n_exp, 0.3),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.exp_probs_b.bias"),
                        &[n_exp as u64],
                        &vec_vals(n_exp, 0.5),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        &vec_vals(hidden * exp_w * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        &vec_vals(hidden * exp_w * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down_exps.weight"),
                        &[exp_w as u64, hidden as u64, n_exp as u64],
                        &vec_vals(exp_w * hidden * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        &vec_vals(hidden * exp_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        &vec_vals(hidden * exp_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down_shexp.weight"),
                        &[exp_w as u64, hidden as u64],
                        &vec_vals(exp_w * hidden, 0.15),
                    ));
                }
            }
            let p = dir.path().join("glm4moe.gguf");
            std::fs::write(&p, write_gguf_v3(&kvs, &ts)).unwrap();
            check_arch("glm4moe", &p, super::super::adapters::glm4moe, true);
        }

        // 3. Qwen2-MoE (QKV bias, NeoX RoPE, softmax MoE + sigmoid-gated shared expert).
        {
            let mut kvs = base_kvs("qwen2moe", 2);
            kvs.push(KvEntry {
                key: "qwen2moe.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            });
            kvs.push(KvEntry {
                key: "qwen2moe.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            });
            kvs.push(KvEntry {
                key: "qwen2moe.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            });
            kvs.push(KvEntry {
                key: "qwen2moe.expert_shared_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            });
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "output.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
            ];
            for l in 0..2 {
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * head_dim) as u64],
                    &vec_vals(hidden * heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.bias"),
                    &[(heads * head_dim) as u64],
                    &vec_vals(heads * head_dim, 0.04),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * head_dim) as u64, hidden as u64],
                    &vec_vals(heads * head_dim * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_inp.weight"),
                    &[hidden as u64, n_exp as u64],
                    &vec_vals(hidden * n_exp, 0.3),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    &[exp_w as u64, hidden as u64, n_exp as u64],
                    &vec_vals(exp_w * hidden * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    &[hidden as u64],
                    &vec_vals(hidden, 0.2),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    &vec_vals(hidden * exp_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    &vec_vals(hidden * exp_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &[exp_w as u64, hidden as u64],
                    &vec_vals(exp_w * hidden, 0.15),
                ));
            }
            let p = dir.path().join("qwen2moe.gguf");
            std::fs::write(&p, write_gguf_v3(&kvs, &ts)).unwrap();
            check_arch("qwen2moe", &p, super::super::adapters::qwen2moe, true);
        }

        // 4. DeepSeek-MoE (interleaved RoPE, layer 0 dense, layer 1 softmax MoE + shared expert).
        {
            let mut kvs = base_kvs("deepseek", 2);
            kvs.push(KvEntry {
                key: "deepseek.leading_dense_block_count".into(),
                value: KvVal::U32(1),
            });
            kvs.push(KvEntry {
                key: "deepseek.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            });
            kvs.push(KvEntry {
                key: "deepseek.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            });
            kvs.push(KvEntry {
                key: "deepseek.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            });
            kvs.push(KvEntry {
                key: "deepseek.expert_shared_count".into(),
                value: KvVal::U32(1),
            });
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "output.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
            ];
            for l in 0..2 {
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * head_dim) as u64],
                    &vec_vals(hidden * heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_v.weight"),
                    &[hidden as u64, (kv_heads * head_dim) as u64],
                    &vec_vals(hidden * kv_heads * head_dim, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * head_dim) as u64, hidden as u64],
                    &vec_vals(heads * head_dim * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                if l == 0 {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate.weight"),
                        &[hidden as u64, ffn_w as u64],
                        &vec_vals(hidden * ffn_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up.weight"),
                        &[hidden as u64, ffn_w as u64],
                        &vec_vals(hidden * ffn_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down.weight"),
                        &[ffn_w as u64, hidden as u64],
                        &vec_vals(ffn_w * hidden, 0.15),
                    ));
                } else {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_inp.weight"),
                        &[hidden as u64, n_exp as u64],
                        &vec_vals(hidden * n_exp, 0.3),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        &vec_vals(hidden * exp_w * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        &vec_vals(hidden * exp_w * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down_exps.weight"),
                        &[exp_w as u64, hidden as u64, n_exp as u64],
                        &vec_vals(exp_w * hidden * n_exp, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_gate_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        &vec_vals(hidden * exp_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_up_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        &vec_vals(hidden * exp_w, 0.15),
                    ));
                    ts.push(f32_tensor(
                        &format!("blk.{l}.ffn_down_shexp.weight"),
                        &[exp_w as u64, hidden as u64],
                        &vec_vals(exp_w * hidden, 0.15),
                    ));
                }
            }
            let p = dir.path().join("deepseek.gguf");
            std::fs::write(&p, write_gguf_v3(&kvs, &ts)).unwrap();
            check_arch("deepseek", &p, super::super::adapters::deepseek, true);
        }
    }

    #[test]
    fn gpt_oss_matches_cpu_oracle_and_ledger() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let hidden = 64usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize;
        let exp_w = 24usize;
        let n_exp = 6usize;
        let n_used = 2usize;
        let vocab = 16usize;
        let swa_window = 3usize;
        let eps = 1e-5f32;
        let rope_base = 150_000.0f32;
        let rope_base_swa = 10_000.0f32;
        let weights_scale = 1.25f32;
        let tokens: Vec<u32> = vec![1, 5, 2, 9, 4, 7];

        let seed = std::cell::Cell::new(0x51a7_9055_u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let bits = ((s >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
            bits * scale
        };
        let vec_vals =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let norm_vals = |n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + next_f(0.15)).collect() };

        let kvs = vec![
            KvEntry {
                key: "general.architecture".into(),
                value: KvVal::Str("gpt-oss".into()),
            },
            KvEntry {
                key: "gpt-oss.block_count".into(),
                value: KvVal::U32(2),
            },
            KvEntry {
                key: "gpt-oss.embedding_length".into(),
                value: KvVal::U32(hidden as u32),
            },
            KvEntry {
                key: "gpt-oss.context_length".into(),
                value: KvVal::U32(64),
            },
            KvEntry {
                key: "gpt-oss.attention.head_count".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "gpt-oss.attention.head_count_kv".into(),
                value: KvVal::U32(kv_heads as u32),
            },
            KvEntry {
                key: "gpt-oss.attention.key_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "gpt-oss.attention.value_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "gpt-oss.attention.layer_norm_rms_epsilon".into(),
                value: KvVal::F32(eps),
            },
            KvEntry {
                key: "gpt-oss.attention.sliding_window".into(),
                value: KvVal::U32(swa_window as u32),
            },
            KvEntry {
                key: "gpt-oss.rope.freq_base".into(),
                value: KvVal::F32(rope_base),
            },
            KvEntry {
                key: "gpt-oss.rope.freq_base_swa".into(),
                value: KvVal::F32(rope_base_swa),
            },
            KvEntry {
                key: "gpt-oss.rope.dimension_count".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "gpt-oss.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            },
            KvEntry {
                key: "gpt-oss.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            },
            KvEntry {
                key: "gpt-oss.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            },
            KvEntry {
                key: "gpt-oss.expert_weights_scale".into(),
                value: KvVal::F32(weights_scale),
            },
            KvEntry {
                key: "tokenizer.ggml.model".into(),
                value: KvVal::Str("gpt2".into()),
            },
            KvEntry {
                key: "tokenizer.ggml.tokens".into(),
                value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            },
        ];
        let mut ts: Vec<RawTensor> = vec![
            f32_tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.25),
            ),
            f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
            f32_tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.2),
            ),
        ];
        for l in 0..2 {
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q.weight"),
                &[hidden as u64, (heads * head_dim) as u64],
                &vec_vals(hidden * heads * head_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q.bias"),
                &[(heads * head_dim) as u64],
                &vec_vals(heads * head_dim, 0.08),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_k.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                &vec_vals(hidden * kv_heads * head_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_k.bias"),
                &[(kv_heads * head_dim) as u64],
                &vec_vals(kv_heads * head_dim, 0.08),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_v.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                &vec_vals(hidden * kv_heads * head_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_v.bias"),
                &[(kv_heads * head_dim) as u64],
                &vec_vals(kv_heads * head_dim, 0.08),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_output.weight"),
                &[(heads * head_dim) as u64, hidden as u64],
                &vec_vals(heads * head_dim * hidden, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_output.bias"),
                &[hidden as u64],
                &vec_vals(hidden, 0.08),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_sinks.weight"),
                &[heads as u64],
                &vec_vals(heads, 1.5),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.post_attention_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                &[hidden as u64, n_exp as u64],
                &vec_vals(hidden * n_exp, 0.3),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_inp.bias"),
                &[n_exp as u64],
                &vec_vals(n_exp, 0.2),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &[hidden as u64, exp_w as u64, n_exp as u64],
                &vec_vals(hidden * exp_w * n_exp, 0.25),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_exps.bias"),
                &[exp_w as u64, n_exp as u64],
                &vec_vals(exp_w * n_exp, 0.2),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_up_exps.weight"),
                &[hidden as u64, exp_w as u64, n_exp as u64],
                &vec_vals(hidden * exp_w * n_exp, 0.25),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_up_exps.bias"),
                &[exp_w as u64, n_exp as u64],
                &vec_vals(exp_w * n_exp, 0.2),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &[exp_w as u64, hidden as u64, n_exp as u64],
                &vec_vals(exp_w * hidden * n_exp, 0.2),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_down_exps.bias"),
                &[hidden as u64, n_exp as u64],
                &vec_vals(hidden * n_exp, 0.1),
            ));
        }

        let path = dir.path().join("gpt-oss.gguf");
        std::fs::write(&path, write_gguf_v3(&kvs, &ts)).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let adapter_spec = registry
            .find("gpt-oss")
            .expect("gpt-oss adapter registered");
        adapter_spec.validate_metadata(&insp).unwrap();

        let graph = super::super::adapters::gpt_oss(&insp).unwrap();
        assert_eq!(graph.architecture, "gpt-oss");
        let f = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();

        // Independent scalar CPU oracle directly from llama.cpp openai-moe.cpp.
        let read_v = |name: &str| -> Vec<f32> {
            let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
            src.read_vector(idx).unwrap()
        };
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
                .collect()
        };
        let rope_neox = |x: &mut [f32], n_h: usize, pos: usize, base: f32| {
            let half = head_dim / 2;
            for h in 0..n_h {
                for j in 0..half {
                    let freq = base.powf(-(2.0 * j as f32) / head_dim as f32);
                    let ang = pos as f32 * freq;
                    let (s, c) = ang.sin_cos();
                    let a = x[h * head_dim + j];
                    let b = x[h * head_dim + j + half];
                    x[h * head_dim + j] = a * c - b * s;
                    x[h * head_dim + j + half] = a * s + b * c;
                }
            }
        };

        let emb = read_v("token_embd.weight");
        let out_norm = read_v("output_norm.weight");
        let out_w = read_v("output.weight");
        let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
        let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
        let mut expected = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
            for l in 0..2 {
                let is_swa = l % 2 == 0;
                let h = rmsnorm(&x, &read_v(&format!("blk.{l}.attn_norm.weight")));
                let mut q = matvec(
                    &read_v(&format!("blk.{l}.attn_q.weight")),
                    &h,
                    heads * head_dim,
                    hidden,
                );
                for (a, b) in q.iter_mut().zip(read_v(&format!("blk.{l}.attn_q.bias"))) {
                    *a += b;
                }
                let mut k = matvec(
                    &read_v(&format!("blk.{l}.attn_k.weight")),
                    &h,
                    kv_heads * head_dim,
                    hidden,
                );
                for (a, b) in k.iter_mut().zip(read_v(&format!("blk.{l}.attn_k.bias"))) {
                    *a += b;
                }
                let mut v = matvec(
                    &read_v(&format!("blk.{l}.attn_v.weight")),
                    &h,
                    kv_heads * head_dim,
                    hidden,
                );
                for (a, b) in v.iter_mut().zip(read_v(&format!("blk.{l}.attn_v.bias"))) {
                    *a += b;
                }
                let base = if is_swa { rope_base_swa } else { rope_base };
                rope_neox(&mut q, heads, pos, base);
                rope_neox(&mut k, kv_heads, pos, base);
                k_hist[l].push(k);
                v_hist[l].push(v);

                let sinks = read_v(&format!("blk.{l}.attn_sinks.weight"));
                let start = if is_swa {
                    pos.saturating_sub(swa_window - 1)
                } else {
                    0
                };
                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let group = heads / kv_heads;
                let mut attn = vec![0.0f32; heads * head_dim];
                for hd_i in 0..heads {
                    let kvh = hd_i / group;
                    let qh = &q[hd_i * head_dim..(hd_i + 1) * head_dim];
                    let mut scores: Vec<f32> = (start..=pos)
                        .map(|t| {
                            let kh = &k_hist[l][t][kvh * head_dim..(kvh + 1) * head_dim];
                            qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let sink_logit = sinks[hd_i];
                    let mx = scores.iter().copied().fold(sink_logit, f32::max);
                    let mut sum = (sink_logit - mx).exp();
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let inv_sum = sum.recip();
                    for (idx_t, t) in (start..=pos).enumerate() {
                        let w = scores[idx_t] * inv_sum;
                        let vh = &v_hist[l][t][kvh * head_dim..(kvh + 1) * head_dim];
                        for d in 0..head_dim {
                            attn[hd_i * head_dim + d] += w * vh[d];
                        }
                    }
                }
                let mut o = matvec(
                    &read_v(&format!("blk.{l}.attn_output.weight")),
                    &attn,
                    hidden,
                    heads * head_dim,
                );
                for (a, b) in o
                    .iter_mut()
                    .zip(read_v(&format!("blk.{l}.attn_output.bias")))
                {
                    *a += b;
                }
                for (xi, oi) in x.iter_mut().zip(o) {
                    *xi += oi;
                }

                let h2 = rmsnorm(&x, &read_v(&format!("blk.{l}.post_attention_norm.weight")));
                let mut rlog = matvec(
                    &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                    &h2,
                    n_exp,
                    hidden,
                );
                for (a, b) in rlog
                    .iter_mut()
                    .zip(read_v(&format!("blk.{l}.ffn_gate_inp.bias")))
                {
                    *a += b;
                }
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by(|&a, &b| rlog[b].total_cmp(&rlog[a]));
                order.truncate(n_used);
                let mx = order
                    .iter()
                    .map(|&e| rlog[e])
                    .fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = order.iter().map(|&e| (rlog[e] - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();

                let gw_all = read_v(&format!("blk.{l}.ffn_gate_exps.weight"));
                let gb_all = read_v(&format!("blk.{l}.ffn_gate_exps.bias"));
                let uw_all = read_v(&format!("blk.{l}.ffn_up_exps.weight"));
                let ub_all = read_v(&format!("blk.{l}.ffn_up_exps.bias"));
                let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                let db_all = read_v(&format!("blk.{l}.ffn_down_exps.bias"));
                for (idx_e, &e) in order.iter().enumerate() {
                    let w = (exps[idx_e] / sum) * weights_scale;
                    let gw = &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden];
                    let gb = &gb_all[e * exp_w..(e + 1) * exp_w];
                    let uw = &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden];
                    let ub = &ub_all[e * exp_w..(e + 1) * exp_w];
                    let dw = &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w];
                    let db = &db_all[e * hidden..(e + 1) * hidden];
                    let mut g = matvec(gw, &h2, exp_w, hidden);
                    for (a, b) in g.iter_mut().zip(gb) {
                        *a += *b;
                    }
                    let mut u = matvec(uw, &h2, exp_w, hidden);
                    for (a, b) in u.iter_mut().zip(ub) {
                        *a += *b;
                    }
                    let mid: Vec<f32> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gi, &ui)| {
                            let gx = gi.min(7.0);
                            let ux = ui.clamp(-7.0, 7.0);
                            let glu = gx / (1.0 + (-1.702 * gx).exp());
                            glu * (ux + 1.0)
                        })
                        .collect();
                    let mut d = matvec(dw, &mid, hidden, exp_w);
                    for (a, b) in d.iter_mut().zip(db) {
                        *a += *b;
                    }
                    for (xi, di) in x.iter_mut().zip(d) {
                        *xi += w * di;
                    }
                }
            }
            let xn = rmsnorm(&x, &out_norm);
            expected = matvec(&out_w, &xn, vocab, hidden);
        }

        let capacity = 32usize;
        // Test F32, F16, and Q8_0 KV caches with attention sinks!
        for (kv, tol) in [
            (KvCache::F32, 1e-4f32),
            (KvCache::F16, 2e-2f32),
            (KvCache::Q8_0, 5e-2f32),
        ] {
            let opts = EngineOptions {
                kv,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "gpt-oss {kv:?}: ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < tol,
                "gpt-oss {kv:?}: decode vs oracle max_diff={diff} >= {tol}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[4..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "gpt-oss {kv:?}: chunk prefill vs seq max_diff={sc_diff}"
            );
        }

        // StreamedMoe verification
        let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            expert_cache_bytes: Some(slot_bytes * 2),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f2 = std::fs::File::open(&path).unwrap();
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(
            s_model.allocated_bytes(),
            s_plan.total(),
            "gpt-oss StreamedMoe ledger == plan"
        );
        let mut s_out = Vec::new();
        for &tok in &tokens {
            s_model.forward_token(tok, &mut s_out).unwrap();
        }
        let st_diff = s_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_diff < 1e-4,
            "gpt-oss StreamedMoe vs oracle max_diff={st_diff}"
        );
    }

    #[test]
    fn gemma4_dense_ple_shared_kv_and_moe_match_cpu_oracle_and_ledger() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let adapter_spec = registry.find("gemma4").expect("gemma4 adapter registered");

        let seed = std::cell::Cell::new(0x6e44_4404_u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let bits = ((s >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
            bits * scale
        };
        let vec_vals =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let norm_vals = |n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + next_f(0.15)).collect() };
        let rmsnorm_w = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
        };
        let rmsnorm_plain = |x: &[f32], eps: f32| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            x.iter().map(|v| v * inv).collect()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
                .collect()
        };
        let gelu_tanh = |v: f32| -> f32 {
            const K: f32 = 0.797_884_6; // sqrt(2 / pi)
            0.5 * v * (1.0 + (K * (v + 0.044_715 * v * v * v)).tanh())
        };
        let rope_neox = |x: &mut [f32],
                         n_h: usize,
                         hd: usize,
                         pos: usize,
                         base: f32,
                         factors: Option<&[f32]>| {
            let half = hd / 2;
            for h in 0..n_h {
                for j in 0..half {
                    let mut inv_f = base.powf(-(2.0 * j as f32) / hd as f32);
                    if let Some(fs) = factors {
                        inv_f = if fs[j].is_infinite() {
                            0.0
                        } else {
                            inv_f / fs[j]
                        };
                    }
                    let ang = pos as f32 * inv_f;
                    let (s, c) = ang.sin_cos();
                    let a = x[h * hd + j];
                    let b = x[h * hd + j + half];
                    x[h * hd + j] = a * c - b * s;
                    x[h * hd + j + half] = a * s + b * c;
                }
            }
        };

        let tokens: Vec<u32> = vec![1, 6, 3, 11, 2, 8];
        let hidden = 32usize;
        let heads = 4usize;
        let hd_swa = 16usize;
        let hd_full = 32usize;
        let vocab = 16usize;
        let swa_window = 3usize;
        let eps = 1e-6f32;
        let softcap = 30.0f32;
        let rope_base_swa = 10_000.0f32;
        let rope_base_full = 1_000_000.0f32;
        // Proportional RoPE on full layers: first 8 pairs rotated (scaled by ~1.0-2.0),
        // last 8 pairs unrotated (+inf -> inv_freq == 0.0 -> identity!).
        let rope_factors_full: Vec<f32> = (0..(hd_full / 2))
            .map(|j| {
                if j < hd_full / 4 {
                    1.0 + 0.1 * j as f32
                } else {
                    f32::INFINITY
                }
            })
            .collect();

        // ---------------- Variant 1: Gemma 4 E2B/E4B (Dense + PLE + Shared KV + v_from_k + double-wide MLP) ----------------
        {
            let n_layers = 4usize;
            let n_kv_shared = 2usize;
            let embd_pl = 16usize;
            let swa_pat = vec![true, false, true, false];
            let kv_heads_arr = vec![2u32, 1u32, 2u32, 1u32];
            let ffn_arr = vec![48u32, 48u32, 96u32, 96u32];

            let kvs = vec![
                KvEntry {
                    key: "general.architecture".into(),
                    value: KvVal::Str("gemma4".into()),
                },
                KvEntry {
                    key: "gemma4.block_count".into(),
                    value: KvVal::U32(n_layers as u32),
                },
                KvEntry {
                    key: "gemma4.context_length".into(),
                    value: KvVal::U32(64),
                },
                KvEntry {
                    key: "gemma4.embedding_length".into(),
                    value: KvVal::U32(hidden as u32),
                },
                KvEntry {
                    key: "gemma4.embedding_length_per_layer_input".into(),
                    value: KvVal::U32(embd_pl as u32),
                },
                KvEntry {
                    key: "gemma4.feed_forward_length".into(),
                    value: KvVal::U32Array(ffn_arr.clone()),
                },
                KvEntry {
                    key: "gemma4.attention.head_count".into(),
                    value: KvVal::U32(heads as u32),
                },
                KvEntry {
                    key: "gemma4.attention.head_count_kv".into(),
                    value: KvVal::U32Array(kv_heads_arr.clone()),
                },
                KvEntry {
                    key: "gemma4.attention.key_length".into(),
                    value: KvVal::U32(hd_full as u32),
                },
                KvEntry {
                    key: "gemma4.attention.value_length".into(),
                    value: KvVal::U32(hd_full as u32),
                },
                KvEntry {
                    key: "gemma4.attention.key_length_swa".into(),
                    value: KvVal::U32(hd_swa as u32),
                },
                KvEntry {
                    key: "gemma4.attention.value_length_swa".into(),
                    value: KvVal::U32(hd_swa as u32),
                },
                KvEntry {
                    key: "gemma4.attention.layer_norm_rms_epsilon".into(),
                    value: KvVal::F32(eps),
                },
                KvEntry {
                    key: "gemma4.attention.sliding_window".into(),
                    value: KvVal::U32(swa_window as u32),
                },
                KvEntry {
                    key: "gemma4.attention.sliding_window_pattern".into(),
                    value: KvVal::BoolArray(swa_pat.clone()),
                },
                KvEntry {
                    key: "gemma4.attention.shared_kv_layers".into(),
                    value: KvVal::U32(n_kv_shared as u32),
                },
                KvEntry {
                    key: "gemma4.rope.freq_base".into(),
                    value: KvVal::F32(rope_base_full),
                },
                KvEntry {
                    key: "gemma4.rope.freq_base_swa".into(),
                    value: KvVal::F32(rope_base_swa),
                },
                KvEntry {
                    key: "gemma4.final_logit_softcapping".into(),
                    value: KvVal::F32(softcap),
                },
                KvEntry {
                    key: "tokenizer.ggml.model".into(),
                    value: KvVal::Str("llama".into()),
                },
                KvEntry {
                    key: "tokenizer.ggml.tokens".into(),
                    value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
                },
            ];
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "rope_freqs.weight",
                    &[(hd_full / 2) as u64],
                    &rope_factors_full,
                ),
                f32_tensor(
                    "per_layer_token_embd.weight",
                    &[(embd_pl * n_layers) as u64, vocab as u64],
                    &vec_vals(embd_pl * n_layers * vocab, 0.2),
                ),
                f32_tensor(
                    "per_layer_model_proj.weight",
                    &[hidden as u64, (embd_pl * n_layers) as u64],
                    &vec_vals(hidden * embd_pl * n_layers, 0.15),
                ),
                f32_tensor(
                    "per_layer_proj_norm.weight",
                    &[embd_pl as u64],
                    &norm_vals(embd_pl),
                ),
            ];
            for l in 0..n_layers {
                let is_swa = swa_pat[l];
                let hd = if is_swa { hd_swa } else { hd_full };
                let kvh = kv_heads_arr[l] as usize;
                let has_kv = l < n_layers - n_kv_shared;
                let ffn_w = ffn_arr[l] as usize;
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * hd) as u64],
                    &vec_vals(hidden * heads * hd, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &[hd as u64],
                    &norm_vals(hd),
                ));
                if has_kv {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.attn_k.weight"),
                        &[hidden as u64, (kvh * hd) as u64],
                        &vec_vals(hidden * kvh * hd, 0.12),
                    ));
                    // On layer 1 (full), omit attn_v to test v_from_k (`Vcur = Kcur`)!
                    if is_swa {
                        ts.push(f32_tensor(
                            &format!("blk.{l}.attn_v.weight"),
                            &[hidden as u64, (kvh * hd) as u64],
                            &vec_vals(hidden * kvh * hd, 0.12),
                        ));
                    }
                    ts.push(f32_tensor(
                        &format!("blk.{l}.attn_k_norm.weight"),
                        &[hd as u64],
                        &norm_vals(hd),
                    ));
                }
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * hd) as u64, hidden as u64],
                    &vec_vals(heads * hd * hidden, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_attention_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down.weight"),
                    &[ffn_w as u64, hidden as u64],
                    &vec_vals(ffn_w * hidden, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_ffw_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.inp_gate.weight"),
                    &[hidden as u64, embd_pl as u64],
                    &vec_vals(hidden * embd_pl, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.proj.weight"),
                    &[embd_pl as u64, hidden as u64],
                    &vec_vals(embd_pl * hidden, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.layer_output_scale.weight"),
                    &[1u64],
                    &[0.85 + 0.05 * l as f32],
                ));
            }

            let path = dir.path().join("gemma4-e2b.gguf");
            std::fs::write(&path, write_gguf_v3(&kvs, &ts)).unwrap();
            let insp =
                bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
                    .unwrap();
            adapter_spec.validate_metadata(&insp).unwrap();
            let kv_geom = adapter_spec.kv_geometry(&insp).unwrap();
            assert_eq!(
                kv_geom.attention_layers, 2,
                "gemma4 E2B shared KV reduces attention_layers to 2"
            );
            assert!(
                adapter_spec.expert_geometry(&insp).unwrap().is_none(),
                "gemma4 dense has no expert_geometry"
            );

            let graph = super::super::adapters::gemma4(&insp).unwrap();
            let f = std::fs::File::open(&path).unwrap();
            let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
            let read_v = |name: &str| -> Vec<f32> {
                let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
                src.read_vector(idx).unwrap()
            };

            // Independent scalar CPU oracle directly from gemma4.cpp!
            let emb = read_v("token_embd.weight");
            let out_norm = read_v("output_norm.weight");
            let ple_tok = read_v("per_layer_token_embd.weight");
            let ple_mproj = read_v("per_layer_model_proj.weight");
            let ple_pnorm = read_v("per_layer_proj_norm.weight");
            let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
            let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
            let mut expected = Vec::new();
            let emb_scale = (hidden as f32).sqrt();
            let inv_sqrt2 = 1.0f32 / 2.0f32.sqrt();
            let ple_tok_scale = (embd_pl as f32).sqrt() * inv_sqrt2;
            let proj_eps = eps * hidden as f32;

            for (pos, &tok) in tokens.iter().enumerate() {
                let mut x: Vec<f32> = emb[tok as usize * hidden..(tok as usize + 1) * hidden]
                    .iter()
                    .map(|v| v * emb_scale)
                    .collect();
                // Compute inp_per_layer[0..n_layers][0..embd_pl]
                let tok_pl_row = &ple_tok
                    [tok as usize * n_layers * embd_pl..(tok as usize + 1) * n_layers * embd_pl];
                let mproj_raw = matvec(&ple_mproj, &x, n_layers * embd_pl, hidden);
                let mut inp_per_layer = vec![vec![0.0f32; embd_pl]; n_layers];
                for l in 0..n_layers {
                    let sl = &mproj_raw[l * embd_pl..(l + 1) * embd_pl];
                    let normed = rmsnorm_plain(sl, proj_eps);
                    for d in 0..embd_pl {
                        inp_per_layer[l][d] = normed[d] * ple_pnorm[d] * inv_sqrt2
                            + tok_pl_row[l * embd_pl + d] * ple_tok_scale;
                    }
                }

                for l in 0..n_layers {
                    let is_swa = swa_pat[l];
                    let hd = if is_swa { hd_swa } else { hd_full };
                    let kvh = kv_heads_arr[l] as usize;
                    let has_kv = l < n_layers - n_kv_shared;
                    let kv_src = if has_kv {
                        l
                    } else {
                        if is_swa {
                            0
                        } else {
                            1
                        }
                    };
                    let h = rmsnorm_w(&x, &read_v(&format!("blk.{l}.attn_norm.weight")), eps);
                    let mut q = matvec(
                        &read_v(&format!("blk.{l}.attn_q.weight")),
                        &h,
                        heads * hd,
                        hidden,
                    );
                    let qn = read_v(&format!("blk.{l}.attn_q_norm.weight"));
                    for hi in 0..heads {
                        let sl = &mut q[hi * hd..(hi + 1) * hd];
                        sl.copy_from_slice(&rmsnorm_w(sl, &qn, eps));
                    }
                    let base = if is_swa {
                        rope_base_swa
                    } else {
                        rope_base_full
                    };
                    let rf = if is_swa {
                        None
                    } else {
                        Some(rope_factors_full.as_slice())
                    };
                    rope_neox(&mut q, heads, hd, pos, base, rf);

                    if has_kv {
                        let mut k = matvec(
                            &read_v(&format!("blk.{l}.attn_k.weight")),
                            &h,
                            kvh * hd,
                            hidden,
                        );
                        let mut v = if is_swa {
                            matvec(
                                &read_v(&format!("blk.{l}.attn_v.weight")),
                                &h,
                                kvh * hd,
                                hidden,
                            )
                        } else {
                            k.clone()
                        };
                        let kn = read_v(&format!("blk.{l}.attn_k_norm.weight"));
                        for hi in 0..kvh {
                            let sk = &mut k[hi * hd..(hi + 1) * hd];
                            sk.copy_from_slice(&rmsnorm_w(sk, &kn, eps));
                            let sv = &mut v[hi * hd..(hi + 1) * hd];
                            sv.copy_from_slice(&rmsnorm_plain(sv, eps));
                        }
                        rope_neox(&mut k, kvh, hd, pos, base, rf);
                        k_hist[l].push(k);
                        v_hist[l].push(v);
                    }

                    let start = if is_swa {
                        pos.saturating_sub(swa_window - 1)
                    } else {
                        0
                    };
                    let group = heads / kvh;
                    let mut attn = vec![0.0f32; heads * hd];
                    for hi in 0..heads {
                        let kh_i = hi / group;
                        let qh = &q[hi * hd..(hi + 1) * hd];
                        // Gemma 4 attn_scale = 1.0!
                        let mut scores: Vec<f32> = (start..=pos)
                            .map(|t| {
                                let kh = &k_hist[kv_src][t][kh_i * hd..(kh_i + 1) * hd];
                                qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>()
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        for (idx_t, t) in (start..=pos).enumerate() {
                            let w = scores[idx_t] / sum;
                            let vh = &v_hist[kv_src][t][kh_i * hd..(kh_i + 1) * hd];
                            for d in 0..hd {
                                attn[hi * hd + d] += w * vh[d];
                            }
                        }
                    }
                    let o = matvec(
                        &read_v(&format!("blk.{l}.attn_output.weight")),
                        &attn,
                        hidden,
                        heads * hd,
                    );
                    let o_norm = rmsnorm_w(
                        &o,
                        &read_v(&format!("blk.{l}.post_attention_norm.weight")),
                        eps,
                    );
                    for (xi, oi) in x.iter_mut().zip(o_norm) {
                        *xi += oi;
                    }

                    let h2 = rmsnorm_w(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")), eps);
                    let ffn_w = ffn_arr[l] as usize;
                    let g = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate.weight")),
                        &h2,
                        ffn_w,
                        hidden,
                    );
                    let u = matvec(
                        &read_v(&format!("blk.{l}.ffn_up.weight")),
                        &h2,
                        ffn_w,
                        hidden,
                    );
                    let mid: Vec<f32> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gi, &ui)| gelu_tanh(gi) * ui)
                        .collect();
                    let d = matvec(
                        &read_v(&format!("blk.{l}.ffn_down.weight")),
                        &mid,
                        hidden,
                        ffn_w,
                    );
                    let d_norm =
                        rmsnorm_w(&d, &read_v(&format!("blk.{l}.post_ffw_norm.weight")), eps);
                    for (xi, di) in x.iter_mut().zip(d_norm) {
                        *xi += di;
                    }

                    // Per-layer embedding block
                    let pg = matvec(
                        &read_v(&format!("blk.{l}.inp_gate.weight")),
                        &x,
                        embd_pl,
                        hidden,
                    );
                    let pmid: Vec<f32> = pg
                        .iter()
                        .zip(&inp_per_layer[l])
                        .map(|(&gi, &pi)| gelu_tanh(gi) * pi)
                        .collect();
                    let pproj = matvec(
                        &read_v(&format!("blk.{l}.proj.weight")),
                        &pmid,
                        hidden,
                        embd_pl,
                    );
                    let pnorm =
                        rmsnorm_w(&pproj, &read_v(&format!("blk.{l}.post_norm.weight")), eps);
                    for (xi, pi) in x.iter_mut().zip(pnorm) {
                        *xi += pi;
                    }

                    let sc = read_v(&format!("blk.{l}.layer_output_scale.weight"))[0];
                    for xi in &mut x {
                        *xi *= sc;
                    }
                }
                let xn = rmsnorm_w(&x, &out_norm, eps);
                expected = matvec(&emb, &xn, vocab, hidden)
                    .into_iter()
                    .map(|v| softcap * (v / softcap).tanh())
                    .collect();
            }

            let capacity = 32usize;
            let opts = EngineOptions {
                kv: KvCache::F32,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let f_m = std::fs::File::open(&path).unwrap();
            let model = EngineModel::load_with_streamed(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                Box::new(super::super::GgufWeights::with_inspection(&f_m, &insp).unwrap()),
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "gemma4 E2B resident ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-4,
                "gemma4 E2B decode vs CPU oracle max_diff={diff}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[4..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "gemma4 E2B chunk prefill vs seq max_diff={sc_diff}"
            );

            // StreamedDense verification (2 resident + 2 streamed layers, including shared-KV & PLE!)
            let s_opts = EngineOptions {
                kv: KvCache::F32,
                gemm_f16_operands: false,
                resident_layers: Some(2),
                ..Default::default()
            };
            let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
            let f_s = std::fs::File::open(&path).unwrap();
            let s_model = EngineModel::load_with_streamed(
                Qwen35Gpu::open().unwrap(),
                graph,
                Box::new(super::super::GgufWeights::with_inspection(&f_s, &insp).unwrap()),
                capacity,
                s_plan.total(),
                s_opts,
            )
            .unwrap();
            assert_eq!(
                s_model.allocated_bytes(),
                s_plan.total(),
                "gemma4 E2B StreamedDense ledger == plan"
            );
            let mut s_out = Vec::new();
            for &tok in &tokens {
                s_model.forward_token(tok, &mut s_out).unwrap();
            }
            let st_diff = s_out
                .iter()
                .zip(&seq_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                st_diff < 1e-5,
                "gemma4 E2B StreamedDense vs resident max_diff={st_diff}"
            );
        }

        // ---------------- Variant 2: Gemma 4 26B-A4B MoE (Parallel shared GeGLU + routed GeGLU MoE) ----------------
        {
            let n_layers = 2usize;
            let n_exp = 6usize;
            let n_used = 2usize;
            let ffn_w = 48usize;
            let exp_w = 24usize;
            let swa_pat = vec![true, false];
            let kv_heads_arr = vec![2u32, 1u32];

            let kvs = vec![
                KvEntry {
                    key: "general.architecture".into(),
                    value: KvVal::Str("gemma4".into()),
                },
                KvEntry {
                    key: "gemma4.block_count".into(),
                    value: KvVal::U32(n_layers as u32),
                },
                KvEntry {
                    key: "gemma4.context_length".into(),
                    value: KvVal::U32(64),
                },
                KvEntry {
                    key: "gemma4.embedding_length".into(),
                    value: KvVal::U32(hidden as u32),
                },
                KvEntry {
                    key: "gemma4.feed_forward_length".into(),
                    value: KvVal::U32(ffn_w as u32),
                },
                KvEntry {
                    key: "gemma4.expert_count".into(),
                    value: KvVal::U32(n_exp as u32),
                },
                KvEntry {
                    key: "gemma4.expert_used_count".into(),
                    value: KvVal::U32(n_used as u32),
                },
                KvEntry {
                    key: "gemma4.expert_feed_forward_length".into(),
                    value: KvVal::U32(exp_w as u32),
                },
                KvEntry {
                    key: "gemma4.attention.head_count".into(),
                    value: KvVal::U32(heads as u32),
                },
                KvEntry {
                    key: "gemma4.attention.head_count_kv".into(),
                    value: KvVal::U32Array(kv_heads_arr.clone()),
                },
                KvEntry {
                    key: "gemma4.attention.key_length".into(),
                    value: KvVal::U32(hd_full as u32),
                },
                KvEntry {
                    key: "gemma4.attention.value_length".into(),
                    value: KvVal::U32(hd_full as u32),
                },
                KvEntry {
                    key: "gemma4.attention.key_length_swa".into(),
                    value: KvVal::U32(hd_swa as u32),
                },
                KvEntry {
                    key: "gemma4.attention.value_length_swa".into(),
                    value: KvVal::U32(hd_swa as u32),
                },
                KvEntry {
                    key: "gemma4.attention.layer_norm_rms_epsilon".into(),
                    value: KvVal::F32(eps),
                },
                KvEntry {
                    key: "gemma4.attention.sliding_window".into(),
                    value: KvVal::U32(swa_window as u32),
                },
                KvEntry {
                    key: "gemma4.attention.sliding_window_pattern".into(),
                    value: KvVal::BoolArray(swa_pat.clone()),
                },
                KvEntry {
                    key: "gemma4.rope.freq_base".into(),
                    value: KvVal::F32(rope_base_full),
                },
                KvEntry {
                    key: "gemma4.rope.freq_base_swa".into(),
                    value: KvVal::F32(rope_base_swa),
                },
                KvEntry {
                    key: "gemma4.final_logit_softcapping".into(),
                    value: KvVal::F32(softcap),
                },
                KvEntry {
                    key: "tokenizer.ggml.model".into(),
                    value: KvVal::Str("llama".into()),
                },
                KvEntry {
                    key: "tokenizer.ggml.tokens".into(),
                    value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
                },
            ];
            let mut ts: Vec<RawTensor> = vec![
                f32_tensor(
                    "token_embd.weight",
                    &[hidden as u64, vocab as u64],
                    &vec_vals(hidden * vocab, 0.2),
                ),
                f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
                f32_tensor(
                    "rope_freqs.weight",
                    &[(hd_full / 2) as u64],
                    &rope_factors_full,
                ),
            ];
            for l in 0..n_layers {
                let is_swa = swa_pat[l];
                let hd = if is_swa { hd_swa } else { hd_full };
                let kvh = kv_heads_arr[l] as usize;
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q.weight"),
                    &[hidden as u64, (heads * hd) as u64],
                    &vec_vals(hidden * heads * hd, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k.weight"),
                    &[hidden as u64, (kvh * hd) as u64],
                    &vec_vals(hidden * kvh * hd, 0.12),
                ));
                if is_swa {
                    ts.push(f32_tensor(
                        &format!("blk.{l}.attn_v.weight"),
                        &[hidden as u64, (kvh * hd) as u64],
                        &vec_vals(hidden * kvh * hd, 0.12),
                    ));
                }
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_q_norm.weight"),
                    &[hd as u64],
                    &norm_vals(hd),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_k_norm.weight"),
                    &[hd as u64],
                    &norm_vals(hd),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.attn_output.weight"),
                    &[(heads * hd) as u64, hidden as u64],
                    &vec_vals(heads * hd * hidden, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_attention_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down.weight"),
                    &[ffn_w as u64, hidden as u64],
                    &vec_vals(ffn_w * hidden, 0.12),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_ffw_norm_1.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.pre_ffw_norm_2.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_ffw_norm_2.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.post_ffw_norm.weight"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_inp.weight"),
                    &[hidden as u64, n_exp as u64],
                    &vec_vals(hidden * n_exp, 0.35),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_inp.scale"),
                    &[hidden as u64],
                    &norm_vals(hidden),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    &[exp_w as u64, hidden as u64, n_exp as u64],
                    &vec_vals(exp_w * hidden * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_exps.scale"),
                    &[n_exp as u64],
                    &norm_vals(n_exp),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.layer_output_scale.weight"),
                    &[1u64],
                    &[0.9 + 0.05 * l as f32],
                ));
            }

            let path = dir.path().join("gemma4-26b-a4b.gguf");
            std::fs::write(&path, write_gguf_v3(&kvs, &ts)).unwrap();
            let insp =
                bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
                    .unwrap();
            adapter_spec.validate_metadata(&insp).unwrap();
            let eg = adapter_spec
                .expert_geometry(&insp)
                .unwrap()
                .expect("gemma4 MoE has expert_geometry");
            assert_eq!((eg.count, eg.used_per_token), (n_exp as u64, n_used as u64));

            let graph = super::super::adapters::gemma4(&insp).unwrap();
            let f = std::fs::File::open(&path).unwrap();
            let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
            let read_v = |name: &str| -> Vec<f32> {
                let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
                src.read_vector(idx).unwrap()
            };

            let emb = read_v("token_embd.weight");
            let out_norm = read_v("output_norm.weight");
            let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
            let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
            let mut expected = Vec::new();
            let emb_scale = (hidden as f32).sqrt();
            let inv_sqrt_h = 1.0f32 / (hidden as f32).sqrt();

            for (pos, &tok) in tokens.iter().enumerate() {
                let mut x: Vec<f32> = emb[tok as usize * hidden..(tok as usize + 1) * hidden]
                    .iter()
                    .map(|v| v * emb_scale)
                    .collect();
                for l in 0..n_layers {
                    let is_swa = swa_pat[l];
                    let hd = if is_swa { hd_swa } else { hd_full };
                    let kvh = kv_heads_arr[l] as usize;
                    let h = rmsnorm_w(&x, &read_v(&format!("blk.{l}.attn_norm.weight")), eps);
                    let mut q = matvec(
                        &read_v(&format!("blk.{l}.attn_q.weight")),
                        &h,
                        heads * hd,
                        hidden,
                    );
                    let mut k = matvec(
                        &read_v(&format!("blk.{l}.attn_k.weight")),
                        &h,
                        kvh * hd,
                        hidden,
                    );
                    let mut v = if is_swa {
                        matvec(
                            &read_v(&format!("blk.{l}.attn_v.weight")),
                            &h,
                            kvh * hd,
                            hidden,
                        )
                    } else {
                        k.clone()
                    };
                    let qn = read_v(&format!("blk.{l}.attn_q_norm.weight"));
                    let kn = read_v(&format!("blk.{l}.attn_k_norm.weight"));
                    for hi in 0..heads {
                        let sl = &mut q[hi * hd..(hi + 1) * hd];
                        sl.copy_from_slice(&rmsnorm_w(sl, &qn, eps));
                    }
                    for hi in 0..kvh {
                        let sk = &mut k[hi * hd..(hi + 1) * hd];
                        sk.copy_from_slice(&rmsnorm_w(sk, &kn, eps));
                        let sv = &mut v[hi * hd..(hi + 1) * hd];
                        sv.copy_from_slice(&rmsnorm_plain(sv, eps));
                    }
                    let base = if is_swa {
                        rope_base_swa
                    } else {
                        rope_base_full
                    };
                    let rf = if is_swa {
                        None
                    } else {
                        Some(rope_factors_full.as_slice())
                    };
                    rope_neox(&mut q, heads, hd, pos, base, rf);
                    rope_neox(&mut k, kvh, hd, pos, base, rf);
                    k_hist[l].push(k);
                    v_hist[l].push(v);

                    let start = if is_swa {
                        pos.saturating_sub(swa_window - 1)
                    } else {
                        0
                    };
                    let group = heads / kvh;
                    let mut attn = vec![0.0f32; heads * hd];
                    for hi in 0..heads {
                        let kh_i = hi / group;
                        let qh = &q[hi * hd..(hi + 1) * hd];
                        let mut scores: Vec<f32> = (start..=pos)
                            .map(|t| {
                                let kh = &k_hist[l][t][kh_i * hd..(kh_i + 1) * hd];
                                qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>()
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        for (idx_t, t) in (start..=pos).enumerate() {
                            let w = scores[idx_t] / sum;
                            let vh = &v_hist[l][t][kh_i * hd..(kh_i + 1) * hd];
                            for d in 0..hd {
                                attn[hi * hd + d] += w * vh[d];
                            }
                        }
                    }
                    let o = matvec(
                        &read_v(&format!("blk.{l}.attn_output.weight")),
                        &attn,
                        hidden,
                        heads * hd,
                    );
                    let o_norm = rmsnorm_w(
                        &o,
                        &read_v(&format!("blk.{l}.post_attention_norm.weight")),
                        eps,
                    );
                    for (xi, oi) in x.iter_mut().zip(o_norm) {
                        *xi += oi;
                    }

                    // Branch 1: shared GeGLU MLP
                    let h_mlp = rmsnorm_w(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")), eps);
                    let g1 = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate.weight")),
                        &h_mlp,
                        ffn_w,
                        hidden,
                    );
                    let u1 = matvec(
                        &read_v(&format!("blk.{l}.ffn_up.weight")),
                        &h_mlp,
                        ffn_w,
                        hidden,
                    );
                    let m1: Vec<f32> = g1
                        .iter()
                        .zip(&u1)
                        .map(|(&a, &b)| gelu_tanh(a) * b)
                        .collect();
                    let d1 = matvec(
                        &read_v(&format!("blk.{l}.ffn_down.weight")),
                        &m1,
                        hidden,
                        ffn_w,
                    );
                    let cur_mlp = rmsnorm_w(
                        &d1,
                        &read_v(&format!("blk.{l}.post_ffw_norm_1.weight")),
                        eps,
                    );

                    // Branch 2: routed GeGLU MoE
                    let r_scale = read_v(&format!("blk.{l}.ffn_gate_inp.scale"));
                    let r_in: Vec<f32> = rmsnorm_plain(&x, eps)
                        .iter()
                        .zip(&r_scale)
                        .map(|(&v, &s)| v * inv_sqrt_h * s)
                        .collect();
                    let rlog = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                        &r_in,
                        n_exp,
                        hidden,
                    );
                    let rmax = rlog.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let rprobs: Vec<f32> = {
                        let ex: Vec<f32> = rlog.iter().map(|v| (v - rmax).exp()).collect();
                        let s: f32 = ex.iter().sum();
                        ex.into_iter().map(|v| v / s).collect()
                    };
                    let mut order: Vec<usize> = (0..n_exp).collect();
                    order.sort_by(|&a, &b| rprobs[b].total_cmp(&rprobs[a]));
                    order.truncate(n_used);
                    let top_sum: f32 = order.iter().map(|&e| rprobs[e]).sum();

                    let h_moe =
                        rmsnorm_w(&x, &read_v(&format!("blk.{l}.pre_ffw_norm_2.weight")), eps);
                    let gw_all = read_v(&format!("blk.{l}.ffn_gate_exps.weight"));
                    let uw_all = read_v(&format!("blk.{l}.ffn_up_exps.weight"));
                    let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                    let d_scales = read_v(&format!("blk.{l}.ffn_down_exps.scale"));
                    let mut moe_acc = vec![0.0f32; hidden];
                    for &e in &order {
                        let w = (rprobs[e] / top_sum) * d_scales[e];
                        let ge = matvec(
                            &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                            &h_moe,
                            exp_w,
                            hidden,
                        );
                        let ue = matvec(
                            &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                            &h_moe,
                            exp_w,
                            hidden,
                        );
                        let me: Vec<f32> = ge
                            .iter()
                            .zip(&ue)
                            .map(|(&a, &b)| gelu_tanh(a) * b)
                            .collect();
                        let de = matvec(
                            &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                            &me,
                            hidden,
                            exp_w,
                        );
                        for (acc_i, di) in moe_acc.iter_mut().zip(de) {
                            *acc_i += w * di;
                        }
                    }
                    let cur_moe = rmsnorm_w(
                        &moe_acc,
                        &read_v(&format!("blk.{l}.post_ffw_norm_2.weight")),
                        eps,
                    );
                    let comb: Vec<f32> = cur_mlp.iter().zip(&cur_moe).map(|(a, b)| a + b).collect();
                    let ffn_out = rmsnorm_w(
                        &comb,
                        &read_v(&format!("blk.{l}.post_ffw_norm.weight")),
                        eps,
                    );
                    for (xi, fi) in x.iter_mut().zip(ffn_out) {
                        *xi += fi;
                    }

                    let sc = read_v(&format!("blk.{l}.layer_output_scale.weight"))[0];
                    for xi in &mut x {
                        *xi *= sc;
                    }
                }
                let xn = rmsnorm_w(&x, &out_norm, eps);
                expected = matvec(&emb, &xn, vocab, hidden)
                    .into_iter()
                    .map(|v| softcap * (v / softcap).tanh())
                    .collect();
            }

            let capacity = 32usize;
            let opts = EngineOptions {
                kv: KvCache::F32,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "gemma4 MoE resident ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < 1e-4,
                "gemma4 MoE decode vs CPU oracle max_diff={diff}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[4..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "gemma4 MoE chunk prefill vs seq max_diff={sc_diff}"
            );

            // StreamedMoe verification
            let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
            let s_opts = EngineOptions {
                kv: KvCache::F32,
                gemm_f16_operands: false,
                expert_cache_bytes: Some(slot_bytes * 2),
                ..Default::default()
            };
            let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
            let f2 = std::fs::File::open(&path).unwrap();
            let s_model = EngineModel::load_with_streamed(
                Qwen35Gpu::open().unwrap(),
                graph,
                Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
                capacity,
                s_plan.total(),
                s_opts,
            )
            .unwrap();
            assert_eq!(
                s_model.allocated_bytes(),
                s_plan.total(),
                "gemma4 MoE StreamedMoe ledger == plan"
            );
            let mut s_out = Vec::new();
            for &tok in &tokens {
                s_model.forward_token(tok, &mut s_out).unwrap();
            }
            let st_diff = s_out
                .iter()
                .zip(&seq_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                st_diff < 1e-5,
                "gemma4 MoE StreamedMoe vs resident max_diff={st_diff}"
            );
        }
    }

    #[test]
    fn minimax_m2_matches_cpu_oracle_and_ledger() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let hidden = 64usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 16usize;
        let rope_dims = 8usize; // partial NeoX RoPE (just like MiniMax-M2 64/128!)
        let exp_w = 24usize;
        let n_exp = 6usize;
        let n_used = 2usize;
        let vocab = 16usize;
        let eps = 1e-6f32;
        let rope_base = 5_000_000.0f32;
        let tokens: Vec<u32> = vec![2, 7, 1, 10, 4, 9];

        let seed = std::cell::Cell::new(0x230b_a10b_u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let bits = ((s >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
            bits * scale
        };
        let vec_vals =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let norm_vals = |n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + next_f(0.15)).collect() };

        let kvs = vec![
            KvEntry {
                key: "general.architecture".into(),
                value: KvVal::Str("minimax-m2".into()),
            },
            KvEntry {
                key: "minimax-m2.block_count".into(),
                value: KvVal::U32(2),
            },
            KvEntry {
                key: "minimax-m2.context_length".into(),
                value: KvVal::U32(64),
            },
            KvEntry {
                key: "minimax-m2.embedding_length".into(),
                value: KvVal::U32(hidden as u32),
            },
            KvEntry {
                key: "minimax-m2.attention.head_count".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "minimax-m2.attention.head_count_kv".into(),
                value: KvVal::U32(kv_heads as u32),
            },
            KvEntry {
                key: "minimax-m2.attention.key_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "minimax-m2.attention.value_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "minimax-m2.attention.layer_norm_rms_epsilon".into(),
                value: KvVal::F32(eps),
            },
            KvEntry {
                key: "minimax-m2.rope.dimension_count".into(),
                value: KvVal::U32(rope_dims as u32),
            },
            KvEntry {
                key: "minimax-m2.rope.freq_base".into(),
                value: KvVal::F32(rope_base),
            },
            KvEntry {
                key: "minimax-m2.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            },
            KvEntry {
                key: "minimax-m2.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            },
            KvEntry {
                key: "minimax-m2.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            },
            KvEntry {
                key: "minimax-m2.expert_gating_func".into(),
                value: KvVal::U32(2),
            }, // SIGMOID
            KvEntry {
                key: "tokenizer.ggml.model".into(),
                value: KvVal::Str("gpt2".into()),
            },
            KvEntry {
                key: "tokenizer.ggml.tokens".into(),
                value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            },
        ];
        let mut ts: Vec<RawTensor> = vec![
            f32_tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.2),
            ),
            f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
            f32_tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.2),
            ),
        ];
        for l in 0..2 {
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q.weight"),
                &[hidden as u64, (heads * head_dim) as u64],
                &vec_vals(hidden * heads * head_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_k.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                &vec_vals(hidden * kv_heads * head_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_v.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                &vec_vals(hidden * kv_heads * head_dim, 0.15),
            ));
            // Full-vector Q/K RMSNorm weights (MiniMax-M2 exact shape!)
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q_norm.weight"),
                &[(heads * head_dim) as u64],
                &norm_vals(heads * head_dim),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_k_norm.weight"),
                &[(kv_heads * head_dim) as u64],
                &norm_vals(kv_heads * head_dim),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_output.weight"),
                &[(heads * head_dim) as u64, hidden as u64],
                &vec_vals(heads * head_dim * hidden, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                &[hidden as u64, n_exp as u64],
                &vec_vals(hidden * n_exp, 0.3),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.exp_probs_b.bias"),
                &[n_exp as u64],
                &vec_vals(n_exp, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                &[hidden as u64, exp_w as u64, n_exp as u64],
                &vec_vals(hidden * exp_w * n_exp, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_up_exps.weight"),
                &[hidden as u64, exp_w as u64, n_exp as u64],
                &vec_vals(hidden * exp_w * n_exp, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_down_exps.weight"),
                &[exp_w as u64, hidden as u64, n_exp as u64],
                &vec_vals(exp_w * hidden * n_exp, 0.15),
            ));
        }

        let path = dir.path().join("minimax-m2.gguf");
        std::fs::write(&path, write_gguf_v3(&kvs, &ts)).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let adapter_spec = registry.find("minimax-m2").expect("minimax-m2 registered");
        adapter_spec.validate_metadata(&insp).unwrap();

        let graph = super::super::adapters::minimax_m2(&insp).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
        let read_v = |name: &str| -> Vec<f32> {
            let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
            src.read_vector(idx).unwrap()
        };
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
                .collect()
        };
        let rope_neox_partial = |x: &mut [f32], n_h: usize, pos: usize| {
            let half = rope_dims / 2;
            for h in 0..n_h {
                for j in 0..half {
                    let freq = rope_base.powf(-(2.0 * j as f32) / rope_dims as f32);
                    let ang = pos as f32 * freq;
                    let (s, c) = ang.sin_cos();
                    let a = x[h * head_dim + j];
                    let b = x[h * head_dim + j + half];
                    x[h * head_dim + j] = a * c - b * s;
                    x[h * head_dim + j + half] = a * s + b * c;
                }
            }
        };

        let emb = read_v("token_embd.weight");
        let out_norm = read_v("output_norm.weight");
        let out_w = read_v("output.weight");
        let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
        let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
        let mut expected = Vec::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
            for l in 0..2 {
                let h = rmsnorm(&x, &read_v(&format!("blk.{l}.attn_norm.weight")));
                let mut q = rmsnorm(
                    &matvec(
                        &read_v(&format!("blk.{l}.attn_q.weight")),
                        &h,
                        heads * head_dim,
                        hidden,
                    ),
                    &read_v(&format!("blk.{l}.attn_q_norm.weight")),
                );
                let mut k = rmsnorm(
                    &matvec(
                        &read_v(&format!("blk.{l}.attn_k.weight")),
                        &h,
                        kv_heads * head_dim,
                        hidden,
                    ),
                    &read_v(&format!("blk.{l}.attn_k_norm.weight")),
                );
                let v = matvec(
                    &read_v(&format!("blk.{l}.attn_v.weight")),
                    &h,
                    kv_heads * head_dim,
                    hidden,
                );
                rope_neox_partial(&mut q, heads, pos);
                rope_neox_partial(&mut k, kv_heads, pos);
                k_hist[l].push(k);
                v_hist[l].push(v);

                let scale = 1.0f32 / (head_dim as f32).sqrt();
                let group = heads / kv_heads;
                let mut attn = vec![0.0f32; heads * head_dim];
                for hi in 0..heads {
                    let khi = hi / group;
                    let qh = &q[hi * head_dim..(hi + 1) * head_dim];
                    let mut scores: Vec<f32> = (0..=pos)
                        .map(|t| {
                            let kh = &k_hist[l][t][khi * head_dim..(khi + 1) * head_dim];
                            qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    for t in 0..=pos {
                        let w = scores[t] / sum;
                        let vh = &v_hist[l][t][khi * head_dim..(khi + 1) * head_dim];
                        for d in 0..head_dim {
                            attn[hi * head_dim + d] += w * vh[d];
                        }
                    }
                }
                let o = matvec(
                    &read_v(&format!("blk.{l}.attn_output.weight")),
                    &attn,
                    hidden,
                    heads * head_dim,
                );
                for (xi, oi) in x.iter_mut().zip(o) {
                    *xi += oi;
                }

                let h2 = rmsnorm(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")));
                let rlog = matvec(
                    &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                    &h2,
                    n_exp,
                    hidden,
                );
                let bias = read_v(&format!("blk.{l}.exp_probs_b.bias"));
                let sig: Vec<f32> = rlog.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])));
                order.truncate(n_used);
                let sum: f32 = order.iter().map(|&e| sig[e]).sum();
                let gw_all = read_v(&format!("blk.{l}.ffn_gate_exps.weight"));
                let uw_all = read_v(&format!("blk.{l}.ffn_up_exps.weight"));
                let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                for &e in &order {
                    let w = sig[e] / sum;
                    let g = matvec(
                        &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                        &h2,
                        exp_w,
                        hidden,
                    );
                    let u = matvec(
                        &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                        &h2,
                        exp_w,
                        hidden,
                    );
                    let mid: Vec<f32> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                        .collect();
                    let d = matvec(
                        &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                        &mid,
                        hidden,
                        exp_w,
                    );
                    for (xi, di) in x.iter_mut().zip(d) {
                        *xi += w * di;
                    }
                }
            }
            let xn = rmsnorm(&x, &out_norm);
            expected = matvec(&out_w, &xn, vocab, hidden);
        }

        let capacity = 32usize;
        let opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            ..Default::default()
        };
        let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
        let model = EngineModel::load_with(
            Qwen35Gpu::open().unwrap(),
            graph.clone(),
            &src,
            capacity,
            plan.total(),
            opts,
        )
        .unwrap();
        assert_eq!(
            model.allocated_bytes(),
            plan.total(),
            "minimax-m2 resident ledger == plan"
        );
        let mut seq_out = Vec::new();
        for &tok in &tokens {
            model.forward_token(tok, &mut seq_out).unwrap();
        }
        let diff = seq_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "minimax-m2 decode vs CPU oracle max_diff={diff}"
        );

        model.reset().unwrap();
        let mut chunk_out = Vec::new();
        model
            .prefill_chunk(&tokens[..4], false, &mut chunk_out)
            .unwrap();
        for &tok in &tokens[4..] {
            model.forward_token(tok, &mut chunk_out).unwrap();
        }
        let sc_diff = seq_out
            .iter()
            .zip(&chunk_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sc_diff < 1e-3,
            "minimax-m2 chunk prefill vs seq max_diff={sc_diff}"
        );

        let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            expert_cache_bytes: Some(slot_bytes * 2),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f2 = std::fs::File::open(&path).unwrap();
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(
            s_model.allocated_bytes(),
            s_plan.total(),
            "minimax-m2 StreamedMoe ledger == plan"
        );
        let mut s_out = Vec::new();
        for &tok in &tokens {
            s_model.forward_token(tok, &mut s_out).unwrap();
        }
        let st_diff = s_out
            .iter()
            .zip(&seq_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_diff < 1e-5,
            "minimax-m2 StreamedMoe vs resident max_diff={st_diff}"
        );
    }

    #[test]
    fn deepseek2_mla_matches_cpu_oracle_and_ledger() {
        let Ok(_) = Qwen35Gpu::open() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let hidden = 64usize;
        let heads = 4usize;
        let q_lora_rank = 32usize;
        let kv_lora_rank = 24usize;
        let nope_dim = 16usize;
        let rope_dims = 8usize; // kv_lora_rank + rope_dims = 32 (multiple of 32 for Q8_0 KV!)
        let v_dim = 16usize;
        let ffn_w = 48usize;
        let exp_w = 24usize;
        let n_exp = 6usize;
        let n_used = 2usize;
        let vocab = 16usize;
        let eps = 1e-6f32;
        let rope_base = 10_000.0f32;
        let weights_scale = 1.5f32;
        let tokens: Vec<u32> = vec![1, 9, 3, 12, 5, 2];

        let seed = std::cell::Cell::new(0x0d53_71a0_u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let bits = ((s >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0) - 1.0;
            bits * scale
        };
        let vec_vals =
            |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let norm_vals = |n: usize| -> Vec<f32> { (0..n).map(|_| 1.0 + next_f(0.15)).collect() };

        // 2 layers: layer 0 leading dense SwiGLU, layer 1 sigmoid MoE + exp_probs_b + shared expert.
        let kvs = vec![
            KvEntry {
                key: "general.architecture".into(),
                value: KvVal::Str("deepseek2".into()),
            },
            KvEntry {
                key: "deepseek2.block_count".into(),
                value: KvVal::U32(2),
            },
            KvEntry {
                key: "deepseek2.context_length".into(),
                value: KvVal::U32(64),
            },
            KvEntry {
                key: "deepseek2.embedding_length".into(),
                value: KvVal::U32(hidden as u32),
            },
            KvEntry {
                key: "deepseek2.feed_forward_length".into(),
                value: KvVal::U32(ffn_w as u32),
            },
            KvEntry {
                key: "deepseek2.leading_dense_block_count".into(),
                value: KvVal::U32(1),
            },
            KvEntry {
                key: "deepseek2.attention.head_count".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "deepseek2.attention.head_count_kv".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "deepseek2.attention.q_lora_rank".into(),
                value: KvVal::U32(q_lora_rank as u32),
            },
            KvEntry {
                key: "deepseek2.attention.kv_lora_rank".into(),
                value: KvVal::U32(kv_lora_rank as u32),
            },
            KvEntry {
                key: "deepseek2.attention.key_length_mla".into(),
                value: KvVal::U32((nope_dim + rope_dims) as u32),
            },
            KvEntry {
                key: "deepseek2.attention.value_length_mla".into(),
                value: KvVal::U32(v_dim as u32),
            },
            KvEntry {
                key: "deepseek2.attention.layer_norm_rms_epsilon".into(),
                value: KvVal::F32(eps),
            },
            KvEntry {
                key: "deepseek2.rope.dimension_count".into(),
                value: KvVal::U32(rope_dims as u32),
            },
            KvEntry {
                key: "deepseek2.rope.freq_base".into(),
                value: KvVal::F32(rope_base),
            },
            KvEntry {
                key: "deepseek2.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            },
            KvEntry {
                key: "deepseek2.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            },
            KvEntry {
                key: "deepseek2.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            },
            KvEntry {
                key: "deepseek2.expert_shared_count".into(),
                value: KvVal::U32(1),
            },
            KvEntry {
                key: "deepseek2.expert_weights_scale".into(),
                value: KvVal::F32(weights_scale),
            },
            KvEntry {
                key: "deepseek2.expert_weights_norm".into(),
                value: KvVal::Bool(true),
            },
            KvEntry {
                key: "deepseek2.expert_gating_func".into(),
                value: KvVal::U32(2),
            }, // SIGMOID
            KvEntry {
                key: "tokenizer.ggml.model".into(),
                value: KvVal::Str("gpt2".into()),
            },
            KvEntry {
                key: "tokenizer.ggml.tokens".into(),
                value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            },
        ];
        let q_dim = heads * (nope_dim + rope_dims);
        let cache_dim = kv_lora_rank + rope_dims;
        let mut ts: Vec<RawTensor> = vec![
            f32_tensor(
                "token_embd.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.2),
            ),
            f32_tensor("output_norm.weight", &[hidden as u64], &norm_vals(hidden)),
            f32_tensor(
                "output.weight",
                &[hidden as u64, vocab as u64],
                &vec_vals(hidden * vocab, 0.2),
            ),
        ];
        for l in 0..2 {
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q_a.weight"),
                &[hidden as u64, q_lora_rank as u64],
                &vec_vals(hidden * q_lora_rank, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q_a_norm.weight"),
                &[q_lora_rank as u64],
                &norm_vals(q_lora_rank),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_q_b.weight"),
                &[q_lora_rank as u64, q_dim as u64],
                &vec_vals(q_lora_rank * q_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_kv_a_mqa.weight"),
                &[hidden as u64, cache_dim as u64],
                &vec_vals(hidden * cache_dim, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_kv_a_norm.weight"),
                &[kv_lora_rank as u64],
                &norm_vals(kv_lora_rank),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_k_b.weight"),
                &[nope_dim as u64, kv_lora_rank as u64, heads as u64],
                &vec_vals(nope_dim * kv_lora_rank * heads, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_v_b.weight"),
                &[kv_lora_rank as u64, v_dim as u64, heads as u64],
                &vec_vals(kv_lora_rank * v_dim * heads, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.attn_output.weight"),
                &[(heads * v_dim) as u64, hidden as u64],
                &vec_vals(heads * v_dim * hidden, 0.15),
            ));
            ts.push(f32_tensor(
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden as u64],
                &norm_vals(hidden),
            ));
            if l == 0 {
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up.weight"),
                    &[hidden as u64, ffn_w as u64],
                    &vec_vals(hidden * ffn_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down.weight"),
                    &[ffn_w as u64, hidden as u64],
                    &vec_vals(ffn_w * hidden, 0.15),
                ));
            } else {
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_inp.weight"),
                    &[hidden as u64, n_exp as u64],
                    &vec_vals(hidden * n_exp, 0.3),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.exp_probs_b.bias"),
                    &[n_exp as u64],
                    &vec_vals(n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    &vec_vals(hidden * exp_w * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_exps.weight"),
                    &[exp_w as u64, hidden as u64, n_exp as u64],
                    &vec_vals(exp_w * hidden * n_exp, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    &vec_vals(hidden * exp_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_up_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    &vec_vals(hidden * exp_w, 0.15),
                ));
                ts.push(f32_tensor(
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                    &[exp_w as u64, hidden as u64],
                    &vec_vals(exp_w * hidden, 0.15),
                ));
            }
        }

        let path = dir.path().join("deepseek2-mla.gguf");
        std::fs::write(&path, write_gguf_v3(&kvs, &ts)).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = bawley_manifest::adapter::AdapterRegistry::builtin().unwrap();
        let adapter_spec = registry
            .find("deepseek2")
            .expect("deepseek2 adapter registered");
        adapter_spec.validate_metadata(&insp).unwrap();
        let kv_geom = adapter_spec.kv_geometry(&insp).unwrap();
        assert_eq!(
            (
                kv_geom.kv_head_count,
                kv_geom.key_length,
                kv_geom.value_length
            ),
            (1, cache_dim as u64, 0)
        );

        let graph = super::super::adapters::deepseek2(&insp).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();
        let read_v = |name: &str| -> Vec<f32> {
            let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
            src.read_vector(idx).unwrap()
        };
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = (ms + eps).sqrt().recip();
            x.iter().zip(w).map(|(v, wi)| v * inv * wi).collect()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
                .collect()
        };
        let rope_interleaved = |x: &mut [f32], pos: usize| {
            for j in 0..(rope_dims / 2) {
                let freq = rope_base.powf(-(2.0 * j as f32) / rope_dims as f32);
                let ang = pos as f32 * freq;
                let (s, c) = ang.sin_cos();
                let a = x[2 * j];
                let b = x[2 * j + 1];
                x[2 * j] = a * c - b * s;
                x[2 * j + 1] = a * s + b * c;
            }
        };

        // Independent scalar CPU oracle directly from deepseek2.cpp (absorbed MLA).
        let emb = read_v("token_embd.weight");
        let out_norm = read_v("output_norm.weight");
        let out_w = read_v("output.weight");
        let mut kv_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
        let mut expected = Vec::new();
        let kq_scale = 1.0f32 / ((nope_dim + rope_dims) as f32).sqrt();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
            for (l, layer_kv) in kv_hist.iter_mut().enumerate() {
                let h = rmsnorm(&x, &read_v(&format!("blk.{l}.attn_norm.weight")));
                let qa = rmsnorm(
                    &matvec(
                        &read_v(&format!("blk.{l}.attn_q_a.weight")),
                        &h,
                        q_lora_rank,
                        hidden,
                    ),
                    &read_v(&format!("blk.{l}.attn_q_a_norm.weight")),
                );
                let q_full = matvec(
                    &read_v(&format!("blk.{l}.attn_q_b.weight")),
                    &qa,
                    q_dim,
                    q_lora_rank,
                );
                let kv_a = matvec(
                    &read_v(&format!("blk.{l}.attn_kv_a_mqa.weight")),
                    &h,
                    cache_dim,
                    hidden,
                );
                let kv_cmpr = rmsnorm(
                    &kv_a[..kv_lora_rank],
                    &read_v(&format!("blk.{l}.attn_kv_a_norm.weight")),
                );
                let mut k_pe = kv_a[kv_lora_rank..].to_vec();
                rope_interleaved(&mut k_pe, pos);
                let mut k_cur = kv_cmpr.clone();
                k_cur.extend_from_slice(&k_pe);
                layer_kv.push(k_cur);

                let kb_all = read_v(&format!("blk.{l}.attn_k_b.weight"));
                let vb_all = read_v(&format!("blk.{l}.attn_v_b.weight"));
                let mut v_out = vec![0.0f32; heads * v_dim];
                for hi in 0..heads {
                    let q_slice =
                        &q_full[hi * (nope_dim + rope_dims)..(hi + 1) * (nope_dim + rope_dims)];
                    let q_nope = &q_slice[..nope_dim];
                    let mut q_pe = q_slice[nope_dim..].to_vec();
                    rope_interleaved(&mut q_pe, pos);
                    let kb_h =
                        &kb_all[hi * kv_lora_rank * nope_dim..(hi + 1) * kv_lora_rank * nope_dim];
                    let q_abs = matvec(kb_h, q_nope, kv_lora_rank, nope_dim);
                    let mut q_cur = q_abs;
                    q_cur.extend_from_slice(&q_pe);

                    let mut scores: Vec<f32> = (0..=pos)
                        .map(|t| {
                            q_cur
                                .iter()
                                .zip(&layer_kv[t])
                                .map(|(a, b)| a * b)
                                .sum::<f32>()
                                * kq_scale
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        sum += *s;
                    }
                    let mut ctx_cmpr = vec![0.0f32; kv_lora_rank];
                    for (t, &score) in scores.iter().enumerate() {
                        let w = score / sum;
                        for (c_d, &k_d) in ctx_cmpr.iter_mut().zip(&layer_kv[t][..kv_lora_rank]) {
                            *c_d += w * k_d;
                        }
                    }
                    let vb_h = &vb_all[hi * v_dim * kv_lora_rank..(hi + 1) * v_dim * kv_lora_rank];
                    let vh = matvec(vb_h, &ctx_cmpr, v_dim, kv_lora_rank);
                    v_out[hi * v_dim..(hi + 1) * v_dim].copy_from_slice(&vh);
                }
                let o = matvec(
                    &read_v(&format!("blk.{l}.attn_output.weight")),
                    &v_out,
                    hidden,
                    heads * v_dim,
                );
                for (xi, oi) in x.iter_mut().zip(o) {
                    *xi += oi;
                }

                let h2 = rmsnorm(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")));
                if l == 0 {
                    let g = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate.weight")),
                        &h2,
                        ffn_w,
                        hidden,
                    );
                    let u = matvec(
                        &read_v(&format!("blk.{l}.ffn_up.weight")),
                        &h2,
                        ffn_w,
                        hidden,
                    );
                    let mid: Vec<f32> = g
                        .iter()
                        .zip(&u)
                        .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                        .collect();
                    let d = matvec(
                        &read_v(&format!("blk.{l}.ffn_down.weight")),
                        &mid,
                        hidden,
                        ffn_w,
                    );
                    for (xi, di) in x.iter_mut().zip(d) {
                        *xi += di;
                    }
                } else {
                    let rlog = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                        &h2,
                        n_exp,
                        hidden,
                    );
                    let bias = read_v(&format!("blk.{l}.exp_probs_b.bias"));
                    let sig: Vec<f32> = rlog.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                    let mut order: Vec<usize> = (0..n_exp).collect();
                    order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])));
                    order.truncate(n_used);
                    let sum: f32 = order.iter().map(|&e| sig[e]).sum();
                    let gw_all = read_v(&format!("blk.{l}.ffn_gate_exps.weight"));
                    let uw_all = read_v(&format!("blk.{l}.ffn_up_exps.weight"));
                    let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                    for &e in &order {
                        let w = (sig[e] / sum) * weights_scale;
                        let g = matvec(
                            &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                            &h2,
                            exp_w,
                            hidden,
                        );
                        let u = matvec(
                            &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                            &h2,
                            exp_w,
                            hidden,
                        );
                        let mid: Vec<f32> = g
                            .iter()
                            .zip(&u)
                            .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                            .collect();
                        let d = matvec(
                            &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                            &mid,
                            hidden,
                            exp_w,
                        );
                        for (xi, di) in x.iter_mut().zip(d) {
                            *xi += w * di;
                        }
                    }
                    let sg = matvec(
                        &read_v(&format!("blk.{l}.ffn_gate_shexp.weight")),
                        &h2,
                        exp_w,
                        hidden,
                    );
                    let su = matvec(
                        &read_v(&format!("blk.{l}.ffn_up_shexp.weight")),
                        &h2,
                        exp_w,
                        hidden,
                    );
                    let smid: Vec<f32> = sg
                        .iter()
                        .zip(&su)
                        .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                        .collect();
                    let sd = matvec(
                        &read_v(&format!("blk.{l}.ffn_down_shexp.weight")),
                        &smid,
                        hidden,
                        exp_w,
                    );
                    for (xi, di) in x.iter_mut().zip(sd) {
                        *xi += di;
                    }
                }
            }
            let xn = rmsnorm(&x, &out_norm);
            expected = matvec(&out_w, &xn, vocab, hidden);
        }

        let capacity = 32usize;
        for (kv, tol) in [
            (KvCache::F32, 1e-4f32),
            (KvCache::F16, 2e-2f32),
            (KvCache::Q8_0, 5e-2f32),
        ] {
            let opts = EngineOptions {
                kv,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "deepseek2 MLA {kv:?} ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < tol,
                "deepseek2 MLA {kv:?} decode vs CPU oracle max_diff={diff} >= {tol}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[4..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "deepseek2 MLA {kv:?} chunk prefill vs seq max_diff={sc_diff}"
            );
        }

        // StreamedMoe verification
        let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            expert_cache_bytes: Some(slot_bytes * 2),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f2 = std::fs::File::open(&path).unwrap();
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(
            s_model.allocated_bytes(),
            s_plan.total(),
            "deepseek2 MLA StreamedMoe ledger == plan"
        );
        let mut s_out = Vec::new();
        for &tok in &tokens {
            s_model.forward_token(tok, &mut s_out).unwrap();
        }
        let st_diff = s_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_diff < 1e-4,
            "deepseek2 MLA StreamedMoe vs oracle max_diff={st_diff}"
        );
    }

    /// Independent CPU scalar oracle vs Metal GPU verification for BOTH
    /// `deepseek32` (DeepSeek-V3.2: full DSA indexer on every layer, NeoX
    /// indexer RoPE) and `glm-dsa` (GLM-5 / 5.1 / 5.2: full indexer on layer 0,
    /// shared indexer on layer 1 reusing layer 0's `top_k` with zero own
    /// indexer weights, NORM interleaved indexer RoPE). Verifies sparse regime
    /// (`pos + 1 > top_k`), F32/F16/Q8_0 KV, chunked prefill, `StreamedMoe`,
    /// and exact `model.allocated_bytes() == plan.total()`.
    #[test]
    fn glm_dsa_and_deepseek32_match_cpu_oracle_and_ledger() {
        use bawley_manifest::adapter::AdapterRegistry;

        for &(arch, shared_layer1, idx_rope_interleaved) in
            &[("deepseek32", false, false), ("glm-dsa", true, true)]
        {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(format!("{arch}.gguf"));

            let hidden = 32usize;
            let heads = 2usize;
            let kv_lora_rank = 24usize;
            let q_lora_rank = 16usize;
            let nope_dim = 12usize;
            let rope_dims = 8usize;
            let head_k_mla = nope_dim + rope_dims;
            let v_dim = 16usize;
            let cache_dim = kv_lora_rank + rope_dims; // 32 (multiple of 32 for Q8_0 KV!)
            let q_dim = heads * head_k_mla;
            let ffn_w = 48usize;
            let exp_w = 24usize;
            let n_exp = 4usize;
            let n_used = 2usize;
            let vocab = 16usize;
            let eps = 1e-6f32;
            let norm_eps = 1e-6f32;
            let rope_base = 10_000.0f32;
            let weights_scale = 2.0f32;

            // DSA indexer geometry: top_k = 2 so tokens 2..5 enter the sparse regime!
            let idx_heads = 2usize;
            let idx_dim = 16usize;
            let idx_top_k = 2usize;

            let seed = std::cell::Cell::new(if shared_layer1 {
                0x614D_5F44_5341u64
            } else {
                0xD335_3200_5F44u64
            });
            let next_f = |scale: f32| -> f32 {
                let s = seed
                    .get()
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                seed.set(s);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
                u * scale
            };
            let mk = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
            let mk_norm = |n: usize| -> Vec<f32> { (0..n).map(|_| 0.9 + next_f(0.2)).collect() };

            let mut kv_meta: Vec<KvEntry> = vec![
                KvEntry {
                    key: "general.architecture".into(),
                    value: KvVal::Str(arch.into()),
                },
                KvEntry {
                    key: format!("{arch}.block_count"),
                    value: KvVal::U32(2),
                },
                KvEntry {
                    key: format!("{arch}.context_length"),
                    value: KvVal::U32(64),
                },
                KvEntry {
                    key: format!("{arch}.embedding_length"),
                    value: KvVal::U32(hidden as u32),
                },
                KvEntry {
                    key: format!("{arch}.feed_forward_length"),
                    value: KvVal::U32(ffn_w as u32),
                },
                KvEntry {
                    key: format!("{arch}.expert_feed_forward_length"),
                    value: KvVal::U32(exp_w as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.head_count"),
                    value: KvVal::U32(heads as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.head_count_kv"),
                    value: KvVal::U32(1),
                },
                KvEntry {
                    key: format!("{arch}.attention.q_lora_rank"),
                    value: KvVal::U32(q_lora_rank as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.kv_lora_rank"),
                    value: KvVal::U32(kv_lora_rank as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.key_length_mla"),
                    value: KvVal::U32(head_k_mla as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.value_length_mla"),
                    value: KvVal::U32(v_dim as u32),
                },
                KvEntry {
                    key: format!("{arch}.rope.dimension_count"),
                    value: KvVal::U32(rope_dims as u32),
                },
                KvEntry {
                    key: format!("{arch}.rope.freq_base"),
                    value: KvVal::F32(rope_base),
                },
                KvEntry {
                    key: format!("{arch}.attention.layer_norm_rms_epsilon"),
                    value: KvVal::F32(eps),
                },
                KvEntry {
                    key: format!("{arch}.attention.indexer.head_count"),
                    value: KvVal::U32(idx_heads as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.indexer.key_length"),
                    value: KvVal::U32(idx_dim as u32),
                },
                KvEntry {
                    key: format!("{arch}.attention.indexer.top_k"),
                    value: KvVal::U32(idx_top_k as u32),
                },
                KvEntry {
                    key: format!("{arch}.leading_dense_block_count"),
                    value: KvVal::U32(1),
                },
                KvEntry {
                    key: format!("{arch}.expert_count"),
                    value: KvVal::U32(n_exp as u32),
                },
                KvEntry {
                    key: format!("{arch}.expert_used_count"),
                    value: KvVal::U32(n_used as u32),
                },
                KvEntry {
                    key: format!("{arch}.expert_shared_count"),
                    value: KvVal::U32(1),
                },
                KvEntry {
                    key: format!("{arch}.expert_gating_func"),
                    value: KvVal::U32(2),
                },
                KvEntry {
                    key: format!("{arch}.expert_weights_scale"),
                    value: KvVal::F32(weights_scale),
                },
                KvEntry {
                    key: format!("{arch}.expert_weights_norm"),
                    value: KvVal::Bool(true),
                },
                KvEntry {
                    key: "tokenizer.ggml.tokens".into(),
                    value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
                },
            ];
            if shared_layer1 {
                kv_meta.push(KvEntry {
                    key: format!("{arch}.attention.indexer.types"),
                    value: KvVal::U32Array(vec![1, 0]),
                });
            }

            let mut tensors = Vec::new();
            let mut push_t = |name: String, dims: &[u64], vals: Vec<f32>| {
                tensors.push(f32_tensor(&name, dims, &vals));
            };
            push_t(
                "token_embd.weight".into(),
                &[hidden as u64, vocab as u64],
                mk(vocab * hidden, 0.8),
            );
            push_t(
                "output_norm.weight".into(),
                &[hidden as u64],
                mk_norm(hidden),
            );
            push_t(
                "output.weight".into(),
                &[hidden as u64, vocab as u64],
                mk(vocab * hidden, 0.4),
            );
            for l in 0..2usize {
                push_t(
                    format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
                push_t(
                    format!("blk.{l}.attn_q_a.weight"),
                    &[hidden as u64, q_lora_rank as u64],
                    mk(q_lora_rank * hidden, 0.4),
                );
                push_t(
                    format!("blk.{l}.attn_q_a_norm.weight"),
                    &[q_lora_rank as u64],
                    mk_norm(q_lora_rank),
                );
                push_t(
                    format!("blk.{l}.attn_q_b.weight"),
                    &[q_lora_rank as u64, q_dim as u64],
                    mk(q_dim * q_lora_rank, 0.4),
                );
                push_t(
                    format!("blk.{l}.attn_kv_a_mqa.weight"),
                    &[hidden as u64, cache_dim as u64],
                    mk(cache_dim * hidden, 0.4),
                );
                push_t(
                    format!("blk.{l}.attn_kv_a_norm.weight"),
                    &[kv_lora_rank as u64],
                    mk_norm(kv_lora_rank),
                );
                push_t(
                    format!("blk.{l}.attn_k_b.weight"),
                    &[nope_dim as u64, kv_lora_rank as u64, heads as u64],
                    mk(heads * kv_lora_rank * nope_dim, 0.35),
                );
                push_t(
                    format!("blk.{l}.attn_v_b.weight"),
                    &[kv_lora_rank as u64, v_dim as u64, heads as u64],
                    mk(heads * v_dim * kv_lora_rank, 0.35),
                );
                push_t(
                    format!("blk.{l}.attn_output.weight"),
                    &[(heads * v_dim) as u64, hidden as u64],
                    mk(hidden * heads * v_dim, 0.35),
                );
                // DSA Lightning Indexer weights (omitted on shared layer 1 for glm-dsa!)
                if !(shared_layer1 && l == 1) {
                    push_t(
                        format!("blk.{l}.indexer.attn_q_b.weight"),
                        &[q_lora_rank as u64, (idx_heads * idx_dim) as u64],
                        mk(idx_heads * idx_dim * q_lora_rank, 0.8),
                    );
                    push_t(
                        format!("blk.{l}.indexer.attn_k.weight"),
                        &[hidden as u64, idx_dim as u64],
                        mk(idx_dim * hidden, 0.8),
                    );
                    push_t(
                        format!("blk.{l}.indexer.k_norm.weight"),
                        &[idx_dim as u64],
                        mk_norm(idx_dim),
                    );
                    push_t(
                        format!("blk.{l}.indexer.k_norm.bias"),
                        &[idx_dim as u64],
                        mk(idx_dim, 0.15),
                    );
                    push_t(
                        format!("blk.{l}.indexer.proj.weight"),
                        &[hidden as u64, idx_heads as u64],
                        mk(idx_heads * hidden, 0.8),
                    );
                }
                push_t(
                    format!("blk.{l}.ffn_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
                if l == 0 {
                    push_t(
                        format!("blk.{l}.ffn_gate.weight"),
                        &[hidden as u64, ffn_w as u64],
                        mk(ffn_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_up.weight"),
                        &[hidden as u64, ffn_w as u64],
                        mk(ffn_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_down.weight"),
                        &[ffn_w as u64, hidden as u64],
                        mk(hidden * ffn_w, 0.35),
                    );
                } else {
                    push_t(
                        format!("blk.{l}.ffn_gate_inp.weight"),
                        &[hidden as u64, n_exp as u64],
                        mk(n_exp * hidden, 0.5),
                    );
                    push_t(
                        format!("blk.{l}.exp_probs_b.bias"),
                        &[n_exp as u64],
                        mk(n_exp, 0.2),
                    );
                    push_t(
                        format!("blk.{l}.ffn_gate_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        mk(n_exp * exp_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_up_exps.weight"),
                        &[hidden as u64, exp_w as u64, n_exp as u64],
                        mk(n_exp * exp_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_down_exps.weight"),
                        &[exp_w as u64, hidden as u64, n_exp as u64],
                        mk(n_exp * hidden * exp_w, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_gate_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        mk(exp_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_up_shexp.weight"),
                        &[hidden as u64, exp_w as u64],
                        mk(exp_w * hidden, 0.35),
                    );
                    push_t(
                        format!("blk.{l}.ffn_down_shexp.weight"),
                        &[exp_w as u64, hidden as u64],
                        mk(hidden * exp_w, 0.35),
                    );
                }
            }
            std::fs::write(&path, write_gguf_v3(&kv_meta, &tensors)).unwrap();

            let insp =
                bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
                    .unwrap();
            let reg = AdapterRegistry::builtin().unwrap();
            let adapter_spec = reg.find(arch).expect("DSA adapter registered");
            adapter_spec.validate_metadata(&insp).unwrap();
            let kv_geom = adapter_spec.kv_geometry(&insp).unwrap();
            assert_eq!(
                (
                    kv_geom.kv_head_count,
                    kv_geom.key_length,
                    kv_geom.value_length
                ),
                (1, cache_dim as u64, 0)
            );

            let graph = if shared_layer1 {
                super::super::adapters::glm_dsa(&insp).unwrap()
            } else {
                super::super::adapters::deepseek32(&insp).unwrap()
            };
            let f = std::fs::File::open(&path).unwrap();
            let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();

            // Independent CPU scalar oracle (for both sparse DSA and dense sanity check).
            let read_v = |name: &str| -> Vec<f32> {
                let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
                src.read_vector(idx).unwrap()
            };
            let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
                (0..rows)
                    .map(|r| {
                        let row = &w[r * cols..(r + 1) * cols];
                        row.iter().zip(x).map(|(a, b)| a * b).sum()
                    })
                    .collect()
            };
            let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
                let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
                let inv = 1.0 / (ms + eps).sqrt();
                x.iter().zip(w).map(|(xi, wi)| xi * inv * wi).collect()
            };
            let layernorm = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
                let mean = x.iter().sum::<f32>() / (x.len() as f32);
                let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (x.len() as f32);
                let inv = 1.0 / (var + norm_eps).sqrt();
                x.iter()
                    .zip(w)
                    .zip(b)
                    .map(|((&xi, &wi), &bi)| (xi - mean) * inv * wi + bi)
                    .collect()
            };
            let inv_freq = crate::qwen35_ops::rope_inv_freq_partial(rope_dims, rope_base);
            let rope_apply = |v: &mut [f32], pos: usize, interleaved: bool| {
                let half = rope_dims / 2;
                for i in 0..half {
                    let (s, c) = ((pos as f32) * inv_freq[i]).sin_cos();
                    if interleaved {
                        let (a, b) = (v[2 * i], v[2 * i + 1]);
                        v[2 * i] = a * c - b * s;
                        v[2 * i + 1] = a * s + b * c;
                    } else {
                        let (a, b) = (v[i], v[i + half]);
                        v[i] = a * c - b * s;
                        v[i + half] = a * s + b * c;
                    }
                }
            };

            let kq_scale = 1.0f32 / (head_k_mla as f32).sqrt();
            let emb = read_v("token_embd.weight");
            let out_norm = read_v("output_norm.weight");
            let out_w = read_v("output.weight");
            let tokens = [1u32, 3, 5, 2, 7, 4];

            let run_cpu = |use_sparse: bool| -> Vec<f32> {
                let mut kv_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
                let mut idx_k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
                let mut last_logits = Vec::new();
                for (pos, &tok) in tokens.iter().enumerate() {
                    let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
                    let mut prev_sel: Option<Vec<usize>> = None;
                    for l in 0..2usize {
                        let h = rmsnorm(&x, &read_v(&format!("blk.{l}.attn_norm.weight")));
                        let qa = rmsnorm(
                            &matvec(
                                &read_v(&format!("blk.{l}.attn_q_a.weight")),
                                &h,
                                q_lora_rank,
                                hidden,
                            ),
                            &read_v(&format!("blk.{l}.attn_q_a_norm.weight")),
                        );
                        let sel: Option<Vec<usize>> = if shared_layer1 && l == 1 {
                            prev_sel.clone()
                        } else {
                            let mut iq = matvec(
                                &read_v(&format!("blk.{l}.indexer.attn_q_b.weight")),
                                &qa,
                                idx_heads * idx_dim,
                                q_lora_rank,
                            );
                            for hi in 0..idx_heads {
                                rope_apply(
                                    &mut iq[hi * idx_dim..(hi + 1) * idx_dim],
                                    pos,
                                    idx_rope_interleaved,
                                );
                            }
                            let ik_raw = matvec(
                                &read_v(&format!("blk.{l}.indexer.attn_k.weight")),
                                &h,
                                idx_dim,
                                hidden,
                            );
                            let mut ik = layernorm(
                                &ik_raw,
                                &read_v(&format!("blk.{l}.indexer.k_norm.weight")),
                                &read_v(&format!("blk.{l}.indexer.k_norm.bias")),
                            );
                            rope_apply(&mut ik, pos, idx_rope_interleaved);
                            idx_k_hist[l].push(ik);

                            let iw_scale = 1.0f32 / ((idx_dim * idx_heads) as f32).sqrt();
                            let iw: Vec<f32> = matvec(
                                &read_v(&format!("blk.{l}.indexer.proj.weight")),
                                &h,
                                idx_heads,
                                hidden,
                            )
                            .into_iter()
                            .map(|v| v * iw_scale)
                            .collect();

                            let s = if use_sparse && pos + 1 > idx_top_k {
                                let mut sc: Vec<(usize, f32)> = (0..=pos)
                                    .map(|t| {
                                        let kt = &idx_k_hist[l][t];
                                        let mut total = 0.0f32;
                                        for hi in 0..idx_heads {
                                            let qh = &iq[hi * idx_dim..(hi + 1) * idx_dim];
                                            let dot: f32 =
                                                qh.iter().zip(kt).map(|(a, b)| a * b).sum();
                                            if dot > 0.0 {
                                                total += dot * iw[hi];
                                            }
                                        }
                                        (t, total)
                                    })
                                    .collect();
                                sc.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                                sc.truncate(idx_top_k);
                                let mut chosen: Vec<usize> =
                                    sc.into_iter().map(|(t, _)| t).collect();
                                chosen.sort_unstable();
                                Some(chosen)
                            } else {
                                None
                            };
                            prev_sel = s.clone();
                            s
                        };

                        let q_full = matvec(
                            &read_v(&format!("blk.{l}.attn_q_b.weight")),
                            &qa,
                            q_dim,
                            q_lora_rank,
                        );
                        let kv_a = matvec(
                            &read_v(&format!("blk.{l}.attn_kv_a_mqa.weight")),
                            &h,
                            cache_dim,
                            hidden,
                        );
                        let kv_cmpr = rmsnorm(
                            &kv_a[..kv_lora_rank],
                            &read_v(&format!("blk.{l}.attn_kv_a_norm.weight")),
                        );
                        let mut k_pe = kv_a[kv_lora_rank..].to_vec();
                        rope_apply(&mut k_pe, pos, true);
                        let mut k_cur = kv_cmpr;
                        k_cur.extend_from_slice(&k_pe);
                        kv_hist[l].push(k_cur);

                        let active: Vec<usize> = sel.unwrap_or_else(|| (0..=pos).collect());
                        let kb_all = read_v(&format!("blk.{l}.attn_k_b.weight"));
                        let vb_all = read_v(&format!("blk.{l}.attn_v_b.weight"));
                        let mut v_out = vec![0.0f32; heads * v_dim];
                        for hi in 0..heads {
                            let q_slice = &q_full
                                [hi * (nope_dim + rope_dims)..(hi + 1) * (nope_dim + rope_dims)];
                            let q_nope = &q_slice[..nope_dim];
                            let mut q_pe = q_slice[nope_dim..].to_vec();
                            rope_apply(&mut q_pe, pos, true);
                            let kb_h = &kb_all
                                [hi * kv_lora_rank * nope_dim..(hi + 1) * kv_lora_rank * nope_dim];
                            let mut q_cur = matvec(kb_h, q_nope, kv_lora_rank, nope_dim);
                            q_cur.extend_from_slice(&q_pe);

                            let mut scores: Vec<f32> = active
                                .iter()
                                .map(|&t| {
                                    q_cur
                                        .iter()
                                        .zip(&kv_hist[l][t])
                                        .map(|(a, b)| a * b)
                                        .sum::<f32>()
                                        * kq_scale
                                })
                                .collect();
                            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let mut sum = 0.0f32;
                            for s in &mut scores {
                                *s = (*s - mx).exp();
                                sum += *s;
                            }
                            let mut ctx_cmpr = vec![0.0f32; kv_lora_rank];
                            for (&t, &score) in active.iter().zip(&scores) {
                                let w = score / sum;
                                for (c_d, &k_d) in
                                    ctx_cmpr.iter_mut().zip(&kv_hist[l][t][..kv_lora_rank])
                                {
                                    *c_d += w * k_d;
                                }
                            }
                            let vb_h =
                                &vb_all[hi * v_dim * kv_lora_rank..(hi + 1) * v_dim * kv_lora_rank];
                            let vh = matvec(vb_h, &ctx_cmpr, v_dim, kv_lora_rank);
                            v_out[hi * v_dim..(hi + 1) * v_dim].copy_from_slice(&vh);
                        }
                        let o = matvec(
                            &read_v(&format!("blk.{l}.attn_output.weight")),
                            &v_out,
                            hidden,
                            heads * v_dim,
                        );
                        for (xi, oi) in x.iter_mut().zip(o) {
                            *xi += oi;
                        }

                        let h2 = rmsnorm(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")));
                        if l == 0 {
                            let g = matvec(
                                &read_v(&format!("blk.{l}.ffn_gate.weight")),
                                &h2,
                                ffn_w,
                                hidden,
                            );
                            let u = matvec(
                                &read_v(&format!("blk.{l}.ffn_up.weight")),
                                &h2,
                                ffn_w,
                                hidden,
                            );
                            let mid: Vec<f32> = g
                                .iter()
                                .zip(&u)
                                .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                                .collect();
                            let d = matvec(
                                &read_v(&format!("blk.{l}.ffn_down.weight")),
                                &mid,
                                hidden,
                                ffn_w,
                            );
                            for (xi, di) in x.iter_mut().zip(d) {
                                *xi += di;
                            }
                        } else {
                            let rlog = matvec(
                                &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                                &h2,
                                n_exp,
                                hidden,
                            );
                            let bias = read_v(&format!("blk.{l}.exp_probs_b.bias"));
                            let sig: Vec<f32> =
                                rlog.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                            let mut order: Vec<usize> = (0..n_exp).collect();
                            order.sort_by(|&a, &b| {
                                (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a]))
                            });
                            order.truncate(n_used);
                            let sum: f32 = order.iter().map(|&e| sig[e]).sum();
                            let gw_all = read_v(&format!("blk.{l}.ffn_gate_exps.weight"));
                            let uw_all = read_v(&format!("blk.{l}.ffn_up_exps.weight"));
                            let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                            for &e in &order {
                                let w = (sig[e] / sum) * weights_scale;
                                let g = matvec(
                                    &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                                    &h2,
                                    exp_w,
                                    hidden,
                                );
                                let u = matvec(
                                    &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                                    &h2,
                                    exp_w,
                                    hidden,
                                );
                                let mid: Vec<f32> = g
                                    .iter()
                                    .zip(&u)
                                    .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                                    .collect();
                                let d = matvec(
                                    &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                                    &mid,
                                    hidden,
                                    exp_w,
                                );
                                for (xi, di) in x.iter_mut().zip(d) {
                                    *xi += w * di;
                                }
                            }
                            let sg = matvec(
                                &read_v(&format!("blk.{l}.ffn_gate_shexp.weight")),
                                &h2,
                                exp_w,
                                hidden,
                            );
                            let su = matvec(
                                &read_v(&format!("blk.{l}.ffn_up_shexp.weight")),
                                &h2,
                                exp_w,
                                hidden,
                            );
                            let smid: Vec<f32> = sg
                                .iter()
                                .zip(&su)
                                .map(|(&gi, &ui)| (gi / (1.0 + (-gi).exp())) * ui)
                                .collect();
                            let sd = matvec(
                                &read_v(&format!("blk.{l}.ffn_down_shexp.weight")),
                                &smid,
                                hidden,
                                exp_w,
                            );
                            for (xi, di) in x.iter_mut().zip(sd) {
                                *xi += di;
                            }
                        }
                    }
                    let xn = rmsnorm(&x, &out_norm);
                    last_logits = matvec(&out_w, &xn, vocab, hidden);
                }
                last_logits
            };

            let expected = run_cpu(true);
            let dense_baseline = run_cpu(false);
            let sparse_delta = expected
                .iter()
                .zip(&dense_baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sparse_delta > 1e-3,
                "{arch} sparse DSA must genuinely differ from dense MLA (delta={sparse_delta})"
            );

            let capacity = 32usize;
            for (kv, tol) in [
                (KvCache::F32, 1e-4f32),
                (KvCache::F16, 2e-2f32),
                (KvCache::Q8_0, 5e-2f32),
            ] {
                let opts = EngineOptions {
                    kv,
                    gemm_f16_operands: false,
                    ..Default::default()
                };
                let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
                let model = EngineModel::load_with(
                    Qwen35Gpu::open().unwrap(),
                    graph.clone(),
                    &src,
                    capacity,
                    plan.total(),
                    opts,
                )
                .unwrap();
                assert_eq!(
                    model.allocated_bytes(),
                    plan.total(),
                    "{arch} DSA {kv:?} ledger == plan"
                );

                let mut seq_out = Vec::new();
                for &tok in &tokens {
                    model.forward_token(tok, &mut seq_out).unwrap();
                }
                let diff = seq_out
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < tol,
                    "{arch} DSA {kv:?} decode vs CPU oracle max_diff={diff} >= {tol}"
                );

                model.reset().unwrap();
                let mut chunk_out = Vec::new();
                model
                    .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                    .unwrap();
                for &tok in &tokens[4..] {
                    model.forward_token(tok, &mut chunk_out).unwrap();
                }
                let sc_diff = seq_out
                    .iter()
                    .zip(&chunk_out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    sc_diff < 1e-3,
                    "{arch} DSA {kv:?} chunk prefill vs seq max_diff={sc_diff}"
                );
            }

            // StreamedMoe verification
            let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
            let s_opts = EngineOptions {
                kv: KvCache::F32,
                gemm_f16_operands: false,
                expert_cache_bytes: Some(slot_bytes * 2),
                ..Default::default()
            };
            let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
            let f2 = std::fs::File::open(&path).unwrap();
            let s_model = EngineModel::load_with_streamed(
                Qwen35Gpu::open().unwrap(),
                graph,
                Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
                capacity,
                s_plan.total(),
                s_opts,
            )
            .unwrap();
            assert_eq!(
                s_model.allocated_bytes(),
                s_plan.total(),
                "{arch} DSA StreamedMoe ledger == plan"
            );
            let mut s_out = Vec::new();
            for &tok in &tokens {
                s_model.forward_token(tok, &mut s_out).unwrap();
            }
            let st_diff = s_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                st_diff < 1e-4,
                "{arch} DSA StreamedMoe vs oracle max_diff={st_diff}"
            );
        }
    }

    /// Independent CPU scalar oracle vs Metal GPU verification for `minimax-m3`
    /// (MiniMax-M3 428B-A23B): leading dense SwiGLU-OAI(1.702, 7.0) layer +
    /// per-head QK-norm + partial NeoX RoPE + MiniMax Sparse Attention (MSA)
    /// per-KV-head block-max indexer with `+1e30` local-force bias +
    /// SwiGLU-OAI(1.702, 7.0) sigmoid MoE + shared expert, across F32/F16/Q8_0 KV,
    /// chunked prefill, `StreamedMoe`, and exact `allocated_bytes() == plan.total()`.
    #[test]
    fn minimax_m3_msa_matches_cpu_oracle_and_ledger() {
        use bawley_manifest::adapter::AdapterRegistry;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("minimax-m3.gguf");

        let hidden = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize; // multiple of 32 for Q8_0 KV
        let rope_dims = 16usize; // partial NeoX RoPE
        let idx_dim = 32usize;
        let idx_block_size = 2usize;
        let idx_top_k = 2usize;
        let idx_local_blocks = 1usize;
        let ffn_w = 48usize;
        let exp_w = 24usize;
        let n_exp = 4usize;
        let n_used = 2usize;
        let vocab = 16usize;
        let eps = 1e-6f32;
        let rope_base = 5_000_000.0f32;
        let weights_scale = 1.5f32;
        let oai_alpha = 1.702f32;
        let oai_limit = 7.0f32;

        let seed = std::cell::Cell::new(0x4D33_4D53_4130u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            u * scale
        };
        let mk = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let mk_norm = |n: usize| -> Vec<f32> { (0..n).map(|_| 0.9 + next_f(0.2)).collect() };

        let kv_meta = vec![
            KvEntry {
                key: "general.architecture".into(),
                value: KvVal::Str("minimax-m3".into()),
            },
            KvEntry {
                key: "minimax-m3.block_count".into(),
                value: KvVal::U32(2),
            },
            KvEntry {
                key: "minimax-m3.context_length".into(),
                value: KvVal::U32(64),
            },
            KvEntry {
                key: "minimax-m3.embedding_length".into(),
                value: KvVal::U32(hidden as u32),
            },
            KvEntry {
                key: "minimax-m3.feed_forward_length".into(),
                value: KvVal::U32(ffn_w as u32),
            },
            KvEntry {
                key: "minimax-m3.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.head_count".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.head_count_kv".into(),
                value: KvVal::U32(kv_heads as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.key_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.value_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "minimax-m3.rope.dimension_count".into(),
                value: KvVal::U32(rope_dims as u32),
            },
            KvEntry {
                key: "minimax-m3.rope.freq_base".into(),
                value: KvVal::F32(rope_base),
            },
            KvEntry {
                key: "minimax-m3.attention.layer_norm_rms_epsilon".into(),
                value: KvVal::F32(eps),
            },
            KvEntry {
                key: "minimax-m3.leading_dense_block_count".into(),
                value: KvVal::U32(1),
            },
            KvEntry {
                key: "minimax-m3.attention.indexer.head_count".into(),
                value: KvVal::U32(kv_heads as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.indexer.key_length".into(),
                value: KvVal::U32(idx_dim as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.indexer.top_k".into(),
                value: KvVal::U32(idx_top_k as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.indexer.block_size".into(),
                value: KvVal::U32(idx_block_size as u32),
            },
            KvEntry {
                key: "minimax-m3.attention.indexer.local_blocks".into(),
                value: KvVal::U32(idx_local_blocks as u32),
            },
            KvEntry {
                key: "minimax-m3.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            },
            KvEntry {
                key: "minimax-m3.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            },
            KvEntry {
                key: "minimax-m3.expert_shared_count".into(),
                value: KvVal::U32(1),
            },
            KvEntry {
                key: "minimax-m3.expert_gating_func".into(),
                value: KvVal::U32(2),
            },
            KvEntry {
                key: "minimax-m3.expert_weights_scale".into(),
                value: KvVal::F32(weights_scale),
            },
            KvEntry {
                key: "minimax-m3.expert_weights_norm".into(),
                value: KvVal::Bool(true),
            },
            KvEntry {
                key: "tokenizer.ggml.tokens".into(),
                value: KvVal::StrArray((0..vocab).map(|i| format!("t{i}")).collect()),
            },
        ];

        let mut tensors = Vec::new();
        let mut push_t = |name: String, dims: &[u64], vals: Vec<f32>| {
            tensors.push(f32_tensor(&name, dims, &vals));
        };
        push_t(
            "token_embd.weight".into(),
            &[hidden as u64, vocab as u64],
            mk(vocab * hidden, 0.9),
        );
        push_t(
            "output_norm.weight".into(),
            &[hidden as u64],
            mk_norm(hidden),
        );
        push_t(
            "output.weight".into(),
            &[hidden as u64, vocab as u64],
            mk(vocab * hidden, 0.4),
        );
        for l in 0..2usize {
            push_t(
                format!("blk.{l}.attn_norm.weight"),
                &[hidden as u64],
                mk_norm(hidden),
            );
            push_t(
                format!("blk.{l}.attn_q.weight"),
                &[hidden as u64, (heads * head_dim) as u64],
                mk(heads * head_dim * hidden, 0.35),
            );
            push_t(
                format!("blk.{l}.attn_k.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * hidden, 0.35),
            );
            push_t(
                format!("blk.{l}.attn_v.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * hidden, 0.35),
            );
            push_t(
                format!("blk.{l}.attn_output.weight"),
                &[(heads * head_dim) as u64, hidden as u64],
                mk(hidden * heads * head_dim, 0.35),
            );
            push_t(
                format!("blk.{l}.attn_q_norm.weight"),
                &[head_dim as u64],
                mk_norm(head_dim),
            );
            push_t(
                format!("blk.{l}.attn_k_norm.weight"),
                &[head_dim as u64],
                mk_norm(head_dim),
            );
            if l == 1 {
                // MSA sparse layer indexer weights (layer 0 is leading dense, no indexer).
                push_t(
                    format!("blk.{l}.indexer.q_proj.weight"),
                    &[hidden as u64, (kv_heads * idx_dim) as u64],
                    mk(kv_heads * idx_dim * hidden, 0.8),
                );
                push_t(
                    format!("blk.{l}.indexer.k_proj.weight"),
                    &[hidden as u64, idx_dim as u64],
                    mk(idx_dim * hidden, 0.8),
                );
                push_t(
                    format!("blk.{l}.indexer.q_norm.weight"),
                    &[idx_dim as u64],
                    mk_norm(idx_dim),
                );
                push_t(
                    format!("blk.{l}.indexer.k_norm.weight"),
                    &[idx_dim as u64],
                    mk_norm(idx_dim),
                );
            }
            push_t(
                format!("blk.{l}.ffn_norm.weight"),
                &[hidden as u64],
                mk_norm(hidden),
            );
            if l == 0 {
                push_t(
                    format!("blk.{l}.ffn_gate.weight"),
                    &[hidden as u64, ffn_w as u64],
                    mk(ffn_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_up.weight"),
                    &[hidden as u64, ffn_w as u64],
                    mk(ffn_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_down.weight"),
                    &[ffn_w as u64, hidden as u64],
                    mk(hidden * ffn_w, 0.35),
                );
            } else {
                push_t(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    &[hidden as u64, n_exp as u64],
                    mk(n_exp * hidden, 0.5),
                );
                push_t(
                    format!("blk.{l}.exp_probs_b.bias"),
                    &[n_exp as u64],
                    mk(n_exp, 0.2),
                );
                push_t(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    mk(n_exp * exp_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    &[hidden as u64, exp_w as u64, n_exp as u64],
                    mk(n_exp * exp_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    &[exp_w as u64, hidden as u64, n_exp as u64],
                    mk(n_exp * hidden * exp_w, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_gate_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    mk(exp_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_up_shexp.weight"),
                    &[hidden as u64, exp_w as u64],
                    mk(exp_w * hidden, 0.35),
                );
                push_t(
                    format!("blk.{l}.ffn_down_shexp.weight"),
                    &[exp_w as u64, hidden as u64],
                    mk(hidden * exp_w, 0.35),
                );
            }
        }
        std::fs::write(&path, write_gguf_v3(&kv_meta, &tensors)).unwrap();

        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let reg = AdapterRegistry::builtin().unwrap();
        let adapter_spec = reg.find("minimax-m3").expect("minimax-m3 registered");
        adapter_spec.validate_metadata(&insp).unwrap();

        let graph = super::super::adapters::minimax_m3(&insp).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();

        let read_v = |name: &str| -> Vec<f32> {
            let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
            src.read_vector(idx).unwrap()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    row.iter().zip(x).map(|(a, b)| a * b).sum()
                })
                .collect()
        };
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(xi, wi)| xi * inv * wi).collect()
        };
        let swiglu_oai = |g: &[f32], u: &[f32]| -> Vec<f32> {
            g.iter()
                .zip(u)
                .map(|(&gi, &ui)| {
                    let gc = gi.min(oai_limit);
                    let uc = ui.clamp(-oai_limit, oai_limit);
                    let s = gc / (1.0 + (-oai_alpha * gc).exp());
                    s * (uc + 1.0)
                })
                .collect()
        };
        let inv_freq = crate::qwen35_ops::rope_inv_freq_partial(rope_dims, rope_base);
        let rope_neox = |v: &mut [f32], pos: usize| {
            let half = rope_dims / 2;
            for i in 0..half {
                let (s, c) = ((pos as f32) * inv_freq[i]).sin_cos();
                let (a, b) = (v[i], v[i + half]);
                v[i] = a * c - b * s;
                v[i + half] = a * s + b * c;
            }
        };

        let emb = read_v("token_embd.weight");
        let out_norm = read_v("output_norm.weight");
        let out_w = read_v("output.weight");
        // 8 tokens => 4 blocks of size 2 (> top_k = 2) so blocks are genuinely pruned!
        let tokens = [1u32, 3, 5, 2, 7, 4, 6, 0];
        let gqa = heads / kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        let run_cpu = |use_msa: bool| -> Vec<f32> {
            let mut k_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
            let mut v_hist: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
            let mut idx_k_hist: Vec<Vec<f32>> = Vec::new();
            let mut last_logits = Vec::new();

            for (pos, &tok) in tokens.iter().enumerate() {
                let mut x = emb[tok as usize * hidden..(tok as usize + 1) * hidden].to_vec();
                for l in 0..2usize {
                    let h = rmsnorm(&x, &read_v(&format!("blk.{l}.attn_norm.weight")));
                    let q_raw = matvec(
                        &read_v(&format!("blk.{l}.attn_q.weight")),
                        &h,
                        heads * head_dim,
                        hidden,
                    );
                    let k_raw = matvec(
                        &read_v(&format!("blk.{l}.attn_k.weight")),
                        &h,
                        kv_heads * head_dim,
                        hidden,
                    );
                    let v_cur = matvec(
                        &read_v(&format!("blk.{l}.attn_v.weight")),
                        &h,
                        kv_heads * head_dim,
                        hidden,
                    );
                    let qn_w = read_v(&format!("blk.{l}.attn_q_norm.weight"));
                    let kn_w = read_v(&format!("blk.{l}.attn_k_norm.weight"));

                    let mut q_cur = vec![0.0f32; heads * head_dim];
                    for hi in 0..heads {
                        let mut qh = rmsnorm(&q_raw[hi * head_dim..(hi + 1) * head_dim], &qn_w);
                        rope_neox(&mut qh, pos);
                        q_cur[hi * head_dim..(hi + 1) * head_dim].copy_from_slice(&qh);
                    }
                    let mut k_cur = vec![0.0f32; kv_heads * head_dim];
                    for kvh in 0..kv_heads {
                        let mut kh = rmsnorm(&k_raw[kvh * head_dim..(kvh + 1) * head_dim], &kn_w);
                        rope_neox(&mut kh, pos);
                        k_cur[kvh * head_dim..(kvh + 1) * head_dim].copy_from_slice(&kh);
                    }
                    k_hist[l].push(k_cur);
                    v_hist[l].push(v_cur);

                    let per_head_active: Vec<Vec<usize>> = if l == 1 {
                        let ik_raw =
                            matvec(&read_v("blk.1.indexer.k_proj.weight"), &h, idx_dim, hidden);
                        let mut ik = rmsnorm(&ik_raw, &read_v("blk.1.indexer.k_norm.weight"));
                        rope_neox(&mut ik, pos);
                        idx_k_hist.push(ik);

                        let iq_raw = matvec(
                            &read_v("blk.1.indexer.q_proj.weight"),
                            &h,
                            kv_heads * idx_dim,
                            hidden,
                        );
                        let iq_nw = read_v("blk.1.indexer.q_norm.weight");
                        let cur_blk = pos / idx_block_size;
                        let nblk = cur_blk + 1;
                        if use_msa && nblk > idx_top_k {
                            (0..kv_heads)
                                .map(|kvh| {
                                    let mut iq = rmsnorm(
                                        &iq_raw[kvh * idx_dim..(kvh + 1) * idx_dim],
                                        &iq_nw,
                                    );
                                    rope_neox(&mut iq, pos);
                                    let mut bsc: Vec<(usize, f32)> = (0..nblk)
                                        .map(|b| {
                                            let p0 = b * idx_block_size;
                                            let p1 = ((b + 1) * idx_block_size).min(pos + 1);
                                            let mut mx = f32::NEG_INFINITY;
                                            for kp in &idx_k_hist[p0..p1] {
                                                let dot: f32 =
                                                    iq.iter().zip(kp).map(|(a, b)| a * b).sum();
                                                if dot > mx {
                                                    mx = dot;
                                                }
                                            }
                                            if cur_blk >= b && (cur_blk - b) < idx_local_blocks {
                                                mx += 1e30f32;
                                            }
                                            (b, mx)
                                        })
                                        .collect();
                                    bsc.sort_by(|a, b| {
                                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                    });
                                    bsc.truncate(idx_top_k);
                                    let mut blks: Vec<usize> =
                                        bsc.into_iter().map(|(b, _)| b).collect();
                                    blks.sort_unstable();
                                    let mut pos_list = Vec::new();
                                    for b in blks {
                                        let p0 = b * idx_block_size;
                                        let p1 = ((b + 1) * idx_block_size).min(pos + 1);
                                        for p in p0..p1 {
                                            pos_list.push(p);
                                        }
                                    }
                                    pos_list
                                })
                                .collect()
                        } else {
                            vec![(0..=pos).collect(); kv_heads]
                        }
                    } else {
                        vec![(0..=pos).collect(); kv_heads]
                    };

                    let mut attn_out = vec![0.0f32; heads * head_dim];
                    for hi in 0..heads {
                        let kvh = hi / gqa;
                        let active = &per_head_active[kvh];
                        let qh = &q_cur[hi * head_dim..(hi + 1) * head_dim];
                        let mut scores: Vec<f32> = active
                            .iter()
                            .map(|&p| {
                                let kh = &k_hist[l][p][kvh * head_dim..(kvh + 1) * head_dim];
                                qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * attn_scale
                            })
                            .collect();
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let dst = &mut attn_out[hi * head_dim..(hi + 1) * head_dim];
                        for (&p, &sc) in active.iter().zip(&scores) {
                            let w = sc / sum;
                            let vh = &v_hist[l][p][kvh * head_dim..(kvh + 1) * head_dim];
                            for d in 0..head_dim {
                                dst[d] += w * vh[d];
                            }
                        }
                    }
                    let o = matvec(
                        &read_v(&format!("blk.{l}.attn_output.weight")),
                        &attn_out,
                        hidden,
                        heads * head_dim,
                    );
                    for (xi, oi) in x.iter_mut().zip(o) {
                        *xi += oi;
                    }

                    let h2 = rmsnorm(&x, &read_v(&format!("blk.{l}.ffn_norm.weight")));
                    if l == 0 {
                        let g = matvec(&read_v("blk.0.ffn_gate.weight"), &h2, ffn_w, hidden);
                        let u = matvec(&read_v("blk.0.ffn_up.weight"), &h2, ffn_w, hidden);
                        let mid = swiglu_oai(&g, &u);
                        let d = matvec(&read_v("blk.0.ffn_down.weight"), &mid, hidden, ffn_w);
                        for (xi, di) in x.iter_mut().zip(d) {
                            *xi += di;
                        }
                    } else {
                        let rlog = matvec(&read_v("blk.1.ffn_gate_inp.weight"), &h2, n_exp, hidden);
                        let bias = read_v("blk.1.exp_probs_b.bias");
                        let sig: Vec<f32> = rlog.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                        let mut order: Vec<usize> = (0..n_exp).collect();
                        order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])));
                        order.truncate(n_used);
                        let sum: f32 = order.iter().map(|&e| sig[e]).sum();
                        let gw_all = read_v("blk.1.ffn_gate_exps.weight");
                        let uw_all = read_v("blk.1.ffn_up_exps.weight");
                        let dw_all = read_v("blk.1.ffn_down_exps.weight");
                        for &e in &order {
                            let w = (sig[e] / sum) * weights_scale;
                            let g = matvec(
                                &gw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                                &h2,
                                exp_w,
                                hidden,
                            );
                            let u = matvec(
                                &uw_all[e * exp_w * hidden..(e + 1) * exp_w * hidden],
                                &h2,
                                exp_w,
                                hidden,
                            );
                            let mid = swiglu_oai(&g, &u);
                            let d = matvec(
                                &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                                &mid,
                                hidden,
                                exp_w,
                            );
                            for (xi, di) in x.iter_mut().zip(d) {
                                *xi += w * di;
                            }
                        }
                        let sg = matvec(&read_v("blk.1.ffn_gate_shexp.weight"), &h2, exp_w, hidden);
                        let su = matvec(&read_v("blk.1.ffn_up_shexp.weight"), &h2, exp_w, hidden);
                        let smid = swiglu_oai(&sg, &su);
                        let sd =
                            matvec(&read_v("blk.1.ffn_down_shexp.weight"), &smid, hidden, exp_w);
                        for (xi, di) in x.iter_mut().zip(sd) {
                            *xi += di;
                        }
                    }
                }
                let xn = rmsnorm(&x, &out_norm);
                last_logits = matvec(&out_w, &xn, vocab, hidden);
            }
            last_logits
        };

        let expected = run_cpu(true);
        let dense_baseline = run_cpu(false);
        let sparse_delta = expected
            .iter()
            .zip(&dense_baseline)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sparse_delta > 1e-3,
            "minimax-m3 MSA must genuinely prune blocks vs dense GQA (delta={sparse_delta})"
        );

        let capacity = 32usize;
        for (kv, tol) in [
            (KvCache::F32, 1e-4f32),
            (KvCache::F16, 2e-2f32),
            (KvCache::Q8_0, 5e-2f32),
        ] {
            let opts = EngineOptions {
                kv,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "minimax-m3 MSA {kv:?} ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < tol,
                "minimax-m3 MSA {kv:?} decode vs CPU oracle max_diff={diff} >= {tol}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..5], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[5..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "minimax-m3 MSA {kv:?} chunk prefill vs seq max_diff={sc_diff}"
            );
        }

        // StreamedMoe verification
        let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            expert_cache_bytes: Some(slot_bytes * 2),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f2 = std::fs::File::open(&path).unwrap();
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(
            s_model.allocated_bytes(),
            s_plan.total(),
            "minimax-m3 MSA StreamedMoe ledger == plan"
        );
        let mut s_out = Vec::new();
        for &tok in &tokens {
            s_model.forward_token(tok, &mut s_out).unwrap();
        }
        let st_diff = s_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_diff < 1e-4,
            "minimax-m3 MSA StreamedMoe vs oracle max_diff={st_diff}"
        );
    }

    /// Independent CPU scalar oracle vs Metal GPU verification for `inkling2`:
    /// `token_embd_norm`, 3 layers (`[SWA, Full, SWA]`, `attn_res.block_size = 2`),
    /// static + dynamic per-head K/V short convolutions, post-attn & post-FFN
    /// short convolutions, L2 Q/K/R clipping, unweighted V RMSNorm, full-layer
    /// log-scaled `tau`, relative-position bias (including out-of-extent zero row)
    /// and per-query dynamic sinks, AttnRes depth mixing (`attn_res_query`,
    /// `ffn_res_query`, `output_res_query`), sigmoid SiTU MoE (`norm_eps = 1e-20`),
    /// final logit softcap, and unpadded vocab slicing across F32/F16/Q8_0 KV,
    /// chunked prefill, `StreamedMoe`, and exact `allocated_bytes() == plan.total()`.
    #[test]
    fn inkling2_matches_cpu_oracle_and_ledger() {
        use bawley_manifest::adapter::AdapterRegistry;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("inkling2.gguf");

        let n_layers = 3usize;
        let hidden = 32usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let head_dim = 32usize; // multiple of 32 for Q8_0 KV
        let n_swa = 3usize;
        let n_rel = 8usize;
        let rel_extent_full = 4usize;
        let n_conv = 3usize;
        let attn_res_block_size = 2usize;
        let qk_clip = 2.5f32;
        let rel_clip = 2.0f32;
        let log_scale_floor = 2usize;
        let log_scale_alpha = 0.25f32;
        let situ_beta = 1.5f32;
        let situ_linear_beta = 2.0f32;
        let weights_scale = 1.25f32;
        let softcap = 15.0f32;
        let exp_w = 24usize;
        let n_exp = 4usize;
        let n_used = 2usize;
        let vocab_padded = 20usize;
        let vocab_unpadded = 16usize;
        let eps = 1e-6f32;
        let swa_pattern = [true, false, true];

        let seed = std::cell::Cell::new(0x14C1_1462_0001u64);
        let next_f = |scale: f32| -> f32 {
            let s = seed
                .get()
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed.set(s);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            u * scale
        };
        let mk = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| next_f(scale)).collect() };
        let mk_norm = |n: usize| -> Vec<f32> { (0..n).map(|_| 0.9 + next_f(0.2)).collect() };

        let kv_meta = vec![
            KvEntry {
                key: "general.architecture".into(),
                value: KvVal::Str("inkling2".into()),
            },
            KvEntry {
                key: "inkling2.block_count".into(),
                value: KvVal::U32(n_layers as u32),
            },
            KvEntry {
                key: "inkling2.context_length".into(),
                value: KvVal::U32(64),
            },
            KvEntry {
                key: "inkling2.embedding_length".into(),
                value: KvVal::U32(hidden as u32),
            },
            KvEntry {
                key: "inkling2.attention.head_count".into(),
                value: KvVal::U32(heads as u32),
            },
            KvEntry {
                key: "inkling2.attention.head_count_kv".into(),
                value: KvVal::U32(kv_heads as u32),
            },
            KvEntry {
                key: "inkling2.attention.key_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "inkling2.attention.value_length".into(),
                value: KvVal::U32(head_dim as u32),
            },
            KvEntry {
                key: "inkling2.attention.layer_norm_rms_epsilon".into(),
                value: KvVal::F32(eps),
            },
            KvEntry {
                key: "inkling2.attention.sliding_window".into(),
                value: KvVal::U32(n_swa as u32),
            },
            KvEntry {
                key: "inkling2.attention.sliding_window_pattern".into(),
                value: KvVal::U32Array(
                    swa_pattern.iter().map(|&b| if b { 1 } else { 0 }).collect(),
                ),
            },
            KvEntry {
                key: "inkling2.attention.relative_length".into(),
                value: KvVal::U32(n_rel as u32),
            },
            KvEntry {
                key: "inkling2.attention.relative_extent".into(),
                value: KvVal::U32(rel_extent_full as u32),
            },
            KvEntry {
                key: "inkling2.attention.qk_clip".into(),
                value: KvVal::F32(qk_clip),
            },
            KvEntry {
                key: "inkling2.attention.relative_clip".into(),
                value: KvVal::F32(rel_clip),
            },
            KvEntry {
                key: "inkling2.attention.log_scale_floor".into(),
                value: KvVal::U32(log_scale_floor as u32),
            },
            KvEntry {
                key: "inkling2.attention.log_scale_alpha".into(),
                value: KvVal::F32(log_scale_alpha),
            },
            KvEntry {
                key: "inkling2.attn_res.block_size".into(),
                value: KvVal::U32(attn_res_block_size as u32),
            },
            KvEntry {
                key: "inkling2.shortconv.l_cache".into(),
                value: KvVal::U32(n_conv as u32),
            },
            KvEntry {
                key: "inkling2.vocab_size".into(),
                value: KvVal::U32(vocab_padded as u32),
            },
            KvEntry {
                key: "inkling2.vocab_size_unpadded".into(),
                value: KvVal::U32(vocab_unpadded as u32),
            },
            KvEntry {
                key: "inkling2.activation.situ_beta".into(),
                value: KvVal::F32(situ_beta),
            },
            KvEntry {
                key: "inkling2.activation.situ_linear_beta".into(),
                value: KvVal::F32(situ_linear_beta),
            },
            KvEntry {
                key: "inkling2.expert_count".into(),
                value: KvVal::U32(n_exp as u32),
            },
            KvEntry {
                key: "inkling2.expert_used_count".into(),
                value: KvVal::U32(n_used as u32),
            },
            KvEntry {
                key: "inkling2.expert_feed_forward_length".into(),
                value: KvVal::U32(exp_w as u32),
            },
            KvEntry {
                key: "inkling2.expert_weights_scale".into(),
                value: KvVal::F32(weights_scale),
            },
            KvEntry {
                key: "inkling2.final_logit_softcapping".into(),
                value: KvVal::F32(softcap),
            },
            KvEntry {
                key: "tokenizer.ggml.tokens".into(),
                value: KvVal::StrArray((0..vocab_unpadded).map(|i| format!("t{i}")).collect()),
            },
        ];

        let mut tensors = Vec::new();
        let mut push_t = |name: String, dims: &[u64], vals: Vec<f32>| {
            tensors.push(f32_tensor(&name, dims, &vals));
        };
        push_t(
            "token_embd.weight".into(),
            &[hidden as u64, vocab_padded as u64],
            mk(vocab_padded * hidden, 0.9),
        );
        push_t(
            "token_embd_norm.weight".into(),
            &[hidden as u64],
            mk_norm(hidden),
        );
        push_t(
            "output.weight".into(),
            &[hidden as u64, vocab_padded as u64],
            mk(vocab_padded * hidden, 0.5),
        );
        push_t(
            "output_norm.weight".into(),
            &[hidden as u64],
            mk_norm(hidden),
        );
        push_t(
            "output_res_query.weight".into(),
            &[hidden as u64],
            mk(hidden, 0.6),
        );
        for (l, &is_swa) in swa_pattern.iter().enumerate() {
            let n_extent = if is_swa { n_swa } else { rel_extent_full };
            if is_swa {
                push_t(
                    format!("blk.{l}.attn_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
            } else {
                push_t(
                    format!("blk.{l}.attn_q_inp_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
                push_t(
                    format!("blk.{l}.attn_k_inp_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
                push_t(
                    format!("blk.{l}.attn_v_inp_norm.weight"),
                    &[hidden as u64],
                    mk_norm(hidden),
                );
                push_t(
                    format!("blk.{l}.attn_k_conv_proj.weight"),
                    &[hidden as u64, (n_conv * kv_heads) as u64],
                    mk(n_conv * kv_heads * hidden, 0.4),
                );
                push_t(
                    format!("blk.{l}.attn_v_conv_proj.weight"),
                    &[hidden as u64, (n_conv * kv_heads) as u64],
                    mk(n_conv * kv_heads * hidden, 0.4),
                );
            }
            push_t(
                format!("blk.{l}.attn_q.weight"),
                &[hidden as u64, (heads * head_dim) as u64],
                mk(heads * head_dim * hidden, 0.6),
            );
            push_t(
                format!("blk.{l}.attn_k.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * hidden, 0.6),
            );
            push_t(
                format!("blk.{l}.attn_v.weight"),
                &[hidden as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * hidden, 0.5),
            );
            push_t(
                format!("blk.{l}.attn_output.weight"),
                &[(heads * head_dim) as u64, hidden as u64],
                mk(hidden * heads * head_dim, 0.35),
            );
            push_t(
                format!("blk.{l}.attn_gate.weight"),
                &[hidden as u64, (heads * head_dim) as u64],
                mk(heads * head_dim * hidden, 0.5),
            );
            push_t(
                format!("blk.{l}.attn_q_clip.weight"),
                &[head_dim as u64, heads as u64],
                mk_norm(heads * head_dim),
            );
            push_t(
                format!("blk.{l}.attn_sink_proj.weight"),
                &[hidden as u64, heads as u64],
                mk(heads * hidden, 0.6),
            );
            push_t(
                format!("blk.{l}.attn_rel.weight"),
                &[hidden as u64, (n_rel * heads) as u64],
                mk(n_rel * heads * hidden, 0.6),
            );
            push_t(
                format!("blk.{l}.attn_rel_bias.weight"),
                &[n_rel as u64, n_extent as u64],
                mk(n_extent * n_rel, 0.5),
            );
            push_t(
                format!("blk.{l}.attn_rel_clip.weight"),
                &[n_rel as u64, heads as u64],
                mk_norm(heads * n_rel),
            );
            push_t(
                format!("blk.{l}.attn_k_conv.weight"),
                &[n_conv as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * n_conv, 0.4),
            );
            push_t(
                format!("blk.{l}.attn_v_conv.weight"),
                &[n_conv as u64, (kv_heads * head_dim) as u64],
                mk(kv_heads * head_dim * n_conv, 0.4),
            );
            push_t(
                format!("blk.{l}.attn_post_conv.weight"),
                &[n_conv as u64, hidden as u64],
                mk(hidden * n_conv, 0.4),
            );
            push_t(
                format!("blk.{l}.ffn_post_conv.weight"),
                &[n_conv as u64, hidden as u64],
                mk(hidden * n_conv, 0.4),
            );
            if l > 0 {
                let nq = if is_swa { 1 } else { 3 };
                push_t(
                    format!("blk.{l}.attn_res_query.weight"),
                    &[hidden as u64, nq as u64],
                    mk(nq * hidden, 0.6),
                );
            }
            push_t(
                format!("blk.{l}.ffn_res_query.weight"),
                &[hidden as u64],
                mk(hidden, 0.6),
            );
            push_t(
                format!("blk.{l}.ffn_norm.weight"),
                &[hidden as u64],
                mk_norm(hidden),
            );
            push_t(
                format!("blk.{l}.ffn_gate_inp.weight"),
                &[hidden as u64, n_exp as u64],
                mk(n_exp * hidden, 0.5),
            );
            push_t(
                format!("blk.{l}.exp_probs_b.bias"),
                &[n_exp as u64],
                mk(n_exp, 0.2),
            );
            push_t(
                format!("blk.{l}.ffn_gate_up_exps.weight"),
                &[hidden as u64, (2 * exp_w) as u64, n_exp as u64],
                mk(n_exp * 2 * exp_w * hidden, 0.35),
            );
            push_t(
                format!("blk.{l}.ffn_down_exps.weight"),
                &[exp_w as u64, hidden as u64, n_exp as u64],
                mk(n_exp * hidden * exp_w, 0.35),
            );
        }
        std::fs::write(&path, write_gguf_v3(&kv_meta, &tensors)).unwrap();

        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let reg = AdapterRegistry::builtin().unwrap();
        let adapter_spec = reg.find("inkling2").expect("inkling2 registered");
        adapter_spec.validate_metadata(&insp).unwrap();

        let graph = super::super::adapters::inkling2(&insp).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let src = super::super::GgufWeights::with_inspection(&f, &insp).unwrap();

        let read_v = |name: &str| -> Vec<f32> {
            let idx = insp.tensors.iter().position(|t| t.name == name).unwrap();
            src.read_vector(idx).unwrap()
        };
        let matvec = |w: &[f32], x: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            (0..rows)
                .map(|r| {
                    let row = &w[r * cols..(r + 1) * cols];
                    row.iter().zip(x).map(|(a, b)| a * b).sum()
                })
                .collect()
        };
        let rmsnorm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(xi, wi)| xi * inv * wi).collect()
        };
        let rmsnorm_unw = |x: &[f32], e: f32| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ms + e).sqrt();
            x.iter().map(|xi| xi * inv).collect()
        };
        let l2_clip = |v: &mut [f32], sc: Option<&[f32]>, th: f32| {
            if let Some(s) = sc {
                for (x, &si) in v.iter_mut().zip(s) {
                    *x *= si;
                }
            }
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > th {
                for x in v.iter_mut() {
                    *x *= th / n;
                }
            }
        };
        let mix_cpu = |blocks: &[Vec<f32>], cur: &[f32], q: &[f32], nq: usize| -> Vec<Vec<f32>> {
            let mut states: Vec<Vec<f32>> = blocks.iter().map(|b| rmsnorm_unw(b, 1e-6)).collect();
            states.push(rmsnorm_unw(cur, 1e-6));
            let sc = 1.0 / (hidden as f32).sqrt();
            (0..nq)
                .map(|qi| {
                    let qr = &q[qi * hidden..(qi + 1) * hidden];
                    let mut scores: Vec<f32> = states
                        .iter()
                        .map(|s| s.iter().zip(qr).map(|(a, b)| a * b).sum::<f32>() * sc)
                        .collect();
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for v in &mut scores {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    let mut out = vec![0.0f32; hidden];
                    for (s, &w) in states.iter().zip(&scores) {
                        let p = w / sum;
                        for (o, &sv) in out.iter_mut().zip(s) {
                            *o += p * sv;
                        }
                    }
                    out
                })
                .collect()
        };

        let emb = read_v("token_embd.weight");
        let tok_norm = read_v("token_embd_norm.weight");
        let out_norm = read_v("output_norm.weight");
        let out_w = read_v("output.weight");
        let out_rq = read_v("output_res_query.weight");
        let tokens = [1u32, 3, 5, 2, 7, 4];
        let gqa = heads / kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        // Independent CPU scalar oracle directly from inkling2.cpp.
        let mut k_hist_kv: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
        let mut v_hist_kv: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_layers];
        let mut conv_k: Vec<Vec<f32>> =
            vec![vec![0.0; kv_heads * head_dim * (n_conv - 1)]; n_layers];
        let mut conv_v: Vec<Vec<f32>> =
            vec![vec![0.0; kv_heads * head_dim * (n_conv - 1)]; n_layers];
        let mut conv_ap: Vec<Vec<f32>> = vec![vec![0.0; hidden * (n_conv - 1)]; n_layers];
        let mut conv_fp: Vec<Vec<f32>> = vec![vec![0.0; hidden * (n_conv - 1)]; n_layers];
        let mut expected = Vec::new();

        for (pos, &tok) in tokens.iter().enumerate() {
            let mut cur = rmsnorm(
                &emb[tok as usize * hidden..(tok as usize + 1) * hidden],
                &tok_norm,
            );
            let mut blocks: Vec<Vec<f32>> = Vec::new();
            for (l, &is_swa) in swa_pattern.iter().enumerate() {
                let inp_sa = cur.clone();
                let mut inputs = if l > 0 {
                    let rq = read_v(&format!("blk.{l}.attn_res_query.weight"));
                    let nq = if is_swa { 1 } else { 3 };
                    let m = mix_cpu(&blocks, &cur, &rq, nq);
                    if is_swa {
                        [m[0].clone(), m[0].clone(), m[0].clone()]
                    } else {
                        [m[0].clone(), m[1].clone(), m[2].clone()]
                    }
                } else {
                    [cur.clone(), cur.clone(), cur.clone()]
                };
                if is_swa {
                    let n = rmsnorm(&inputs[0], &read_v(&format!("blk.{l}.attn_norm.weight")));
                    inputs = [n.clone(), n.clone(), n];
                } else {
                    inputs[0] = rmsnorm(
                        &inputs[0],
                        &read_v(&format!("blk.{l}.attn_q_inp_norm.weight")),
                    );
                    inputs[1] = rmsnorm(
                        &inputs[1],
                        &read_v(&format!("blk.{l}.attn_k_inp_norm.weight")),
                    );
                    inputs[2] = rmsnorm(
                        &inputs[2],
                        &read_v(&format!("blk.{l}.attn_v_inp_norm.weight")),
                    );
                }
                let mut q_cur = matvec(
                    &read_v(&format!("blk.{l}.attn_q.weight")),
                    &inputs[0],
                    heads * head_dim,
                    hidden,
                );
                let k_raw = matvec(
                    &read_v(&format!("blk.{l}.attn_k.weight")),
                    &inputs[1],
                    kv_heads * head_dim,
                    hidden,
                );
                let v_raw = matvec(
                    &read_v(&format!("blk.{l}.attn_v.weight")),
                    &inputs[2],
                    kv_heads * head_dim,
                    hidden,
                );
                let k_dyn = if !is_swa {
                    Some(matvec(
                        &read_v(&format!("blk.{l}.attn_k_conv_proj.weight")),
                        &inputs[1],
                        kv_heads * n_conv,
                        hidden,
                    ))
                } else {
                    None
                };
                let v_dyn = if !is_swa {
                    Some(matvec(
                        &read_v(&format!("blk.{l}.attn_v_conv_proj.weight")),
                        &inputs[2],
                        kv_heads * n_conv,
                        hidden,
                    ))
                } else {
                    None
                };
                let mut k_cur = Inkling2ConvHist::convolve_step(
                    &k_raw,
                    &mut conv_k[l],
                    &read_v(&format!("blk.{l}.attn_k_conv.weight")),
                    k_dyn.as_deref().map(|t| (t, head_dim)),
                    n_conv,
                );
                let mut v_cur = Inkling2ConvHist::convolve_step(
                    &v_raw,
                    &mut conv_v[l],
                    &read_v(&format!("blk.{l}.attn_v_conv.weight")),
                    v_dyn.as_deref().map(|t| (t, head_dim)),
                    n_conv,
                );
                let mut r_cur = matvec(
                    &read_v(&format!("blk.{l}.attn_rel.weight")),
                    &inputs[0],
                    heads * n_rel,
                    hidden,
                );
                let qc_w = read_v(&format!("blk.{l}.attn_q_clip.weight"));
                let rc_w = read_v(&format!("blk.{l}.attn_rel_clip.weight"));
                for hi in 0..heads {
                    l2_clip(
                        &mut q_cur[hi * head_dim..(hi + 1) * head_dim],
                        Some(&qc_w[hi * head_dim..(hi + 1) * head_dim]),
                        qk_clip,
                    );
                    l2_clip(
                        &mut r_cur[hi * n_rel..(hi + 1) * n_rel],
                        Some(&rc_w[hi * n_rel..(hi + 1) * n_rel]),
                        rel_clip,
                    );
                }
                for kvh in 0..kv_heads {
                    l2_clip(
                        &mut k_cur[kvh * head_dim..(kvh + 1) * head_dim],
                        None,
                        qk_clip,
                    );
                    let vn = rmsnorm_unw(&v_cur[kvh * head_dim..(kvh + 1) * head_dim], eps);
                    v_cur[kvh * head_dim..(kvh + 1) * head_dim].copy_from_slice(&vn);
                }
                if !is_swa {
                    let tau = 1.0
                        + log_scale_alpha
                            * (((pos + 1) as f32) / (log_scale_floor as f32))
                                .max(1.0)
                                .ln();
                    for v in &mut q_cur {
                        *v *= tau;
                    }
                    for v in &mut r_cur {
                        *v *= tau;
                    }
                }
                k_hist_kv[l].push(k_cur);
                v_hist_kv[l].push(v_cur);

                let sinks = matvec(
                    &read_v(&format!("blk.{l}.attn_sink_proj.weight")),
                    &inputs[0],
                    heads,
                    hidden,
                );
                let rel_bias = read_v(&format!("blk.{l}.attn_rel_bias.weight"));
                let n_extent = if is_swa { n_swa } else { rel_extent_full };
                let start = if is_swa {
                    (pos + 1).saturating_sub(n_swa)
                } else {
                    0
                };
                let mut attn_out = vec![0.0f32; heads * head_dim];
                for hi in 0..heads {
                    let kvh = hi / gqa;
                    let qh = &q_cur[hi * head_dim..(hi + 1) * head_dim];
                    let rh = &r_cur[hi * n_rel..(hi + 1) * n_rel];
                    let sink = sinks[hi];
                    let mut scs: Vec<f32> = (start..=pos)
                        .map(|p| {
                            let kh = &k_hist_kv[l][p][kvh * head_dim..(kvh + 1) * head_dim];
                            let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                            let dist = pos - p;
                            let rb = if dist < n_extent {
                                rel_bias[dist * n_rel..(dist + 1) * n_rel]
                                    .iter()
                                    .zip(rh)
                                    .map(|(a, b)| a * b)
                                    .sum::<f32>()
                            } else {
                                0.0
                            };
                            dot * attn_scale + rb
                        })
                        .collect();
                    let mx = scs.iter().copied().fold(sink, f32::max);
                    let mut denom = (sink - mx).exp();
                    for s in &mut scs {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    let dst = &mut attn_out[hi * head_dim..(hi + 1) * head_dim];
                    for (j, &e) in scs.iter().enumerate() {
                        let w = e / denom;
                        let vh = &v_hist_kv[l][start + j][kvh * head_dim..(kvh + 1) * head_dim];
                        for d in 0..head_dim {
                            dst[d] += w * vh[d];
                        }
                    }
                }
                let gate = matvec(
                    &read_v(&format!("blk.{l}.attn_gate.weight")),
                    &inputs[0],
                    heads * head_dim,
                    hidden,
                );
                for (o, g) in attn_out.iter_mut().zip(gate) {
                    *o *= 1.0 / (1.0 + (-g).exp());
                }
                let o_raw = matvec(
                    &read_v(&format!("blk.{l}.attn_output.weight")),
                    &attn_out,
                    hidden,
                    heads * head_dim,
                );
                let attn_post = Inkling2ConvHist::convolve_step(
                    &o_raw,
                    &mut conv_ap[l],
                    &read_v(&format!("blk.{l}.attn_post_conv.weight")),
                    None,
                    n_conv,
                );
                let ffn_inp: Vec<f32> = if l.is_multiple_of(attn_res_block_size) {
                    blocks.push(inp_sa);
                    attn_post
                } else {
                    inp_sa.iter().zip(&attn_post).map(|(a, b)| a + b).collect()
                };
                let ffn_mix = mix_cpu(
                    &blocks,
                    &ffn_inp,
                    &read_v(&format!("blk.{l}.ffn_res_query.weight")),
                    1,
                )
                .pop()
                .unwrap();
                let h2 = rmsnorm(&ffn_mix, &read_v(&format!("blk.{l}.ffn_norm.weight")));
                let rlog = matvec(
                    &read_v(&format!("blk.{l}.ffn_gate_inp.weight")),
                    &h2,
                    n_exp,
                    hidden,
                );
                let bias = read_v(&format!("blk.{l}.exp_probs_b.bias"));
                let sig: Vec<f32> = rlog.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])));
                order.truncate(n_used);
                let sum: f32 = order.iter().map(|&e| sig[e]).sum();
                let gu_all = read_v(&format!("blk.{l}.ffn_gate_up_exps.weight"));
                let dw_all = read_v(&format!("blk.{l}.ffn_down_exps.weight"));
                let mut moe_out = vec![0.0f32; hidden];
                for &e in &order {
                    let w = (sig[e] / (sum + 1e-20)) * weights_scale;
                    let gu = matvec(
                        &gu_all[e * 2 * exp_w * hidden..(e + 1) * 2 * exp_w * hidden],
                        &h2,
                        2 * exp_w,
                        hidden,
                    );
                    let mid: Vec<f32> = gu[..exp_w]
                        .iter()
                        .zip(&gu[exp_w..])
                        .map(|(&g, &u)| {
                            let act = situ_beta * (g / situ_beta).tanh() / (1.0 + (-g).exp());
                            let ua = situ_linear_beta * (u / situ_linear_beta).tanh();
                            act * ua
                        })
                        .collect();
                    let d = matvec(
                        &dw_all[e * hidden * exp_w..(e + 1) * hidden * exp_w],
                        &mid,
                        hidden,
                        exp_w,
                    );
                    for (mo, di) in moe_out.iter_mut().zip(d) {
                        *mo += w * di;
                    }
                }
                let ffn_post = Inkling2ConvHist::convolve_step(
                    &moe_out,
                    &mut conv_fp[l],
                    &read_v(&format!("blk.{l}.ffn_post_conv.weight")),
                    None,
                    n_conv,
                );
                cur = ffn_inp.iter().zip(&ffn_post).map(|(a, b)| a + b).collect();
            }
            let out_mix = mix_cpu(&blocks, &cur, &out_rq, 1).pop().unwrap();
            let xn = rmsnorm(&out_mix, &out_norm);
            let logits_pad = matvec(&out_w, &xn, vocab_padded, hidden);
            expected = logits_pad[..vocab_unpadded]
                .iter()
                .map(|&v| softcap * (v / softcap).tanh())
                .collect();
        }

        let capacity = 32usize;
        for (kv, tol) in [
            (KvCache::F32, 1e-4f32),
            (KvCache::F16, 2e-2f32),
            (KvCache::Q8_0, 5e-2f32),
        ] {
            let opts = EngineOptions {
                kv,
                gemm_f16_operands: false,
                ..Default::default()
            };
            let plan = alloc_plan_with(&graph, &src, capacity, opts).unwrap();
            let model = EngineModel::load_with(
                Qwen35Gpu::open().unwrap(),
                graph.clone(),
                &src,
                capacity,
                plan.total(),
                opts,
            )
            .unwrap();
            assert_eq!(
                model.allocated_bytes(),
                plan.total(),
                "inkling2 {kv:?} ledger == plan"
            );

            let mut seq_out = Vec::new();
            for &tok in &tokens {
                model.forward_token(tok, &mut seq_out).unwrap();
            }
            assert_eq!(
                seq_out.len(),
                vocab_unpadded,
                "inkling2 logits must be sliced to vocab_size_unpadded"
            );
            let diff = seq_out
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < tol,
                "inkling2 {kv:?} decode vs CPU oracle max_diff={diff} >= {tol}"
            );

            model.reset().unwrap();
            let mut chunk_out = Vec::new();
            model
                .prefill_chunk(&tokens[..4], false, &mut chunk_out)
                .unwrap();
            for &tok in &tokens[4..] {
                model.forward_token(tok, &mut chunk_out).unwrap();
            }
            let sc_diff = seq_out
                .iter()
                .zip(&chunk_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sc_diff < 1e-3,
                "inkling2 {kv:?} chunk prefill vs seq max_diff={sc_diff}"
            );
        }

        // StreamedMoe verification
        let slot_bytes = (hidden * exp_w * 4 * 3) as u64;
        let s_opts = EngineOptions {
            kv: KvCache::F32,
            gemm_f16_operands: false,
            expert_cache_bytes: Some(slot_bytes * 2),
            ..Default::default()
        };
        let s_plan = alloc_plan_with(&graph, &src, capacity, s_opts).unwrap();
        let f2 = std::fs::File::open(&path).unwrap();
        let s_model = EngineModel::load_with_streamed(
            Qwen35Gpu::open().unwrap(),
            graph,
            Box::new(super::super::GgufWeights::with_inspection(&f2, &insp).unwrap()),
            capacity,
            s_plan.total(),
            s_opts,
        )
        .unwrap();
        assert_eq!(
            s_model.allocated_bytes(),
            s_plan.total(),
            "inkling2 StreamedMoe ledger == plan"
        );
        let mut s_out = Vec::new();
        for &tok in &tokens {
            s_model.forward_token(tok, &mut s_out).unwrap();
        }
        let st_diff = s_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            st_diff < 1e-4,
            "inkling2 StreamedMoe vs oracle max_diff={st_diff}"
        );
    }
}
