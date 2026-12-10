//! BawleyCore executor: the `InferenceBackend` implementation.
//!
//! Stage 0 executes dense Qwen3 GGUF artifacts with scalar f32 reference
//! kernels and bounded weight streaming. It is uncertified by construction:
//! `EngineIdentity.certified` is false, and its note says exactly what it is.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Deserialize;

use bawley_backend::output::VisibleOutputBuffer;
use bawley_backend::{
    ArtifactRef, BackendCapabilities, BackendId, BackendStats, BatchControl, BatchEvent,
    FinishReason, GenControl, GenOutcome, GenerateRequest, InferenceBackend, RequestTiming,
    RunState, StorageStats,
};
use bawley_manifest::adapter::AdapterRegistry;
use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::plan::{ExecutionMode, ExecutionPlan};
use bawley_manifest::records::EngineIdentity;
use bawley_manifest::units::Bytes;
use bawley_manifest::{BACKEND_ABI_VERSION, WORKER_PROTOCOL_VERSION};

use crate::completion::CompletionTracker;
use crate::engine::metal::{
    self as engine_metal, EngineModel, EngineOptions, GreedyInput, KvCache, PendingToken,
};
use crate::forward::{
    self, Forward, KvPrecision, KvState, ModelWeights, NumericalProfile, ProfileCounters,
};
use crate::kernels::{KernelSelection, ResolvedKernels};
use crate::loader::{BlockLoader, BlockPolicy, StorageSelection};
use crate::model;
use crate::qwen35_forward::{ArtifactTensorSource, TensorSource};
use crate::qwen35_gpu::{GpuAllocPlan, Qwen35Gpu};
use crate::sampling::{self, Rng, SamplingConfig};
use crate::tensor;
use crate::tokenizer::{DecodeVocab, Utf8StreamDecoder};

/// Defaults; overridable per run through the versioned Load options.
pub const DEFAULT_CACHE_BYTES: u64 = 512 * 1024 * 1024;
pub const DEFAULT_BLOCK_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct BawleyCoreOptions {
    weight_cache_bytes: Option<u64>,
    block_bytes: Option<u64>,
    /// "oracle-f32" (default) or "llama-cpu" (mirrors pinned llama.cpp CPU
    /// kernels; used for reference comparisons).
    numerical_profile: Option<String>,
    /// KV cache precision: "f32" (default) or "f16". Stored entries are
    /// f16-representable f32 values when "f16"; the actual setting is
    /// reported in stats so comparisons never trust the request alone.
    kv_precision: Option<String>,
    /// Verify the artifact's canonical content digest before executing
    /// (default true; a bounded single streaming pass). Disabling is an
    /// explicit, recorded choice.
    verify_content_hash: Option<bool>,
    /// Enable phase profiling counters (also via BAWLEY_TUCKORE_PROFILE=1).
    profile: Option<bool>,
    /// Kernel implementation: "auto" (default; NEON where the target has
    /// it), "scalar" (force the portable reference kernels), or "neon"
    /// (require NEON; refused where unavailable).
    kernels: Option<KernelSelection>,
    /// Weight-block storage: "auto" (default; map when possible), "mapped"
    /// (require the zero-copy mapping), or "owned" (always copy into
    /// bounded buffers).
    storage: Option<StorageSelection>,
    /// Metal prefill micro-batch (default 8, bounded 1..=32; the effective
    /// size is the largest candidate whose exact workspace geometry fits
    /// the admitted workspaces reservation). Applies to `--kernels metal`
    /// only; refused elsewhere rather than ignored.
    prefill_batch: Option<u32>,
    /// Engine prefix cache (ADR-012 step 2); default on. Benchmarks turn it
    /// off so repeated prompts never become hidden cache hits.
    #[serde(default)]
    prefix_cache: Option<bool>,
    /// Speculative greedy decoding with the artifact's MTP head (ADR-012
    /// step 3); default off. Greedy output is token-identical to plain
    /// decoding; refused for an artifact without an MTP block.
    #[serde(default)]
    speculative: Option<bool>,
    /// Universal drafter-free n-gram / prompt-lookup speculative greedy
    /// decoding (ADR-014 item 3); default off. Works on every Metal engine
    /// model family with zero extra weights and token-identical greedy output.
    #[serde(default)]
    speculative_lookup: Option<bool>,
    /// Decode batch slots (ADR-014 item 1): the number of concurrent
    /// member sessions the engine holds state for — the per-slot KV
    /// planes and recurrent state are priced into the plan's kv_state
    /// reservation (admission decides the batch width). Default 1 (the
    /// single-session engine). Refused together with `speculative` or
    /// `prefix_cache` in this build.
    #[serde(default)]
    decode_slots: Option<u32>,
    /// External small draft GGUF model path for speculative decoding
    /// (ADR-014 item 3): token-identical greedy + exact Leviathan/Chen
    /// stochastic rejection sampling at temperature > 0.
    #[serde(default)]
    draft_model: Option<String>,
    /// Optional GGUF multimodal vision projector (`mmproj`) path for image
    /// inputs on OpenAI/Anthropic/Ollama APIs and CLI.
    #[serde(default)]
    mmproj: Option<String>,
}

struct Loaded {
    loader: Arc<BlockLoader>,
    tracker: Arc<CompletionTracker>,
    weights: Arc<ModelWeights>,
    tokenizer: DecodeVocab,
    context_total: u64,
    profile: NumericalProfile,
    kv_precision: KvPrecision,
    counters: ProfileCounters,
    kernels: ResolvedKernels,
    /// KV bytes allocated for the most recent request (the request's actual
    /// prompt+output need), set at generate time. The prepared capacity is
    /// `context_total`; per-request sessions are allocated for their own
    /// admitted need, never for a previously prepared larger capacity.
    session_kv_bytes: Arc<AtomicU64>,
    /// Largest weight-cache allocation this load can retain between
    /// requests: the cache budget clamped to the payload, plus one block of
    /// transient overhead. This is exactly the quantity the load-time
    /// arena check validated against the plan, reported so the supervisor
    /// can re-check it against every later plan before reusing the worker.
    retained_weight_bytes: u64,
}

/// A loaded artifact served by the unified engine on the resident Metal
/// path (ADR-011): `qwen35`, and dense `qwen3` with `--kernels metal`.
/// Weights, KV planes and any recurrent/convolution state live on one GPU
/// owner for the prepared capacity; every request starts from a reset
/// session, so state is never shared across requests.
struct EngineLoaded {
    /// The graph executed by the unified engine.
    model: EngineModel,
    /// Optional external small draft model for speculative decoding
    /// (`--draft-model`), vocabulary-verified and budget-checked at load.
    draft_model: Option<EngineModel>,
    /// Optional multimodal vision encoder (`--mmproj`) producing
    /// `[n_patches, hidden]` image embeddings for `EngineModel::prefill_embeds`.
    vision: Option<crate::vision::VisionEncoder>,
    /// Declared KV cache precision of the attention layers.
    kv: KvCache,
    /// Kernel identity reported in records.
    kernel_id: String,
    /// Resolved numerical profile of the engine's GEMM operands
    /// (metal-f16-act default, oracle-f32 opt-out), reported in stats.
    numerical_profile: &'static str,
    tokenizer: DecodeVocab,
    eos_token_id: Option<u32>,
    context_total: u64,
    /// Exact preflighted GPU allocation (equal to the device ledger after
    /// load); each class was checked against its plan reservation.
    alloc: GpuAllocPlan,
    /// Session state bytes used by the most recent request (the prepared
    /// state; 0 before the first request).
    session_kv_bytes: Arc<AtomicU64>,
    /// Prompt positions the most recent request resumed from the prefix
    /// cache (0: cold).
    last_prefix_hit: AtomicU64,
    /// Whether the engine was loaded with the prefix cache.
    prefix_cache: bool,
    /// Number of concurrent decode slots prepared by this load (ADR-014 item 1).
    decode_slots: u32,
    counters: ProfileCounters,
}

/// The experimental custom native executor.
pub struct BawleyCore {
    loaded: Option<Loaded>,
    /// A model served by the unified engine on Metal (qwen35, and dense
    /// qwen3 with `--kernels metal`).
    engine: Option<EngineLoaded>,
    /// Dedicated bidirectional embedding encoder (`bert` / `nomic-bert`).
    encoder: Option<crate::encoder::BidirectionalEncoder>,
    /// Optional artificial per-token pacing (tests only; real forward work is
    /// its own pacing).
    pub per_token_delay: Duration,
    /// Shared cache-trim epoch (governor -> engine). Incremented via Control
    /// frames; applied by the forward loops at safe checkpoints.
    trim_epoch: Arc<std::sync::atomic::AtomicU64>,
    applied_trim_epoch: Arc<std::sync::atomic::AtomicU64>,
}

impl Default for BawleyCore {
    fn default() -> Self {
        Self::new()
    }
}

impl BawleyCore {
    pub fn new() -> Self {
        Self {
            loaded: None,
            engine: None,
            encoder: None,
            per_token_delay: Duration::ZERO,
            trim_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            applied_trim_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded.is_some() || self.engine.is_some() || self.encoder.is_some()
    }

    /// Applies a pending cache trim if the governor asked for one; returns
    /// the number of evicted blocks (0 when nothing was pending). Pinned,
    /// in-flight blocks are never evicted.
    fn apply_pending_trim(&self) -> usize {
        let requested = self.trim_epoch.load(Ordering::Relaxed);
        let applied = self.applied_trim_epoch.load(Ordering::Relaxed);
        if requested == applied {
            return 0;
        }
        if let Some(engine) = self.engine.as_ref() {
            let evicted = engine.model.clear_prefix_lru();
            engine
                .counters
                .trims_applied
                .fetch_add(1, Ordering::Relaxed);
            self.applied_trim_epoch.store(requested, Ordering::Relaxed);
            return evicted;
        }
        let Some(loaded) = self.loaded.as_ref() else {
            self.applied_trim_epoch.store(requested, Ordering::Relaxed);
            return 0;
        };
        let evicted = loaded.loader.evict_all();
        loaded
            .counters
            .trims_applied
            .fetch_add(1, Ordering::Relaxed);
        self.applied_trim_epoch.store(requested, Ordering::Relaxed);
        evicted
    }

    /// Engine identity (inherent form so the supervisor can query the
    /// backend's declared identity before any worker or load exists). After
    /// a load, `kernels` names the kernel package and the *resolved*
    /// implementation actually selected; before a load it declares the
    /// package without claiming an implementation.
    pub fn identity(&self) -> EngineIdentity {
        EngineIdentity {
            engine: BackendId::BawleyCore.as_str().to_string(),
            certified: false,
            backend_abi_version: BACKEND_ABI_VERSION,
            worker_protocol_version: WORKER_PROTOCOL_VERSION,
            kernels: if let Some(engine) = &self.engine {
                vec![engine.kernel_id.clone()]
            } else {
                kernel_ids(self.loaded.as_ref().map(|l| l.kernels))
            },
            build_id: crate::format_build_id(),
        }
    }
}

impl InferenceBackend for BawleyCore {
    fn backend_id(&self) -> BackendId {
        BackendId::BawleyCore
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            architectures: vec![
                "qwen2".to_string(),
                "qwen2moe".to_string(),
                "qwen3".to_string(),
                "qwen3moe".to_string(),
                "qwen35".to_string(),
                "qwen35moe".to_string(),
                "qwen4exp".to_string(),
                "deepseek".to_string(),
                "deepseek2".to_string(),
                "deepseek32".to_string(),
                "deepseek4".to_string(),
                "deepseek41".to_string(),
                "glm4".to_string(),
                "glm4moe".to_string(),
                "glm-dsa".to_string(),
                "glm5-next".to_string(),
                "gpt-oss".to_string(),
                "minimax-m2".to_string(),
                "minimax-m3".to_string(),
                "inkling2".to_string(),
                "inkling2_loop".to_string(),
                "gemma3".to_string(),
                "gemma4".to_string(),
                "llama".to_string(),
            ],
            moe: true,
            hybrid: true,
            ternary: false,
            requires_gpu: false,
            notes: vec![
                "Stage 0: dense Qwen3 GGUF, scalar f32 reference kernels, bounded weight streaming (ADR-005)"
                    .to_string(),
                "Metal (--kernels metal): unified engine serves dense qwen2/qwen3/llama/glm4, hybrid qwen35, sliding-window gemma3, and sparse qwen2moe/qwen3moe/qwen35moe/qwen4exp/deepseek/glm4moe (Resident or StreamedMoe with bounded GPU LRU expert cache; exact top-K, zero dropped experts)"
                    .to_string(),
                "Ternary profiles remain separately gated; routing is never substituted"
                    .to_string(),
            ],
        }
    }

    fn identity(&self) -> EngineIdentity {
        self.identity()
    }

    fn load(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        options: Option<&serde_json::Value>,
    ) -> Result<String> {
        plan.validate()?;
        if plan.mode == ExecutionMode::Rejected {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                "refusing to load a rejected plan",
            ));
        }
        let opts: BawleyCoreOptions = match options {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| {
                BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("invalid bawleycore options: {e}"),
                )
            })?,
            None => BawleyCoreOptions::default(),
        };
        let policy = BlockPolicy {
            block_bytes: opts.block_bytes.unwrap_or(DEFAULT_BLOCK_BYTES),
            cache_bytes: opts.weight_cache_bytes.unwrap_or(DEFAULT_CACHE_BYTES),
        };
        policy.validate()?;
        let kernels = opts.kernels.unwrap_or(KernelSelection::Auto).resolve()?;
        let metal_mode = kernels == ResolvedKernels::Metal;
        // Engine (Metal) loads default to the declared metal-f16-act
        // profile (ADR-010; default changed by recorded decision, ADR-011
        // engine note 2026-11-22): batched prefill GEMMs stage operands as
        // half, llama.cpp kernel_mul_mm numerics. CPU loads stay
        // oracle-f32. An explicit value is never silently substituted.
        let profile = match opts.numerical_profile.as_deref() {
            None => {
                if metal_mode {
                    NumericalProfile::MetalF16Act
                } else {
                    NumericalProfile::OracleF32
                }
            }
            Some("oracle-f32") => NumericalProfile::OracleF32,
            Some("llama-cpu") => NumericalProfile::LlamaCpu,
            Some("metal-f16-act") => NumericalProfile::MetalF16Act,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!(
                        "unknown numerical profile {other:?}; use \"oracle-f32\", \"llama-cpu\" or \"metal-f16-act\""
                    ),
                ))
            }
        };
        let verify_content_hash = opts.verify_content_hash.unwrap_or(true);
        let profile_enabled = opts.profile.unwrap_or(false)
            || std::env::var("BAWLEY_TUCKORE_PROFILE")
                .map(|v| v == "1")
                .unwrap_or(false);
        let counters = ProfileCounters {
            enabled: profile_enabled,
            ..Default::default()
        };
        let storage_selection = opts.storage.unwrap_or(StorageSelection::Auto);
        if !metal_mode && opts.prefill_batch.is_some() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "prefill_batch applies only to the Metal kernel path; the resolved CPU kernels execute single-token steps and must not silently ignore it",
            ));
        }
        if !metal_mode && opts.speculative_lookup == Some(true) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "speculative_lookup applies only to the Metal kernel path; the resolved CPU kernels execute single-token steps and must not silently ignore it",
            ));
        }
        if !metal_mode && opts.decode_slots.is_some_and(|s| s > 1) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "decode_slots > 1 applies only to the Metal kernel path; the resolved CPU kernels execute single-session steps and must not silently ignore it",
            ));
        }
        if opts.speculative == Some(true) && opts.speculative_lookup == Some(true) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "speculative (MTP) and speculative_lookup cannot be enabled together",
            ));
        }
        if opts.draft_model.is_some() {
            if !metal_mode {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "draft_model applies only to the Metal kernel path",
                ));
            }
            if opts.speculative == Some(true) || opts.speculative_lookup == Some(true) {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "draft_model cannot be combined with speculative (MTP) or speculative_lookup",
                ));
            }
            if opts.decode_slots.is_some_and(|s| s > 1) {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "draft_model cannot be combined with decode_slots > 1",
                ));
            }
        }
        if metal_mode && storage_selection != StorageSelection::Auto {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "storage selection applies to CPU weight streaming; the Metal path keeps weights resident on the GPU",
            ));
        }
        if metal_mode
            && !matches!(
                profile,
                NumericalProfile::OracleF32 | NumericalProfile::MetalF16Act
            )
        {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "the Metal path implements the oracle-f32 and metal-f16-act numerical profiles; the llama-cpu activation-quantization profile is CPU-only",
            )
            .with_action("Select --numerical-profile metal-f16-act (the default) or oracle-f32 for --kernels metal."));
        }
        if !metal_mode && profile == NumericalProfile::MetalF16Act {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "metal-f16-act is the unified engine's Metal GEMM profile; the CPU kernels execute oracle-f32 or llama-cpu",
            )
            .with_action("Select --kernels metal, or drop the metal-f16-act profile."));
        }
        let load_start = Instant::now();
        if let Some(other) = opts.kv_precision.as_deref() {
            if !matches!(other, "f32" | "f16" | "q8_0") {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ));
            }
        }

        // ---- identity verification before anything executes ----
        let path = std::path::Path::new(&artifact.path);
        let insp = bawley_manifest::gguf::inspect(path, &bawley_manifest::gguf::Limits::default())?;
        if insp.file_len != artifact.file_bytes {
            return Err(BawleyError::new(
                ErrorCode::IntegrityFailure,
                format!(
                    "artifact file is {} bytes but the recorded identity says {}",
                    insp.file_len, artifact.file_bytes
                ),
            ));
        }
        let metadata_hash = insp.metadata_hash()?;
        let tensor_index_hash = insp.tensor_index_hash()?;
        if metadata_hash.as_str() != artifact.metadata_hash
            || tensor_index_hash.as_str() != artifact.tensor_index_hash
        {
            return Err(BawleyError::new(
                ErrorCode::IntegrityFailure,
                "artifact hashes do not match the recorded identity; refusing to execute",
            )
            .with_action("Re-import the artifact; never execute drifted weights."));
        }
        if let (Some(expected), Ok(Some(actual))) =
            (&artifact.tokenizer_hash, insp.tokenizer_hash())
        {
            if actual.as_str() != expected.as_str() {
                return Err(BawleyError::new(
                    ErrorCode::IntegrityFailure,
                    "tokenizer hash does not match the recorded identity",
                ));
            }
        }
        // Open the artifact once. Content verification, the length check,
        // and the weight mapping all use this exact handle — never a re-open
        // by path — so the file identity that was verified is the file
        // identity that executes. Store replacement is atomic (rename or
        // unlink; see docs), and the length is re-checked after the
        // verification pass to catch truncation during the window.
        let artifact_file = std::fs::File::open(path).map_err(BawleyError::from)?;
        let opened_len = artifact_file.metadata().map_err(BawleyError::from)?.len();
        let expected_primary_len = insp
            .shard_extents
            .first()
            .map(|&(_, len)| len)
            .unwrap_or(artifact.file_bytes);
        if opened_len != expected_primary_len {
            return Err(BawleyError::new(
                ErrorCode::IntegrityFailure,
                format!(
                    "artifact file opened at {opened_len} bytes but the recorded identity says {expected_primary_len}; refusing to execute"
                ),
            )
            .with_action("Re-import the artifact; never execute drifted weights."));
        }
        if !insp.shard_paths.is_empty() {
            let mut sum = opened_len;
            for (s_path, &(_, s_len)) in insp
                .shard_paths
                .iter()
                .zip(insp.shard_extents.iter())
                .skip(1)
            {
                let got = std::fs::metadata(s_path).map_err(BawleyError::from)?.len();
                if got != s_len {
                    return Err(BawleyError::new(
                        ErrorCode::IntegrityFailure,
                        format!(
                            "multi-shard sibling {s_path} is {got} bytes, expected {s_len}; refusing to execute"
                        ),
                    ));
                }
                sum = sum.saturating_add(got);
            }
            if sum != artifact.file_bytes {
                return Err(BawleyError::new(
                    ErrorCode::IntegrityFailure,
                    format!(
                        "combined multi-shard length is {sum} bytes, expected {}",
                        artifact.file_bytes
                    ),
                ));
            }
        }
        // Full-payload identity: the store's canonical chunked digest of
        // the open file (independent chunks hashed in parallel with
        // positioned reads, bounded buffers), compared against the recorded
        // one. Drifted bytes must never execute; disabling is explicit and
        // recorded.
        let verify_start = Instant::now();
        let content_verified = if verify_content_hash {
            match &artifact.content_hash {
                Some(expected) => {
                    let (actual, _) = bawley_manifest::digest::digest_file(
                        &artifact_file,
                        opened_len,
                        bawley_manifest::digest::DEFAULT_CHUNK_BYTES,
                    )
                    .map_err(BawleyError::from)?;
                    if &actual != expected {
                        return Err(BawleyError::new(
                            ErrorCode::IntegrityFailure,
                            "artifact content digest does not match the recorded identity; refusing to execute drifted weights",
                        ));
                    }
                    true
                }
                None => false,
            }
        } else {
            false
        };
        let post_len = artifact_file.metadata().map_err(BawleyError::from)?.len();
        if post_len != expected_primary_len {
            return Err(BawleyError::new(
                ErrorCode::IntegrityFailure,
                format!(
                    "artifact changed size during verification ({post_len} bytes now); refusing to execute"
                ),
            ));
        }
        ProfileCounters::record(&counters.content_verify_nanos, verify_start);

        // ---- configuration and type checks ----
        for t in &insp.tensors {
            if !tensor::is_supported(t.type_id) {
                return Err(BawleyError::new(
                    ErrorCode::UnsupportedQuantization,
                    format!(
                        "tensor {:?} uses {}, which bawleycore Stage 0 does not execute (supported: {})",
                        t.name,
                        t.type_name,
                        tensor::supported_type_names()
                    ),
                )
                .with_action("Use a supported type set; packing never re-quantizes."));
            }
        }
        let payload: u64 = insp.tensors.iter().map(|t| t.byte_size).sum();
        if matches!(insp.arch_id().as_deref(), Some("bert" | "nomic-bert")) {
            let enc = crate::encoder::BidirectionalEncoder::load(
                &insp,
                path,
                plan.context.total_context as usize,
            )?;
            let note = format!(
                "bawleycore: dedicated bidirectional embedding encoder ({}, {} layers, hidden {}, {} weights)",
                enc.architecture(),
                enc.layer_count(),
                enc.hidden(),
                Bytes(enc.weight_bytes())
            );
            self.loaded = None;
            self.engine = None;
            self.encoder = Some(enc);
            return Ok(note);
        }
        if insp.arch_id().as_deref() == Some("qwen35") {
            let note = self.load_qwen35(
                plan,
                artifact,
                &opts,
                kernels,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            )?;
            return Ok(note);
        }
        if insp.arch_id().as_deref() == Some("gemma3") {
            return self.load_gemma3_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if insp.arch_id().as_deref() == Some("qwen2") {
            return self.load_qwen2_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if insp.arch_id().as_deref() == Some("llama") {
            return self.load_llama_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if matches!(
            insp.arch_id().as_deref(),
            Some(
                "qwen2moe"
                    | "deepseek"
                    | "deepseek2"
                    | "deepseek32"
                    | "deepseek4"
                    | "deepseek41"
                    | "glm4"
                    | "glm4moe"
                    | "glm-dsa"
                    | "glm5-next"
                    | "gpt-oss"
                    | "gemma4"
                    | "minimax-m2"
                    | "minimax-m3"
                    | "inkling2"
                    | "inkling2_loop"
            )
        ) {
            return self.load_unified_metal_arch_engine(
                insp.arch_id().as_deref().unwrap_or(""),
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if insp.arch_id().as_deref() == Some("qwen3moe") {
            return self.load_qwen3moe_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if insp.arch_id().as_deref() == Some("qwen35moe") {
            return self.load_qwen35moe_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        if insp.arch_id().as_deref() == Some("qwen4exp") {
            return self.load_qwen4exp_engine(
                plan,
                artifact,
                &opts,
                metal_mode,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        let registry = AdapterRegistry::builtin()?;
        let (cfg, _adapter) = model::resolve(&insp, &registry)?;
        if metal_mode {
            return self.load_qwen3_engine(
                plan,
                artifact,
                &opts,
                &cfg,
                &insp,
                &artifact_file,
                EngineLoadContext {
                    payload,
                    content_verified,
                    counters,
                    load_start,
                    draft_model: opts.draft_model.clone(),
                    mmproj: opts.mmproj.clone(),
                },
            );
        }
        let kv_precision = match opts.kv_precision.as_deref() {
            None | Some("f32") => KvPrecision::F32,
            Some("f16") => KvPrecision::F16,
            Some("q8_0") => {
                return Err(BawleyError::new(
                    ErrorCode::UnsupportedArchitecture,
                    "q8_0 KV cache is implemented on the Metal path; CPU execution never substitutes a different KV representation",
                )
                .with_action("Select --kernels metal for --kv-precision q8_0, or use f16/f32 on CPU."))
            }
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let kv_bound = KvState::bytes_for(&cfg, plan.context.total_context);
        if kv_bound > KvState::MAX_KV_BYTES {
            return Err(BawleyError::new(
                ErrorCode::ContextExceedsBudget,
                format!(
                    "KV state for context {} needs {} bytes, beyond the stage-0 executor bound",
                    plan.context.total_context,
                    bawley_manifest::units::Bytes(kv_bound)
                ),
            ));
        }
        // ---- plan arena enforcement (B3) ----
        // Every live arena this load will own must fit the reservation the
        // supervisor already admitted against the process budget. An
        // understated or foreign plan is refused before anything allocates.
        let kv_reserved = plan.budget.reservation_breakdown.kv_state.bytes();
        if kv_bound > kv_reserved {
            return Err(BawleyError::new(
                ErrorCode::ContextExceedsBudget,
                format!(
                    "the plan reserves {} for KV state but this executor allocates {} for the admitted context {} in its f32 store; refusing to allocate beyond the acknowledged plan",
                    Bytes(kv_reserved),
                    Bytes(kv_bound),
                    plan.context.total_context
                ),
            )
            .with_action(
                "Rebuild the plan from the executor's resolved KV representation (4 bytes per element); understated reservations are never loaded.",
            ));
        }
        let weight_allowance = plan
            .budget
            .reservation_breakdown
            .weights
            .bytes()
            .saturating_add(plan.budget.reservation_breakdown.io_buffers.bytes());
        // A cache larger than the payload is never useful; clamp before
        // charging it so the check prices the allocation that can happen.
        let effective_cache = policy.cache_bytes.min(payload);
        let cache_wanted = effective_cache.saturating_add(policy.block_bytes);
        if cache_wanted > weight_allowance {
            return Err(BawleyError::new(
                ErrorCode::InvalidPlan,
                format!(
                    "the plan reserves {} for weights + I/O but this load requests up to {} (cache {} clamped to payload {} plus one block of {}); refusing an unacknowledged weight-cache allocation",
                    Bytes(weight_allowance),
                    Bytes(cache_wanted),
                    Bytes(policy.cache_bytes),
                    Bytes(payload),
                    Bytes(policy.block_bytes)
                ),
            )
            .with_action(
                "Raise --memory-budget so the plan reserves resident weights, lower --context, or configure a smaller weight cache — this plan's mode does not cover the executor's live arenas.",
            ));
        }
        let mut names = model::TensorNames::for_layers(cfg.layers);
        names.resolve(&insp)?;
        // The worker only decodes (requests carry token ids): keep the
        // compact decode table, not the encoder.
        let tokenizer = DecodeVocab::from_gguf(&insp)?;

        let entries = forward::tensor_entries(&insp, policy.block_bytes);
        let loader = Arc::new(BlockLoader::open_file(
            artifact_file,
            insp.data_start,
            entries,
            policy,
            storage_selection,
            Some(artifact.file_bytes),
        )?);
        let tracker = Arc::new(CompletionTracker::new());
        let weights = forward::prepare(&loader, cfg.clone(), names)?;

        let mut note = format!(
            "bawleycore (experimental, uncertified): dense Qwen3, {} layers, vocab {}, byte-level BPE tokenizer, kernels {} [{}] (K01 scope: Q8_0/F16 CPU fused dot; Q4 and Metal unbuilt), weights {}; kv {}; real weights from {} ({} payload), weight cache {}, block {}",
            cfg.layers,
            cfg.vocab,
            kernels.as_str(),
            profile.as_str(),
            loader.storage_mode().as_str(),
            kv_precision.as_str(),
            artifact.path,
            bawley_manifest::units::Bytes(payload),
            bawley_manifest::units::Bytes(policy.cache_bytes),
            bawley_manifest::units::Bytes(policy.block_bytes)
        );
        note.push_str(&format!(
            "; payload content hash {}",
            if content_verified {
                "verified"
            } else {
                "not verified (no digest recorded or verification disabled by option)"
            }
        ));
        if let Some(extra) = tokenizer.pretokenizer_note() {
            note.push_str("; ");
            note.push_str(&extra);
        }
        ProfileCounters::record(&counters.load_nanos, load_start);
        self.engine = None;
        self.loaded = Some(Loaded {
            loader,
            tracker,
            weights,
            tokenizer,
            context_total: plan.context.total_context,
            profile,
            kv_precision,
            counters,
            kernels,
            session_kv_bytes: Arc::new(AtomicU64::new(0)),
            retained_weight_bytes: cache_wanted,
        });
        crate::release_freed_heap();
        Ok(note)
    }

    fn generate(&mut self, req: &GenerateRequest, ctl: &mut GenControl<'_>) -> Result<GenOutcome> {
        if let Some(enc) = &self.encoder {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "model architecture '{}' is a bidirectional embedding encoder and does not support text generation",
                    enc.architecture()
                ),
            )
            .with_action("Use `bawley embed`, `/v1/embeddings`, or `/api/embed` instead."));
        }
        let context_total = match (&self.loaded, &self.engine) {
            (Some(l), _) => l.context_total,
            (None, Some(h)) => h.context_total,
            (None, None) => {
                return Err(BawleyError::new(
                    ErrorCode::WorkerFailed,
                    "bawleycore has no loaded artifact",
                ))
            }
        };
        let prompt_len = req.prompt_tokens.len() as u64;
        if prompt_len == 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "prompt must contain at least one token",
            ));
        }
        if req.max_output_tokens == 0 {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "max_output_tokens must be positive",
            ));
        }
        if prompt_len + req.max_output_tokens > context_total {
            return Err(BawleyError::new(
                ErrorCode::ContextExceedsBudget,
                format!(
                    "prompt {prompt_len} + max output {} exceeds admitted context {context_total}",
                    req.max_output_tokens
                ),
            ));
        }

        if let Some(hybrid) = &self.engine {
            if !req.images.is_empty() {
                let Some(vision) = hybrid.vision.as_ref() else {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        "image inputs require loading a vision projector (--mmproj <mmproj.gguf>)",
                    )
                    .with_action("Pass --mmproj <path/to/mmproj.gguf> when loading the model."));
                };
                let mut total_img_tokens = 0usize;
                let mut all_embeds: Vec<f32> = Vec::new();
                for img_bytes in &req.images {
                    let (n_toks, embeds) = vision.encode_image(img_bytes)?;
                    total_img_tokens += n_toks;
                    all_embeds.extend_from_slice(&embeds);
                }
                if (total_img_tokens as u64) + prompt_len + req.max_output_tokens > context_total {
                    return Err(BawleyError::new(
                        ErrorCode::ContextExceedsBudget,
                        format!(
                            "image tokens ({total_img_tokens}) + prompt ({prompt_len}) + max output ({}) exceeds admitted context {context_total}",
                            req.max_output_tokens
                        ),
                    ));
                }
                hybrid.model.reset()?;
                hybrid.last_prefix_hit.store(0, Ordering::Relaxed);
                hybrid
                    .session_kv_bytes
                    .store(hybrid.alloc.state, Ordering::Relaxed);
                let mut discard = Vec::new();
                hybrid
                    .model
                    .prefill_embeds(&all_embeds, total_img_tokens, false, &mut discard)?;
                let mut engine = StepEngine::Engine {
                    model: &hybrid.model,
                };
                let spec = SessionSpec {
                    tokenizer: &hybrid.tokenizer,
                    eos_token_id: hybrid.eos_token_id,
                    prefill_batch: hybrid.model.prefill_batch(),
                    start: 0,
                    pos_offset: total_img_tokens,
                    per_token_delay: self.per_token_delay,
                    draft_model: None,
                };
                return run_session(&mut engine, &spec, req, ctl);
            }
            // Every request starts from a reset session, except that with
            // the prefix cache a prompt extending the snapshotted prefix
            // resumes from the snapshot (state that is exactly what a cold
            // prefill of those tokens produces; ADR-012 step 2).
            let start = hybrid.model.begin_request(&req.prompt_tokens)?;
            hybrid
                .last_prefix_hit
                .store(start as u64, Ordering::Relaxed);
            hybrid
                .session_kv_bytes
                .store(hybrid.alloc.state, Ordering::Relaxed);
            let mut engine = StepEngine::Engine {
                model: &hybrid.model,
            };
            let spec = SessionSpec {
                tokenizer: &hybrid.tokenizer,
                eos_token_id: hybrid.eos_token_id,
                prefill_batch: hybrid.model.prefill_batch(),
                start,
                pos_offset: 0,
                per_token_delay: self.per_token_delay,
                draft_model: hybrid.draft_model.as_ref(),
            };
            return run_session(&mut engine, &spec, req, ctl);
        }
        let Some(loaded) = self.loaded.as_ref() else {
            return Err(BawleyError::new(
                ErrorCode::WorkerFailed,
                "bawleycore has no loaded artifact",
            ));
        };
        if !req.images.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "image inputs require the Metal engine with --mmproj <mmproj.gguf>",
            ));
        }
        // Control closure for the forward loops: services external input
        // (poll) and applies governor-ordered cache trims at safe points.
        // `poll` is copied out so the closure never borrows `ctl` mutably.
        let poll_hook = ctl.poll;
        let control = || {
            if let Some(poll) = poll_hook {
                poll();
            }
            let _ = self.apply_pending_trim();
        };
        // Per-request KV session: allocated for this request's actual
        // admitted need (prompt + output), bounded by the prepared capacity.
        // A warm-reused worker never allocates for an older, larger
        // prepared context than the one this request was priced against.
        let session_context = prompt_len + req.max_output_tokens;
        let session_kv_bytes = KvState::bytes_for(&loaded.weights.cfg, session_context);
        loaded
            .session_kv_bytes
            .store(session_kv_bytes, Ordering::Relaxed);
        let kv = KvState::new(&loaded.weights.cfg, session_context, loaded.kv_precision)?;
        let mut engine = StepEngine::Cpu {
            fwd: Box::new(Forward {
                loader: &loaded.loader,
                tracker: &loaded.tracker,
                weights: &loaded.weights,
                profile: loaded.profile,
                kernels: loaded.kernels,
                kv_precision: loaded.kv_precision,
                control: &control,
                counters: if loaded.counters.enabled {
                    Some(&loaded.counters)
                } else {
                    None
                },
            }),
            kv,
        };

        let spec = SessionSpec {
            tokenizer: &loaded.tokenizer,
            eos_token_id: loaded.weights.cfg.eos_token_id,
            prefill_batch: 1,
            start: 0,
            pos_offset: 0,
            per_token_delay: self.per_token_delay,
            draft_model: None,
        };
        run_session(&mut engine, &spec, req, ctl)
    }

    fn decode_slots(&self) -> u32 {
        self.engine.as_ref().map_or(1, |e| e.decode_slots)
    }

    fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
        ctl: &mut BatchControl<'_>,
    ) -> Result<()> {
        if requests.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "generate_batch requires at least one member",
            ));
        }
        if ctl.cancels.len() != requests.len() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                "generate_batch cancel slice length does not match requests",
            ));
        }
        if requests.len() == 1 {
            let on_event = &mut *ctl.on_event;
            let outcome = {
                let sink = std::cell::RefCell::new(on_event);
                let mut on_token = |index: u64, text: &str| -> bool {
                    (sink.borrow_mut())(BatchEvent::Token {
                        member: 0,
                        index,
                        text,
                    })
                };
                let mut on_state = |state: RunState| {
                    let _ = (sink.borrow_mut())(BatchEvent::State { member: 0, state });
                };
                let mut single = GenControl {
                    cancel: ctl.cancels[0].clone(),
                    paused: ctl.paused.clone(),
                    trim_epoch: ctl.trim_epoch.clone(),
                    poll: ctl.poll,
                    on_token: &mut on_token,
                    on_state: &mut on_state,
                };
                self.generate(&requests[0], &mut single)
            };
            match outcome {
                Ok(o) => {
                    let _ = (ctl.on_event)(BatchEvent::Done {
                        member: 0,
                        outcome: o,
                    });
                }
                Err(e) => {
                    let _ = (ctl.on_event)(BatchEvent::Error {
                        member: 0,
                        error: e,
                    });
                }
            }
            return Ok(());
        }
        let Some(hybrid) = &self.engine else {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "batched generation requires the unified Metal engine loaded with decode_slots > 1",
            ));
        };
        if requests.len() > hybrid.decode_slots as usize {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "batch of {} members exceeds the {} prepared decode slots on this load",
                    requests.len(),
                    hybrid.decode_slots
                ),
            ));
        }
        for req in requests {
            let prompt_len = req.prompt_tokens.len() as u64;
            if prompt_len == 0 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "prompt must contain at least one token",
                ));
            }
            if req.max_output_tokens == 0 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "max_output_tokens must be positive",
                ));
            }
            if prompt_len + req.max_output_tokens > hybrid.context_total {
                return Err(BawleyError::new(
                    ErrorCode::ContextExceedsBudget,
                    format!(
                        "prompt {prompt_len} + max output {} exceeds admitted context {}",
                        req.max_output_tokens, hybrid.context_total
                    ),
                ));
            }
            req.sampling.validate()?;
        }
        hybrid
            .session_kv_bytes
            .store(hybrid.alloc.state, Ordering::Relaxed);
        run_batch_session(hybrid, requests, ctl, self.per_token_delay)
    }

    fn score(
        &mut self,
        tokens: &[u32],
        positions: &[u64],
        cancelled: &dyn Fn() -> bool,
        sink: &mut dyn FnMut(u64, &[f32]) -> bool,
    ) -> Result<u64> {
        if let Some(hybrid) = &self.engine {
            return Self::score_engine(hybrid, tokens, positions, cancelled, sink);
        }
        let loaded = self.loaded.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::WorkerFailed, "bawleycore has no loaded artifact")
        })?;
        let control = || {
            let _ = self.apply_pending_trim();
        };
        let fwd = Forward {
            loader: &loaded.loader,
            tracker: &loaded.tracker,
            weights: &loaded.weights,
            profile: loaded.profile,
            kernels: loaded.kernels,
            kv_precision: loaded.kv_precision,
            control: &control,
            counters: if loaded.counters.enabled {
                Some(&loaded.counters)
            } else {
                None
            },
        };
        let mut scored = 0u64;
        for position in positions {
            if cancelled() {
                return Err(BawleyError::new(
                    ErrorCode::Cancelled,
                    "scoring cancelled at a position boundary",
                ));
            }
            let pos = *position as usize;
            let logits = fwd.logits_at(tokens, pos, cancelled)?;
            scored += 1;
            if !sink(*position, &logits) {
                break;
            }
        }
        Ok(scored)
    }

    fn embed(&mut self, tokens: &[u32], normalize: bool) -> Result<Vec<f32>> {
        if let Some(enc) = &self.encoder {
            return enc.embed_tokens(tokens, normalize);
        }
        if let Some(hybrid) = &self.engine {
            return hybrid.model.embed_tokens(tokens, normalize);
        }
        let loaded = self.loaded.as_ref().ok_or_else(|| {
            BawleyError::new(ErrorCode::WorkerFailed, "bawleycore has no loaded artifact")
        })?;
        let control = || {
            let _ = self.apply_pending_trim();
        };
        let fwd = Forward {
            loader: &loaded.loader,
            tracker: &loaded.tracker,
            weights: &loaded.weights,
            profile: loaded.profile,
            kernels: loaded.kernels,
            kv_precision: loaded.kv_precision,
            control: &control,
            counters: if loaded.counters.enabled {
                Some(&loaded.counters)
            } else {
                None
            },
        };
        fwd.embed_tokens(tokens, normalize, &|| false)
    }

    fn trim_epoch(&self) -> Arc<std::sync::atomic::AtomicU64> {
        self.trim_epoch.clone()
    }

    fn stats(&self) -> BackendStats {
        if let Some(hybrid) = &self.engine {
            return Self::engine_stats(hybrid);
        }
        match &self.loaded {
            Some(loaded) => {
                let s = loaded.loader.stats();
                let residency = loaded.loader.residency();
                let storage = Some(StorageStats {
                    mode: s.storage_mode.clone(),
                    owned_cache_bytes: s.owned_cache_bytes,
                    owned_in_flight_bytes: loaded.tracker.in_flight_owned_bytes(),
                    mapped_vm_bytes: s.mapped_vm_bytes,
                    mapped_resident_bytes: residency.as_ref().map(|r| r.resident_bytes),
                    mapped_resident_sampled: residency.as_ref().map(|r| r.sampled).unwrap_or(false),
                    page_size_bytes: residency.as_ref().map(|r| r.page_size_bytes).unwrap_or(0),
                    page_advice_bytes: s.page_advice_bytes,
                });
                BackendStats {
                    logical_read_bytes: s.logical_read_bytes,
                    blocks_loaded: s.blocks_loaded,
                    cache_hits: s.cache_hits,
                    cache_misses: s.cache_misses,
                    evictions: s.cache_entry_evictions,
                    in_flight_leases: loaded.tracker.in_flight() as u64,
                    buffer_releases: Some(loaded.tracker.completed()),
                    released_bytes: Some(loaded.tracker.released_bytes()),
                    storage,
                    footprint_bytes: None,
                    kv_precision: Some(loaded.kv_precision.as_str().to_string()),
                    kv_state_bytes: Some(KvState::bytes_for(
                        &loaded.weights.cfg,
                        loaded.context_total,
                    )),
                    session_kv_bytes: match loaded.session_kv_bytes.load(Ordering::Relaxed) {
                        0 => None,
                        bytes => Some(bytes),
                    },
                    retained_weight_bytes: Some(loaded.retained_weight_bytes),
                    // Dense KV is allocated per request; nothing is held.
                    retained_state_bytes: None,
                    trims_applied: Some(loaded.counters.trims_applied.load(Ordering::Relaxed)),
                    gpu_allocated_bytes: None,
                    retained_workspace_bytes: None,
                    prefill_batch: None,
                    threads: Some(1), // scalar executor is single-threaded
                    kernel_impl: Some(loaded.kernels.as_str().to_string()),
                    numerical_profile: Some(loaded.profile.as_str().to_string()),
                    profile: if loaded.counters.enabled {
                        let c = &loaded.counters;
                        let ns = |a: &std::sync::atomic::AtomicU64| {
                            a.load(Ordering::Relaxed) as f64 / 1e9
                        };
                        Some(serde_json::json!({
                            "enabled": true,
                            "load_seconds": ns(&c.load_nanos),
                            "content_verify_seconds": ns(&c.content_verify_nanos),
                            "forward_seconds": ns(&c.forward_nanos),
                            "matvec_seconds": ns(&c.matvec_nanos),
                            "matvec_fetch_seconds": ns(&c.matvec_fetch_nanos),
                            "matvec_compute_seconds": ns(&c.matvec_compute_nanos),
                            "embed_seconds": ns(&c.embed_nanos),
                            "attention_seconds": ns(&c.attention_nanos),
                            "norm_rope_seconds": ns(&c.norm_rope_nanos),
                            "ffn_seconds": ns(&c.ffn_nanos),
                            "tokens_processed": c.tokens.load(Ordering::Relaxed),
                            "profile": loaded.profile.as_str(),
                            "kv_precision": loaded.kv_precision.as_str(),
                        }))
                    } else {
                        None
                    },
                }
            }
            None => BackendStats::default(),
        }
    }

    fn shutdown(&mut self) {
        self.engine = None;
        self.encoder = None;
        if let Some(loaded) = self.loaded.take() {
            loaded.loader.evict_all();
            // Leases must have drained; anything left would be a bug.
            debug_assert_eq!(loaded.tracker.in_flight(), 0);
        }
    }
}

/// What the shared decode loop needs from a loaded model family.
struct SessionSpec<'a> {
    tokenizer: &'a DecodeVocab,
    eos_token_id: Option<u32>,
    prefill_batch: usize,
    /// Prompt positions already in the session (a prefix-cache hit);
    /// prefill starts here.
    start: usize,
    /// Leading positions already occupied by multimodal image embeddings.
    pos_offset: usize,
    per_token_delay: Duration,
    /// Optional external draft model (`--draft-model`) for lossless greedy and
    /// exact stochastic rejection sampling.
    draft_model: Option<&'a EngineModel>,
}

/// The request loop shared by every model family: chunked prefill, typed
/// sampling, stop/EOS-correct visible output, and production-based timing.
/// The engine decides the arithmetic; this loop decides nothing about it.
fn run_session(
    engine: &mut StepEngine<'_>,
    spec: &SessionSpec<'_>,
    req: &GenerateRequest,
    ctl: &mut GenControl<'_>,
) -> Result<GenOutcome> {
    let prompt_len = req.prompt_tokens.len() as u64;
    let cancelled = {
        let cancel = ctl.cancel.clone();
        move || cancel.load(Ordering::Relaxed)
    };
    // Worker-side timing: measured inside the request, so supervisor
    // wall time minus this is queueing/transport, never compute.
    let t0 = Instant::now();
    let empty_timing = |t0: Instant| RequestTiming {
        total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        prefill_ms: None,
        first_token_ms: None,
        decode_ms: None,
    };

    (ctl.on_state)(RunState::Warming);
    pause_loop(ctl, Duration::from_millis(1))?;
    if ctl.cancel.load(Ordering::Relaxed) {
        return Ok(GenOutcome::new(FinishReason::Cancelled, 0).with_timing(empty_timing(t0)));
    }

    (ctl.on_state)(RunState::Prefilling);
    // Chunked prefill: the Metal path processes up to its prepared
    // micro-batch per dispatch group; the CPU path keeps single-token
    // steps. Vocabulary logits are computed for the final chunk only.
    let prefill_batch = spec.prefill_batch;
    let mut constraint = match req.response_format.as_ref() {
        Some(fmt) => bawley_backend::grammar::JsonConstraint::from_format(fmt)?,
        None => None,
    };
    let mut logits: Vec<f32> = Vec::new();
    // Greedy requests on an engine that can choose on the device never
    // download logits: the step returns the token the CPU greedy rule
    // would pick (`sampling::argmax`, verified equal). Structured-output
    // constraints disable device-greedy so logits are masked on CPU.
    let device_greedy =
        engine.device_greedy() && req.sampling.temperature <= 0.0 && constraint.is_none();
    let mut next: Option<Option<u32>> = None;
    // The pipelined step already queued (it computes the token after the
    // one being collected).
    let mut in_flight: Option<PendingToken> = None;
    // A token a speculative cycle already verified; the queue drains
    // the rest of the cycle's commits one per step.
    let mut verified: std::collections::VecDeque<u32> = Default::default();
    // Next token already selected by exact speculative rejection sampling
    // at temperature > 0 (when `device_greedy` is false).
    let mut sampled_next: Option<u32> = None;
    // Universal n-gram lookup speculation history (prompt + emitted tokens);
    // disabled when an external draft model is attached (external drafter
    // takes precedence).
    let use_lookup = spec.draft_model.is_none()
        && constraint.is_none()
        && engine
            .engine_model()
            .is_some_and(|m| m.can_lookup_speculate());
    let use_external_draft = spec.draft_model.is_some()
        && constraint.is_none()
        && engine
            .engine_model()
            .is_some_and(|m| m.can_lookup_speculate());
    let mut lookup_drafter = engine_metal::NgramLookupDrafter;
    let mut lookup_history: Vec<u32> = if use_lookup {
        req.prompt_tokens.clone()
    } else {
        Vec::new()
    };
    let prompt_tokens = &req.prompt_tokens;
    // Sync external draft model KV cache to `prompt_tokens` up front.
    if use_external_draft {
        if let Some(draft) = spec.draft_model {
            let d_start = draft.begin_request(prompt_tokens)?;
            let d_batch = draft.prefill_batch();
            let mut d_pos = d_start;
            let mut d_logits_discard = Vec::new();
            while d_pos < prompt_tokens.len() {
                let d_take = d_batch.min(prompt_tokens.len() - d_pos);
                let chunk = &prompt_tokens[d_pos..d_pos + d_take];
                draft.prefill_chunk(chunk, false, &mut d_logits_discard)?;
                d_pos += d_take;
            }
        }
    }
    let mut pos = spec.start;
    while pos < prompt_tokens.len() {
        let next_boundary = (pos / prefill_batch + 1) * prefill_batch;
        let take = prefill_batch
            .min(prompt_tokens.len() - pos)
            .min(next_boundary - pos);
        let want = pos + take == prompt_tokens.len();
        pause_loop(ctl, Duration::ZERO)?;
        let chunk = &prompt_tokens[pos..pos + take];
        let result = if device_greedy {
            engine
                .prefill_chunk_greedy(chunk, pos + spec.pos_offset, want, &cancelled)
                .map(|choice| {
                    if choice.is_some() {
                        next = choice;
                    }
                    None
                })
        } else {
            engine.prefill_chunk(chunk, pos + spec.pos_offset, want, &cancelled)
        };
        match result {
            Ok(Some(l)) => logits = l,
            Ok(None) => {}
            Err(e) if e.code() == ErrorCode::Cancelled => {
                return Ok(GenOutcome::new(FinishReason::Cancelled, 0).with_timing(empty_timing(t0)))
            }
            Err(e) => return Err(e),
        }
        pos += take;
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    (ctl.on_state)(RunState::Generating);
    // Typed sampling policy from the request: greedy when temperature is
    // zero; the declared transforms and seed otherwise. Unsupported
    // values are refused before any compute, never ignored.
    req.sampling.validate()?;
    let sampling_cfg = SamplingConfig {
        temperature: req.sampling.temperature,
        top_k: None,
        top_p: req.sampling.top_p,
    };
    let mut rng = Rng::new(req.seed);
    let mut generated_ids: u64 = 0;
    let mut release_index: u64 = 0;
    // Model-token production timing (the honest basis for decode
    // throughput); visible-content timing stays a supervisor-side,
    // user-experience concern and is never mixed into it.
    let mut first_generated_at: Option<Instant> = None;
    let mut last_generated_at: Option<Instant> = None;
    // Incremental UTF-8 assembly with byte-level token provenance:
    // multibyte characters split across tokens are held until complete,
    // and every token that contributed a byte to a visible character is
    // counted, never just the token that happened to complete it.
    let mut decoder = Utf8StreamDecoder::new();
    // Bounded pending-output buffering: a stop sequence spanning several
    // tokens (or completing inside a piece, with trailing text after it)
    // is held until it is found, so no stop marker can leak into the
    // visible stream.
    let mut buffer = VisibleOutputBuffer::new(&req.stop);
    // Emit a release: deliver the chunk and report whether the client
    // asked to stop.
    let emit = |text: &str, release_index: &mut u64, ctl: &mut GenControl<'_>| -> bool {
        if text.is_empty() {
            return true;
        }
        let keep = (ctl.on_token)(*release_index, text);
        *release_index += 1;
        keep
    };
    let outcome = 'decode: {
        for i in 0..req.max_output_tokens {
            if ctl.cancel.load(Ordering::Relaxed) {
                let r = buffer.flush();
                let _ = emit(&r.text, &mut release_index, ctl);
                break 'decode GenOutcome::new(FinishReason::Cancelled, buffer.visible_tokens())
                    .with_generated(generated_ids);
            }
            pause_loop(ctl, spec.per_token_delay)?;

            let choice = if device_greedy {
                next.take().flatten()
            } else if let Some(tok) = sampled_next.take() {
                Some(tok)
            } else if let Some(ref c) = constraint {
                c.sample(&logits, &sampling_cfg, &mut rng, spec.eos_token_id, |tok| {
                    spec.tokenizer
                        .contains(tok)
                        .then(|| spec.tokenizer.token_bytes(tok))
                })
            } else {
                sampling::sample(&logits, &sampling_cfg, &mut rng)
            };
            let Some(token) = choice else {
                return Err(BawleyError::new(
                    ErrorCode::WorkerFailed,
                    "sampling produced no token: every logit was non-finite",
                ));
            };
            generated_ids = i + 1;
            let produced_at = Instant::now();
            if first_generated_at.is_none() {
                first_generated_at = Some(produced_at);
            }
            last_generated_at = Some(produced_at);
            let is_eos = Some(token) == spec.eos_token_id;
            if is_eos && !req.ignore_eos {
                // The model-defined EOS token is never visible: its
                // bytes are not pushed, and anything held is flushed
                // because no stop sequence can complete after EOS.
                let r = buffer.flush();
                let _ = emit(&r.text, &mut release_index, ctl);
                break 'decode GenOutcome::new(FinishReason::Eos, buffer.visible_tokens())
                    .with_generated(generated_ids);
            }
            // Benchmark workloads (`ignore_eos`): EOS stays invisible but
            // does not end generation; it is fed back like any token.
            let piece = match (is_eos, spec.tokenizer.contains(token)) {
                (true, _) => Vec::new(),
                (false, true) => decoder.push_token(spec.tokenizer.token_bytes(token), i),
                (false, false) => {
                    let placeholder = format!("<tok {token}>");
                    decoder.push_token(placeholder.as_bytes(), i)
                }
            };
            let mut client_stop = false;
            let mut stop = false;
            for run in piece {
                let release = buffer.push(&run.owners, &run.text);
                if !emit(&release.text, &mut release_index, ctl) {
                    client_stop = true;
                    break;
                }
                if release.stop {
                    stop = true;
                    break;
                }
            }
            if client_stop {
                let r = buffer.flush();
                let _ = emit(&r.text, &mut release_index, ctl);
                break 'decode GenOutcome::new(FinishReason::Stop, buffer.visible_tokens())
                    .with_generated(generated_ids);
            }
            if stop {
                break 'decode GenOutcome::new(FinishReason::Stop, buffer.visible_tokens())
                    .with_generated(generated_ids);
            }
            if let Some(ref mut c) = constraint {
                if !is_eos && spec.tokenizer.contains(token) {
                    let _ = c.advance(spec.tokenizer.token_bytes(token));
                }
                if c.is_finished() {
                    let r = buffer.flush();
                    let _ = emit(&r.text, &mut release_index, ctl);
                    break 'decode GenOutcome::new(FinishReason::Stop, buffer.visible_tokens())
                        .with_generated(generated_ids);
                }
            }
            if i + 1 < req.max_output_tokens {
                // The generated token i occupies position pos_offset + prompt_len + i.
                let pos = spec.pos_offset + (prompt_len + i) as usize;
                let result = match (device_greedy, engine.engine_model()) {
                    // Pipelined: queue step i+1 (reading step i's choice on
                    // the device) before waiting for step i, so the host's
                    // encoding overlaps the GPU's work.
                    (true, Some(model)) => (|| -> Result<()> {
                        if cancelled() {
                            return Err(BawleyError::new(
                                ErrorCode::Cancelled,
                                "generation cancelled at a token boundary",
                            ));
                        }
                        if use_lookup {
                            lookup_history.push(token);
                        }
                        // Speculative greedy (ADR-012 step 3 / ADR-014 item 3):
                        // a cycle commits 1..=drafts+1 tokens — the accepted
                        // draft prefix plus the main model's own next — each
                        // exactly the token plain greedy decoding chooses; the
                        // queue drains them one per step.
                        if let Some(t) = verified.pop_front() {
                            next = Some(Some(t));
                            return Ok(());
                        }
                        if in_flight.is_none() && model.can_speculate() {
                            let step = model.speculate_greedy(token)?;
                            let mut it = step.tokens.into_iter();
                            next = Some(Some(it.next().expect("a cycle commits a token")));
                            verified = it.collect::<std::collections::VecDeque<_>>();
                            return Ok(());
                        }
                        if use_external_draft && in_flight.is_none() {
                            if let Some(draft) = spec.draft_model {
                                let remaining = (req.max_output_tokens - (i + 1)) as usize;
                                let k = remaining
                                    .saturating_sub(1)
                                    .min(model.lookup_draft_room())
                                    .min(draft.capacity().saturating_sub(pos + 2));
                                if k > 0 {
                                    if draft.has_gdn() {
                                        draft.snapshot_live_state()?;
                                    }
                                    let mut drafts = Vec::with_capacity(k);
                                    let mut prev = token;
                                    for _ in 0..k {
                                        let Some(d) = draft.forward_token_greedy(prev)? else {
                                            break;
                                        };
                                        drafts.push(d);
                                        prev = d;
                                    }
                                    if !drafts.is_empty() {
                                        let step = model.verify_drafts_greedy(token, &drafts)?;
                                        let a = step.accepted;
                                        if a == drafts.len() {
                                            let _ = draft
                                                .forward_token_greedy(*drafts.last().unwrap())?;
                                        } else if !draft.has_gdn() {
                                            draft.rewind_to(pos + a + 1)?;
                                        } else {
                                            draft.restore_live_state(pos)?;
                                            let _ = draft.forward_token_greedy(token)?;
                                            for &acc_tok in &drafts[..a] {
                                                let _ = draft.forward_token_greedy(acc_tok)?;
                                            }
                                        }
                                        let mut it = step.tokens.into_iter();
                                        next =
                                            Some(Some(it.next().expect("a cycle commits a token")));
                                        verified = it.collect::<std::collections::VecDeque<_>>();
                                        return Ok(());
                                    }
                                }
                            }
                        }
                        let lookup_max = if use_lookup {
                            let remaining = (req.max_output_tokens - (i + 1)) as usize;
                            remaining.saturating_sub(1).min(model.lookup_draft_room())
                        } else {
                            0
                        };
                        if use_lookup && in_flight.is_none() && lookup_max > 0 {
                            let drafts =
                                engine_metal::ngram_lookup_draft(&lookup_history, lookup_max);
                            if !drafts.is_empty() {
                                let step = model.verify_drafts_greedy(token, &drafts)?;
                                let mut it = step.tokens.into_iter();
                                next = Some(Some(it.next().expect("a cycle commits a token")));
                                verified = it.collect::<std::collections::VecDeque<_>>();
                                return Ok(());
                            }
                        }
                        let had_in_flight = in_flight.is_some();
                        let current = match in_flight.take() {
                            Some(p) => p,
                            None => model.submit_greedy(GreedyInput::Token(token))?,
                        };
                        if i + 2 < req.max_output_tokens && model.can_pipeline_greedy() {
                            // On a lookup match while a pipelined step is
                            // already in flight, drain the pipeline instead of
                            // queueing another single-token step so the next
                            // token enters verify_drafts_greedy immediately.
                            let drain_for_lookup = use_lookup
                                && had_in_flight
                                && lookup_max > 0
                                && !engine_metal::ngram_lookup_draft(&lookup_history, 1).is_empty();
                            if !drain_for_lookup {
                                in_flight =
                                    Some(model.submit_greedy(GreedyInput::Previous(current))?);
                            }
                        }
                        next = Some(model.collect_greedy(current)?);
                        Ok(())
                    })(),
                    (false, Some(model))
                        if constraint.is_none()
                            && (use_lookup
                                || use_external_draft
                                || model.can_speculate_sampled()
                                || !verified.is_empty()) =>
                    {
                        (|| -> Result<()> {
                            if cancelled() {
                                return Err(BawleyError::new(
                                    ErrorCode::Cancelled,
                                    "generation cancelled at a token boundary",
                                ));
                            }
                            if use_lookup {
                                lookup_history.push(token);
                            }
                            if let Some(t) = verified.pop_front() {
                                sampled_next = Some(t);
                                return Ok(());
                            }
                            if model.can_speculate_sampled() {
                                let step =
                                    model.speculate_sampled(token, &sampling_cfg, &mut rng)?;
                                let mut it = step.tokens.into_iter();
                                sampled_next = Some(it.next().expect("a cycle commits a token"));
                                verified = it.collect::<std::collections::VecDeque<_>>();
                                return Ok(());
                            }
                            if use_external_draft {
                                if let Some(draft) = spec.draft_model {
                                    let remaining = (req.max_output_tokens - (i + 1)) as usize;
                                    let k = remaining
                                        .saturating_sub(1)
                                        .min(model.lookup_draft_room())
                                        .min(draft.capacity().saturating_sub(pos + 2));
                                    if k > 0 {
                                        if draft.has_gdn() {
                                            draft.snapshot_live_state()?;
                                        }
                                        let mut drafts = Vec::with_capacity(k);
                                        let mut draft_dists: Vec<Vec<(u32, f64)>> =
                                            Vec::with_capacity(k);
                                        let mut d_logits = Vec::new();
                                        let mut prev = token;
                                        for _ in 0..k {
                                            draft.forward_token(prev, &mut d_logits)?;
                                            let Some(q) =
                                                sampling::distribution(&d_logits, &sampling_cfg)
                                            else {
                                                break;
                                            };
                                            let Some(d) =
                                                sampling::draw_from_distribution(&q, &mut rng)
                                            else {
                                                break;
                                            };
                                            drafts.push(d);
                                            draft_dists.push(q);
                                            prev = d;
                                        }
                                        if !drafts.is_empty() {
                                            let step = model.verify_drafts_sampled(
                                                token,
                                                &drafts,
                                                Some(&draft_dists),
                                                &sampling_cfg,
                                                &mut rng,
                                            )?;
                                            let a = step.accepted;
                                            if a == drafts.len() {
                                                draft.forward_token(
                                                    *drafts.last().unwrap(),
                                                    &mut d_logits,
                                                )?;
                                            } else if !draft.has_gdn() {
                                                draft.rewind_to(pos + a + 1)?;
                                            } else {
                                                draft.restore_live_state(pos)?;
                                                draft.forward_token(token, &mut d_logits)?;
                                                for &acc_tok in &drafts[..a] {
                                                    draft.forward_token(acc_tok, &mut d_logits)?;
                                                }
                                            }
                                            let mut it = step.tokens.into_iter();
                                            sampled_next =
                                                Some(it.next().expect("a cycle commits a token"));
                                            verified =
                                                it.collect::<std::collections::VecDeque<_>>();
                                            return Ok(());
                                        }
                                    }
                                }
                            }
                            let lookup_max = if use_lookup {
                                let remaining = (req.max_output_tokens - (i + 1)) as usize;
                                remaining.saturating_sub(1).min(model.lookup_draft_room())
                            } else {
                                0
                            };
                            if use_lookup && lookup_max > 0 {
                                let proposal = engine_metal::SpeculativeDrafter::draft(
                                    &mut lookup_drafter,
                                    &lookup_history,
                                    lookup_max,
                                    &sampling_cfg,
                                    &mut rng,
                                );
                                if !proposal.tokens.is_empty() {
                                    let step = model.verify_drafts_sampled(
                                        token,
                                        &proposal.tokens,
                                        proposal.distributions.as_deref(),
                                        &sampling_cfg,
                                        &mut rng,
                                    )?;
                                    let mut it = step.tokens.into_iter();
                                    sampled_next =
                                        Some(it.next().expect("a cycle commits a token"));
                                    verified = it.collect::<std::collections::VecDeque<_>>();
                                    return Ok(());
                                }
                            }
                            engine.step(token, pos, &cancelled, &mut logits)
                        })()
                    }
                    _ => engine.step(token, pos, &cancelled, &mut logits),
                };
                match result {
                    Ok(()) => {}
                    Err(e) if e.code() == ErrorCode::Cancelled => {
                        let r = buffer.flush();
                        let _ = emit(&r.text, &mut release_index, ctl);
                        break 'decode GenOutcome::new(
                            FinishReason::Cancelled,
                            buffer.visible_tokens(),
                        )
                        .with_generated(generated_ids);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let r = buffer.flush();
        let _ = emit(&r.text, &mut release_index, ctl);
        GenOutcome::new(FinishReason::Length, buffer.visible_tokens()).with_generated(generated_ids)
    };
    let ms = |from: Instant, to: Instant| (to - from).as_secs_f64() * 1000.0;
    let timing = RequestTiming {
        total_ms: ms(t0, Instant::now()),
        prefill_ms: Some(prefill_ms),
        // Production-based: time to the first sampled token, and the
        // span between first and last sampled token. Buffering and
        // visibility decisions cannot inflate model throughput.
        first_token_ms: first_generated_at.map(|f| ms(t0, f)),
        decode_ms: match (first_generated_at, last_generated_at) {
            (Some(f), Some(l)) if l > f => Some(ms(f, l)),
            _ => None,
        },
    };
    Ok(outcome.with_timing(timing))
}

/// Multi-member batched generation loop (ADR-014 item 1): prefills each active
/// member into its own decode slot, then runs lockstep batched decode steps
/// over all unfinished members. Finished or cancelled members drop out of the
/// active slot list immediately; remaining siblings keep stepping together.
fn run_batch_session(
    loaded: &EngineLoaded,
    requests: &[GenerateRequest],
    ctl: &mut BatchControl<'_>,
    per_token_delay: Duration,
) -> Result<()> {
    struct Member<'a> {
        slot: u32,
        req: &'a GenerateRequest,
        sampling_cfg: SamplingConfig,
        rng: Rng,
        constraint: Option<bawley_backend::grammar::JsonConstraint>,
        decoder: Utf8StreamDecoder,
        buffer: VisibleOutputBuffer,
        t0: Instant,
        prefill_ms: Option<f64>,
        first_generated_at: Option<Instant>,
        last_generated_at: Option<Instant>,
        generated_ids: u64,
        release_index: u64,
        step_index: u64,
        next_token: Option<u32>,
        finished: bool,
    }

    let model = &loaded.model;
    model.reset()?;

    let now = Instant::now();
    let mut members: Vec<Member<'_>> = Vec::with_capacity(requests.len());
    for (idx, req) in requests.iter().enumerate() {
        let constraint = match req.response_format.as_ref() {
            Some(fmt) => bawley_backend::grammar::JsonConstraint::from_format(fmt)?,
            None => None,
        };
        members.push(Member {
            slot: idx as u32,
            req,
            sampling_cfg: SamplingConfig {
                temperature: req.sampling.temperature,
                top_k: None,
                top_p: req.sampling.top_p,
            },
            rng: Rng::new(req.seed),
            constraint,
            decoder: Utf8StreamDecoder::new(),
            buffer: VisibleOutputBuffer::new(&req.stop),
            t0: now,
            prefill_ms: None,
            first_generated_at: None,
            last_generated_at: None,
            generated_ids: 0,
            release_index: 0,
            step_index: 0,
            next_token: None,
            finished: false,
        });
    }

    let finish_member = |idx: usize,
                         m: &mut Member<'_>,
                         reason: FinishReason,
                         on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool| {
        if m.finished {
            return;
        }
        m.finished = true;
        let ms = |from: Instant, to: Instant| (to - from).as_secs_f64() * 1000.0;
        let timing = RequestTiming {
            total_ms: ms(m.t0, Instant::now()),
            prefill_ms: m.prefill_ms,
            first_token_ms: m.first_generated_at.map(|f| ms(m.t0, f)),
            decode_ms: match (m.first_generated_at, m.last_generated_at) {
                (Some(f), Some(l)) if l > f => Some(ms(f, l)),
                _ => None,
            },
        };
        let outcome = GenOutcome::new(reason, m.buffer.visible_tokens())
            .with_generated(m.generated_ids)
            .with_timing(timing);
        let _ = on_event(BatchEvent::Done {
            member: idx,
            outcome,
        });
    };

    let emit_text = |idx: usize,
                     m: &mut Member<'_>,
                     text: &str,
                     on_event: &mut dyn FnMut(BatchEvent<'_>) -> bool|
     -> bool {
        if text.is_empty() {
            return true;
        }
        let keep = on_event(BatchEvent::Token {
            member: idx,
            index: m.release_index,
            text,
        });
        m.release_index += 1;
        keep
    };

    // Pause/poll helper shared across prefill and decode boundaries.
    let pause_and_poll = |ctl: &mut BatchControl<'_>, members: &[Member<'_>], delay: Duration| {
        let mut reported = false;
        let mut remaining = delay;
        loop {
            ctl.poll();
            let all_done_or_cancelled = members
                .iter()
                .enumerate()
                .all(|(i, m)| m.finished || ctl.cancels[i].load(Ordering::Relaxed));
            if all_done_or_cancelled {
                return;
            }
            if ctl.paused.load(Ordering::Relaxed) {
                if !reported {
                    for (i, m) in members.iter().enumerate() {
                        if !m.finished {
                            let _ = (ctl.on_event)(BatchEvent::State {
                                member: i,
                                state: RunState::Paused,
                            });
                        }
                    }
                    reported = true;
                }
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            if reported {
                for (i, m) in members.iter().enumerate() {
                    if !m.finished {
                        let _ = (ctl.on_event)(BatchEvent::State {
                            member: i,
                            state: RunState::Generating,
                        });
                    }
                }
                reported = false;
            }
            if remaining.is_zero() {
                return;
            }
            let slice = remaining.min(Duration::from_millis(20));
            std::thread::sleep(slice);
            remaining = remaining.saturating_sub(slice);
        }
    };

    // Phase 1: prefill each member's prompt into its own decode slot.
    let mut prefill_logits: Vec<f32> = Vec::new();
    for (idx, m) in members.iter_mut().enumerate() {
        let _ = (ctl.on_event)(BatchEvent::State {
            member: idx,
            state: RunState::Warming,
        });
        ctl.poll();
        if ctl.cancels[idx].load(Ordering::Relaxed) {
            finish_member(idx, m, FinishReason::Cancelled, ctl.on_event);
            continue;
        }
        let _ = (ctl.on_event)(BatchEvent::State {
            member: idx,
            state: RunState::Prefilling,
        });
        let prompt = &m.req.prompt_tokens;
        let greedy = m.req.sampling.is_greedy() && m.constraint.is_none();
        let mut pos = 0usize;
        let mut cancelled_during_prefill = false;
        while pos < prompt.len() {
            ctl.poll();
            if ctl.cancels[idx].load(Ordering::Relaxed) {
                cancelled_during_prefill = true;
                break;
            }
            let take = model.prefill_batch().min(prompt.len() - pos);
            let last = pos + take == prompt.len();
            let chunk = &prompt[pos..pos + take];
            if last && greedy {
                m.next_token = model.prefill_chunk_greedy_slot(chunk, m.slot)?;
            } else {
                model.prefill_chunk_slot(chunk, last, &mut prefill_logits, m.slot)?;
                if last {
                    m.next_token = if let Some(ref c) = m.constraint {
                        c.sample(
                            &prefill_logits,
                            &m.sampling_cfg,
                            &mut m.rng,
                            loaded.eos_token_id,
                            |tok| {
                                loaded
                                    .tokenizer
                                    .contains(tok)
                                    .then(|| loaded.tokenizer.token_bytes(tok))
                            },
                        )
                    } else {
                        sampling::sample(&prefill_logits, &m.sampling_cfg, &mut m.rng)
                    };
                }
            }
            pos += take;
        }
        if cancelled_during_prefill {
            finish_member(idx, m, FinishReason::Cancelled, ctl.on_event);
            continue;
        }
        m.prefill_ms = Some(m.t0.elapsed().as_secs_f64() * 1000.0);
        let _ = (ctl.on_event)(BatchEvent::State {
            member: idx,
            state: RunState::Generating,
        });
    }

    // Phase 2: lockstep batched decode over all remaining active members.
    let mut batch_logits: Vec<Vec<f32>> = Vec::new();
    let mut step_members: Vec<(usize, u32, u32)> = Vec::with_capacity(members.len());
    loop {
        if members.iter().all(|m| m.finished) {
            break;
        }
        pause_and_poll(ctl, &members, per_token_delay);
        step_members.clear();

        for (idx, m) in members.iter_mut().enumerate() {
            if m.finished {
                continue;
            }
            if ctl.cancels[idx].load(Ordering::Relaxed) {
                let r = m.buffer.flush();
                let _ = emit_text(idx, m, &r.text, ctl.on_event);
                finish_member(idx, m, FinishReason::Cancelled, ctl.on_event);
                continue;
            }
            let Some(token) = m.next_token.take() else {
                m.finished = true;
                let _ = (ctl.on_event)(BatchEvent::Error {
                    member: idx,
                    error: BawleyError::new(
                        ErrorCode::WorkerFailed,
                        "sampling produced no token: every logit was non-finite",
                    ),
                });
                continue;
            };
            let i = m.step_index;
            m.step_index += 1;
            m.generated_ids = i + 1;
            let produced_at = Instant::now();
            if m.first_generated_at.is_none() {
                m.first_generated_at = Some(produced_at);
            }
            m.last_generated_at = Some(produced_at);
            let is_eos = Some(token) == loaded.eos_token_id;
            if is_eos && !m.req.ignore_eos {
                let r = m.buffer.flush();
                let _ = emit_text(idx, m, &r.text, ctl.on_event);
                finish_member(idx, m, FinishReason::Eos, ctl.on_event);
                continue;
            }
            let piece = match (is_eos, loaded.tokenizer.contains(token)) {
                (true, _) => Vec::new(),
                (false, true) => m.decoder.push_token(loaded.tokenizer.token_bytes(token), i),
                (false, false) => {
                    let placeholder = format!("<tok {token}>");
                    m.decoder.push_token(placeholder.as_bytes(), i)
                }
            };
            let mut client_stop = false;
            let mut stop = false;
            for run in piece {
                let release = m.buffer.push(&run.owners, &run.text);
                if !emit_text(idx, m, &release.text, ctl.on_event) {
                    client_stop = true;
                    break;
                }
                if release.stop {
                    stop = true;
                    break;
                }
            }
            if client_stop {
                let r = m.buffer.flush();
                let _ = emit_text(idx, m, &r.text, ctl.on_event);
                finish_member(idx, m, FinishReason::Stop, ctl.on_event);
                continue;
            }
            if stop {
                finish_member(idx, m, FinishReason::Stop, ctl.on_event);
                continue;
            }
            if let Some(ref mut c) = m.constraint {
                if !is_eos && loaded.tokenizer.contains(token) {
                    let _ = c.advance(loaded.tokenizer.token_bytes(token));
                }
                if c.is_finished() {
                    let r = m.buffer.flush();
                    let _ = emit_text(idx, m, &r.text, ctl.on_event);
                    finish_member(idx, m, FinishReason::Stop, ctl.on_event);
                    continue;
                }
            }
            if m.step_index >= m.req.max_output_tokens {
                let r = m.buffer.flush();
                let _ = emit_text(idx, m, &r.text, ctl.on_event);
                finish_member(idx, m, FinishReason::Length, ctl.on_event);
                continue;
            }
            step_members.push((idx, m.slot, token));
        }

        if step_members.is_empty() {
            break;
        }
        ctl.poll();
        // Drop any member cancelled while emitting tokens before launching GPU work.
        step_members.retain(|&(idx, _, _)| {
            if ctl.cancels[idx].load(Ordering::Relaxed) {
                let m = &mut members[idx];
                let r = m.buffer.flush();
                let _ = emit_text(idx, m, &r.text, ctl.on_event);
                finish_member(idx, m, FinishReason::Cancelled, ctl.on_event);
                false
            } else {
                true
            }
        });
        if step_members.is_empty() {
            break;
        }

        let slots: Vec<u32> = step_members.iter().map(|&(_, slot, _)| slot).collect();
        let tokens: Vec<u32> = step_members.iter().map(|&(_, _, tok)| tok).collect();
        let any_sampled = step_members.iter().any(|&(idx, _, _)| {
            !members[idx].req.sampling.is_greedy() || members[idx].constraint.is_some()
        });
        if !any_sampled {
            let nexts = model.step_batch_greedy(&tokens, &slots)?;
            for (k, &(idx, _, _)) in step_members.iter().enumerate() {
                members[idx].next_token = nexts[k];
            }
        } else {
            batch_logits.resize_with(step_members.len(), Vec::new);
            let nexts = model.step_batch_logits(
                &tokens,
                &slots,
                &mut batch_logits[..step_members.len()],
            )?;
            for (k, &(idx, _, _)) in step_members.iter().enumerate() {
                let m = &mut members[idx];
                if let Some(ref c) = m.constraint {
                    m.next_token = c.sample(
                        &batch_logits[k],
                        &m.sampling_cfg,
                        &mut m.rng,
                        loaded.eos_token_id,
                        |tok| {
                            loaded
                                .tokenizer
                                .contains(tok)
                                .then(|| loaded.tokenizer.token_bytes(tok))
                        },
                    );
                } else if m.req.sampling.is_greedy() {
                    m.next_token = nexts[k];
                } else {
                    m.next_token = sampling::sample(&batch_logits[k], &m.sampling_cfg, &mut m.rng);
                }
            }
        }
    }
    Ok(())
}

/// One request's execution session: the CPU forward with its KV, or the
/// unified engine on Metal. Selection happened at load (`--kernels`); there
/// is no per-step fallback.
enum StepEngine<'a> {
    Cpu {
        fwd: Box<Forward<'a>>,
        kv: KvState,
    },
    /// The unified engine on the GPU: the model owns its (reset) session
    /// state and its position counter; tokens are processed strictly in
    /// order.
    Engine {
        model: &'a EngineModel,
    },
}

impl<'a> StepEngine<'a> {
    /// One decode step into `logits` (reused across steps: the hybrid
    /// engine fills it in place instead of allocating per token).
    fn step(
        &mut self,
        token: u32,
        pos: usize,
        cancelled: &dyn Fn() -> bool,
        logits: &mut Vec<f32>,
    ) -> Result<()> {
        match self {
            StepEngine::Cpu { fwd, kv } => {
                *logits = fwd.forward_token(kv, token, pos, cancelled)?;
            }
            StepEngine::Engine { model } => engine_step(model, token, pos, cancelled, logits)?,
        }
        Ok(())
    }

    /// Whether greedy choices can be made on the device (only the 4-byte
    /// token crosses to the host); identical to the CPU greedy rule.
    fn device_greedy(&self) -> bool {
        matches!(self, StepEngine::Engine { .. })
    }

    /// Device-greedy prefill chunk: `Some(choice)` for the final chunk
    /// (`choice` is `None` when every logit was NaN), `None` otherwise.
    fn prefill_chunk_greedy(
        &mut self,
        tokens: &[u32],
        start: usize,
        last: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Option<u32>>> {
        let StepEngine::Engine { model } = self else {
            return Err(device_greedy_unsupported());
        };
        engine_chunk_preamble(model, start, cancelled)?;
        if last {
            Ok(Some(model.prefill_chunk_greedy(tokens)?))
        } else {
            model.prefill_chunk(tokens, false, &mut Vec::new())?;
            Ok(None)
        }
    }

    /// The engine model, when this session runs on the unified engine
    /// (pipelined greedy decoding talks to it directly).
    fn engine_model(&self) -> Option<&'a EngineModel> {
        match self {
            StepEngine::Engine { model } => Some(*model),
            _ => None,
        }
    }

    /// Process a prefix chunk; logits are produced only when requested
    /// (the last chunk of a prefill). The CPU arm keeps its single-token
    /// semantics; the engine arm batches the whole chunk.
    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        start: usize,
        want_logits: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        match self {
            StepEngine::Cpu { fwd, kv } => {
                let mut last = None;
                for (i, token) in tokens.iter().enumerate() {
                    last = Some(fwd.forward_token(kv, *token, start + i, cancelled)?);
                }
                Ok(if want_logits { last } else { None })
            }
            // Batched prefill (Q35-2D): one command buffer per chunk of at
            // most PREFILL_BATCH tokens; cancellation is honored between
            // chunks.
            StepEngine::Engine { model } => {
                engine_chunk_preamble(model, start, cancelled)?;
                let mut logits = Vec::new();
                model.prefill_chunk(tokens, want_logits, &mut logits)?;
                Ok(if want_logits { Some(logits) } else { None })
            }
        }
    }
}

/// One in-order hybrid step. Cancellation is honored at every token
/// boundary; a position that disagrees with the model's own counter is an
/// internal fault, never silently re-aligned.
fn device_greedy_unsupported() -> BawleyError {
    BawleyError::new(
        ErrorCode::Internal,
        "device greedy selection requested on an engine without it",
    )
}

/// Chunk-boundary checks shared by the hybrid prefill paths.
fn engine_chunk_preamble(
    model: &EngineModel,
    start: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<()> {
    if cancelled() {
        return Err(BawleyError::new(
            ErrorCode::Cancelled,
            "prefill cancelled at a chunk boundary",
        ));
    }
    if model.positions() != start {
        return Err(BawleyError::new(
            ErrorCode::Internal,
            format!(
                "engine prefill at position {start} but the session holds {} positions",
                model.positions()
            ),
        ));
    }
    Ok(())
}

/// Token-boundary checks shared by the hybrid decode paths.
fn engine_preamble(model: &EngineModel, pos: usize, cancelled: &dyn Fn() -> bool) -> Result<()> {
    if cancelled() {
        return Err(BawleyError::new(
            ErrorCode::Cancelled,
            "generation cancelled at a token boundary",
        ));
    }
    if model.positions() != pos {
        return Err(BawleyError::new(
            ErrorCode::Internal,
            format!(
                "engine step at position {pos} but the session holds {} positions",
                model.positions()
            ),
        ));
    }
    Ok(())
}

fn engine_step(
    model: &EngineModel,
    token: u32,
    pos: usize,
    cancelled: &dyn Fn() -> bool,
    logits: &mut Vec<f32>,
) -> Result<()> {
    engine_preamble(model, pos, cancelled)?;
    model.forward_token(token, logits)
}

/// Identity of the hybrid device path: the Q35-2C GPU model, resolved
/// implementation "metal". The quant segment is derived from the
/// artifact's dominant weight bytes (records must not claim a quant the
/// artifact does not carry).
fn hybrid_kernel_id(insp: &bawley_manifest::gguf::GgufInspection) -> String {
    format!("Q35-2C:qwen35-{}+f16:metal", dominant_weight_quant(insp))
}

/// Identity of dense Qwen3 on the unified engine (ADR-011 step 2),
/// resolved implementation "metal".
fn qwen3_engine_kernel_id(insp: &bawley_manifest::gguf::GgufInspection) -> String {
    format!("ADR011:qwen3-{}+f16:metal", dominant_weight_quant(insp))
}

/// Kernel identity of Gemma 3 on the unified engine (ADR-013).
fn gemma3_engine_kernel_id(insp: &bawley_manifest::gguf::GgufInspection) -> String {
    format!("ADR013:gemma3-{}+f16:metal", dominant_weight_quant(insp))
}

/// The quant label for the kernel identity: the weight format carrying
/// the most bytes in the artifact (Q8_0 vs Q4_0 today).
fn dominant_weight_quant(insp: &bawley_manifest::gguf::GgufInspection) -> &'static str {
    let stats = insp.tensor_stats();
    // The label names the type carrying the most weight bytes; ties and
    // all smaller types fold into the dominant one, so the record can
    // never claim a quant the artifact does not carry.
    let best = [
        ("Q8_0", "q8_0"),
        ("Q4_0", "q4_0"),
        ("Q4_1", "q4_1"),
        ("Q5_0", "q5_0"),
        ("Q5_1", "q5_1"),
        ("Q2_K", "q2_k"),
        ("Q3_K", "q3_k"),
        ("Q4_K", "q4_k"),
        ("Q5_K", "q5_k"),
        ("Q6_K", "q6_k"),
        ("Q8_K", "q8_k"),
        ("IQ4_NL", "iq4_nl"),
        ("IQ4_XS", "iq4_xs"),
        ("MXFP4", "mxfp4"),
        ("BF16", "bf16"),
    ]
    .into_iter()
    .max_by_key(|(name, _)| stats.by_type.get(*name).copied().unwrap_or(0))
    .map(|(_, label)| label);
    best.unwrap_or("q8_0")
}

/// Resolved GEMM operand profile for engine (Metal) loads: true is the
/// declared metal-f16-act default; "oracle-f32" restores f32 operands.
/// Unknown or CPU-only values were already refused at load entry.
fn engine_gemm_f16_operands(opts: &BawleyCoreOptions) -> Result<bool> {
    match opts.numerical_profile.as_deref() {
        None | Some("metal-f16-act") => Ok(true),
        Some("oracle-f32") => Ok(false),
        Some(other) => Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "the unified engine's GEMM operand profile is metal-f16-act (default) or oracle-f32; got {other:?}"
            ),
        )),
    }
}

/// Resolved drafts per speculative cycle: the measured engine default,
/// overridable for acceptance experiments (BAWLEY_MTP_DRAFTS). Served
/// tokens never depend on it — only cycle length and accept rate do.
fn resolve_prefix_disk_dir(artifact_path: &str) -> Option<std::path::PathBuf> {
    if let Ok(explicit) = std::env::var("BAWLEY_PREFIX_DISK_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(std::path::PathBuf::from(trimmed));
        }
    }
    if let Ok(data_dir) = std::env::var("BAWLEY_DATA_DIR") {
        let trimmed = data_dir.trim();
        if !trimmed.is_empty() {
            return Some(
                std::path::PathBuf::from(trimmed)
                    .join("cache")
                    .join("prefix"),
            );
        }
    }
    // Derive store root when executing a managed artifact (`<root>/artifacts/<id>/model.bin`).
    let p = std::path::Path::new(artifact_path);
    if let Some(root) = p
        .parent()
        .and_then(|d| d.parent())
        .filter(|d| d.file_name().and_then(|n| n.to_str()) == Some("artifacts"))
        .and_then(|d| d.parent())
    {
        return Some(root.join("cache").join("prefix"));
    }
    if cfg!(test) {
        return None;
    }
    std::env::var("HOME").ok().map(|h| {
        std::path::PathBuf::from(h)
            .join("Library")
            .join("Application Support")
            .join("Bawley")
            .join("cache")
            .join("prefix")
    })
}

fn resolve_calibration_path(artifact_path: &str) -> Option<std::path::PathBuf> {
    if let Ok(data_dir) = std::env::var("BAWLEY_DATA_DIR") {
        let trimmed = data_dir.trim();
        if !trimmed.is_empty() {
            return Some(std::path::PathBuf::from(trimmed).join("calibration.json"));
        }
    }
    let p = std::path::Path::new(artifact_path);
    if let Some(root) = p
        .parent()
        .and_then(|d| d.parent())
        .filter(|d| d.file_name().and_then(|n| n.to_str()) == Some("artifacts"))
        .and_then(|d| d.parent())
    {
        return Some(root.join("calibration.json"));
    }
    if cfg!(test) {
        return None;
    }
    std::env::var("HOME").ok().map(|h| {
        std::path::PathBuf::from(h)
            .join("Library")
            .join("Application Support")
            .join("Bawley")
            .join("calibration.json")
    })
}

fn load_calibrated_draft_cap(
    path: &std::path::Path,
    device_id: &str,
    artifact_id: &str,
    drafter_kind: &str,
) -> Option<usize> {
    let bytes = std::fs::read(path).ok()?;
    let root: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let caps = root.get("draft_caps")?.as_array()?;
    caps.iter().rev().find_map(|entry| {
        let same = entry.get("device_id")?.as_str()? == device_id
            && entry.get("artifact_id")?.as_str()? == artifact_id
            && entry.get("drafter_kind")?.as_str()? == drafter_kind;
        if same {
            entry
                .get("optimal_drafts")?
                .as_u64()
                .map(|v| (v as usize).max(1))
        } else {
            None
        }
    })
}

fn save_calibrated_draft_cap(
    path: &std::path::Path,
    device_id: &str,
    artifact_id: &str,
    drafter_kind: &str,
    m: &engine_metal::DraftCapMeasurement,
) {
    let mut root = std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .filter(|v| v.is_object())
        .unwrap_or_else(|| {
            serde_json::json!({
                "schema_version": 1,
                "entries": [],
                "draft_caps": []
            })
        });
    let Some(obj) = root.as_object_mut() else {
        return;
    };
    let caps = obj
        .entry("draft_caps")
        .or_insert_with(|| serde_json::Value::Array(Vec::new()));
    if !caps.is_array() {
        *caps = serde_json::Value::Array(Vec::new());
    }
    if let Some(arr) = caps.as_array_mut() {
        arr.retain(|e| {
            !(e.get("device_id").and_then(|v| v.as_str()) == Some(device_id)
                && e.get("artifact_id").and_then(|v| v.as_str()) == Some(artifact_id)
                && e.get("drafter_kind").and_then(|v| v.as_str()) == Some(drafter_kind))
        });
        arr.push(serde_json::json!({
            "device_id": device_id,
            "artifact_id": artifact_id,
            "drafter_kind": drafter_kind,
            "optimal_drafts": m.optimal_drafts,
            "single_token_ms": m.single_token_ms,
            "verify_ms_per_k": m.verify_ms_per_k,
            "recorded_unix_ms": bawley_manifest::ids::now_unix_ms(),
        }));
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if let Ok(bytes) = serde_json::to_vec_pretty(&root) {
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

fn engine_mtp_drafts() -> Result<usize> {
    let drafts = std::env::var("BAWLEY_MTP_DRAFTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(engine_metal::MTP_DRAFTS);
    if !(1..=4).contains(&drafts) {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "speculative drafts per cycle must be 1..=4",
        ));
    }
    Ok(drafts)
}

/// Explicit override for universal n-gram lookup verify drafts
/// (`BAWLEY_LOOKUP_DRAFTS` in `1..=4`). When unset, `load_engine` picks the
/// largest draft count in `1..=LOOKUP_DRAFTS` whose exact preflight fits the
/// admitted `workspaces` reservation (greedy tokens never depend on it).
fn engine_lookup_drafts_override() -> Result<Option<usize>> {
    let Ok(raw) = std::env::var("BAWLEY_LOOKUP_DRAFTS") else {
        return Ok(None);
    };
    let drafts = raw.parse::<usize>().map_err(|_| {
        BawleyError::new(
            ErrorCode::InvalidRequest,
            format!("BAWLEY_LOOKUP_DRAFTS={raw:?} is not a valid integer in 1..=4"),
        )
    })?;
    if !(1..=4).contains(&drafts) {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "lookup speculative drafts per cycle must be 1..=4",
        ));
    }
    Ok(Some(drafts))
}

fn check_engine_options(plan: &ExecutionPlan, opts: &BawleyCoreOptions) -> Result<()> {
    if !matches!(
        plan.mode,
        ExecutionMode::Resident | ExecutionMode::StreamedDense | ExecutionMode::StreamedMoe
    ) {
        return Err(BawleyError::new(
            ErrorCode::InvalidPlan,
            format!(
                "the Metal engine supports Resident, StreamedDense, and StreamedMoe plans, but the plan mode is {}",
                plan.mode.as_str()
            ),
        )
        .with_action("Raise --memory-budget or lower --context so the plan admits Resident, StreamedDense, or StreamedMoe."));
    }
    if opts.prefill_batch.is_some() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "the unified engine chooses its prefill chunk size from the plan (up to {} tokens); prefill_batch must not be set",
                engine_metal::PREFILL_BATCH
            ),
        ));
    }
    if opts.weight_cache_bytes.is_some() || opts.block_bytes.is_some() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "weight-cache and block options apply to CPU weight streaming; the Metal path sizes residency from the admitted plan",
        ));
    }
    Ok(())
}

/// Load-time facts the shared verification prologue hands to the hybrid
/// loader.
struct EngineLoadContext {
    payload: u64,
    content_verified: bool,
    counters: ProfileCounters,
    load_start: Instant,
    draft_model: Option<String>,
    mmproj: Option<String>,
}

/// Build a unified-engine [`ModelGraph`] + [`WeightSource`] for an external
/// speculative draft GGUF artifact (supports all unified-engine families).
fn load_external_draft_model(
    draft_path: &std::path::Path,
    target_vocab: usize,
    target_alloc: u64,
    budget_bytes: u64,
    capacity: usize,
    kv: KvCache,
    gemm_f16_operands: bool,
) -> Result<(EngineModel, u64)> {
    let insp =
        bawley_manifest::gguf::inspect(draft_path, &bawley_manifest::gguf::Limits::default())?;
    let draft_file = std::fs::File::open(draft_path)?;
    let arch = insp.arch_id().ok_or_else(|| {
        BawleyError::new(
            ErrorCode::InvalidArtifact,
            "external draft model is missing general.architecture",
        )
    })?;
    let (graph, source): (
        crate::engine::ModelGraph,
        Box<dyn crate::engine::WeightSource + Send>,
    ) = match arch.as_str() {
        "qwen35" => {
            let src =
                crate::qwen35_forward::ArtifactTensorSource::with_inspection(&draft_file, &insp)?;
            let g = crate::engine::adapters::qwen35(src.config(), src.layout());
            (g, Box::new(src))
        }
        "qwen3" => {
            let reg = bawley_manifest::adapter::AdapterRegistry::builtin()?;
            let (cfg, _) = crate::model::resolve(&insp, &reg)?;
            let mut names = crate::model::TensorNames::for_layers(cfg.layers);
            names.resolve(&insp)?;
            let g = crate::engine::adapters::qwen3(&cfg, &names, &insp)?;
            let src = crate::engine::GgufWeights::with_inspection(&draft_file, &insp)?;
            (g, Box::new(src))
        }
        "qwen2" => (
            crate::engine::adapters::qwen2(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "gemma3" => (
            crate::engine::adapters::gemma3(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "gemma4" => (
            crate::engine::adapters::gemma4(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "llama" => (
            crate::engine::adapters::llama(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "glm4" => (
            crate::engine::adapters::glm4(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "qwen3moe" => (
            crate::engine::adapters::qwen3moe(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "qwen35moe" => (
            crate::engine::adapters::qwen35moe(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        "gpt-oss" => (
            crate::engine::adapters::gpt_oss(&insp)?,
            Box::new(crate::engine::GgufWeights::with_inspection(
                &draft_file,
                &insp,
            )?),
        ),
        other => {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!("external draft model architecture {other:?} is not supported"),
            ))
        }
    };
    if graph.vocab != target_vocab {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            format!(
                "external draft model vocabulary ({}) does not match target model vocabulary ({target_vocab})",
                graph.vocab
            ),
        )
        .with_action("Select a draft model from the same tokenizer family as the target model."));
    }
    let draft_opts = EngineOptions {
        kv,
        // Enable snapshot buffers so even hybrid GDN draft models can roll back cleanly.
        prefix_cache: true,
        mtp: false,
        mtp_drafts: 1,
        lookup_drafts: 0,
        gemm_f16_operands,
        decode_slots: 1,
        resident_layers: None,
        max_prefill_batch: None,
        expert_cache_bytes: None,
    };
    let draft_alloc = engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, draft_opts)?;
    let combined = target_alloc.saturating_add(draft_alloc.total());
    if budget_bytes > 0 && combined > budget_bytes {
        return Err(BawleyError::new(
            ErrorCode::ContextExceedsBudget,
            format!(
                "target ({}) + external draft model ({}) requires {}, exceeding budget {}",
                Bytes(target_alloc),
                Bytes(draft_alloc.total()),
                Bytes(combined),
                Bytes(budget_bytes)
            ),
        )
        .with_action("Raise --memory-budget or choose a smaller draft model."));
    }
    let draft = EngineModel::load_with_streamed(
        Qwen35Gpu::open()?,
        graph,
        source,
        capacity,
        draft_alloc.total(),
        draft_opts,
    )?;
    Ok((draft, draft_alloc.total()))
}

impl BawleyCore {
    /// Q35-1E.2: load a verified `qwen35` artifact onto the resident Metal
    /// path. Every option that does not apply is refused rather than
    /// ignored, and every GPU allocation class is checked against its plan
    /// reservation from the exact preflight before any buffer exists.
    #[allow(clippy::too_many_arguments)]
    fn load_qwen35(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        kernels: ResolvedKernels,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if kernels != ResolvedKernels::Metal {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!(
                    "qwen35 executes on the Metal path only in this build (resolved kernels: {}); the CPU forward is the test oracle, not a served path",
                    kernels.as_str()
                ),
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("q8_0") => KvCache::Q8_0,
            Some("f32") => {
                return Err(BawleyError::new(
                    ErrorCode::UnsupportedArchitecture,
                    "the qwen35 GPU KV cache stores packed f16 or q8_0; f32 KV is not implemented on this path and is never substituted",
                )
                .with_action("Use f16 (default) or q8_0 KV precision for qwen35."))
            }
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };

        // The tensor source reads through the verified handle.
        // Reuses the identity-checked inspection (hashes vs the record, full
        // content digest of this handle) instead of parsing it again.
        let source = ArtifactTensorSource::with_inspection(artifact_file, insp)?;
        let graph = crate::engine::adapters::qwen35(source.config(), source.layout());
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &hybrid_kernel_id(insp),
            ctx,
        )
    }

    /// ADR-011 step 2: load a verified dense `qwen3` artifact onto the
    /// unified engine (`--kernels metal`). Options that do not apply are
    /// refused; the declared KV precision (f32 by default, as on the CPU
    /// path) is honored exactly.
    #[allow(clippy::too_many_arguments)]
    fn load_qwen3_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        cfg: &model::Qwen3Config,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        check_engine_options(plan, opts)?;
        let mut names = model::TensorNames::for_layers(cfg.layers);
        names.resolve(insp)?;
        let graph = crate::engine::adapters::qwen3(cfg, &names, insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f32") => KvCache::F32,
            Some("f16") => KvCache::F16,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &qwen3_engine_kernel_id(insp),
            ctx,
        )
    }

    /// ADR-013: load a verified Gemma 3 text artifact onto the unified
    /// engine (Metal only). KV precision defaults to f16, as in llama.cpp.
    #[allow(clippy::too_many_arguments)]
    fn load_gemma3_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "gemma3 runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::gemma3(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &gemma3_engine_kernel_id(insp),
            ctx,
        )
    }

    /// Load a verified Llama / Mistral / DeepSeek-R1-Distill-Llama (`llama`)
    /// artifact onto the unified Metal engine. KV precision defaults to f16.
    #[allow(clippy::too_many_arguments)]
    fn load_qwen2_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "qwen2 runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::qwen2(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        let kernel_id = format!("E01:qwen2+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_llama_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "llama runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::llama(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        let kernel_id = format!("E01:llama+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    /// Load a verified unified-Metal architecture (`qwen2moe`, `deepseek`,
    /// `glm4`, `glm4moe`) onto the unified Metal engine.
    #[allow(clippy::too_many_arguments)]
    fn load_unified_metal_arch_engine(
        &mut self,
        arch: &str,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!("{arch} runs on the unified engine's Metal path only; there is no CPU path for it"),
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = match arch {
            "qwen2moe" => crate::engine::adapters::qwen2moe(insp)?,
            "deepseek" => crate::engine::adapters::deepseek(insp)?,
            "deepseek2" => crate::engine::adapters::deepseek2(insp)?,
            "deepseek32" => crate::engine::adapters::deepseek32(insp)?,
            "deepseek4" => crate::engine::adapters::deepseek4(insp)?,
            "deepseek41" => crate::engine::adapters::deepseek41(insp)?,
            "glm4" => crate::engine::adapters::glm4(insp)?,
            "glm4moe" => crate::engine::adapters::glm4moe(insp)?,
            "glm-dsa" => crate::engine::adapters::glm_dsa(insp)?,
            "glm5-next" => crate::engine::adapters::glm5_next(insp)?,
            "gpt-oss" => crate::engine::adapters::gpt_oss(insp)?,
            "gemma4" => crate::engine::adapters::gemma4(insp)?,
            "minimax-m2" => crate::engine::adapters::minimax_m2(insp)?,
            "minimax-m3" => crate::engine::adapters::minimax_m3(insp)?,
            "inkling2" => crate::engine::adapters::inkling2(insp)?,
            "inkling2_loop" => crate::engine::adapters::inkling2_loop(insp)?,
            other => {
                return Err(BawleyError::new(
                    ErrorCode::UnsupportedArchitecture,
                    format!("unsupported unified Metal architecture {other:?}"),
                ))
            }
        };
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        let kernel_id = format!("ADR014:{arch}+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    /// Load a verified Qwen3-MoE (`qwen3moe`, ADR-014 item 6) artifact onto
    /// the unified Metal engine with exact top-K routing (zero dropped experts).
    #[allow(clippy::too_many_arguments)]
    fn load_qwen3moe_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "qwen3moe runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::qwen3moe(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        let kernel_id = format!("ADR014:qwen3moe+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    /// Load a verified Qwen3.5 / Qwen3.6 hybrid MoE (`qwen35moe`) artifact onto
    /// the unified Metal engine (Resident or StreamedMoe with bounded GPU LRU
    /// expert cache; exact top-K routing, zero dropped experts).
    #[allow(clippy::too_many_arguments)]
    fn load_qwen35moe_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "qwen35moe runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::qwen35moe(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(decode_slots <= 1);
        let kernel_id = format!("ADR014:qwen35moe+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    /// Load a verified Qwen3.8 / Qwen4 (`qwen4exp`) artifact onto the unified
    /// Metal engine (Hyper-Connections, grouped Gated DeltaNet with sigmoid gate,
    /// QSA block-pooled sparse attention, off-GPU host-streamed PLE n-gram table,
    /// and Resident or StreamedMoe MoE with bounded GPU LRU expert cache).
    #[allow(clippy::too_many_arguments)]
    fn load_qwen4exp_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        opts: &BawleyCoreOptions,
        metal_mode: bool,
        insp: &bawley_manifest::gguf::GgufInspection,
        artifact_file: &std::fs::File,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        if !metal_mode {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "qwen4exp runs on the unified engine's Metal path only; there is no CPU path for it",
            )
            .with_action("Select --kernels metal."));
        }
        check_engine_options(plan, opts)?;
        let kv = match opts.kv_precision.as_deref() {
            None | Some("f16") => KvCache::F16,
            Some("f32") => KvCache::F32,
            Some("q8_0") => KvCache::Q8_0,
            Some(other) => {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("unknown kv_precision {other:?}; use \"f32\", \"f16\", or \"q8_0\""),
                ))
            }
        };
        let graph = crate::engine::adapters::qwen4exp(insp)?;
        let source = crate::engine::GgufWeights::with_inspection(artifact_file, insp)?;
        let decode_slots = opts.decode_slots.unwrap_or(1);
        let prefix_cache = opts.prefix_cache.unwrap_or(false);
        let kernel_id = format!("ADR014:qwen4exp+{}:metal", dominant_weight_quant(insp));
        self.load_engine(
            plan,
            artifact,
            insp,
            graph,
            Box::new(source),
            kv,
            prefix_cache,
            opts.speculative.unwrap_or(false),
            opts.speculative_lookup.unwrap_or(false),
            decode_slots,
            engine_gemm_f16_operands(opts)?,
            &kernel_id,
            ctx,
        )
    }

    /// The load shared by every engine-served family: per-class plan
    /// checks before any GPU allocation, the exact preflighted upload, and
    /// the ledger == plan check after it.
    #[allow(clippy::too_many_arguments)]
    fn load_engine(
        &mut self,
        plan: &ExecutionPlan,
        artifact: &ArtifactRef,
        insp: &bawley_manifest::gguf::GgufInspection,
        graph: crate::engine::ModelGraph,
        source: Box<dyn crate::engine::WeightSource + Send>,
        kv: KvCache,
        prefix_cache: bool,
        speculative: bool,
        speculative_lookup: bool,
        decode_slots: u32,
        gemm_f16_operands: bool,
        kernel_id: &str,
        ctx: EngineLoadContext,
    ) -> Result<String> {
        let capacity = usize::try_from(plan.context.total_context).map_err(|_| {
            BawleyError::new(
                ErrorCode::ContextExceedsBudget,
                "admitted context does not fit this platform's address space",
            )
        })?;
        let arch = graph.architecture.clone();
        let reserved = &plan.budget.reservation_breakdown;
        let streamed_dense = plan.mode == ExecutionMode::StreamedDense;
        let streamed_moe = plan.mode == ExecutionMode::StreamedMoe;
        let base_opts = EngineOptions {
            kv,
            prefix_cache,
            mtp: speculative,
            mtp_drafts: if speculative { engine_mtp_drafts()? } else { 1 },
            lookup_drafts: 0,
            gemm_f16_operands,
            decode_slots: decode_slots.max(1) as usize,
            resident_layers: None,
            max_prefill_batch: None,
            expert_cache_bytes: None,
        };
        let weight_allowance = if streamed_dense || streamed_moe {
            reserved
                .weights
                .bytes()
                .saturating_add(reserved.io_buffers.bytes())
        } else {
            reserved.weights.bytes()
        };
        let need_verify_bufs = speculative_lookup || ctx.draft_model.is_some();
        let (engine_opts, alloc) = if streamed_moe {
            if speculative || speculative_lookup {
                return Err(BawleyError::new(
                    ErrorCode::InvalidPlan,
                    "speculative decoding requires a Resident Metal plan; it cannot run on StreamedMoe",
                )
                .with_action("Remove --speculative / --speculative-lookup or raise --memory-budget."));
            }
            if decode_slots > 1 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidPlan,
                    "concurrent decode batching requires a Resident Metal plan; it cannot run on StreamedMoe",
                )
                .with_action("Use a single decode slot on StreamedMoe plans or raise --memory-budget."));
            }
            let expert_budget = reserved.expert_cache.bytes();
            let mut max_batch = 16usize;
            for cand_batch in [512usize, 256, 128, 64, 32, 16] {
                let probe = EngineOptions {
                    expert_cache_bytes: Some(expert_budget),
                    max_prefill_batch: Some(cand_batch),
                    ..base_opts
                };
                let probe_alloc =
                    engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, probe)?;
                if probe_alloc.scratch <= reserved.workspaces.bytes() {
                    max_batch = cand_batch;
                    break;
                }
            }
            let opts = EngineOptions {
                expert_cache_bytes: Some(expert_budget),
                max_prefill_batch: Some(max_batch),
                ..base_opts
            };
            let alloc = engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, opts)?;
            (opts, alloc)
        } else if streamed_dense {
            if speculative || speculative_lookup {
                return Err(BawleyError::new(
                    ErrorCode::InvalidPlan,
                    "speculative decoding requires a Resident Metal plan; it cannot run on StreamedDense",
                )
                .with_action("Remove --speculative / --speculative-lookup or raise --memory-budget."));
            }
            if decode_slots > 1 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidPlan,
                    "concurrent decode batching requires a Resident Metal plan; it cannot run on StreamedDense",
                )
                .with_action("Use a single decode slot on streamed plans or raise --memory-budget."));
            }
            // Pick the largest prefill chunk size fitting reserved.workspaces
            // (streamed plans reserve a smaller workspace tier than resident).
            let mut max_batch = 16usize;
            for cand_batch in [512usize, 256, 128, 64, 32, 16] {
                let probe = EngineOptions {
                    resident_layers: Some(0),
                    max_prefill_batch: Some(cand_batch),
                    ..base_opts
                };
                let probe_alloc =
                    engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, probe)?;
                if probe_alloc.scratch <= reserved.workspaces.bytes() {
                    max_batch = cand_batch;
                    break;
                }
            }
            // Maximize leading resident layers within the admitted GPU
            // weights + io_buffers allowance (ADR-014 item 7).
            let mut chosen = None;
            for res_k in (0..=graph.layers.len()).rev() {
                let opts = EngineOptions {
                    resident_layers: Some(res_k),
                    max_prefill_batch: Some(max_batch),
                    ..base_opts
                };
                let alloc = engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, opts)?;
                if alloc.weights <= weight_allowance || res_k == 0 {
                    chosen = Some((opts, alloc));
                    break;
                }
            }
            chosen.expect("0..=layers.len() is non-empty")
        } else if need_verify_bufs {
            if let Some(explicit) = engine_lookup_drafts_override()? {
                let opts = EngineOptions {
                    lookup_drafts: explicit,
                    ..base_opts
                };
                let alloc = engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, opts)?;
                (opts, alloc)
            } else {
                // Tier-adaptive sizing: pick the largest draft count in
                // 1..=LOOKUP_DRAFTS whose exact preflight fits the admitted
                // workspaces reservation (dense models always get the full 3;
                // hybrid GDN models adapt cleanly to context & budget).
                let mut chosen = None;
                for cand in (1..=engine_metal::LOOKUP_DRAFTS).rev() {
                    let opts = EngineOptions {
                        lookup_drafts: cand,
                        ..base_opts
                    };
                    let alloc =
                        engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, opts)?;
                    if alloc.scratch <= reserved.workspaces.bytes() || cand == 1 {
                        chosen = Some((opts, alloc));
                        break;
                    }
                }
                chosen.expect("1..=LOOKUP_DRAFTS is non-empty")
            }
        } else {
            let alloc =
                engine_metal::alloc_plan_with(&graph, source.as_ref(), capacity, base_opts)?;
            (base_opts, alloc)
        };
        // The identity records the resolved GEMM operand profile, so every
        // later record is self-documenting (ADR-010).
        let kernel_id = format!(
            "{kernel_id}:{}",
            if gemm_f16_operands { "f16op" } else { "f32op" }
        );
        let kernel_id = kernel_id.as_str();
        for (class, need, have) in [
            ("weights", alloc.weights, weight_allowance),
            (
                "expert_cache",
                alloc.expert_cache,
                reserved.expert_cache.bytes(),
            ),
            ("kv_state", alloc.state, reserved.kv_state.bytes()),
            ("workspaces", alloc.scratch, reserved.workspaces.bytes()),
        ] {
            if need > have {
                return Err(BawleyError::new(
                    ErrorCode::InvalidPlan,
                    format!(
                        "the plan reserves {} for {class} but the {arch} GPU model needs {} at context {}; refusing before any GPU allocation",
                        Bytes(have),
                        Bytes(need),
                        plan.context.total_context
                    ),
                )
                .with_action("Rebuild the plan for this executor; understated reservations are never loaded."));
            }
        }
        let model = EngineModel::load_with_streamed(
            Qwen35Gpu::open()?,
            graph,
            source,
            capacity,
            alloc.total(),
            engine_opts,
        )?;
        if model.allocated_bytes() != alloc.total() {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "{arch} GPU ledger holds {} but the preflight priced {}; refusing an unaccounted allocation",
                    model.allocated_bytes(),
                    alloc.total()
                ),
            ));
        }
        if prefix_cache {
            let disk_bytes = std::env::var("BAWLEY_PREFIX_DISK_BYTES")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(crate::engine::prefix_disk::DEFAULT_PREFIX_DISK_BYTES);
            if disk_bytes > 0 {
                if let Some(cache_dir) = resolve_prefix_disk_dir(&artifact.path) {
                    let artifact_id_str =
                        artifact.content_hash.as_deref().unwrap_or(&artifact.path);
                    let cache_key = format!(
                        "{artifact_id_str}:{arch}:{}:{kv:?}:{gemm_f16_operands}",
                        model.graph().layers.len()
                    );
                    model.enable_prefix_disk_cache(crate::engine::prefix_disk::PrefixDiskConfig {
                        dir: cache_dir,
                        cache_key,
                        max_bytes: disk_bytes,
                        max_entries: crate::engine::prefix_disk::DEFAULT_PREFIX_DISK_ENTRIES,
                    });
                }
            }
        }
        if speculative_lookup && engine_lookup_drafts_override()?.is_none() {
            let cal_path = resolve_calibration_path(&artifact.path);
            let persisted = cal_path.as_deref().and_then(|p| {
                load_calibrated_draft_cap(
                    p,
                    plan.device_id.as_str(),
                    plan.artifact_id.as_str(),
                    "ngram-lookup",
                )
            });
            if let Some(k) = persisted {
                model.set_lookup_draft_cap(k);
            } else if !cfg!(test) || std::env::var("BAWLEY_CALIBRATE_DRAFTS").as_deref() == Ok("1")
            {
                if let Ok(m) = model.calibrate_draft_cap(model.lookup_drafts(), 0.65) {
                    model.set_lookup_draft_cap(m.optimal_drafts);
                    if let Some(p) = cal_path {
                        save_calibrated_draft_cap(
                            &p,
                            plan.device_id.as_str(),
                            plan.artifact_id.as_str(),
                            "ngram-lookup",
                            &m,
                        );
                    }
                }
            }
        }
        let lookup_drafts = model.lookup_drafts();
        let external_draft = if let Some(ref draft_path) = ctx.draft_model {
            let (draft, draft_bytes) = load_external_draft_model(
                std::path::Path::new(draft_path),
                model.graph().vocab,
                alloc.total(),
                plan.budget.requested_budget.bytes(),
                capacity,
                kv,
                gemm_f16_operands,
            )?;
            Some((draft, draft_path.clone(), draft_bytes))
        } else {
            None
        };
        let vision_loaded = if let Some(ref mmproj_path) = ctx.mmproj {
            let enc = crate::vision::VisionEncoder::load(
                std::path::Path::new(mmproj_path),
                model.graph().hidden,
            )?;
            Some((enc, mmproj_path.clone()))
        } else {
            None
        };
        let tokenizer = DecodeVocab::from_gguf(insp)?;
        let kv_note = match kv {
            KvCache::F16 => "kv f16 packed",
            KvCache::F32 => "kv f32",
            KvCache::Q8_0 => "kv q8_0 packed",
        };
        let mut note = format!(
            "bawleycore (experimental, uncertified): unified engine (ADR-011), graph {} with {} layers, vocab {}, kernels metal [oracle-f32], {kv_note}, batched prefill x{}; real weights from {} ({} payload), GPU ledger {} = weights {} + expert_cache {} + state {} + scratch {}",
            model.graph().architecture,
            model.graph().layers.len(),
            model.graph().vocab,
            model.prefill_batch(),
            artifact.path,
            Bytes(ctx.payload),
            Bytes(alloc.total()),
            Bytes(alloc.weights),
            Bytes(alloc.expert_cache),
            Bytes(alloc.state),
            Bytes(alloc.scratch)
        );
        note.push_str(&format!(
            "; payload content hash {}",
            if ctx.content_verified {
                "verified"
            } else {
                "not verified (no digest recorded or verification disabled by option)"
            }
        ));
        if let Some((slots, pool_bytes, _, _)) = model.expert_cache_stats() {
            note.push_str(&format!(
                "; StreamedMoe GPU LRU expert cache: {slots} expert slots ({}) with non-expert weights GPU-resident",
                Bytes(pool_bytes)
            ));
        }
        if model.resident_layers() < model.graph().layers.len() {
            let res_k = model.resident_layers();
            let total_l = model.graph().layers.len();
            note.push_str(&format!(
                "; partial GPU residency (ADR-014 item 7): {res_k}/{total_l} layers resident, {} streamed via bounded GPU pool",
                total_l - res_k
            ));
        }
        if speculative {
            note.push_str(
                "; speculative decoding with the artifact's MTP head (token-identical greedy + exact Leviathan/Chen rejection sampling at temperature > 0)",
            );
        }
        if speculative_lookup {
            note.push_str(&format!(
                "; universal n-gram prompt-lookup speculative decoding (up to {lookup_drafts} drafts verified per pass; token-identical greedy + exact Leviathan/Chen rejection sampling at temperature > 0)"
            ));
        }
        if let Some((_, ref draft_path, draft_bytes)) = external_draft {
            note.push_str(&format!(
                "; external draft-model speculative decoding ({draft_path}, {}, up to {lookup_drafts} drafts/pass; token-identical greedy + exact Leviathan/Chen rejection sampling at temperature > 0)",
                Bytes(draft_bytes)
            ));
        }
        if let Some((ref enc, ref mmproj_path)) = vision_loaded {
            note.push_str(&format!(
                "; multimodal vision projector ({mmproj_path}, {} image tokens/frame, {})",
                enc.image_tokens(),
                Bytes(enc.weight_bytes())
            ));
        }
        if engine_opts.decode_slots > 1 {
            note.push_str(&format!(
                "; concurrent decode batching prepared for up to {} slots (ADR-014 item 1)",
                engine_opts.decode_slots
            ));
        }
        if let Some(extra) = tokenizer.pretokenizer_note() {
            note.push_str("; ");
            note.push_str(&extra);
        }
        ProfileCounters::record(&ctx.counters.load_nanos, ctx.load_start);
        self.loaded = None;
        self.encoder = None;
        self.engine = Some(EngineLoaded {
            eos_token_id: model.graph().eos_token_id,
            model,
            draft_model: external_draft.map(|(d, _, _)| d),
            vision: vision_loaded.map(|(v, _)| v),
            kv,
            kernel_id: kernel_id.to_string(),
            tokenizer,
            context_total: plan.context.total_context,
            alloc,
            session_kv_bytes: Arc::new(AtomicU64::new(0)),
            last_prefix_hit: AtomicU64::new(0),
            prefix_cache,
            decode_slots: engine_opts.decode_slots as u32,
            numerical_profile: if gemm_f16_operands {
                NumericalProfile::MetalF16Act.as_str()
            } else {
                NumericalProfile::OracleF32.as_str()
            },
            counters: ctx.counters,
        });
        crate::release_freed_heap();
        Ok(note)
    }

    /// Teacher-forced scoring on the hybrid path: the session is replayed
    /// in order from a reset state, so logits at a position always come
    /// from exactly the tokens before and at it.
    fn score_engine(
        hybrid: &EngineLoaded,
        tokens: &[u32],
        positions: &[u64],
        cancelled: &dyn Fn() -> bool,
        sink: &mut dyn FnMut(u64, &[f32]) -> bool,
    ) -> Result<u64> {
        let model = &hybrid.model;
        model.reset()?;
        let mut logits = Vec::new();
        let mut scored = 0u64;
        for position in positions {
            let pos = usize::try_from(*position).unwrap_or(usize::MAX);
            if tokens.is_empty() || pos >= tokens.len() {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "scoring position is outside the token sequence",
                ));
            }
            if model.positions() > pos {
                model.reset()?;
            }
            while model.positions() <= pos {
                if cancelled() {
                    return Err(BawleyError::new(
                        ErrorCode::Cancelled,
                        "scoring cancelled at a position boundary",
                    ));
                }
                model.forward_token(tokens[model.positions()], &mut logits)?;
            }
            scored += 1;
            if !sink(*position, &logits) {
                break;
            }
        }
        Ok(scored)
    }

    fn engine_stats(hybrid: &EngineLoaded) -> BackendStats {
        BackendStats {
            kv_precision: Some(hybrid.kv.as_str().to_string()),
            kv_state_bytes: Some(hybrid.alloc.state),
            session_kv_bytes: match hybrid.session_kv_bytes.load(Ordering::Relaxed) {
                0 => None,
                bytes => Some(bytes),
            },
            retained_weight_bytes: Some(
                hybrid
                    .alloc
                    .weights
                    .saturating_add(hybrid.alloc.expert_cache),
            ),
            retained_workspace_bytes: Some(hybrid.alloc.scratch),
            retained_state_bytes: Some(hybrid.alloc.state),
            trims_applied: Some(hybrid.counters.trims_applied.load(Ordering::Relaxed)),
            gpu_allocated_bytes: Some(hybrid.model.allocated_bytes()),
            prefill_batch: Some(hybrid.model.prefill_batch() as u32),
            kernel_impl: Some(ResolvedKernels::Metal.as_str().to_string()),
            numerical_profile: Some(hybrid.numerical_profile.to_string()),
            profile: Some(
                if let Some((slots, bytes, hits, misses)) = hybrid.model.expert_cache_stats() {
                    serde_json::json!({
                        "prefix_cache": hybrid.prefix_cache,
                        "last_prefix_hit_tokens": hybrid.last_prefix_hit.load(Ordering::Relaxed),
                        "expert_cache_slots": slots,
                        "expert_cache_bytes": bytes,
                        "expert_cache_hits": hits,
                        "expert_cache_misses": misses,
                    })
                } else {
                    serde_json::json!({
                        "prefix_cache": hybrid.prefix_cache,
                        "last_prefix_hit_tokens": hybrid.last_prefix_hit.load(Ordering::Relaxed),
                    })
                },
            ),
            ..BackendStats::default()
        }
    }
}

/// Kernel-package identifiers for identity records: K01 is the CPU
/// fused-dot package (Q8_0/F16; Q4 tensors dequantize through the scalar
/// path) — a *package* declaration, valid before any load exists, when no
/// artifact quant can be derived; the implementation suffix is the
/// resolved selection, "auto" before a load. After a Metal load the
/// identity is the engine id instead (artifact-derived quant, ADR-011
/// note 2026-11-22), so records never claim a quant the artifact does
/// not carry.
fn kernel_ids(impl_: Option<ResolvedKernels>) -> Vec<String> {
    match impl_ {
        Some(k) => vec![format!("K01:q8_0+f16:{}", k.as_str())],
        None => vec!["K01:q8_0+f16:auto".to_string()],
    }
}

/// Same safe-boundary pause semantics as every backend.
fn pause_loop(ctl: &mut GenControl<'_>, mut remaining: Duration) -> Result<()> {
    let slice = Duration::from_millis(2);
    let mut paused_reported = false;
    loop {
        ctl.poll();
        if ctl.cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        if ctl.paused.load(Ordering::Relaxed) {
            if !paused_reported {
                (ctl.on_state)(RunState::Paused);
                paused_reported = true;
            }
            std::thread::sleep(slice);
            continue;
        }
        if paused_reported {
            (ctl.on_state)(RunState::Generating);
            paused_reported = false;
        }
        if remaining <= Duration::ZERO {
            return Ok(());
        }
        let step = remaining.min(slice);
        std::thread::sleep(step);
        remaining -= step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bawley_backend::SamplingPolicy;
    use bawley_manifest::ids::Id;
    use bawley_manifest::plan::PlanContext;
    use bawley_manifest::testing::{write_synthetic, SyntheticConfig};
    use std::sync::atomic::AtomicBool;

    // Local alias to avoid importing the full plan module in every test.
    use bawley_manifest::plan::ExecutionPlan as Plan;

    fn fixture() -> (tempfile::TempDir, ArtifactRef, Plan) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_qwen3()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let artifact = ArtifactRef {
            path: path.display().to_string(),
            file_bytes: insp.file_len,
            metadata_hash: insp.metadata_hash().unwrap().as_str().to_string(),
            tensor_index_hash: insp.tensor_index_hash().unwrap().as_str().to_string(),
            tokenizer_hash: insp
                .tokenizer_hash()
                .unwrap()
                .map(|h| h.as_str().to_string()),
            arch_id: Some("qwen3".into()),
            content_hash: None,
        };
        let mut plan = Plan::new_skeleton(
            Id::new("a".repeat(64)).unwrap(),
            Id::new("b".repeat(64)).unwrap(),
            "qwen3".into(),
        );
        plan.mode = ExecutionMode::Resident;
        plan.context = PlanContext::new(256, 64);
        // Arena reservations the executor acknowledges at load: KV priced at
        // the actual f32 representation, plus generous weights/IO for the
        // tiny fixture. Understated plans are exercised separately.
        plan.budget.requested_budget = bawley_manifest::units::Bytes::parse("2GiB").unwrap();
        plan.budget.add_reservation(
            bawley_manifest::records::ReserveClass::KvState,
            Bytes(64 * 1024 * 1024),
        );
        plan.budget.add_reservation(
            bawley_manifest::records::ReserveClass::Weights,
            Bytes(64 * 1024 * 1024),
        );
        plan.budget.add_reservation(
            bawley_manifest::records::ReserveClass::IoBuffers,
            Bytes(16 * 1024 * 1024),
        );
        plan.budget.add_reservation(
            bawley_manifest::records::ReserveClass::Workspaces,
            Bytes(64 * 1024 * 1024),
        );
        plan.plan_id = plan.compute_id().unwrap();
        (dir, artifact, plan)
    }

    fn run_generate(
        engine: &mut BawleyCore,
        prompt: Vec<u32>,
        max_out: u64,
    ) -> (GenOutcome, Vec<String>) {
        run_generate_with(
            engine,
            prompt,
            max_out,
            vec![],
            7,
            SamplingPolicy::default(),
        )
    }

    fn run_generate_with(
        engine: &mut BawleyCore,
        prompt: Vec<u32>,
        max_out: u64,
        stop: Vec<String>,
        seed: u64,
        sampling: SamplingPolicy,
    ) -> (GenOutcome, Vec<String>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let mut texts = Vec::new();
        let mut on_token = |_i: u64, t: &str| {
            texts.push(t.to_string());
            true
        };
        let mut on_state = |_s: RunState| {};
        let mut ctl = GenControl::new(cancel.clone(), paused.clone(), &mut on_token, &mut on_state);
        let req = GenerateRequest {
            request_id: "t1".into(),
            prompt_tokens: prompt,
            max_output_tokens: max_out,
            stop,
            seed,
            sampling,
            ignore_eos: false,
            response_format: None,
            images: Vec::new(),
        };
        let outcome = engine.generate(&req, &mut ctl).unwrap();
        (outcome, texts)
    }

    #[test]
    fn load_verifies_identity_and_reports_honestly() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        let note = engine
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"weight_cache_bytes": 262144, "block_bytes": 65536})),
            )
            .unwrap();
        assert!(note.contains("uncertified"));
        assert!(
            note.contains("kernels neon [oracle-f32]")
                || note.contains("kernels scalar [oracle-f32]")
        );
        assert!(note.contains("K01 scope: Q8_0/F16 CPU fused dot"));
        let identity = engine.identity();
        assert_eq!(identity.engine, "bawleycore");
        assert!(!identity.certified);
        assert!(engine.is_loaded());

        // Wrong hash: refuse to execute.
        let mut bad = artifact.clone();
        bad.metadata_hash = "0".repeat(64);
        let err = engine.load(&plan, &bad, None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::IntegrityFailure);
    }

    #[test]
    fn unknown_options_are_rejected_not_ignored() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        let err = engine
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"cache_bytes": 1})),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
    }

    #[test]
    fn generate_is_deterministic_and_bounded() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        let (a, ta) = run_generate(&mut engine, vec![1, 2, 3], 6);
        let (_b, tb) = run_generate(&mut engine, vec![1, 2, 3], 6);
        assert_eq!(a.finish_reason, FinishReason::Length);
        assert_eq!(a.committed, 6);
        assert_eq!(ta, tb, "greedy generation is deterministic");
        assert!(ta.iter().all(|t| !t.is_empty()));
        // Context overflow rejected before compute.
        let err = {
            let cancel = Arc::new(AtomicBool::new(false));
            let paused = Arc::new(AtomicBool::new(false));
            let mut on_token = |_i: u64, _t: &str| true;
            let mut on_state = |_s: RunState| {};
            let mut ctl =
                GenControl::new(cancel.clone(), paused.clone(), &mut on_token, &mut on_state);
            let req = GenerateRequest {
                request_id: "t2".into(),
                prompt_tokens: vec![1; 200],
                max_output_tokens: 200,
                stop: vec![],
                seed: 0,
                sampling: bawley_backend::SamplingPolicy::default(),
                ignore_eos: false,
                response_format: None,
                images: Vec::new(),
            };
            engine.generate(&req, &mut ctl).unwrap_err()
        };
        assert_eq!(err.code(), ErrorCode::ContextExceedsBudget);
    }

    #[test]
    fn understated_plan_reservations_are_refused_before_allocation() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();

        // KV understated (the pre-Gate-B "2 bytes per element" mistake).
        let mut understated = plan.clone();
        understated.budget.reservation_breakdown.kv_state = Bytes::ZERO;
        understated.budget.reservation = understated.budget.reservation_breakdown.total();
        understated.plan_id = understated.compute_id().unwrap();
        let err = engine.load(&understated, &artifact, None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::ContextExceedsBudget);
        assert!(err.message().contains("acknowledged plan"));

        // Weight cache not covered by the weights + I/O reservation.
        let mut starved = plan.clone();
        starved.budget.reservation_breakdown.weights = Bytes(0);
        starved.budget.reservation_breakdown.io_buffers = Bytes(0);
        starved.budget.reservation = starved.budget.reservation_breakdown.total();
        starved.plan_id = starved.compute_id().unwrap();
        let err = engine.load(&starved, &artifact, None).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidPlan);

        // The fixture plan remains loadable and acknowledges its KV bytes
        // and the weight-cache allocation it can retain between requests.
        engine.load(&plan, &artifact, None).unwrap();
        let stats = engine.stats();
        assert_eq!(
            stats.kv_state_bytes,
            Some(KvState::bytes_for(
                &engine.loaded.as_ref().unwrap().weights.cfg,
                256
            ))
        );
        let payload: u64 = bawley_manifest::gguf::inspect(
            std::path::Path::new(&artifact.path),
            &bawley_manifest::gguf::Limits::default(),
        )
        .unwrap()
        .tensors
        .iter()
        .map(|t| t.byte_size)
        .sum();
        assert_eq!(
            stats.retained_weight_bytes,
            Some(payload.min(DEFAULT_CACHE_BYTES) + DEFAULT_BLOCK_BYTES),
            "the retained weight allocation is the cache clamped to the payload plus one block"
        );
    }

    /// Gate C2 end-to-end on the fixture: the Metal resident path must
    /// produce teacher-forced logits and greedy output matching the CPU
    /// scalar reference exactly where required (top-1, finish reason) and
    /// within the registered f32 reduction-order tolerance where GPU
    /// summation order legitimately differs. CI runs this because the
    /// runner has a GPU; a dev machine without one skips loudly.
    /// Hybrid (qwen35) fixture artifact with the same generous arena
    /// reservations as the dense fixture.
    fn hybrid_fixture() -> (tempfile::TempDir, ArtifactRef, Plan) {
        let (dir, mut artifact, plan) = fixture();
        let path = dir.path().join("q35.gguf");
        write_synthetic(&path, &SyntheticConfig::tiny_qwen35()).unwrap();
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        artifact.path = path.display().to_string();
        artifact.file_bytes = insp.file_len;
        artifact.metadata_hash = insp.metadata_hash().unwrap().as_str().to_string();
        artifact.tensor_index_hash = insp.tensor_index_hash().unwrap().as_str().to_string();
        artifact.tokenizer_hash = insp
            .tokenizer_hash()
            .unwrap()
            .map(|h| h.as_str().to_string());
        artifact.arch_id = Some("qwen35".into());
        (dir, artifact, plan)
    }

    fn metal_or_skip() -> bool {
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
    fn hybrid_load_refuses_every_option_it_cannot_honor() {
        let (_dir, artifact, plan) = hybrid_fixture();
        assert!(BawleyCore::new().capabilities().supports_arch("qwen35"));
        for (opts, code) in [
            (
                serde_json::json!({"kernels": "scalar"}),
                ErrorCode::UnsupportedArchitecture,
            ),
            (
                serde_json::json!({"kernels": "metal", "kv_precision": "f32"}),
                ErrorCode::UnsupportedArchitecture,
            ),
            (
                serde_json::json!({"kernels": "metal", "prefill_batch": 4}),
                ErrorCode::InvalidRequest,
            ),
            (
                serde_json::json!({"kernels": "metal", "weight_cache_bytes": 65536}),
                ErrorCode::InvalidRequest,
            ),
        ] {
            let mut engine = BawleyCore::new();
            let err = engine.load(&plan, &artifact, Some(&opts)).unwrap_err();
            assert_eq!(err.code(), code, "{opts}: {err}");
            assert!(!engine.is_loaded(), "{opts}: nothing is loaded on refusal");
        }
    }

    #[test]
    fn hybrid_load_refuses_understated_reservations_before_allocating() {
        if !metal_or_skip() {
            return;
        }
        let (_dir, artifact, mut plan) = hybrid_fixture();
        plan.budget.reservation_breakdown.kv_state = Bytes(1);
        plan.plan_id = plan.compute_id().unwrap();
        let mut engine = BawleyCore::new();
        let err = engine
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal"})),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidPlan, "{err}");
        assert!(err.to_string().contains("kv_state"), "{err}");
        assert!(!engine.is_loaded());
    }

    #[test]
    fn hybrid_metal_session_matches_the_cpu_oracle_and_resets_per_request() {
        if !metal_or_skip() {
            return;
        }
        let (dir, artifact, plan) = hybrid_fixture();
        let insp = bawley_manifest::gguf::inspect(
            &dir.path().join("q35.gguf"),
            &bawley_manifest::gguf::Limits::default(),
        )
        .unwrap();
        let mut engine = BawleyCore::new();
        let note = engine
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal"})),
            )
            .unwrap();
        assert!(
            note.contains("unified engine") && note.contains("graph qwen35"),
            "{note}"
        );
        assert_eq!(
            engine.identity().kernels,
            // The default engine load resolves the metal-f16-act GEMM
            // profile, recorded in the identity (ADR-010).
            vec![format!("{}:f16op", hybrid_kernel_id(&insp))]
        );

        // The device ledger equals the preflight, and every class is
        // reported for the supervisor's plan and reuse checks.
        let stats = engine.stats();
        let state = stats.retained_state_bytes.expect("held session state");
        let weights = stats.retained_weight_bytes.unwrap();
        let scratch = stats.retained_workspace_bytes.unwrap();
        assert_eq!(stats.gpu_allocated_bytes, Some(weights + state + scratch));
        assert_eq!(stats.kv_state_bytes, Some(state));
        assert_eq!(stats.kernel_impl.as_deref(), Some("metal"));
        assert_eq!(stats.kv_precision.as_deref(), Some("f16"));

        // Teacher-forced logits vs the CPU oracle (registered 1e-4 on the
        // fixture, ADR-008 Addendum 10), positions out of order included.
        let tokens: Vec<u32> = vec![1, 9, 4, 17, 5, 23];
        let positions = [0u64, 3, 5, 2];
        let mut got = Vec::new();
        {
            let mut sink = |pos: u64, logits: &[f32]| {
                got.push((pos, logits.to_vec()));
                true
            };
            let scored = engine
                .score(&tokens, &positions, &|| false, &mut sink)
                .unwrap();
            assert_eq!(scored, positions.len() as u64);
        }
        let path = std::path::Path::new(&artifact.path);
        for (pos, logits) in &got {
            let mut oracle = crate::qwen35_forward::Qwen35Model::open(
                path,
                tokens.len(),
                crate::qwen35_kv::KvPrecision::F16,
            )
            .unwrap();
            let mut want = Vec::new();
            oracle
                .forward_tokens(&tokens[..=*pos as usize], &mut want)
                .unwrap();
            let worst = logits
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= 1e-4, "position {pos}: |diff| {worst}");
        }

        // Two identical requests produce identical output: recurrent state
        // never leaks from one request into the next.
        let (first, text_a) = run_generate(&mut engine, vec![1, 2, 3], 6);
        let (second, text_b) = run_generate(&mut engine, vec![1, 2, 3], 6);
        assert_eq!(first.generated, second.generated);
        assert_eq!(text_a, text_b);
        assert_eq!(engine.stats().session_kv_bytes, Some(state));
    }

    #[test]
    fn metal_forward_matches_scalar_on_fixture() {
        if !bawley_metal::probe().available {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
            );
            eprintln!("skipping: no Metal device");
            return;
        }
        let (_dir, artifact, plan) = fixture();
        let mut cpu = BawleyCore::new();
        cpu.load(
            &plan,
            &artifact,
            Some(&serde_json::json!({"kernels": "scalar"})),
        )
        .unwrap();
        let mut gpu = BawleyCore::new();
        let note = gpu
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal"})),
            )
            .unwrap();
        assert!(
            note.contains("unified engine")
                && note.contains("graph qwen3 ")
                && note.contains("kv f32"),
            "{note}"
        );

        // Teacher-forced logits on a fixed sequence (held positions).
        let tokens: Vec<u32> = vec![1, 9, 4, 17, 5, 23];
        let positions = [0u64, 2, 4];
        let collect = |engine: &mut BawleyCore| -> Vec<(u64, Vec<f32>)> {
            let mut out = Vec::new();
            {
                let mut sink = |pos: u64, logits: &[f32]| {
                    out.push((pos, logits.to_vec()));
                    true
                };
                engine
                    .score(&tokens, &positions, &|| false, &mut sink)
                    .unwrap();
            }
            out
        };
        let cpu_logits = collect(&mut cpu);
        let gpu_logits = collect(&mut gpu);
        assert_eq!(cpu_logits.len(), 3);
        assert_eq!(gpu_logits.len(), 3);
        for ((pos, a), (_, b)) in cpu_logits.iter().zip(gpu_logits.iter()) {
            assert_eq!(a.len(), b.len());
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let max_diff = a
                .iter()
                .zip(b.iter())
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            // Registered fixture policy: same f32 arithmetic, different
            // summation order; ~1e-4 relative is expected, 1e-2 is margin.
            assert!(
                max_diff <= 1e-2 * scale,
                "position {pos}: max |diff| {max_diff} over scale {scale}"
            );
            assert_eq!(
                sampling::argmax(a),
                sampling::argmax(b),
                "position {pos}: top-1 must agree"
            );
        }

        // Greedy generation path: same tokens and finish through both.
        let (cpu_outcome, cpu_text) = run_generate_with(
            &mut cpu,
            tokens.clone(),
            6,
            vec![],
            0,
            SamplingPolicy::default(),
        );
        let (gpu_outcome, gpu_text) =
            run_generate_with(&mut gpu, tokens, 6, vec![], 0, SamplingPolicy::default());
        assert_eq!(cpu_outcome.finish_reason, gpu_outcome.finish_reason);
        assert_eq!(
            cpu_text, gpu_text,
            "greedy visible text must match the scalar reference"
        );

        // Honest stats: the GPU path reports itself and its live bytes.
        let st = gpu.stats();
        assert_eq!(st.kernel_impl.as_deref(), Some("metal"));
        assert!(st.gpu_allocated_bytes.unwrap_or(0) > 0);
        assert!(
            st.storage.is_none(),
            "GPU resident path has no CPU storage mode"
        );
        assert!(st.retained_weight_bytes.unwrap_or(0) > 0);
    }

    /// ADR-011 step 2: dense Qwen3 on the engine with declared f16 KV
    /// matches the CPU oracle with the same declared precision (packed f16
    /// holds exactly the values the CPU stores as f16-rounded f32).
    #[test]
    fn metal_engine_f16_kv_matches_the_cpu_oracle_on_fixture() {
        if !metal_or_skip() {
            return;
        }
        let (_dir, artifact, plan) = fixture();
        let mut cpu = BawleyCore::new();
        cpu.load(
            &plan,
            &artifact,
            Some(&serde_json::json!({"kernels": "scalar", "kv_precision": "f16"})),
        )
        .unwrap();
        let mut gpu = BawleyCore::new();
        let note = gpu
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal", "kv_precision": "f16"})),
            )
            .unwrap();
        assert!(note.contains("kv f16 packed"), "{note}");
        assert_eq!(gpu.stats().kv_precision.as_deref(), Some("f16"));
        let tokens: Vec<u32> = vec![1, 9, 4, 17, 5, 23];
        let positions = [1u64, 3, 5];
        let collect = |engine: &mut BawleyCore| -> Vec<Vec<f32>> {
            let mut out = Vec::new();
            {
                let mut sink = |_: u64, logits: &[f32]| {
                    out.push(logits.to_vec());
                    true
                };
                engine
                    .score(&tokens, &positions, &|| false, &mut sink)
                    .unwrap();
            }
            out
        };
        for (a, b) in collect(&mut cpu).iter().zip(collect(&mut gpu).iter()) {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let max_diff = a
                .iter()
                .zip(b.iter())
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(
                max_diff <= 1e-2 * scale,
                "max |diff| {max_diff} over {scale}"
            );
            assert_eq!(sampling::argmax(a), sampling::argmax(b), "top-1");
        }
        let (_, cpu_text) = run_generate_with(
            &mut cpu,
            tokens.clone(),
            6,
            vec![],
            0,
            SamplingPolicy::default(),
        );
        let (_, gpu_text) =
            run_generate_with(&mut gpu, tokens, 6, vec![], 0, SamplingPolicy::default());
        assert_eq!(cpu_text, gpu_text, "greedy text with f16 KV");
    }

    #[test]
    fn metal_engine_refuses_options_it_cannot_honor_for_qwen3() {
        let (_dir, artifact, plan) = fixture();
        for opts in [
            serde_json::json!({"kernels": "metal", "prefill_batch": 4}),
            serde_json::json!({"kernels": "metal", "weight_cache_bytes": 65536}),
        ] {
            let mut engine = BawleyCore::new();
            let err = engine.load(&plan, &artifact, Some(&opts)).unwrap_err();
            assert_eq!(err.code(), ErrorCode::InvalidRequest, "{opts}: {err}");
            assert!(!engine.is_loaded(), "{opts}: nothing is loaded on refusal");
        }
    }

    /// Gate C2 milestone (release-gated, real weights): the Metal resident
    /// path must reproduce the CPU scalar oracle on the pinned Qwen3-0.6B
    /// Q8_0 artifact — teacher-forced logits at held positions and greedy
    /// generation — within a registered f32 reduction-order policy.
    /// Debug builds skip it (the CPU oracle is ~10x slower there); run with
    /// `cargo test --release -p bawley-core real_model_metal` and
    /// BAWLEY_REAL_GGUF pointing at the pinned artifact.
    #[cfg(not(debug_assertions))]
    #[test]
    fn real_model_metal_matches_the_cpu_oracle() {
        let Ok(gguf) = std::env::var("BAWLEY_REAL_GGUF") else {
            eprintln!("skipping: BAWLEY_REAL_GGUF not set (real-weight label)");
            return;
        };
        if !bawley_metal::probe().available {
            assert!(
                std::env::var("BAWLEY_REQUIRE_METAL").is_err(),
                "BAWLEY_REQUIRE_METAL is set but no Metal device is available"
            );
            eprintln!("skipping: no Metal device");
            return;
        }
        let path = std::path::PathBuf::from(&gguf);
        let insp = bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
            .unwrap();
        let registry = AdapterRegistry::builtin().unwrap();
        let (cfg, _) = crate::model::resolve(&insp, &registry).unwrap();
        // Fixed in-vocabulary token sequence: the comparison is about
        // arithmetic, not tokenization (which reference-first encoding
        // covers separately in the supervisor).
        let tokens: Vec<u32> = vec![9707, 11, 1879, 0, 374, 264, 1879];
        for t in &tokens {
            assert!((*t as u64) < cfg.vocab, "token {t} in vocabulary");
        }

        let artifact = {
            let meta = insp.metadata_hash().unwrap();
            let index = insp.tensor_index_hash().unwrap();
            bawley_backend::ArtifactRef {
                path: path.display().to_string(),
                file_bytes: insp.file_len,
                metadata_hash: meta.as_str().to_string(),
                tensor_index_hash: index.as_str().to_string(),
                tokenizer_hash: None,
                arch_id: Some("qwen3".into()),
                content_hash: None,
            }
        };
        let payload: u64 = insp.tensors.iter().map(|t| t.byte_size).sum();
        let context = 2048u64;
        let plan = {
            let mut p = bawley_manifest::plan::ExecutionPlan::new_skeleton(
                artifact_artifact_id(),
                bawley_manifest::ids::Id::new("d".repeat(64)).unwrap(),
                "qwen3".into(),
            );
            p.mode = bawley_manifest::plan::ExecutionMode::Resident;
            p.context = bawley_manifest::plan::PlanContext::new(context, 64);
            p.budget.requested_budget = bawley_manifest::units::Bytes::parse("2GiB").unwrap();
            p.budget.add_reservation(
                bawley_manifest::records::ReserveClass::Weights,
                bawley_manifest::units::Bytes(payload),
            );
            p.budget.add_reservation(
                bawley_manifest::records::ReserveClass::KvState,
                bawley_manifest::units::Bytes(KvState::bytes_for(&cfg, context)),
            );
            p.budget.add_reservation(
                bawley_manifest::records::ReserveClass::Workspaces,
                bawley_manifest::units::Bytes(64 * 1024 * 1024),
            );
            p.budget.add_reservation(
                bawley_manifest::records::ReserveClass::IoBuffers,
                bawley_manifest::units::Bytes(16 * 1024 * 1024),
            );
            p.budget.reservation = p.budget.reservation_breakdown.total();
            p.plan_id = p.compute_id().unwrap();
            p
        };

        let mut cpu = BawleyCore::new();
        cpu.load(
            &plan,
            &artifact,
            Some(&serde_json::json!({"kernels": "scalar", "verify_content_hash": false})),
        )
        .unwrap();
        let mut gpu = BawleyCore::new();
        gpu.load(
            &plan,
            &artifact,
            Some(&serde_json::json!({"kernels": "metal", "verify_content_hash": false})),
        )
        .unwrap();

        // Teacher-forced logits at held positions.
        let positions: Vec<u64> = vec![(tokens.len() - 1) as u64];
        let collect = |engine: &mut BawleyCore| -> Vec<(u64, Vec<f32>)> {
            let mut out = Vec::new();
            {
                let mut sink = |pos: u64, logits: &[f32]| {
                    out.push((pos, logits.to_vec()));
                    true
                };
                engine
                    .score(&tokens, &positions, &|| false, &mut sink)
                    .unwrap();
            }
            out
        };
        let cpu_logits = collect(&mut cpu);
        let gpu_logits = collect(&mut gpu);
        for ((pos, a), (_, b)) in cpu_logits.iter().zip(gpu_logits.iter()) {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1.0);
            let max_diff = a
                .iter()
                .zip(b.iter())
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            let top1_a = sampling::argmax(a).unwrap();
            let top1_b = sampling::argmax(b).unwrap();
            println!(
                "position {pos}: max |diff| {max_diff:.4e} over scale {scale:.4e}; top1 {top1_a} vs {top1_b}"
            );
            assert_eq!(top1_a, top1_b, "position {pos}: top-1 must agree");
            assert!(
                max_diff <= 5e-2 * scale,
                "position {pos}: max |diff| {max_diff} over scale {scale}"
            );
        }

        // Greedy generation through both paths.
        let (cpu_outcome, cpu_text) = run_generate_with(
            &mut cpu,
            tokens.clone(),
            6,
            vec![],
            0,
            SamplingPolicy::default(),
        );
        let (gpu_outcome, gpu_text) =
            run_generate_with(&mut gpu, tokens, 6, vec![], 0, SamplingPolicy::default());
        println!("cpu text: {cpu_text:?}");
        println!("gpu text: {gpu_text:?}");
        assert_eq!(cpu_outcome.finish_reason, gpu_outcome.finish_reason);
        assert_eq!(cpu_text, gpu_text, "greedy output must match the oracle");
        let st = gpu.stats();
        println!(
            "gpu stats: kernel_impl {:?}, gpu_allocated_bytes {:?}, retained {:?}",
            st.kernel_impl, st.gpu_allocated_bytes, st.retained_weight_bytes
        );
        assert_eq!(st.kernel_impl.as_deref(), Some("metal"));
    }

    #[cfg(not(debug_assertions))]
    fn artifact_artifact_id() -> bawley_manifest::ids::Id {
        bawley_manifest::ids::Id::new("a".repeat(64)).unwrap()
    }

    #[test]
    fn warm_style_smaller_request_allocates_its_own_session_kv() {
        // Gate B review finding 2, at the byte level: with a large capacity
        // already prepared, a smaller request's KV session is allocated for
        // its own prompt+output need — never for the prepared capacity.
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        // Snapshot the geometry so the closure does not hold the engine.
        let cfg = engine.loaded.as_ref().unwrap().weights.cfg.clone();
        let cfg_bytes = move |cap: u64| KvState::bytes_for(&cfg, cap);

        let prepared = engine.stats().kv_state_bytes.unwrap();
        assert_eq!(prepared, cfg_bytes(256), "prepared capacity is the plan's");

        // Prompt 8 + max 16 = 24 admitted tokens.
        let (_o, _t) = run_generate_with(
            &mut engine,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            16,
            vec![],
            0,
            SamplingPolicy::default(),
        );
        let session = engine.stats().session_kv_bytes.expect("session bytes");
        assert_eq!(
            session,
            cfg_bytes(24),
            "the session allocates the request's own admitted need"
        );
        assert!(
            session < prepared,
            "a reused worker must not allocate the prepared capacity for a smaller request"
        );
    }

    #[test]
    fn stop_markers_never_reach_the_visible_stream() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();

        // Learn the deterministic greedy continuation, then use its own
        // suffix as the stop sequence: the stopped run is the same greedy
        // stream, so the stop must fire and must never be visible.
        let (_o, texts) = run_generate(&mut engine, vec![1, 2, 3], 12);
        let plain: String = texts.concat();
        assert!(
            plain.chars().count() >= 4,
            "fixture text too short: {plain:?}"
        );
        let stop: String = plain
            .chars()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        let (outcome, stopped) = run_generate_with(
            &mut engine,
            vec![1, 2, 3],
            12,
            vec![stop.clone()],
            7,
            SamplingPolicy::default(),
        );
        let visible: String = stopped.concat();
        assert_eq!(outcome.finish_reason, FinishReason::Stop);
        assert!(
            !visible.ends_with(stop.as_str()),
            "stop marker leaked: {visible:?}"
        );
        assert!(
            plain.starts_with(&visible),
            "visible output must be an unmodified prefix"
        );
        assert!(visible.len() < plain.len());
        assert!(outcome.generated >= outcome.committed);
        assert_eq!(outcome.generated, 12.min(outcome.generated)); // bounded by max
    }

    #[test]
    fn sampling_policy_from_the_request_is_honored() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();

        // Greedy stays deterministic regardless of seed.
        let (g1, t1) = run_generate_with(
            &mut engine,
            vec![9, 8, 7],
            8,
            vec![],
            1,
            SamplingPolicy::default(),
        );
        let (_g2, t2) = run_generate_with(
            &mut engine,
            vec![9, 8, 7],
            8,
            vec![],
            2,
            SamplingPolicy::default(),
        );
        assert_eq!(g1.finish_reason, FinishReason::Length);
        assert_eq!(t1, t2, "greedy ignores the seed");

        // Nonzero temperature with a seed is reproducible...
        let warm = SamplingPolicy {
            temperature: 1.2,
            top_p: Some(0.9),
        };
        let (a, ta) = run_generate_with(&mut engine, vec![9, 8, 7], 12, vec![], 11, warm);
        let (_b, tb) = run_generate_with(&mut engine, vec![9, 8, 7], 12, vec![], 11, warm);
        assert_eq!(ta, tb, "seeded sampling is reproducible");
        assert_eq!(a.finish_reason, FinishReason::Length);
        // ...and a different seed diverges.
        let (_c, tc) = run_generate_with(&mut engine, vec![9, 8, 7], 12, vec![], 12, warm);
        assert_ne!(ta, tc, "different seeds must produce different samples");

        // Unsupported values are refused before compute, never ignored.
        let bad = SamplingPolicy {
            temperature: 3.0,
            top_p: None,
        };
        let err = {
            let cancel = Arc::new(AtomicBool::new(false));
            let paused = Arc::new(AtomicBool::new(false));
            let mut on_token = |_i: u64, _t: &str| true;
            let mut on_state = |_s: RunState| {};
            let mut ctl =
                GenControl::new(cancel.clone(), paused.clone(), &mut on_token, &mut on_state);
            let req = GenerateRequest {
                request_id: "bad-sampling".into(),
                prompt_tokens: vec![1, 2],
                max_output_tokens: 4,
                stop: vec![],
                seed: 0,
                sampling: bad,
                ignore_eos: false,
                response_format: None,
                images: Vec::new(),
            };
            engine.generate(&req, &mut ctl).unwrap_err()
        };
        assert_eq!(err.code(), ErrorCode::InvalidRequest);
    }

    #[test]
    fn generation_cancels_at_a_boundary() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let cancel2 = cancel.clone();
        let mut count = 0u64;
        let mut on_token = |_i: u64, _t: &str| {
            count += 1;
            if count >= 3 {
                cancel2.store(true, Ordering::Relaxed);
            }
            true
        };
        let mut on_state = |_s: RunState| {};
        let mut ctl = GenControl::new(cancel.clone(), paused.clone(), &mut on_token, &mut on_state);
        let req = GenerateRequest {
            request_id: "t3".into(),
            prompt_tokens: vec![4, 5],
            max_output_tokens: 200,
            stop: vec![],
            seed: 0,
            sampling: bawley_backend::SamplingPolicy::default(),
            ignore_eos: false,
            response_format: None,
            images: Vec::new(),
        };
        let outcome = engine.generate(&req, &mut ctl).unwrap();
        assert_eq!(outcome.finish_reason, FinishReason::Cancelled);
        assert!(outcome.committed >= 3);
        assert!(outcome.committed < 200);
    }

    #[test]
    fn scoring_returns_vocab_logits_per_position() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        let tokens = [2u32, 4, 6, 8];
        let mut seen = Vec::new();
        let scored = engine
            .score(&tokens, &[1, 3], &|| false, &mut |pos, logits| {
                seen.push((pos, logits.len(), logits[0]));
                true
            })
            .unwrap();
        assert_eq!(scored, 2);
        assert_eq!(seen.len(), 2);
        assert!(seen.iter().all(|(_, len, _)| *len == 512));
        // Logits at the same position are deterministic across runs.
        let mut a = Vec::new();
        engine
            .score(&tokens, &[3], &|| false, &mut |_, l| {
                a.extend_from_slice(l);
                true
            })
            .unwrap();
        let mut b = Vec::new();
        engine
            .score(&tokens, &[3], &|| false, &mut |_, l| {
                b.extend_from_slice(l);
                true
            })
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn streaming_config_changes_evidence_not_numbers() {
        let (_dir, artifact, plan) = fixture();
        let tokens = [3u32, 1, 4, 1, 5];
        let mut resident = BawleyCore::new();
        resident
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"weight_cache_bytes": 33554432, "block_bytes": 1048576})),
            )
            .unwrap();
        let mut streamed = BawleyCore::new();
        streamed
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"weight_cache_bytes": 65536, "block_bytes": 65536})),
            )
            .unwrap();
        let mut ra = Vec::new();
        resident
            .score(&tokens, &[4], &|| false, &mut |_, l| {
                ra.extend_from_slice(l);
                true
            })
            .unwrap();
        let mut sb = Vec::new();
        streamed
            .score(&tokens, &[4], &|| false, &mut |_, l| {
                sb.extend_from_slice(l);
                true
            })
            .unwrap();
        assert_eq!(ra, sb, "streaming must not change the numbers");
        let stats = streamed.stats();
        assert!(stats.evictions > 0, "forced streaming exercised: {stats:?}");
        assert_eq!(stats.in_flight_leases, 0, "leases drain after scoring");
    }

    #[test]
    fn governor_trim_epoch_evicts_caches_during_generation() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"weight_cache_bytes": 65536, "block_bytes": 65536})),
            )
            .unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let trim = engine.trim_epoch();
        // Bump the epoch from "the governor" mid-run via the token callback.
        let trim2 = trim.clone();
        let mut bumped = false;
        let mut on_token = |_i: u64, _t: &str| {
            if !bumped {
                bumped = true;
                trim2.fetch_add(1, Ordering::Relaxed);
            }
            true
        };
        let mut on_state = |_s: RunState| {};
        let mut ctl = GenControl::new(cancel, paused, &mut on_token, &mut on_state);
        ctl.trim_epoch = trim.clone();
        let req = GenerateRequest {
            request_id: "trim".into(),
            prompt_tokens: vec![1, 2],
            max_output_tokens: 8,
            stop: vec![],
            seed: 0,
            sampling: bawley_backend::SamplingPolicy::default(),
            ignore_eos: false,
            response_format: None,
            images: Vec::new(),
        };
        let before = engine.stats().evictions;
        let outcome = engine.generate(&req, &mut ctl).unwrap();
        assert_eq!(outcome.committed, 8);
        let after = engine.stats().evictions;
        assert!(
            after > before,
            "trim request must evict expendable caches at a safe point (before {before}, after {after})"
        );
        assert_eq!(
            engine.stats().in_flight_leases,
            0,
            "trim never touches in-flight buffers"
        );
    }

    #[test]
    fn shutdown_releases_everything() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        let _ = run_generate(&mut engine, vec![1], 2);
        engine.shutdown();
        assert!(!engine.is_loaded());
        assert_eq!(engine.stats(), BackendStats::default());
    }

    #[test]
    fn structured_json_schema_constraint_produces_valid_conforming_json() {
        let (_dir, artifact, plan) = fixture();
        let mut engine = BawleyCore::new();
        engine.load(&plan, &artifact, None).unwrap();
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "ok": { "type": "boolean" },
                "n": { "type": "integer", "enum": [1, 2] }
            },
            "required": ["ok", "n"],
            "additionalProperties": false
        });
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let mut out = String::new();
        let mut on_token = |_i: u64, t: &str| {
            out.push_str(t);
            true
        };
        let mut on_state = |_s: RunState| {};
        let mut ctl = GenControl::new(cancel, paused, &mut on_token, &mut on_state);
        let req = GenerateRequest {
            request_id: "json-schema-1".into(),
            prompt_tokens: vec![1, 2],
            max_output_tokens: 96,
            stop: vec![],
            seed: 42,
            sampling: bawley_backend::SamplingPolicy::default(),
            ignore_eos: false,
            response_format: Some(bawley_backend::ResponseFormat::JsonSchema {
                name: "status".into(),
                schema,
                strict: true,
            }),
            images: Vec::new(),
        };
        let outcome = engine.generate(&req, &mut ctl).unwrap();
        assert_eq!(
            outcome.finish_reason,
            FinishReason::Stop,
            "root JSON close finishes cleanly; output={out:?}"
        );
        let parsed: serde_json::Value =
            serde_json::from_str(&out).unwrap_or_else(|e| panic!("invalid JSON {out:?}: {e}"));
        let obj = parsed.as_object().expect("JSON object");
        assert_eq!(obj.len(), 2, "additionalProperties=false: {out}");
        assert!(obj["ok"].is_boolean(), "{out}");
        assert!(
            matches!(obj["n"].as_i64(), Some(1 | 2)),
            "enum enforced: {out}"
        );
    }

    #[test]
    fn streamed_moe_executor_loads_and_matches_resident_for_qwen3moe_and_qwen35moe() {
        if !bawley_metal::probe().available {
            return;
        }
        use bawley_manifest::records::{ReservationBreakdown, ReserveClass};
        use bawley_manifest::units::MIB;

        for (arch, cfg) in [
            ("qwen3moe", SyntheticConfig::tiny_qwen3moe()),
            ("qwen35moe", SyntheticConfig::tiny_qwen35moe()),
            ("qwen4exp", SyntheticConfig::tiny_qwen4exp()),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(format!("{arch}.gguf"));
            write_synthetic(&path, &cfg).unwrap();
            let insp =
                bawley_manifest::gguf::inspect(&path, &bawley_manifest::gguf::Limits::default())
                    .unwrap();
            let artifact = ArtifactRef {
                path: path.display().to_string(),
                file_bytes: insp.file_len,
                metadata_hash: insp.metadata_hash().unwrap().as_str().to_string(),
                tensor_index_hash: insp.tensor_index_hash().unwrap().as_str().to_string(),
                tokenizer_hash: insp
                    .tokenizer_hash()
                    .unwrap()
                    .map(|h| h.as_str().to_string()),
                arch_id: Some(arch.into()),
                content_hash: None,
            };
            let stats = insp.tensor_stats();
            let moe_bytes = stats.by_class.get("moe_expert").copied().unwrap_or(0);
            let non_expert = stats.total_bytes - moe_bytes;
            assert!(
                moe_bytes > 0,
                "{arch} fixture must contain moe_expert bytes"
            );

            let make_plan = |mode: ExecutionMode| {
                let mut plan = Plan::new_skeleton(
                    Id::new("a".repeat(64)).unwrap(),
                    Id::new("b".repeat(64)).unwrap(),
                    arch.into(),
                );
                plan.mode = mode;
                plan.context = PlanContext::new(32, 16);
                let mut bd = ReservationBreakdown::default();
                if mode == ExecutionMode::StreamedMoe {
                    bd.add(ReserveClass::Weights, Bytes(non_expert));
                    // Reserve half of expert bytes so LRU cache holds a strict subset of experts.
                    bd.add(
                        ReserveClass::ExpertCache,
                        Bytes((moe_bytes / 2).max(65_536)),
                    );
                    bd.add(ReserveClass::IoBuffers, Bytes(8 * MIB));
                    bd.add(ReserveClass::Workspaces, Bytes(32 * MIB));
                } else {
                    bd.add(ReserveClass::Weights, Bytes(stats.total_bytes + 8 * MIB));
                    bd.add(ReserveClass::Workspaces, Bytes(192 * MIB));
                }
                bd.add(ReserveClass::KvState, Bytes(32 * MIB));
                plan.budget.reservation_breakdown = bd;
                plan.budget.reservation = plan.budget.reservation_breakdown.total();
                plan.budget.requested_budget = Bytes(plan.budget.reservation.bytes() + 64 * MIB);
                plan.plan_id = plan.compute_id().unwrap();
                plan
            };

            let load_opts = serde_json::json!({
                "kernels": "metal",
                "kv_precision": "f16",
                "prefix_cache": false
            });
            let mut res_core = BawleyCore::new();
            let res_note = res_core
                .load(
                    &make_plan(ExecutionMode::Resident),
                    &artifact,
                    Some(&load_opts),
                )
                .unwrap();
            assert!(res_note.contains(arch));
            let (res_outcome, res_text) = run_generate(&mut res_core, vec![3, 7, 11, 19], 6);
            assert_eq!(res_outcome.generated, 6);

            let mut sm_core = BawleyCore::new();
            let sm_note = sm_core
                .load(
                    &make_plan(ExecutionMode::StreamedMoe),
                    &artifact,
                    Some(&load_opts),
                )
                .unwrap();
            assert!(
                sm_note.contains("StreamedMoe GPU LRU expert cache"),
                "unexpected note: {sm_note}"
            );
            let (sm_outcome, sm_text) = run_generate(&mut sm_core, vec![3, 7, 11, 19], 6);
            assert_eq!(sm_outcome.generated, 6);
            assert_eq!(
                sm_text, res_text,
                "{arch}: StreamedMoe generated text must match Resident exactly"
            );
            let st = sm_core.stats();
            let prof = st.profile.expect("engine profile stats");
            assert!(prof["expert_cache_slots"].as_u64().unwrap_or(0) >= 1);
            assert!(prof["expert_cache_misses"].as_u64().unwrap_or(0) >= 1);
            assert!(
                st.gpu_allocated_bytes.unwrap() < res_core.stats().gpu_allocated_bytes.unwrap(),
                "{arch}: StreamedMoe GPU allocation must stay strictly below Resident"
            );
        }
    }

    #[test]
    fn metal_sampled_speculative_lookup_is_seeded_deterministic() {
        if !bawley_metal::probe().available {
            return;
        }
        use bawley_manifest::records::{ReservationBreakdown, ReserveClass};
        use bawley_manifest::units::MIB;
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("q3_spec_sampled.gguf");
        write_synthetic(&p, &SyntheticConfig::tiny_qwen3()).unwrap();
        let insp =
            bawley_manifest::gguf::inspect(&p, &bawley_manifest::gguf::Limits::default()).unwrap();
        let artifact = ArtifactRef {
            path: p.display().to_string(),
            file_bytes: insp.file_len,
            metadata_hash: insp.metadata_hash().unwrap().as_str().to_string(),
            tensor_index_hash: insp.tensor_index_hash().unwrap().as_str().to_string(),
            tokenizer_hash: insp
                .tokenizer_hash()
                .unwrap()
                .map(|h| h.as_str().to_string()),
            arch_id: Some("qwen3".into()),
            content_hash: None,
        };
        let mut plan = Plan::new_skeleton(
            Id::new("a".repeat(64)).unwrap(),
            Id::new("b".repeat(64)).unwrap(),
            "qwen3".into(),
        );
        plan.mode = ExecutionMode::Resident;
        plan.context = PlanContext::new(64, 16);
        let mut bd = ReservationBreakdown::default();
        bd.add(ReserveClass::Weights, Bytes(128 * MIB));
        bd.add(ReserveClass::KvState, Bytes(32 * MIB));
        bd.add(ReserveClass::Workspaces, Bytes(192 * MIB));
        plan.budget.reservation_breakdown = bd;
        plan.budget.reservation = plan.budget.reservation_breakdown.total();
        plan.budget.requested_budget = Bytes(plan.budget.reservation.bytes() + 64 * MIB);
        plan.plan_id = plan.compute_id().unwrap();

        let load_opts = serde_json::json!({
            "kernels": "metal",
            "kv_precision": "f16",
            "speculative_lookup": true
        });
        let run_once = || -> Vec<String> {
            let mut core = BawleyCore::new();
            let note = core.load(&plan, &artifact, Some(&load_opts)).unwrap();
            assert!(
                note.contains("exact Leviathan/Chen rejection sampling"),
                "unexpected note: {note}"
            );
            // Repetitive prompt ensures n-gram lookup triggers during sampled decode.
            let (outcome, texts) = run_generate_with(
                &mut core,
                vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3],
                10,
                vec![],
                9001,
                SamplingPolicy {
                    temperature: 0.8,
                    top_p: Some(0.9),
                },
            );
            assert!(outcome.generated >= 1);
            texts
        };

        let a = run_once();
        let b = run_once();
        assert_eq!(
            a, b,
            "sampled speculative lookup must be deterministic for a fixed seed"
        );
    }

    #[test]
    fn metal_external_draft_model_is_greedy_exact_and_sampled_deterministic() {
        if !bawley_metal::probe().available {
            return;
        }
        use bawley_manifest::records::{ReservationBreakdown, ReserveClass};
        use bawley_manifest::units::MIB;
        let dir = tempfile::tempdir().unwrap();
        let target_path = dir.path().join("q3_target.gguf");
        let draft_path = dir.path().join("q3_draft.gguf");
        let bad_vocab_path = dir.path().join("q3_bad_vocab.gguf");

        let mut target_cfg = SyntheticConfig::tiny_qwen3();
        target_cfg.layers = 3;
        write_synthetic(&target_path, &target_cfg).unwrap();

        let mut draft_cfg = SyntheticConfig::tiny_qwen3();
        draft_cfg.layers = 1;
        write_synthetic(&draft_path, &draft_cfg).unwrap();

        let mut bad_cfg = SyntheticConfig::tiny_qwen3();
        bad_cfg.vocab = target_cfg.vocab + 16;
        write_synthetic(&bad_vocab_path, &bad_cfg).unwrap();

        let insp =
            bawley_manifest::gguf::inspect(&target_path, &bawley_manifest::gguf::Limits::default())
                .unwrap();
        let artifact = ArtifactRef {
            path: target_path.display().to_string(),
            file_bytes: insp.file_len,
            metadata_hash: insp.metadata_hash().unwrap().as_str().to_string(),
            tensor_index_hash: insp.tensor_index_hash().unwrap().as_str().to_string(),
            tokenizer_hash: insp
                .tokenizer_hash()
                .unwrap()
                .map(|h| h.as_str().to_string()),
            arch_id: Some("qwen3".into()),
            content_hash: None,
        };
        let mut plan = Plan::new_skeleton(
            Id::new("a".repeat(64)).unwrap(),
            Id::new("b".repeat(64)).unwrap(),
            "qwen3".into(),
        );
        plan.mode = ExecutionMode::Resident;
        plan.context = PlanContext::new(64, 16);
        let mut bd = ReservationBreakdown::default();
        bd.add(ReserveClass::Weights, Bytes(128 * MIB));
        bd.add(ReserveClass::KvState, Bytes(32 * MIB));
        bd.add(ReserveClass::Workspaces, Bytes(192 * MIB));
        plan.budget.reservation_breakdown = bd;
        plan.budget.reservation = plan.budget.reservation_breakdown.total();
        plan.budget.requested_budget = Bytes(plan.budget.reservation.bytes() + 256 * MIB);
        plan.plan_id = plan.compute_id().unwrap();

        // 1. Mismatched vocabulary draft model must fail closed with InvalidRequest.
        let mut bad_core = BawleyCore::new();
        let err = bad_core
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({
                    "kernels": "metal",
                    "kv_precision": "f16",
                    "draft_model": bad_vocab_path.display().to_string()
                })),
            )
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);

        // 2. Plain greedy vs. external draft model greedy must be 100% token-identical.
        let prompt = vec![1, 2, 3, 4, 5, 6];
        let mut plain_core = BawleyCore::new();
        plain_core
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal", "kv_precision": "f16"})),
            )
            .unwrap();
        let (_, plain_text) = run_generate(&mut plain_core, prompt.clone(), 12);

        let draft_opts = serde_json::json!({
            "kernels": "metal",
            "kv_precision": "f16",
            "draft_model": draft_path.display().to_string()
        });
        let mut draft_core = BawleyCore::new();
        let note = draft_core
            .load(&plan, &artifact, Some(&draft_opts))
            .unwrap();
        assert!(
            note.contains("external draft-model speculative decoding"),
            "{note}"
        );
        let (_, draft_greedy_text) = run_generate(&mut draft_core, prompt.clone(), 12);
        assert_eq!(
            draft_greedy_text, plain_text,
            "external draft model greedy output must be 100% token-identical to plain target"
        );

        // 3. Sampled rejection sampling (temperature > 0) must be deterministic for a fixed seed.
        let run_sampled = || -> Vec<String> {
            let mut c = BawleyCore::new();
            c.load(&plan, &artifact, Some(&draft_opts)).unwrap();
            let (_, texts) = run_generate_with(
                &mut c,
                prompt.clone(),
                10,
                vec![],
                7777,
                SamplingPolicy {
                    temperature: 0.8,
                    top_p: Some(0.9),
                },
            );
            texts
        };
        assert_eq!(run_sampled(), run_sampled());
    }

    #[test]
    fn metal_multimodal_mmproj_prefills_image_embeddings_and_refuses_without_mmproj() {
        if !bawley_metal::probe().available {
            return;
        }
        use bawley_manifest::records::{ReservationBreakdown, ReserveClass};
        use bawley_manifest::units::MIB;
        let dir = tempfile::tempdir().unwrap();
        let model_path = dir.path().join("q3_mm.gguf");
        let mmproj_path = dir.path().join("mmproj.gguf");

        let cfg = SyntheticConfig::tiny_qwen3();
        write_synthetic(&model_path, &cfg).unwrap();
        crate::vision::tests::write_synthetic_mmproj(&mmproj_path, cfg.hidden as usize);

        let insp =
            bawley_manifest::gguf::inspect(&model_path, &bawley_manifest::gguf::Limits::default())
                .unwrap();
        let artifact = ArtifactRef {
            path: model_path.display().to_string(),
            file_bytes: insp.file_len,
            metadata_hash: insp.metadata_hash().unwrap().as_str().to_string(),
            tensor_index_hash: insp.tensor_index_hash().unwrap().as_str().to_string(),
            tokenizer_hash: insp
                .tokenizer_hash()
                .unwrap()
                .map(|h| h.as_str().to_string()),
            arch_id: Some("qwen3".into()),
            content_hash: None,
        };
        let mut plan = Plan::new_skeleton(
            Id::new("a".repeat(64)).unwrap(),
            Id::new("b".repeat(64)).unwrap(),
            "qwen3".into(),
        );
        plan.mode = ExecutionMode::Resident;
        plan.context = PlanContext::new(64, 16);
        let mut bd = ReservationBreakdown::default();
        bd.add(ReserveClass::Weights, Bytes(128 * MIB));
        bd.add(ReserveClass::KvState, Bytes(32 * MIB));
        bd.add(ReserveClass::Workspaces, Bytes(192 * MIB));
        plan.budget.reservation_breakdown = bd;
        plan.budget.reservation = plan.budget.reservation_breakdown.total();
        plan.budget.requested_budget = Bytes(plan.budget.reservation.bytes() + 64 * MIB);
        plan.plan_id = plan.compute_id().unwrap();

        let mut ppm = b"P6\n4 4\n255\n".to_vec();
        ppm.extend((0..4 * 4 * 3).map(|i| (i * 7) as u8));

        // 1. Without --mmproj, attaching an image fails closed with InvalidRequest.
        let mut no_mm = BawleyCore::new();
        no_mm
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({"kernels": "metal", "kv_precision": "f16"})),
            )
            .unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let mut on_tok = |_i: u64, _t: &str| true;
        let mut on_state = |_s: RunState| {};
        let mut ctl = GenControl::new(cancel.clone(), paused.clone(), &mut on_tok, &mut on_state);
        let req = GenerateRequest {
            request_id: "mm-1".into(),
            prompt_tokens: vec![1, 2, 3],
            max_output_tokens: 4,
            stop: vec![],
            seed: 1,
            sampling: SamplingPolicy::default(),
            ignore_eos: false,
            response_format: None,
            images: vec![ppm.clone()],
        };
        let err = no_mm.generate(&req, &mut ctl).unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidRequest);

        // 2. With --mmproj, image embeddings prefill onto Metal and generate cleanly.
        let mut with_mm = BawleyCore::new();
        let note = with_mm
            .load(
                &plan,
                &artifact,
                Some(&serde_json::json!({
                    "kernels": "metal",
                    "kv_precision": "f16",
                    "mmproj": mmproj_path.display().to_string()
                })),
            )
            .unwrap();
        assert!(note.contains("multimodal vision projector"), "{note}");
        let mut ctl2 = GenControl::new(cancel, paused, &mut on_tok, &mut on_state);
        let outcome = with_mm.generate(&req, &mut ctl2).unwrap();
        assert!(outcome.generated >= 1);
    }
}
