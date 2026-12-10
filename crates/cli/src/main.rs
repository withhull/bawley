//! Bawley command line interface.
//!
//! Exit codes: 0 success, 1 typed failure (printed to stderr with a safe next
//! action), 2 usage error (clap), 130 interrupted.
//! Data goes to stdout; diagnostics go to stderr.

mod commands;
mod launch;
mod pull;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::{Parser, Subcommand};

use bawley_manifest::error::BawleyError;

/// Set by the SIGINT handler.
pub static INTERRUPTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_sigint(_sig: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
    if let Some(flag) = commands::serve_shutdown_flag() {
        flag.store(true, Ordering::SeqCst);
    }
}

pub fn install_sigint_handler() {
    // SAFETY: installing a signal handler for SIGINT with a function that
    // only performs atomic stores (async-signal-safe).
    unsafe {
        libc::signal(libc::SIGINT, handle_sigint as *const () as usize);
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "bawley",
    version,
    about = "Run Qwen, Llama, Gemma, Mistral, and other open-weight models locally on Apple Silicon Macs.",
    propagate_version = true
)]
struct Cli {
    /// Machine-readable JSON output on stdout.
    #[arg(long, global = true)]
    json: bool,

    /// Data directory (defaults to ~/Library/Application Support/Bawley).
    #[arg(long, global = true, env = "BAWLEY_DATA_DIR", hide_env_values = true)]
    data_dir: Option<PathBuf>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Report chip, memory, OS, backends, storage, and missing requirements.
    Doctor {
        /// Run the explicit, bounded storage probe (writes a temporary file
        /// under the data directory; never reads personal files).
        #[arg(long)]
        probe_storage: bool,
    },

    /// Inspect a model artifact without loading weights.
    Inspect {
        /// Path to a .gguf or .safetensors file.
        path: PathBuf,
    },

    /// Import a local artifact into the managed store (validated, atomic).
    Import {
        path: PathBuf,
        /// Register an alias for the imported artifact.
        #[arg(long)]
        alias: Option<String>,
        /// License note recorded with the artifact (not a license review).
        #[arg(long)]
        license: Option<String>,
        /// Source revision note recorded with the artifact.
        #[arg(long)]
        revision: Option<String>,
    },

    /// Pull a GGUF artifact from Hugging Face (or URL) with resumable download
    /// and SHA-256 verification before atomic import (ADR-014 item 8).
    Pull {
        /// Catalog tag (e.g. qwen3.5:2b, llama3.2:1b, gemma3:1b),
        /// hf://org/repo[:file.gguf], org/repo[:file.gguf], https://..., or file:///...
        reference: Option<String>,
        /// List built-in verified catalog tags and exit.
        #[arg(long)]
        list: bool,
        /// Register an alias for the pulled artifact (defaults to catalog tag or file stem).
        #[arg(long)]
        alias: Option<String>,
        /// Exact filename (or substring) to select when pulling a Hugging Face repo.
        #[arg(long)]
        file: Option<String>,
        /// Quantization tag selector (e.g. Q4_K_M, Q8_0) for a Hugging Face repo.
        #[arg(long)]
        quant: Option<String>,
        /// Hugging Face git revision (branch, tag, or commit hash).
        #[arg(long, default_value = "main")]
        revision: String,
        /// Optional explicit 64-hex SHA-256 digest to enforce (HF LFS OID is
        /// verified automatically when present).
        #[arg(long)]
        sha256: Option<String>,
        /// Optional Hugging Face access token (defaults to HF_TOKEN env var).
        #[arg(long, env = "HF_TOKEN", hide_env_values = true)]
        token: Option<String>,
        /// Suppress download progress output on stderr.
        #[arg(long)]
        quiet: bool,
    },

    /// List installed models in the local store.
    #[command(visible_alias = "ls")]
    List,

    /// Remove an installed model from the local store (never deletes external source files).
    Rm {
        /// Alias or artifact id.
        model: String,
    },

    /// Show currently loaded models on a running local `bawley serve` daemon.
    Ps {
        /// Loopback port of the running `bawley serve` instance.
        #[arg(long, default_value_t = bawley_supervisor::api::DEFAULT_PORT)]
        port: u16,
    },

    /// Unload a model (or all idle models) from a running local `bawley serve` daemon.
    #[command(visible_alias = "stop")]
    Unload {
        /// Alias or artifact id to unload; omit to unload every idle loaded model.
        model: Option<String>,
        /// Loopback port of the running `bawley serve` instance.
        #[arg(long, default_value_t = bawley_supervisor::api::DEFAULT_PORT)]
        port: u16,
    },

    /// Show detailed metadata, geometry, aliases, and chat template for an installed model (or local file).
    #[command(visible_alias = "show")]
    Info {
        /// Alias, artifact id, or direct path to a local .gguf / .safetensors file.
        model: String,
    },

    /// Create a new alias pointing to an existing installed model (zero disk copy).
    #[command(visible_alias = "cp")]
    Alias {
        /// Source alias or artifact id.
        source: String,
        /// New alias name (e.g. `my-model:fast`).
        target: String,
    },

    /// Compute an embedding vector from real model weights (final-norm last-token hidden state).
    Embed {
        /// Alias, artifact id, or direct path to a local .gguf file.
        model: String,
        /// Input text (reads stdin when omitted).
        #[arg(long)]
        input: Option<String>,
        /// Return the raw unnormalized vector instead of L2-normalizing to unit length.
        #[arg(long)]
        raw: bool,
        /// Requested process budget (binary units, e.g. 2GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        /// Total sequence allowance in tokens.
        #[arg(long, default_value_t = 2048)]
        context: u64,
        /// Backend: bawleycore (default; Metal on Apple Silicon).
        #[arg(long)]
        engine: Option<String>,
        /// Kernel implementation for bawleycore: auto, scalar, neon, metal.
        #[arg(long)]
        kernels: Option<String>,
        /// Declared KV cache precision (f16, f32, or q8_0 on Metal).
        #[arg(long)]
        kv_precision: Option<String>,
    },

    /// Interactive multi-turn terminal chat (prefix-cached across turns).
    Chat {
        /// Alias, artifact id, or direct path to a local .gguf file.
        model: String,
        /// Optional system prompt prepended to the conversation.
        #[arg(long)]
        system: Option<String>,
        /// Optional single user message (non-interactive one-shot chat turn).
        #[arg(long)]
        message: Option<String>,
        /// Sampling temperature (0.0 = deterministic greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Optional nucleus top-p threshold in (0, 1].
        #[arg(long)]
        top_p: Option<f32>,
        /// Requested process budget (binary units, e.g. 2GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        /// Total sequence allowance in tokens, including output.
        #[arg(long, default_value_t = 4096)]
        context: u64,
        /// Maximum output tokens per turn.
        #[arg(long, default_value_t = 512)]
        max_output: u64,
        /// Accept the reference test engine (synthetic output).
        #[arg(long)]
        allow_test_engine: bool,
        /// Backend: bawleycore (default; Metal on Apple Silicon), llama, or reference-test.
        #[arg(long)]
        engine: Option<String>,
        /// Kernel implementation for bawleycore: auto, scalar, neon, metal.
        #[arg(long)]
        kernels: Option<String>,
        /// BawleyCore speculative decoding with the artifact's MTP head (greedy + temperature > 0).
        #[arg(long)]
        speculative: bool,
        /// Universal drafter-free n-gram prompt-lookup speculative decoding (greedy + temperature > 0).
        #[arg(long)]
        speculative_lookup: bool,
        /// Declared KV cache precision (f16, f32, or q8_0 on Metal).
        #[arg(long)]
        kv_precision: Option<String>,
        /// External small draft GGUF model (alias, id, or path) for speculative decoding.
        #[arg(long)]
        draft_model: Option<String>,
        /// Multimodal vision projector GGUF (`mmproj`) for image inputs.
        #[arg(long)]
        mmproj: Option<String>,
    },

    /// Pack an imported artifact into the bounded, layout-preserving format.
    Pack {
        /// Alias or artifact id.
        model: String,
    },

    /// Produce an execution plan or a typed infeasibility explanation.
    Plan {
        /// Alias or artifact id.
        model: String,
        /// Requested process budget (binary units, e.g. 2GiB). Defaults to
        /// a hardware-adaptive quarter of unified memory (2–24GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        /// Total sequence allowance in tokens, including output.
        #[arg(long, default_value_t = 2048)]
        context: u64,
        /// Maximum output tokens (part of --context).
        #[arg(long, default_value_t = 256)]
        max_output: u64,
    },

    /// Run one generation request.
    Run {
        /// Alias, artifact id, or direct path to a local .gguf file.
        model: String,
        /// Prompt text (reads stdin when omitted).
        #[arg(long)]
        prompt: Option<String>,
        /// Requested process budget (binary units, e.g. 2GiB). Defaults to
        /// a hardware-adaptive quarter of unified memory (2–24GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        #[arg(long, default_value_t = 2048)]
        context: u64,
        #[arg(long, default_value_t = 256)]
        max_output: u64,
        /// Accept the reference test engine (synthetic output; executes no
        /// model weights). Without this flag, non-certified profiles are
        /// refused.
        #[arg(long)]
        allow_test_engine: bool,
        /// Backend: bawleycore (default; uses Metal kernels on Apple Silicon),
        /// llama (pinned llama.cpp reference), or reference-test ('isolated',
        /// requires --allow-test-engine). 'in-process' is a debugging placement
        /// for the reference test engine.
        #[arg(long)]
        engine: Option<String>,
        /// Suppress state messages on stderr.
        #[arg(long)]
        quiet: bool,
        /// llama.cpp GPU offload layers (Metal performance baseline ONLY;
        /// never for arithmetic diagnostics). Requires --engine llama.
        #[arg(long)]
        gpu_layers: Option<i32>,
        /// Kernel implementation for bawleycore: auto (default; Metal on Apple
        /// Silicon, NEON on CPU), scalar (force the reference kernels), neon, metal.
        #[arg(long)]
        kernels: Option<String>,
        /// Weight-block storage for bawleycore: auto (default; map when
        /// possible), mapped (require zero-copy views), owned (copied
        /// bounded buffers).
        #[arg(long)]
        storage: Option<String>,
        /// BawleyCore speculative decoding with the artifact's MTP head
        /// (ADR-012 step 3 / ADR-014 item 3): token-identical greedy and exact
        /// rejection sampling at temperature > 0; refused without an MTP block.
        #[arg(long)]
        speculative: bool,
        /// Universal drafter-free n-gram / prompt-lookup speculative decoding
        /// (ADR-014 item 3): works across every supported model family and
        /// memory tier with zero extra weights (token-identical greedy + exact
        /// rejection sampling at temperature > 0; per-Mac calibrated draft cap).
        #[arg(long)]
        speculative_lookup: bool,
        /// Declared KV cache precision (f16, f32, or q8_0 on Metal; ADR-014
        /// item 4). q8_0 cuts KV memory by ~47% for long contexts (16K–64K).
        #[arg(long)]
        kv_precision: Option<String>,
        /// External small draft GGUF model (alias, id, or path) for speculative decoding.
        #[arg(long)]
        draft_model: Option<String>,
        /// Multimodal vision projector GGUF (`mmproj`) for image inputs.
        #[arg(long)]
        mmproj: Option<String>,
        /// Image file path(s) (PNG/JPEG/WebP/BMP/HEIC/PPM) to attach with `--mmproj`.
        #[arg(long)]
        image: Vec<PathBuf>,
    },

    /// Serve the local API on loopback.
    Serve {
        #[arg(long, default_value_t = bawley_supervisor::api::DEFAULT_PORT)]
        port: u16,
        /// Accept the reference test engine for incoming requests.
        #[arg(long)]
        allow_test_engine: bool,
        /// Backend: bawleycore (default; uses Metal kernels on Apple Silicon),
        /// llama, or reference-test ('isolated', requires --allow-test-engine).
        #[arg(long)]
        engine: Option<String>,
        /// Start and exit immediately (used by tests to validate binding).
        #[arg(long, hide = true)]
        probe_only: bool,
        /// How long an idle loaded model stays resident: a duration such as
        /// 30s, 5m or 1h, 0 to unload after every request, or forever.
        #[arg(long, default_value = "5m")]
        keep_alive: String,
        /// Most models resident at once (each load is also admitted against
        /// the memory budget; idle models leave least recently used first).
        #[arg(long, default_value_t = 1)]
        max_loaded_models: usize,
        /// Keep idle models loaded under macOS memory pressure (by default
        /// a sustained warning unloads idle models but the most recent one,
        /// and a critical level unloads every idle model).
        #[arg(long)]
        no_pressure_unload: bool,
        /// llama.cpp GPU offload layers (Metal performance baseline ONLY;
        /// never for arithmetic diagnostics). Requires --engine llama.
        #[arg(long)]
        gpu_layers: Option<i32>,
        /// Kernel implementation for bawleycore: auto (default; Metal on Apple
        /// Silicon, NEON on CPU), scalar (force the reference kernels), neon, metal.
        #[arg(long)]
        kernels: Option<String>,
        /// Weight-block storage for bawleycore: auto (default; map when
        /// possible), mapped (require zero-copy views), owned (copied
        /// bounded buffers).
        #[arg(long)]
        storage: Option<String>,
        /// BawleyCore speculative decoding with the artifact's MTP head
        /// (ADR-012 step 3 / ADR-014 item 3): token-identical greedy and exact
        /// rejection sampling at temperature > 0; refused without an MTP block.
        #[arg(long)]
        speculative: bool,
        /// Universal drafter-free n-gram / prompt-lookup speculative decoding
        /// (ADR-014 item 3): works across every supported model family and
        /// memory tier with zero extra weights (token-identical greedy + exact
        /// rejection sampling at temperature > 0; per-Mac calibrated draft cap).
        #[arg(long)]
        speculative_lookup: bool,
        /// Concurrent decode batch slots (ADR-014 item 1, 1..=8; default 1).
        /// Priced into the plan's KV reservation upfront (`R + U + H <= B`);
        /// enables continuous batching across concurrent `/v1/chat/completions`
        /// requests on the Metal engine.
        #[arg(long, default_value_t = 1)]
        decode_slots: u32,
        /// Default process memory budget for served requests (binary units,
        /// e.g. 4GiB). Defaults to a hardware-adaptive quarter of unified
        /// memory (2–24GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        /// Default context length for served requests.
        #[arg(long, default_value_t = 2048)]
        context: u64,
        /// Declared KV cache precision (f16, f32, or q8_0 on Metal; ADR-014
        /// item 4). q8_0 cuts KV memory by ~47% for long contexts (16K–64K).
        #[arg(long)]
        kv_precision: Option<String>,
        /// Disable bearer/API-key authentication on loopback (127.0.0.1 only)
        /// so local Ollama clients, Open WebUI, or Continue.dev can connect
        /// without configuring an API token. Host/Origin validation stays on.
        #[arg(long)]
        no_auth: bool,
        /// External small draft GGUF model (alias, id, or path) for speculative decoding.
        #[arg(long)]
        draft_model: Option<String>,
        /// Multimodal vision projector GGUF (`mmproj`) for image inputs.
        #[arg(long)]
        mmproj: Option<String>,
    },

    /// Configure and launch a local coding agent (claude, codex, hull, opencode)
    /// against Bawley.
    Launch {
        /// Integration to launch: claude, codex, hull, or opencode. Omit to list tools.
        tool: Option<String>,
        /// Model alias or artifact id (defaults to the first installed model).
        #[arg(long, short = 'm')]
        model: Option<String>,
        /// Configure the tool's settings file without starting it.
        #[arg(long)]
        config: bool,
        /// Loopback port for the local Bawley server.
        #[arg(long, default_value_t = bawley_supervisor::api::DEFAULT_PORT)]
        port: u16,
        /// Context window for the managed server when starting it automatically.
        #[arg(long, default_value_t = crate::launch::DEFAULT_LAUNCH_CONTEXT)]
        context: u64,
        /// KV cache precision (q8_0, f16, or f32) for the managed server.
        #[arg(long, default_value = crate::launch::DEFAULT_LAUNCH_KV_PRECISION)]
        kv_precision: String,
        /// Optional process memory budget for the managed server (e.g. 8GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        /// Extra arguments passed straight through to the launched tool (after `--`).
        #[arg(last = true)]
        args: Vec<String>,
    },

    /// Verify equivalence: identical token IDs through resident and
    /// forced-streaming bawleycore configurations, comparing teacher-forced
    /// logits and generated text (ADR-005).
    Verify {
        /// Alias or artifact id.
        model: String,
        /// Requested process budget (binary units, e.g. 2GiB). Defaults to
        /// a hardware-adaptive quarter of unified memory (2–24GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        #[arg(long, default_value_t = 2048)]
        context: u64,
        /// Number of deterministic token ids scored per side.
        #[arg(long, default_value_t = 6)]
        positions: u64,
        /// Tokens generated per side for text equality.
        #[arg(long, default_value_t = 8)]
        generate: u64,
        /// Compare against the pinned llama.cpp reference backend instead of
        /// the resident/streamed scheduling comparison (requires
        /// BAWLEY_LLAMA_LIB; see scripts/fetch-llama.sh).
        #[arg(long)]
        reference: bool,
        /// Override the registered logit tolerance for --reference
        /// comparisons (default: registered per dominant weight dtype —
        /// 5e-2 for F16/F32, 5e-1 for Q8_0).
        #[arg(long, default_value_t = 0.0)]
        tolerance: f64,
        /// BawleyCore numerical profile for --reference comparisons:
        /// "llama-cpu" (mirrors pinned llama.cpp CPU kernels; default) or
        /// "oracle-f32" (scalar FP32 reference, no activation
        /// quantization). With --kernels metal, "metal-f16-act" (batched
        /// prefill GEMMs stage operands as half, llama.cpp kernel_mul_mm
        /// numerics; the engine's default) or "oracle-f32" apply.
        #[arg(long, default_value = "llama-cpu")]
        bawleycore_profile: String,
        /// KV cache precision for both sides in --reference comparisons:
        /// "f16" (matches llama.cpp's default) or "f32".
        #[arg(long, default_value = "f16")]
        kv_precision: String,
        /// Held-out qualification run: frozen inputs disjoint from the
        /// calibration workload (required before a configuration counts as
        /// qualified, not just calibrated).
        #[arg(long)]
        held_out: bool,
        /// Kernel implementation to exercise: auto (default), scalar, neon.
        #[arg(long)]
        kernels: Option<String>,
        /// Weight-block storage to exercise: auto (default), mapped, owned.
        #[arg(long)]
        storage: Option<String>,
    },

    /// Run the standard benchmark suite and write a machine-readable record.
    Bench {
        /// Alias or artifact id.
        model: String,
        #[arg(long, default_value = "standard-v1")]
        suite: String,
        #[arg(long, default_value_t = 512)]
        input: u32,
        #[arg(long, default_value_t = 256)]
        output: u32,
        #[arg(long, default_value_t = 3)]
        repetitions: u32,
        /// Requested process budget (binary units, e.g. 2GiB). Defaults to
        /// a hardware-adaptive quarter of unified memory (2–24GiB).
        #[arg(long)]
        memory_budget: Option<String>,
        #[arg(long, default_value_t = 2048)]
        context: u64,
        #[arg(long)]
        allow_test_engine: bool,
        /// Backend selection: reference-test (default) or bawleycore.
        #[arg(long, default_value = "isolated")]
        engine: String,
        /// llama.cpp GPU offload layers (Metal performance baseline ONLY;
        /// never for arithmetic diagnostics). Requires --engine llama.
        #[arg(long)]
        gpu_layers: Option<i32>,
        /// Kernel implementation for bawleycore: auto (default; Metal on Apple
        /// Silicon, NEON on CPU), scalar (force the reference kernels), neon, metal.
        #[arg(long)]
        kernels: Option<String>,
        /// Weight-block storage for bawleycore: auto (default; map when
        /// possible), mapped (require zero-copy views), owned (copied
        /// bounded buffers).
        #[arg(long)]
        storage: Option<String>,
        /// KV cache precision, passed identically to the engine under test
        /// (f32 or f16; default: the engine's own default). Comparisons
        /// across engines must declare the same precision.
        #[arg(long)]
        kv_precision: Option<String>,
        /// Decode-throughput workload: the model's end-of-sequence token
        /// does not end generation, so every engine generates the full
        /// --output count (recorded in the workload; output text past EOS
        /// is not meaningful).
        #[arg(long)]
        ignore_eos: bool,
        /// BawleyCore speculative decoding with the artifact's MTP head
        /// (ADR-012 step 3 / ADR-014 item 3): token-identical greedy and exact
        /// rejection sampling at temperature > 0; refused without an MTP block.
        #[arg(long)]
        speculative: bool,
        /// Universal drafter-free n-gram / prompt-lookup speculative decoding
        /// (ADR-014 item 3): works across every supported model family and
        /// memory tier with zero extra weights (token-identical greedy + exact
        /// rejection sampling at temperature > 0; per-Mac calibrated draft cap).
        #[arg(long)]
        speculative_lookup: bool,
        /// External small draft GGUF model (alias, id, or path) for speculative decoding.
        #[arg(long)]
        draft_model: Option<String>,
    },

    /// Show backend statistics and profile counters after a short probe run.
    Stats {
        /// Alias or artifact id.
        model: String,
        /// Backend: bawleycore (default) or llama.
        #[arg(long, default_value = "bawleycore")]
        engine: String,
        /// Probe tokens to process before reporting.
        #[arg(long, default_value_t = 3)]
        tokens: u64,
        /// Kernel implementation to exercise while probing.
        #[arg(long)]
        kernels: Option<String>,
        /// Weight-block storage to exercise while probing.
        #[arg(long)]
        storage: Option<String>,
    },

    /// Cache inventory and garbage collection.
    Cache {
        #[command(subcommand)]
        cmd: CacheCmd,
    },

    /// Internal: serve an inference backend over the framed protocol on a
    /// private socket.
    #[command(name = "__worker-reference", hide = true)]
    WorkerReference {
        #[arg(long)]
        socket: PathBuf,
        /// Backend: reference-test or bawleycore.
        #[arg(long, default_value = "reference-test")]
        engine: String,
    },
}

#[derive(Subcommand, Debug)]
enum CacheCmd {
    /// Show installed artifacts and reclaimable space.
    List,
    /// Remove derived, inactive data (never artifacts or source files).
    Prune {
        #[arg(long)]
        dry_run: bool,
    },
}

fn main() -> ExitCode {
    install_sigint_handler();
    let cli = Cli::parse();
    match commands::dispatch(&cli.cmd, cli.json, cli.data_dir.as_deref()) {
        Ok(code) => code,
        Err(e) => {
            print_error(&e, cli.json);
            ExitCode::from(1)
        }
    }
}

fn print_error(e: &BawleyError, json: bool) {
    if json {
        eprintln!(
            "{}",
            serde_json::to_string_pretty(&e.to_json()).unwrap_or_else(|_| e.to_string())
        );
    } else {
        eprintln!("error[{}]: {}", e.code(), e.message());
        eprintln!("  next: {}", e.action());
    }
}
