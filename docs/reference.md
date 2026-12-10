# Bawley Technical Reference

Complete CLI, HTTP API, architecture, quantization, and runtime reference for Bawley.

- Product contract: [ADR-001](adr/ADR-001-product-contract.md)
- Memory tiers & resident-first execution: [ADR-006](adr/ADR-006-positioning-and-memory-tiers.md)
- Unified Metal engine: [ADR-011](adr/ADR-011-unified-layer-engine.md)
- Capability status & verification evidence: [certification-matrix.md](certification-matrix.md)
- Claims policy: [claims.md](claims.md)

---

## CLI Reference

All commands accept `--json` for machine-readable stdout (diagnostics go to stderr) and `--data-dir <path>` / `BAWLEY_DATA_DIR` (defaults to `~/Library/Application Support/Bawley`).

| Command | Alias | Purpose |
| --- | --- | --- |
| `bawley doctor` | — | Report chip, unified memory, OS, Metal status, and optional storage probe (`--probe-storage`). |
| `bawley pull [ref]` | — | Resumable, SHA-256-verified GGUF download from built-in catalog (`--list`), Hugging Face (`org/repo[:file]`), or HTTPS URL. |
| `bawley import <path>` | — | Validate and atomically import a local `.gguf` or `.safetensors` file into the managed store. |
| `bawley list` | `ls` | List installed models, aliases, architectures, quantizations, sizes, and advertised contexts. |
| `bawley info <model>` | `show` | Show manifest metadata, geometry, aliases, tensor breakdown, and recognized chat template / tool support. |
| `bawley alias <src> <dst>` | `cp` | Bind a new alias to an existing installed artifact (zero disk copy). |
| `bawley rm <model>` | — | Remove an installed artifact and its aliases from the local store. |
| `bawley inspect <path>` | — | Inspect raw GGUF/Safetensors headers and tensor layouts without loading weights. |
| `bawley pack <model>` | — | Pack an imported artifact into Bawley's bounded, layout-preserving format. |
| `bawley plan <model>` | — | Compute a versioned `ExecutionPlan` (`R + U + H ≤ B`) or typed infeasibility explanation. |
| `bawley run <model>` | — | Execute raw completion (`--prompt` or stdin, `--kv-precision`, `--speculative`, `--speculative-lookup`). |
| `bawley chat <model>` | — | Interactive multi-turn chat REPL (`--message` for one-shot, `--system`, `--temperature`, `--top-p`). |
| `bawley embed <model>` | — | Compute L2-normalized (or `--raw`) embedding vectors from real model weights (`--input` or stdin). |
| `bawley serve` | — | Run the local HTTP server (`--port`, `--no-auth`, `--decode-slots`, `--keep-alive`, `--max-loaded-models`, `--memory-budget`). |
| `bawley ps` | — | List resident models, memory charge, idle time, and expiry on a running local server. |
| `bawley unload [model]` | `stop` | Unload one model or all idle models from a running local server via `POST /control/unload`. |
| `bawley verify <model>` | — | Verify resident vs. streamed execution, or `--reference` teacher-forced logits against pinned `llama.cpp`. |
| `bawley bench <model>` | — | Run the `standard-v1` benchmark and write a labeled JSON record under `bench/`. |
| `bawley stats <model>` | — | Report memory accounting (owned vs. mapped vs. resident) and per-phase execution timings. |
| `bawley cache list\|prune` | — | Inspect or prune managed store artifacts and temporary staging files. |

---

## HTTP API Reference

By default, `bawley serve` binds loopback (`127.0.0.1:8378`), creates `<data-dir>/control/api-token` (`0600`), and requires `Authorization: Bearer <token>` or `x-api-key: <token>`. Passing `--no-auth` disables token checks on loopback only while keeping `Host` and `Origin` validation active.

| Compatibility | Method & Route | Notes |
| --- | --- | --- |
| OpenAI | `GET /v1/models` | Lists installed artifacts with Bawley metadata. |
| OpenAI | `POST /v1/chat/completions` | JSON + SSE streaming, `tools` / `tool_choice`, `response_format` (`json_object` and logit-masked `json_schema`), `keep_alive` / `ttl`. |
| OpenAI | `POST /v1/completions` | Raw text completions (JSON + SSE). |
| OpenAI | `POST /v1/embeddings` | Single string or batch array, `encoding_format` (`float` or IEEE-754 `base64`), strict `dimensions` check (refuses silent truncation). |
| Anthropic | `POST /v1/messages` | JSON + SSE (`message_start`, `content_block_delta`, `tool_use`, `tool_result`, `message_stop`), `x-api-key` auth. |
| Ollama | `GET /` | Plain-text liveness probe (`"Bawley is running"`). |
| Ollama | `GET /api/version` | Returns Bawley version JSON. |
| Ollama | `GET /api/tags` | Installed model list in Ollama tag format. |
| Ollama | `GET /api/ps` | Currently resident workers and memory usage. |
| Ollama | `POST /api/show` | Artifact metadata and adapter state. |
| Ollama | `POST /api/generate` | Raw generation (NDJSON stream or JSON, `format` JSON/JSON-Schema). |
| Ollama | `POST /api/chat` | Chat completions (NDJSON stream or JSON, `tools`, `format`). |
| Ollama | `POST /api/embed` | Batch embeddings (`input: string \| string[]`, `keep_alive`, strict `truncate: false`). |
| Ollama | `POST /api/embeddings` | Legacy single-prompt embedding endpoint. |
| Control | `GET /healthz`, `GET /control/status` | Health probe and live governor/worker state. |
| Control | `POST /control/load`, `POST /control/unload`, `POST /control/cancel` | Explicit model preload, targeted/idle unload, and active-request cancellation. |
| Control | `GET /control/bench/latest` | Most recent recorded benchmark JSON. |

---

## Model Families, Formats & Runtime Subsystems

### Model Families

| Architecture (`arch_id`) | Examples | Execution | Native Tokenizer | Verification |
| --- | --- | --- | --- | --- |
| `qwen3` | Qwen3 0.6B, 1.7B | Resident + `StreamedDense` | Byte-level BPE (`qwen2`) | `verify --reference` PASS (`0.6B`, `1.7B`) |
| `qwen35` | Qwen3.5 0.8B/2B/4B/9B/27B, Qwen3.6 27B (hybrid GDN + Attention) | Resident + `StreamedDense` | Byte-level BPE (`qwen35`) | `verify --reference` PASS (`0.8B`, `2B`) |
| `qwen35moe` | Qwen3.5 / Qwen3.6 MoE (35B-A3B, 122B-A10B, 397B-A17B) | Resident + `StreamedMoe` | Byte-level BPE (`qwen35`) | Synthetic fixture + Metal `Resident`/`StreamedMoe` (`< 1e-5`, `F16`/`Q8_0` KV); real 35B+ pin pending |
| `qwen4exp` | Qwen3.8 / Qwen4 (Hyper-Connections, grouped GDN sigmoid gate, QSA sparse attention, off-GPU `F8_E4M3` PLE, MoE) | Resident + `StreamedMoe` | Byte-level BPE (`qwen35`) | Independent CPU scalar oracle vs Metal (`8.345e-7` max \|Δ\| over 10 tokens) + `StreamedMoe` (`< 1e-5`); real 35B+ pin pending |
| `gemma3` | Gemma 3 1B text (sliding-window + global) | Resident + `StreamedDense` | SentencePiece BPE (`llama`) | Metal gate PASS (`1B` Q8_0, Q4_0) |
| `llama` | Llama 3.2 1B/3B, Mistral, DeepSeek-Llama | Resident + `StreamedDense` | Byte-level BPE (`llama-bpe`/`llama3`) | `verify --reference` PASS (`Llama-3.2-1B-Instruct-Q4_K_M`, top-1 100%, max \|Δ\| 0.622 ≤ 1.5); ABBA decode **1.07×** paired (`88.5` vs `88.0` tok/s), TTFT `1.10×` |
| `qwen2` | Qwen2 / Qwen2.5 / Qwen2.5-Coder / DeepSeek-R1-Distill-Qwen | Resident + `StreamedDense` | Byte-level BPE (`qwen2`) | Synthetic fixture + CPU scalar oracle (incl. QKV biases) verified (`< 1e-4`) |
| `qwen3moe` | Qwen3-MoE (sparse top-K + optional shared expert) | Resident + `StreamedMoe` + `StreamedDense` | Byte-level BPE (`qwen2`) | Synthetic fixture + CPU scalar MoE oracle (`< 1e-4`) + `StreamedMoe` (`< 1e-5`); real 30B+ pin pending |

Built-in verified chat templates: `qwen3-chatml` (tools), `qwen35-chatml` (tools), `llama32-instruct` (tools), and `gemma3-turns`. Unrecognized chat templates are refused explicitly.

### Quantization Formats

- **Metal**: `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Host-streamed off-GPU tables**: `F8_E4M3` (plus all supported dequant types, e.g. `qwen4exp` `per_layer_token_embd.weight` with optional F32 scale — zero GPU VRAM).
- **CPU (scalar oracle + aarch64 NEON)**: `F32`, `F16`, `BF16`, `F8_E4M3`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Container**: single-file and multi-shard split GGUF (`-00001-of-0000N.gguf`).
- **Refused (typed error)**: `Q2_K`, `Q3_K`, `Q8_K`, and `IQ*`.

### Runtime Features

- **Memory admission (`R + U + H ≤ B`)**: Default process budget is a quarter of unified memory (2 GiB floor, 24 GiB cap), overridable via `--memory-budget`.
- **KV cache precision (`--kv-precision`)**: `f16` (default), `f32`, or `q8_0` on Metal (46.9% KV memory savings vs. `f16`; adaptive chunking keeps attention score scratch ≤ 64 MiB at 16K–64K context).
- **Prefix caching**: Live multi-turn continuation (all 5 families), partial-prefix LCP reuse (dense/windowed families), bounded host-RAM multi-conversation LRU snapshot cache (128 MiB / 8 slots, governor-evictable under memory pressure), and chunk-boundary GDN restore (`qwen35`).
- **Concurrent decode batching (`--decode-slots 1..=8`)**: Priced into admission upfront, 4×4 register-tiled small-batch `mul_mv`, per-member cancel, and mid-batch crash recovery.
- **Greedy speculative decoding**: Universal n-gram prompt lookup (`--speculative-lookup`) and artifact-native MTP head (`--speculative`), both 100% token-identical to plain greedy decoding.
- **GPU partial residency (`StreamedDense`) & MoE expert streaming (`StreamedMoe`)**: `StreamedDense` holds leading layers resident and streams tail layers through a bounded GPU pool behind completion fences; `StreamedMoe` keeps all non-expert weights GPU-resident and streams routed MoE experts on demand through a bounded GPU LRU `ExpertCachePool` behind completion fences (`ledger == plan` exact, zero dropped experts).
- **Embeddings**: Final-norm last-token pooling on Metal (0 extra GPU bytes, preserves host-RAM prefix LRU) and CPU oracle over protocol v11. Synthetic engines refuse with `UNAVAILABLE`.
- **Governor**: Driven by real macOS memory-pressure and thermal signals; supports `--keep-alive` (`5m`, `0`, `forever`), per-request `keep_alive`/`ttl`, and `--max-loaded-models`.

### Workload Measurements (M3 8 GB, Release, Locally-Calibrated)

| Feature | Workload | Measured Result |
| --- | --- | --- |
| Concurrent batching (`--decode-slots 4`) | 4 concurrent `/v1/chat/completions`, `max_tokens=128`, 4/4 exact text | **2.84×** (`Qwen3-0.6B-Q8_0`), **2.69×** (`Gemma 3 1B Q4_0`), **2.56×** (`Qwen3.5-0.8B-Q8_0`), **1.84×** (`Qwen3.5-2B-Q4_K_M`) |
| Multi-turn prefix cache | HTTP `/v1/chat/completions`, ~1,150-token shared context | **20.14×** (`Qwen3-0.6B-Q8_0`: 735 → 36.5 ms), **16.83×** (`Gemma 3 1B Q4_0`: 782 → 46.5 ms), **5.95×** (`Qwen3.5-2B-Q4_K_M`: 1,540 → 259 ms), **5.77×** (`Qwen3.5-0.8B-Q8_0`: 652 → 113 ms) |
| Prompt-lookup greedy speculation | In-process release, 64 tokens, 100% token-identical | **1.09–3.48×** on copy/repeat (`Qwen3-1.7B-Q8_0` 3.48×, `Gemma 3 1B Q8_0` 3.00×, `Q4_0` 2.09×, `Qwen3.5-0.8B` 1.69×, `2B` 1.09×); **0.97–1.52×** on novel prose |
| MTP greedy speculation | `Qwen3.5-0.8B-Q8_0`, 100% token-identical | **~1.30×** decode (98–101 vs. 76–78 tok/s plain; TTFT +4%) |
| Partial GPU residency (`StreamedDense`) | Budget below model size, token-identical to `Resident` | `Qwen3-1.7B-Q8_0` (1.70 GiB) @ `1.5GiB`: `11/28` resident, `1.05 GiB` GPU ledger; `Qwen3.5-2B-Q4_K_M` (1.18 GiB) @ `1.0GiB`: `0/24` resident, `603.9 MiB` GPU ledger |

### Memory Tiers (ADR-006)

| Unified Memory | Strategy | State |
| --- | --- | --- |
| < 8 GB | Strict admission and `StreamedDense` partial residency | Unmeasured |
| 8 GB | Compact weights, resident ≤ 2B, `StreamedDense` above budget | Measured (MacBook Air M3 8 GB) |
| 16–24 GB | Resident mid-size models, partial residency, `q8_0` KV | Implemented; unmeasured |
| 32–48 GB | Larger resident & sparse MoE models, batched prefill, speculation | Implemented; unmeasured |
| 64–128 GB+ | Maximum resident execution, multi-slot concurrent batching | Implemented; unmeasured |

### Not Built Yet

- Speculative rejection sampling at `temperature > 0`
- Dedicated bidirectional encoder adapters (e.g. `bert` / `nomic-bert`)
- Vision / multimodal inputs
- `Q2_K`, `Q3_K`, `Q8_K`, and `IQ*` quantizations
- Apple Developer ID signing and notarization
- Physical qualification on 16 GB–128 GB+ Macs (incl. real 35B-A3B+ Qwen3.5/3.6/3.8/4 MoE checkpoints)

---

## Architecture & Repository Layout

```text
CLI / OpenAI / Anthropic / Ollama client
        │
Supervisor (crates/supervisor): admission, queue, governor, cancellation, HTTP/SSE/NDJSON
        │
Planner (crates/planner): device profile, KV/state math, versioned ExecutionPlan
        │
InferenceBackend (crates/backend, ADR-005)
   ├── bawleycore         unified Metal engine (ADR-011) + CPU scalar/NEON oracle
   ├── llama             runtime-loaded pinned llama.cpp reference (never vendored)
   └── reference-test    synthetic pipeline test engine (explicitly disclosed)
```

| Path | Role |
| --- | --- |
| `crates/manifest` | Schemas, GGUF/Safetensors inspection, adapters, units, typed `ErrorCode`, synthetic fixtures |
| `crates/backend` | Versioned `InferenceBackend` interface, sampling, output stop-buffering, JSON-Schema logit mask |
| `crates/planner` | Device profiler, admission math, KV/state sizing, cost model |
| `crates/store` | Managed store layout, resumable atomic import, aliases, lossless packer, GC |
| `crates/core` | BawleyCore executor: unified Metal engine, CPU oracle, block loader, native BPE/SPM tokenizers |
| `crates/metal` | Typed Rust handles and allocation ledger over the Metal C ABI |
| `crates/llamaref` | Runtime-loaded pinned `llama.cpp` reference wrapper |
| `crates/supervisor` | Worker isolation & protocol (v11), governor, resident pool, HTTP API, `bench`, `verify` |
| `crates/cli` | The `bawley` binary |
| `native/metal` | Metal C ABI (`ch_metal.h`) and MSL compute kernels ([ADR-007](adr/ADR-007-bawleycore-metal-abi.md)) |
| `native/llamaref` | Narrow C shim for runtime-loaded pinned `llama.cpp` |
| `adapters/` | Declarative per-family adapter specs |
| `benchmarks/` | `standard-v1` workload spec and recorded results |
| `packaging/` | Homebrew formula ([bawley.rb](../packaging/bawley.rb)) |

---

## Development Scripts

| Script | Purpose |
| --- | --- |
| `scripts/build.sh` | Workspace build + native ABI stub check |
| `scripts/test.sh` | CI gate: `cargo fmt --check`, `clippy -D warnings`, and all 588 workspace/Metal/isolated-worker tests |
| `scripts/demo.sh` | End-to-end smoke run on a generated fixture |
| `scripts/verify-harnesses.sh <model.gguf> [budget]` | Live Metal verification of all CLI commands and OpenAI/Anthropic/Ollama HTTP routes |
| `scripts/fetch-llama.sh` | Builds pinned `llama.cpp` `b13122` + reference shim into `.deps/` (gitignored) |
| `scripts/bench-baseline.sh <model.gguf>` | Paired ABBA benchmark comparing BawleyCore Metal vs. pinned `llama.cpp` Metal |
| `scripts/package-macos.sh` | Builds standalone Apple Silicon macOS release tarball + SHA-256 (`otool -L` system-only check) |
