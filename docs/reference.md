# Bawley Technical Reference

Complete CLI, HTTP API, architecture, quantization, and runtime reference for Bawley.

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
| `bawley run <model>` | — | Execute raw completion (`--prompt` or stdin, `--kv-precision`, `--speculative`, `--speculative-lookup`, `--draft-model`, `--mmproj`, `--image`). |
| `bawley chat <model>` | — | Interactive multi-turn chat REPL (`--message` for one-shot, `--system`, `--temperature`, `--top-p`, `--draft-model`, `--mmproj`). |
| `bawley embed <model>` | — | Compute L2-normalized (or `--raw`) embedding vectors from decoder LLMs or dedicated bidirectional encoders (`bert`, `nomic-bert`, `bge`). |
| `bawley serve` | — | Run the local HTTP server (`--port`, `--no-auth`, `--decode-slots`, `--keep-alive`, `--max-loaded-models`, `--memory-budget`, `--draft-model`, `--mmproj`). |
| `bawley launch [tool]` | — | Configure and launch `claude`, `codex`, `hull`, or `opencode` against Bawley (auto-starts server with 32K context + `q8_0` KV; `--config` writes config only). |
| `bawley ps` | — | List resident models, memory charge, idle time, and expiry on a running local server. |
| `bawley unload [model]` | `stop` | Unload one model or all idle models from a running local server via `POST /control/unload`. |
| `bawley verify <model>` | — | Verify resident vs. streamed execution, or `--reference` teacher-forced logits against pinned `llama.cpp`. |
| `bawley bench <model>` | — | Run the `standard-v1` benchmark and write a JSON record under `bench/`. |
| `bawley stats <model>` | — | Report memory accounting (owned vs. mapped vs. resident) and per-phase execution timings. |
| `bawley cache list\|prune` | — | Inspect or prune managed store artifacts and temporary staging files. |

---

## HTTP API Reference

By default, `bawley serve` binds loopback (`127.0.0.1:8378`), creates `<data-dir>/control/api-token` (`0600`), and requires `Authorization: Bearer <token>` or `x-api-key: <token>`. Passing `--no-auth` disables token checks on loopback only while keeping `Host` and `Origin` validation active.

| Compatibility | Method & Route | Notes |
| --- | --- | --- |
| OpenAI | `GET /v1/models` | Lists installed artifacts with Bawley metadata. |
| OpenAI | `POST /v1/responses` | OpenAI Responses API (JSON + SSE `response.created`, `response.output_text.delta`, `response.function_call_arguments.*`, `response.completed`) for Codex CLI (`wire_api = "responses"`). |
| OpenAI | `POST /v1/chat/completions` | JSON + SSE streaming, `tools` / `tool_choice`, `response_format` (`json_object` and logit-masked `json_schema`), multimodal `image_url` (`data:image/...;base64,...` with `--mmproj`), `keep_alive` / `ttl`. |
| OpenAI | `POST /v1/completions` | Raw text completions (JSON + SSE). |
| OpenAI | `POST /v1/embeddings` | Single string or batch array, `encoding_format` (`float` or IEEE-754 `base64`), strict `dimensions` check (refuses silent truncation). |
| Anthropic | `POST /v1/messages` | JSON + SSE (`message_start`, `content_block_delta`, `tool_use`, `tool_result`, `message_stop`), base64 `image` blocks (with `--mmproj`), `x-api-key` auth, Claude Code schema compatibility. |
| Anthropic | `POST /v1/messages/count_tokens` | Exact prompt token counting for Claude Code and Anthropic SDKs. |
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

| Architecture (`arch_id`) | Examples | Execution | Native Tokenizer |
| --- | --- | --- | --- |
| `gemma4` | Gemma 4 E2B / E4B (off-GPU PLE + shared KV), 12B / 31B (dense), 26B-A4B (parallel shared GeGLU + 128-expert routed MoE) | Resident + `StreamedDense` + `StreamedMoe` | SentencePiece BPE (`llama`) |
| `gpt-oss` | OpenAI GPT-OSS 20B / 120B (alternating SWA + full GQA, learned attention sinks, SwiGLU-OAI, biased top-K-softmax MoE) | Resident + `StreamedMoe` | Byte-level BPE (`gpt2`) |
| `deepseek4` | DeepSeek-V4 (4-stream Sinkhorn mHC + `hc_head`, single-head unified KV with LoRA Q + unweighted Q RMSNorm + trailing-offset NORM RoPE/De-RoPE + `attn_sinks` + grouped LoRA O, CSA+LID 2×-overlap `ratio=4` & HCA `ratio=128` KV compression, `sqrt(softplus)` clamped-SwiGLU MoE + `tid2eid` hash layers + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `deepseek41` | DeepSeek-V4.1-Flash (lagged single-pass 4-stream Sinkhorn mHC, shared compressed KV `ratio` 0/1/2 + shared sparse indexer with 2-level candidate block selection, off-GPU multi-layer Engram n-gram PLE, `sqrt(softplus)` clamped-SwiGLU MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `deepseek32` | DeepSeek-V3.2 (685B-A37B, absorbed MLA + per-layer DSA Lightning Indexer with NeoX indexer RoPE and LayerNorm K, leading dense + sigmoid MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `deepseek2` | DeepSeek-V3 / R1, GLM-4.7-Flash (30B-A3B), Kimi-K2 (absorbed MLA single compressed KV cache, leading dense + sigmoid/softmax MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `glm5-next` | GLM-5.3-Flash (320B-A18B, 4-stream Sinkhorn mHC, Kimi Delta Attention + NoPE absorbed MLA with K-Pool DSA indexer, clamped-SwiGLU MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `glm-dsa` | GLM-5 / GLM-5.1 / GLM-5.2 (744B-A40B, absorbed MLA + full and shared DSA Lightning Indexer layers with NORM indexer RoPE, leading dense + sigmoid MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `minimax-m2` | MiniMax-M2 / M2.5 / M2.7 (230B-A10B, full-vector Q/K RMSNorm, partial NeoX RoPE, bias-corrected MoE) | Resident + `StreamedMoe` | Byte-level BPE |
| `minimax-m3` | MiniMax-M3 (428B-A23B, per-head QK-norm, partial NeoX RoPE, MiniMax Sparse Attention per-KV-head block-max indexer, SwiGLU-OAI leading dense + routed/shared MoE) | Resident + `StreamedMoe` | Byte-level BPE |
| `inkling2` | Inkling 2 (RoPE-free relative-position bias + per-query dynamic sinks, causal static + dynamic shortconv, L2 Q/K/R clipping, unweighted V RMSNorm, full-layer log-scaled `tau`, AttnRes depth mixing, sigmoid SiTU MoE) | Resident + `StreamedMoe` | Byte-level BPE |
| `inkling2_loop` | Looped Inkling 2 (weight-shared recurrent core passes with per-pass KV/shortconv state, cross-pass AttnRes bank mixing, and low-rank tanh gain/forget control gates) | Resident + `StreamedMoe` | Byte-level BPE |
| `qwen4exp` | Qwen3.8 / Qwen4 (Hyper-Connections, grouped GDN, QSA sparse attention, off-GPU `F8_E4M3` PLE, MoE) | Resident + `StreamedMoe` | Byte-level BPE (`qwen35`) |
| `qwen35` | Qwen3.5 0.8B–27B, Qwen3.6 27B (hybrid GDN + Attention) | Resident + `StreamedDense` | Byte-level BPE (`qwen35`) |
| `qwen35moe` | Qwen3.5 / Qwen3.6 MoE (35B-A3B, 122B-A10B, 397B-A17B) | Resident + `StreamedMoe` | Byte-level BPE (`qwen35`) |
| `qwen3` | Qwen3 0.6B–32B (Instruct & Thinking) | Resident + `StreamedDense` | Byte-level BPE (`qwen2`) |
| `qwen3moe` | Qwen3-MoE, Qwen3-Coder-30B-A3B, Qwen3-30B-A3B-Thinking | Resident + `StreamedMoe` + `StreamedDense` | Byte-level BPE (`qwen2`) |
| `qwen2` | Qwen2 / Qwen2.5 / Qwen2.5-Coder / DeepSeek-R1-Distill-Qwen | Resident + `StreamedDense` | Byte-level BPE (`qwen2`) |
| `qwen2moe` | Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B (softmax MoE + gated shared expert) | Resident + `StreamedMoe` | Byte-level BPE (`qwen2`) |
| `deepseek` | DeepSeek-MoE 16B / 20B (leading dense + softmax MoE + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `glm4` | GLM-4-9B / 32B, GLM-Z1-9B / 32B Thinking (merged SwiGLU, sandwich norms, partial interleaved RoPE) | Resident + `StreamedDense` | Byte-level BPE |
| `glm4moe` | GLM-4.5-Air (106B-A12B), GLM-4.5 / 4.6 / 4.7 MoE (sigmoid MoE + `exp_probs_b` bias + shared expert) | Resident + `StreamedMoe` | Byte-level BPE |
| `gemma3` | Gemma 3 text (sliding-window + global) | Resident + `StreamedDense` | SentencePiece BPE (`llama`) |
| `llama` | Llama 3.1 / 3.2, Mistral, DeepSeek-R1-Distill-Llama | Resident + `StreamedDense` | Byte-level BPE (`llama-bpe`/`llama3`) |
| `bert` | BERT, BGE, E5, all-MiniLM (bidirectional post-LN GELU encoder, mean/CLS pooling) | Dedicated encoder (`embed` only) | Native WordPiece (`bert`) |
| `nomic-bert` | Nomic Embed Text v1 / v1.5 (bidirectional fused-QKV NeoX RoPE + SwiGLU encoder) | Dedicated encoder (`embed` only) | Native WordPiece (`bert`) |

Built-in chat templates: `gemma4-turns` (tools), `gpt-oss-harmony` (tools), `qwen3-chatml` (tools), `qwen35-chatml` (tools), `chatml` (tools), `deepseek-r1` (tools), `glm4` (tools), `minimax` (tools), `llama32-instruct` (tools), `gemma3-turns`, and `mistral-inst`. Unrecognized or malformed chat templates are refused explicitly.

### Quantization Formats

- **Metal**: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`.
- **Host-streamed off-GPU tables**: `F8_E4M3` (plus all supported dequant types, e.g., `qwen4exp`, `gemma4`, and `deepseek41` `per_layer_token_embd.weight` — zero GPU VRAM).
- **CPU (scalar oracle + aarch64 NEON)**: `F32`, `F16`, `BF16`, `F8_E4M3`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`.
- **Container**: single-file and multi-shard split GGUF (`-00001-of-0000N.gguf`).
- **Unsupported (typed error)**: `IQ1_*`, `IQ2_*`, `IQ3_*`, `TQ*`.

### Runtime Features

- **Memory admission (`R + U + H ≤ B`)**: Automatically adapts to unified memory (default budget is a quarter of system RAM, 2 GiB floor, 24 GiB cap), overridable via `--memory-budget`.
- **KV cache precision (`--kv-precision`)**: `f16` (default), `f32`, or `q8_0` on Metal (46.9% KV memory savings vs. `f16`; adaptive chunking keeps attention score scratch ≤ 64 MiB at 16K–64K context).
- **Prefix caching**: Live multi-turn continuation, partial-prefix LCP reuse (dense/windowed families), bounded host-RAM multi-conversation LRU snapshot cache (128 MiB / 8 slots, governor-evictable under memory pressure), bounded SHA-256-checksummed SSD cold tier (2 GiB / 64 entries, survives RAM eviction and restarts with bit-identical TTFT; `BAWLEY_PREFIX_DISK_BYTES` / `BAWLEY_PREFIX_DISK_DIR`), and chunk-boundary GDN restore (`qwen35`).
- **Concurrent decode batching (`--decode-slots 1..=8`)**: Priced into admission upfront, 4×4 register-tiled small-batch `mul_mv`, per-member cancel, and mid-batch crash recovery.
- **Speculative decoding**: Universal n-gram prompt lookup (`--speculative-lookup`), artifact-native MTP head (`--speculative`), external small draft GGUF models (`--draft-model <model>`), and an extensible `SpeculativeDrafter` trait — token-identical at greedy (`temperature = 0`), exact Leviathan/Chen rejection sampling at `temperature > 0`, and per-Mac auto-calibrated draft caps persisted in `calibration.json`.
- **Vision / multimodal inputs (`--mmproj`)**: Loads GGUF `mmproj` ViT projectors, decodes PNG/JPEG/WebP/BMP/GIF/TIFF/HEIC natively via Apple ImageIO (plus PPM P6), prefills vision embeddings directly into the Metal engine, and accepts multimodal image payloads on OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, Ollama `/api/chat` & `/api/generate`, and `bawley run --image`.
- **Streaming execution (`StreamedDense` & `StreamedMoe`)**: `StreamedDense` holds leading layers resident and streams tail layers through a bounded GPU pool behind completion fences; `StreamedMoe` keeps all non-expert weights GPU-resident and streams routed MoE experts on demand through a bounded GPU LRU `ExpertCachePool` behind completion fences (exact top-K, zero dropped experts).
- **Embeddings**: Dedicated bidirectional encoders (`bert`, `nomic-bert`, `bge` with native WordPiece and Mean/CLS pooling) plus decoder final-norm last-token pooling on Metal (0 extra GPU bytes, preserves host-RAM prefix LRU) and CPU oracle.
- **Hardening & Robustness**: Deterministic GGUF/Safetensors mutation & overflow fuzzing, SSD prefix-cache tamper/truncation/eviction soak, worker crash/pressure soak, and mid-stream SSE/NDJSON TCP disconnect recovery tests.
- **Governor**: Driven by macOS memory-pressure and thermal signals; supports `--keep-alive` (`5m`, `0`, `forever`), per-request `keep_alive`/`ttl`, and `--max-loaded-models`.

### Workload Measurements (MacBook Air M3, 8 GB)

| Feature | Workload | Measured Result |
| --- | --- | --- |
| Concurrent batching (`--decode-slots 4`) | 4 concurrent `/v1/chat/completions`, `max_tokens=128`, 4/4 exact text | **2.84×** (`Qwen3-0.6B-Q8_0`), **2.69×** (`Gemma 3 1B Q4_0`), **2.56×** (`Qwen3.5-0.8B-Q8_0`), **1.84×** (`Qwen3.5-2B-Q4_K_M`) |
| Multi-turn prefix cache | HTTP `/v1/chat/completions`, ~1,150-token shared context | **20.14×** (`Qwen3-0.6B-Q8_0`: 735 → 36.5 ms), **16.83×** (`Gemma 3 1B Q4_0`: 782 → 46.5 ms), **5.95×** (`Qwen3.5-2B-Q4_K_M`: 1,540 → 259 ms), **5.77×** (`Qwen3.5-0.8B-Q8_0`: 652 → 113 ms) |
| Prompt-lookup greedy speculation | Release build, 64 tokens, 100% token-identical | **1.09–3.48×** on copy/repeat (`Qwen3-1.7B-Q8_0` 3.48×, `Gemma 3 1B Q8_0` 3.00×, `Q4_0` 2.09×, `Qwen3.5-0.8B` 1.69×, `2B` 1.09×); **0.97–1.52×** on novel prose |
| MTP greedy speculation | `Qwen3.5-0.8B-Q8_0`, 100% token-identical | **~1.30×** decode (98–101 vs. 76–78 tok/s plain; TTFT +4%) |
| Partial GPU residency (`StreamedDense`) | Budget below model size, token-identical to `Resident` | `Qwen3-1.7B-Q8_0` (1.70 GiB) @ `1.5GiB`: `11/28` resident, `1.05 GiB` GPU ledger; `Qwen3.5-2B-Q4_K_M` (1.18 GiB) @ `1.0GiB`: `0/24` resident, `603.9 MiB` GPU ledger |

### Roadmap / Not Built Yet

- Sub-3-bit / ternary experimental quantizations (`IQ1_*`, `IQ2_*`, `IQ3_*`, `TQ*`)
- Multi-tier hardware certification measurements on 16–64 GB Macs (harness shipped in `scripts/bench-multitier.sh`)

---

## Architecture & Repository Layout

```text
CLI / OpenAI / Anthropic / Ollama client
        │
Supervisor (crates/supervisor): admission, queue, governor, cancellation, HTTP/SSE/NDJSON
        │
Planner (crates/planner): device profile, KV/state math, versioned ExecutionPlan
        │
InferenceBackend (crates/backend)
   ├── bawleycore        unified Metal engine + CPU scalar/NEON oracle
   ├── llama             runtime-loaded pinned llama.cpp reference (never vendored)
   └── reference-test    synthetic pipeline test engine (opt-in only)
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
| `crates/supervisor` | Worker isolation & protocol, governor, resident pool, HTTP API, `bench`, `verify` |
| `crates/cli` | The `bawley` binary |
| `native/metal` | Metal C ABI (`ch_metal.h`) and MSL compute kernels |
| `native/llamaref` | Narrow C shim for runtime-loaded pinned `llama.cpp` |
| `adapters/` | Declarative per-family adapter specs |
| `benchmarks/` | `standard-v1` workload definition and benchmark protocol |
| `packaging/` | Homebrew formula ([bawley.rb](../packaging/bawley.rb)) |

---

## Development Scripts

| Script | Purpose |
| --- | --- |
| `scripts/build.sh` | Workspace build + native ABI stub check |
| `scripts/test.sh` | CI gate: `cargo fmt --check`, `clippy -D warnings`, and full workspace/Metal/isolated-worker test suite |
| `scripts/demo.sh` | End-to-end smoke run on a generated fixture |
| `scripts/verify-harnesses.sh <model.gguf> [budget]` | Live Metal verification of all CLI commands and OpenAI/Anthropic/Ollama HTTP routes |
| `scripts/fetch-llama.sh` | Builds pinned `llama.cpp` `b13122` + reference shim into `.deps/` (gitignored) |
| `scripts/bench-baseline.sh <model.gguf>` | Paired ABBA benchmark comparing BawleyCore Metal vs. pinned `llama.cpp` Metal |
| `scripts/bench-multitier.sh <model.gguf>` | Multi-tier Apple Silicon benchmark runner (baseline, `--draft-model`/`--speculative-lookup`, `q8_0` KV, optional `llama.cpp` pairing) |
| `scripts/package-macos.sh` | Builds standalone Apple Silicon macOS release tarball + SHA-256 (`otool -L` system-only check) |
