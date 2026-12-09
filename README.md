# Chine

Local AI inference engine for Apple Silicon.

- **One unified Metal engine runs every supported family** (ADR-011). A
  small adapter describes a model as a typed graph — which tensors are
  which projections, the attention window, the activation — and the
  engine executes it from shared blocks: matrix-unit F16, Q8_0, Q4 and
  K-quant GEMMs, chunk attention with or without sliding windows, Gated
  DeltaNet recurrence, RMSNorm, GeGLU, sampling. There is no per-model
  forward pass and no vendored foreign engine on this path.
- **llama.cpp b11695 is pinned as both oracle and baseline**
  (`scripts/fetch-llama.sh`, loaded at runtime, never vendored). Every
  comparison runs under identity rules — identical artifact, token IDs,
  declared numerical profile and cache state — and every displayed
  number is labeled `estimated`, `locally-calibrated` or `certified`
  (ADR-001, [docs/claims.md](docs/claims.md)).
- **The model you chose runs with its own computation.** No dropped
  experts, no precision substitution, no truncated context. The
  numerical profile is declared per load and recorded in every
  identity, stat and verify record (ADR-010).

Product contract: [ADR-001](docs/adr/ADR-001-product-contract.md).
Positioning and memory tiers: [ADR-006](docs/adr/ADR-006-positioning-and-memory-tiers.md).

## Status

Engineering build; nothing is certified. The full state, with evidence
per row, is [docs/certification-matrix.md](docs/certification-matrix.md).

- **Orchestration & APIs**: implemented and tested — `pull` (hash-verified
  Hugging Face / URL downloads), direct `.gguf` execution, inspect, import,
  pack, plan (`R + U + H ≤ B` admission), an isolated worker, OpenAI
  `/v1/chat/completions` (with `tools` and `response_format` JSON/JSON-Schema
  enforcement), Anthropic `/v1/messages` (JSON + SSE, `x-api-key`,
  `tool_use`/`tool_result`), `verify --reference` against pinned llama.cpp,
  and labeled bench records.
- **ChineCore executor**: `qwen35` (hybrid GDN + Attention), dense `qwen3`,
  `gemma3` (ADR-013), `llama` (Llama/Mistral/DeepSeek-Llama, fixture-verified),
  and `qwen3moe` (sparse MoE with exact top-K routing, fixture + CPU-oracle
  verified) run standalone on the unified Metal engine (default on Apple
  Silicon; no `CHINE_LLAMA_LIB` required — native exact `qwen2`/`qwen35`/
  `llama-bpe` byte-level BPE and `llama`/Gemma 3 SentencePiece BPE tokenizers)
  with batched prefill, declared `f16`/`f32`/`q8_0` KV cache (`--kv-precision
  q8_0` cuts KV memory 46.9% for 16K–64K contexts), pipelined greedy decoding,
  GPU partial residency / layer streaming (`StreamedDense`), concurrent HTTP
  decode batching (`--decode-slots`), multi-conversation LRU + live prefix
  caching, and universal n-gram prompt-lookup speculative greedy decoding
  (`--speculative-lookup`). The CPU path (scalar + NEON, bounded weight
  streaming) stays as the CPU executor and arithmetic oracle.
- **Not built yet**: expert-level `StreamedMoe` streaming, speculative
  sampling at `temperature > 0` (greedy MTP and lookup speculation are built),
  vision/multimodal inputs, Q2/Q3/Q8_K and IQ formats, Developer ID
  signing/notarization (G5), and multi-tier hardware certification beyond M3 8 GB.
- **Hardware exercised**: one MacBook Air M3 8 GB; every number below is
  locally-calibrated on it. Other tiers are unmeasured.

## Measured against pinned llama.cpp (M3 8 GB, 512 tokens in / 256 out, ABBA)

| Model | Decode, paired | First token, paired |
| --- | --- | --- |
| Qwen3.5-0.8B | 0.99–1.26× (two idle runs + a rerun; 84.2–84.3 vs 66.8–84.7 tok/s) | 94–106% — parity |
| Qwen3.5-2B (3 GiB budget) | 0.956–1.030 across four runs, **0.996 on the reproduction** (40.42–40.52 vs llama's 40.62–40.63, the tightest control band recorded on any model) — parity | 94% with f32-operand GEMMs, 98% on the f16-operand profile, **~101% on the reproduction** (585 vs 588 ms, paired 0.99) |
| Qwen3-1.7B (4 GiB budget) | **0.990 (0.989–0.991)** — the tightest paired band recorded on any model (both engines ± 0.05 tok/s) | **95% (588 vs 559 ms, paired 1.05×)** — the dense family one size up, zero engine changes; both Phase 1 bars met |
| Qwen3-0.6B | not measurable in this harness (the frozen prompt hits EOS after 1–2 tokens on both engines) | 83% (0.254 vs 0.212 s) |
| Gemma 3 1B (f16 KV, ignore-EOS) | **1.067 median (0.977–1.197)** — split-K decode attention: 74.2 tok/s steady, up from 65.0; ≥ 0.9 even against llama.cpp's fastest round | **96% (301 vs 289 ms, paired 1.04×)** — prefill chunks of 512 tokens: 324 → 301 ms; **both Phase 1 bars met in this run** |
| Gemma 3 1B **Q4_0** (with Q4_1 tensors) | **0.932 (0.931/0.932/0.938) — the bar met with margin in every clean fast-mode pair**: 94.2–95.7 steady vs llama's 101.2–102.2. The arc: vectorized gemv loads 86.4 → 91.7, then the shape-adaptive redesign (one-row-per-simdgroup below 2048 rows, multi-row above) → 95.3 (+3.9%); the head is measured at the DRAM ceiling (closed) and the norm stack at its floor | **92% (312 vs 287 ms, paired 1.09×)** — prefill bar met on the first Q4 artifact |
| Qwen3.5-0.8B **Q4_K_M** (K-quants: Q4_K + Q6_K + Q5_K + F32 GDN projections) | **1.020 (1.028/1.020/1.008) — parity-plus, reproduced across three quiet runs**: 112.71/113.03/111.81 vs 109.62/110.79/110.94. The arc: first-cut 0.866 → three invented/derived forms quiet-reverted → **the verbatim port of the reference lane decomposition** (+17.2% decode, then held) | **104% (267.7 vs 279 ms, paired 0.96 — ahead in every pair)**: the grouped prefill profile relocated the gap to the unsloth F32 GDN projections on the scalar path (171.8 ms = 37.8% of prefill GPU, absent from the Q8_0 control); F32 admitted to the MMA fast path — the class collapses to 6.4 ms and the quiet TTFT moved 384 → 268 ms. **Both Phase 1 bars met; the fifth of five pins** |
| Qwen3.5-2B **Q4_K_M** (dominant Q6_K; no MTP block) | **1.017 (1.014/1.018/1.017) — parity-plus, ahead in every pair**: 58.44/58.81/57.75 vs 57.62/57.74/56.78 (2026-12-09 clean-tree idle re-check `34029a3`: 56.02 vs llama slow-band 50.05, paired 1.123). The arc: 0.886 standing → Q5_K gemv port (`N_R0_Q5_K = 1`) → **+14.7% decode** | **~100% (paired 1.00; 622/621/657 vs 621/619/668 ms; 2026-12-09 idle re-check paired 1.02)** |
| Llama 3.2 1B **Q4_K_M** (`llama` family; `head_dim=64`, `group=4`, `rope_freqs`) | **0.830 (0.830/0.834/0.830)**: 72.63 steady vs llama.cpp 87.44 tok/s (`20261209T152818Z`, AC power, 0 swap, `34029a3`). First real-artifact `llama` baseline — `verify --reference` PASS (`top-1 100%`, max \|Δ\| 0.621 under registered 1.5 Q4_K policy, equal text); decode gap reflects unspecialized `head_dim=64` attention | **75% (543 vs 407 ms, paired 1.33×)**: `prefill_batch` adapts to 256 (`32` heads × `2048` ctx fits ≤ 64 MiB score budget); first baseline recorded before any `head_dim=64` kernel work |

The Phase 1 bar is ≥ 90% of llama.cpp for decode and prefill. Both bars
are met on every measured pin: the five Phase 1 pins — the 0.8B
(reproduced), the 2B (decode parity 0.996, prefill ~101%, reproduced
across two runs), Gemma 3 (decode worst pair 0.977, prefill 96%), its
Q4_0 pin (decode 0.931–0.938 with margin, prefill 92%), and the 0.8B
Q4_K_M pin (decode 1.020 parity-plus, prefill 104% — ahead in every
pair) — and the sixth model, the 2B Q4_K_M (decode 1.017, prefill
~100%). llama.cpp's own first-token spread (0.269–0.300 s on the
0.8B) is as wide as several of these margins, so parity is stated
where a lead is not established.

**GEMM operand profile (`metal-f16-act`, ADR-010/ADR-011).** Batched
prefill GEMMs stage dequantized weights and activations as half and
multiply in half with f32 accumulation — llama.cpp `kernel_mul_mm`
numerics. This is the default; `--chinecore-profile oracle-f32` (with
`--kernels metal`) restores f32 operands. Qualified: `verify
--reference` PASS on the 0.8B / 2B / Qwen3-0.6B (max |Δ| 0.34–0.35
under the registered 5e-1 Q8_0 policy, generated texts equal); the
Gemma 3 real-text Metal gate is unchanged (max |Δ| 0.026, top-1 equal
at every length). The resolved profile appears in every record.

**Where Gemma prefill stands, and what the record says to do next.**
The grouped-regime ablation (ADR-011 note, 2026-11-22) measured the
production encoder directly: the 512-token prefill is **~85% GEMM**
(303.0/357.9 and 314.7/370.7 ms across two passes); attention ≤ 11.9%,
GeGLU ≤ 3.4%, all norms ≤ 3.7%, host skeleton ~1.4%. The isolated FFN
kernels are 1.6–1.9% behind llama's and the small attention shapes are
ahead of it, which bounds further per-shape kernel tuning at ~1.5% of
prefill. Node-concurrent encoding is worth less than the early ADR-011
note hoped: llama.cpp's own merged concurrency reordering (PR #19555,
Feb 2026) measures 0.98–1.03× on dense prefill — the GEMMs already
saturate the GPU, so overlap has little idle capacity to fill. The
headroom other engines measurably exploit on Apple Silicon is
decode-side (Rec's fused whole-decode-pass Metal kernel claims
1.4–2.6×; MLX leads llama.cpp decode by ~9%), workload-level (prefix
caching — built here, bit-identical), and long-context KV pruning. The
Gemma decode gap is closed: the per-row GEMV kernels measured at
parity with llama.cpp, the actual cost was the decode attention (one
128-thread group per row at ~5.4 GB/s), and the shipped split-K decode
attention (up to 16 slice groups + merge at n = 1, llama.cpp's own
split) moved the request-level number exactly as its −60% in-engine
attention cost says: 65.0 → 74.2 tok/s steady, paired 0.977–1.197.
The Gemma prefill gap closed the same way, by matching the request
shape: llama.cpp prefills as one 512-row GEMM batch and its kernels
scale better with M (FFN down +25% per token from 128 to 512 rows);
shipping 512-token chunks (one line, every dependent derives from the
constant) moved TTFT 324 → 301 ms, paired 1.04× — both Phase 1 bars
met. The remaining ~4% is the at-512 GEMM kernel deficit (FFN down
1.199× isolated; llama pipelines its K-loop), the recorded follow-up.

**Beyond decode and prefill:**

- **Concurrent decode batching** (`chine serve --decode-slots N`,
  ADR-014 item 1): admission-priced per-slot KV/GDN state (`R + U + H ≤ B`)
  with 4×4 register-tiled small-batch `mul_mv`, protocol v9 `GenerateBatch`,
  per-member cancellation, and mid-batch crash recovery. Locally-calibrated
  end-to-end HTTP `/v1/chat/completions` on 4 concurrent chat prompts (M3
  8 GB, release, `max_tokens = 128`, `exact_texts = 4/4`): **2.84×** on
  `Qwen3-0.6B-Q8_0` (`314.8` vs `110.8 agg tok/s`), **2.69×** on
  `Gemma 3 1B Q4_0` (`173.1` vs `64.4`), **2.56×** on `Qwen3.5-0.8B-Q8_0`
  (`193.3` vs `75.4`; `2.98×` at 64 tok), and **1.84×** on
  `Qwen3.5-2B-Q4_K_M` (`100.7` vs `54.7`; `2.29–2.56×` in-process steady).
- **Universal prompt-lookup speculative greedy** (`--speculative-lookup`,
  ADR-014 item 3): drafter-free n-gram suffix lookup + 1-pass verification
  riding the 4×4 small-batch `mul_mv` kernels. Works across every Metal
  engine family (`qwen35`, dense `qwen3`, `gemma3`) with zero extra
  weights, tier-adaptive draft sizing, prefix-cache compatibility, and
  100% token-identical greedy output. Locally-calibrated (M3 8 GB,
  in-process release, 64 tokens): **1.09–3.48×** on copy/repeat workloads
  (`Qwen3-1.7B-Q8_0` 3.48×, `Gemma 3 1B Q8_0` 3.00×, `Gemma 3 1B Q4_0`
  2.09×, `Qwen3.5-0.8B-Q8_0` 1.69×, `Qwen3.5-2B-Q4_K_M` 1.09×) and
  **0.97–1.52×** on novel prose.
- **MTP speculative greedy** (`--speculative`, ADR-012): the artifact's
  own MTP head drafts one token, the engine verifies with its exact
  decode arithmetic, output is token-identical to plain greedy. 0.8B
  decode 98–101 vs 76–78 tok/s plain, TTFT +4% (indicative). The 2B has
  no MTP block and is refused.
- **Multi-turn, partial-prefix & multi-conversation LRU cache** (ADR-012
  step 2 + ADR-014 item 2): zero-extra-GPU-memory live multi-turn
  continuation (all 5 families: reuses prior prompt + generated assistant
  tokens), arbitrary partial-prefix LCP reuse at any token count (dense and
  windowed families), bounded host-RAM multi-conversation LRU snapshot cache
  (128 MiB / 8 slots, governor-evictable under memory pressure, `< 1e-5` vs
  cold prefill across alternating conversations), and bit-identical chunk-
  boundary GDN snapshot restore (`qwen35`). End-to-end HTTP
  `/v1/chat/completions` (~1,150-token context, M3 8 GB, release,
  `1st-tok EXACT`): **20.14×** on `Qwen3-0.6B-Q8_0` (`735 → 36.5 ms`),
  **16.83×** on `Gemma 3 1B Q4_0` (`782 → 46.5 ms`), **5.95×** on
  `Qwen3.5-2B-Q4_K_M` (`1,540 → 259 ms`), and **5.77×** on
  `Qwen3.5-0.8B-Q8_0` (`652 → 113 ms`). Off in `bench`.
- **Declared `Q8_0` KV cache & adaptive long-context prefill** (`--kv-precision
  q8_0`, ADR-014 item 4): 46.9% KV memory reduction vs f16 with adaptive
  chunking keeping attention score scratch ≤ 64 MiB; verified at 16K context
  on `Qwen3-1.7B-Q8_0`, `Qwen3.5-2B-Q4_K_M`, and `gemma-3-1b-it-Q4_0`.
- **GPU partial residency / layer streaming** (`StreamedDense`, ADR-014
  item 7): when a model exceeds the admitted GPU memory budget, leading
  layers stay resident and tail layers stream through a single bounded GPU
  pool (`ledger == plan` exact, zero dropped layers). Verified token-for-token
  identical to `Resident` on `Qwen3-1.7B-Q8_0` (`11/28` resident in `1.05 GiB`
  GPU ledger @ `1.5GiB` budget) and `Qwen3.5-2B-Q4_K_M` (`0/24` resident in
  `603.9 MiB` GPU ledger @ `1.0GiB` budget).
- **Agent, IDE & Ollama Ecosystem APIs & Embeddings** (ADR-014 item 8):
  OpenAI `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`,
  and `POST /v1/embeddings` (`float` + `base64`, strict `dimensions` check,
  zero silent truncation), Anthropic `POST /v1/messages` (JSON + SSE,
  `x-api-key`, `tool_use`/`tool_result`), Ollama-compatible `GET /`,
  `/api/version`, `/api/tags`, `/api/ps`, `POST /api/show`,
  `POST /api/generate`, `POST /api/chat`, `POST /api/embed`, and
  `POST /api/embeddings` (NDJSON + JSON, tools, JSON-Schema `format`), plus
  declared-template tool calling (`qwen3-chatml`, `qwen35-chatml`; explicit
  refusal on non-tool templates) and token-level logit-masked JSON /
  JSON-Schema enforcement. Real final-norm last-token embeddings execute on
  the unified Metal engine (0 extra GPU bytes, preserves host-RAM prefix LRU,
  works across all 5 families) and CPU oracle; synthetic engines fail closed.
  Opt-in loopback-only `chine serve --no-auth` lets Ollama/Open WebUI/Continue
  clients connect without token config while default `chine serve` enforces
  `control/api-token` (0600). End-to-end harness script:
  `scripts/verify-harnesses.sh`.
- **Cold first request** (worker start, full-payload identity check, GPU
  upload, first prefill): 1.13–1.26 s vs llama.cpp's 0.75–1.40 s in the
  same harness (0.8B).
- **Not measured:** other models, contexts and memory tiers. Records are
  in [benchmarks/results/](benchmarks/results/), each with the command,
  conditions and a validity check per round.

## Quickstart

```bash
scripts/build.sh             # cargo build + native ABI stub check
scripts/test.sh              # fmt + clippy -D warnings + full test suite
scripts/demo.sh              # end-to-end on a generated fixture
scripts/verify-harnesses.sh  # live CLI + Ollama + OpenAI + Anthropic check
scripts/package-macos.sh     # standalone Apple Silicon tarball + SHA256SUMS
scripts/fetch-llama.sh       # pinned llama.cpp reference + tm shim into .deps/
```

```bash
chine doctor                                    # device profile, honest labels
chine pull --list                               # built-in verified catalog tags
chine pull qwen3.5:2b                           # SHA-256 verified pull & import
chine list                                      # list installed models (alias: ls)
chine info qwen3.5:2b                           # metadata, geometry, chat template (alias: show)
chine alias qwen3.5:2b my:fast                  # create zero-copy model alias (alias: cp)
chine chat qwen3.5:2b                           # interactive multi-turn terminal chat
chine embed qwen3.5:2b --input "Hello world"    # L2-normalized embedding vector (or --json / --raw)
chine run ./model.gguf --prompt "..."           # direct .gguf run (Metal default)
chine run my-model --prompt "..." --kv-precision q8_0 --context 16384
chine run my-model --prompt "..." --speculative        # MTP greedy, opt-in
chine run my-model --prompt "..." --speculative-lookup # universal n-gram greedy, opt-in
chine serve --decode-slots 4 --memory-budget 4GiB      # OpenAI + Anthropic + Ollama API (127.0.0.1:8378)
chine serve --port 11434 --no-auth              # drop-in loopback Ollama port for local tools
chine ps                                        # show loaded models on local server
chine unload qwen3.5:2b                         # unload model from running server (alias: stop)
chine rm qwen3.5:2b                             # remove model from local store
chine verify my-model --reference               # ChineCore vs llama.cpp logits
chine bench my-model --engine chinecore         # labeled benchmark record
scripts/bench-baseline.sh model.gguf            # ABBA: ChineCore vs llama.cpp
```

`serve` accepts `--keep-alive 5m` (or `0`, or `forever`), per-request
`keep_alive`/`ttl`, `--max-loaded-models N` within the budget, and
`POST /control/load` / `/control/unload`; idle models are released under
real macOS memory pressure. The default process budget is a quarter of
unified memory, at least 2 GiB and at most 24 GiB; `--memory-budget`
overrides it.

## Execution strategy by memory tier

One engine; the planner picks a strategy per model and per Mac by
admission (`R + U + H ≤ B`). Execution is resident-first: weights load
once and stay resident when they fit. Streaming is a strategy for
constrained machines, not the architecture (ADR-006).

| Unified memory | Strategy | State |
| --- | --- | --- |
| < 8 GB | Same admission and partial-residency streaming strategies | unmeasured |
| 8 GB | Compact weights, strict budgeting, partial GPU residency | budgeting & admission ✅; resident Metal ✅ (≤ 2B); GPU partial residency (`StreamedDense`) ✅; CPU block streaming ✅ (dense Qwen3) |
| 16–24 GB | Resident mid-size models, hybrid partial residency, Q8_0 KV | engine & planner implemented; physical tier unmeasured ⛔ G2 |
| 32–48 GB | Larger resident & MoE models, fast prefill, speculative decoding | unified Metal engine + `qwen3moe` + speculation implemented; physical tier unmeasured ⛔ G2 |
| 64–128 GB+ | Maximum resident execution, concurrent batching, low-latency decoding | engine + batching implemented; physical tier unmeasured ⛔ G2 |

8 GB is the tier with measured records — one MacBook Air M3; every other
tier is unmeasured until a record exists ([docs/claims.md](docs/claims.md),
ADR-006).

## What works today

| Component | State |
| --- | --- |
| `doctor`: device profile from the system; unavailable signals are labeled, never guessed | ✅ |
| `inspect`: GGUF v2/v3 and Safetensors, validated with checked arithmetic before any allocation | ✅ |
| `pull` / `list` / `info` / `alias` / `rm` / `ps` / `unload` / `chat` / `embed`: catalog & HF SHA-256 pull, local model inventory/metadata/zero-copy aliasing/removal, running-model inspection & unload, interactive multi-turn chat REPL, and real-weight embeddings (with muscle-memory aliases `ls`, `show`, `cp`, `stop`) | ✅ |
| `import` / `pack`: resumable chunked-digest imports, atomic publish, lossless packer | ✅ |
| `plan`: `R + U + H ≤ B` admission, KV math (`f32`/`f16`/`q8_0`), mode selection, partial-residency sizing, typed infeasibility | ✅ |
| `run` / `serve`: direct `.gguf` run, isolated worker, OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`), Anthropic (`/v1/messages`), Ollama (`/api/tags`, `/api/ps`, `/api/show`, `/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings`), tool calling, JSON-Schema enforcement, streaming, cancellation, bearer/`x-api-key` auth (opt-in loopback `--no-auth`) | ✅ |
| `verify`: resident vs streamed, and ChineCore vs llama.cpp on identical token IDs with registered tolerances | ✅ |
| `bench`: standard-v1 records with cache-state labels and caveats | ✅ |
| Governor: Normal / Constrained / Paused / Draining / Failed, driven by real memory-pressure and thermal signals (evicts LRU prefix cache on trim) | ✅ |
| Qwen3.5 hybrid, dense Qwen3, Gemma 3 text, Llama 3.2 (`llama`) on Metal (unified engine): resident + `StreamedDense` partial residency, `f32`/`f16`/`q8_0` KV, batched prefill, prefix LRU, lookup/MTP greedy speculation, concurrent decode batching | ✅ experimental; real-artifact verified on M3 8 GB |
| Qwen3-MoE (`qwen3moe`) on Metal (unified engine) | ✅ experimental (fixture + CPU-oracle verified; real 30B+ MoE artifact pin pending ⛔ G2) |
| Dense Qwen3 on CPU: scalar f32 oracle and NEON Q8_0/F16 kernels, bounded weight streaming | ✅ experimental |
| Packaging: `scripts/package-macos.sh` (system-only linkage verified) + `packaging/chine.rb` Homebrew formula | ✅ local unsigned build; Developer ID signing & notarization ⛔ G5 |
| Formats executed | CPU: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K. Metal: F32, F16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K. Other K-quants (Q2/Q3/Q8_K) and IQ formats are refused with a typed error |
| Expert-level `StreamedMoe`, `temperature > 0` speculative sampling, vision/multimodal, compressed (Bonsai) execution | ⛔ Phases 2–3 |

## Architecture

```text
CLI / local API client
        |
Rust supervisor: admission, queue, governor, cancellation, non-content logs
        |
planner -> versioned ExecutionPlan (mode, budget, assumptions, confidence)
        |
InferenceBackend interface (ADR-005)
   ├── chinecore         custom executor: unified Metal engine (ADR-011), CPU oracle
   ├── reference        pinned llama.cpp/ggml (compatibility and oracle)
   └── reference-test   synthetic pipeline engine (disclosed)
```

- **Supervisor** (`crates/supervisor`): never computes tensors; stays
  responsive when a worker fails and fabricates nothing.
- **Planner** (`crates/planner`): prices memory and latency from artifact
  metadata and device measurements; projections stay `estimated` until
  they are measured.
- **Store** (`crates/store`): keeps data under
  `~/Library/Application Support/Chine` (override with
  `CHINE_DATA_DIR`), installs atomically and never deletes sources.

## Repository layout

```text
crates/manifest     schemas, GGUF/Safetensors inspection, adapters, fixtures
crates/backend      versioned inference-backend interface
crates/planner      device profiler, admission and KV math, cost model
crates/store        imports, packing, cache/GC
crates/core     custom executor: unified engine, CPU oracle, loader, tokenizer
crates/metal        typed Rust handles over the Metal C ABI
crates/llamaref     pinned llama.cpp reference backend
crates/supervisor   queue, governor, worker protocol, API, bench, verify
crates/cli          the chine binary
native/executor     executor C ABI header and worker protocol spec
native/metal        Metal C ABI (ch_metal.h) and MSL kernels (ADR-007)
native/llamaref     narrow C shim over pinned llama.cpp
kernels/            kernel work-package registry
adapters/           model-family adapter specs
benchmarks/         standard-v1 workload and per-tier results
docs/adr/           architecture decisions (ADR-001..014)
scripts/            build, test, demo, fetch-llama, bench-baseline
```

## Verification

`scripts/test.sh` is the gate (575 test functions at this revision) and
the same gate CI runs on a macOS runner. It covers formatting,
`clippy -D warnings`, and:

- adversarial GGUF and Safetensors fixtures;
- planner math, governor semantics and import fault injection;
- worker protocol and HTTP/SSE;
- CLI end-to-end runs with an isolated worker, crash injection and
  cancellation;
- Metal kernels and engine blocks qualified against the CPU oracle, with
  bit-identity gates between chunk and per-token execution paths. Those
  gates assert exact bits on physical Apple GPUs; a CI runner's
  paravirtualized GPU compiles fast-math differently, so there the
  recorded contract is the drift-bounded form with top-1 equality.

GPU and isolated-worker tests are mandatory: a missing device or worker
binary fails the gate instead of skipping. Real-weight comparisons against
pinned llama.cpp are machine-local gates. `rust-toolchain.toml` pins the
toolchain that CI also uses.

Comparisons follow the four-way identity rules in
[benchmarks/README.md](benchmarks/README.md): identical artifacts, token
IDs, numerical profiles and declared cache state. Nothing is claimed
until the measurement is in the record.

## License

Apache-2.0 (see [LICENSE](LICENSE)). Importing a model is not a license
review: model weights carry their own licenses.
