# ADR-012: Serving features adopted from the Ollama reference

Status: **accepted** (2026-10-27). Builds on ADR-001 (product contract),
ADR-006 (tiers), ADR-008 (Qwen3.5 contract) and ADR-011 (unified engine).

## Context

A review of Ollama (`github.com/ollama/ollama`) showed five features that
make a local engine usable day to day and that Bawley does not have:

- chat for every supported family;
- a prefix cache;
- speculative decoding through the model's own MTP head (Ollama's MLX
  runner does this for Qwen3.5);
- model lifecycle (keep-alive, several resident models, idle eviction);
- distribution (pull and verify, Anthropic-compatible API).

Ollama also makes choices Bawley's contract forbids. On out-of-memory it
shrinks the context; it admits models by an 80%-of-free-memory heuristic;
and it writes one forward pass per family. Those are explicitly **not**
adopted.

## Decision

Adopt the five features in this order. Each is a gated step of its own,
and each keeps the contract: same-profile execution, exact admission,
honest labels, and the unified engine.

1. **Chat for Qwen3.5.** Pin the declared templates byte-exactly (the 0.8B
   and 2B revisions differ only inside the tool-call branch, which is
   outside the request subset). Implement their semantics in the
   restricted renderer. Gate: goldens rendered with Jinja2 configured as
   Hugging Face applies it, and token ids from pinned llama.cpp. The
   template's default (thinking disabled) is the default.
2. **Prefix cache.** Reuse an exact token prefix's session state across
   requests: KV for attention layers, plus the recurrent and convolution
   state at the prefix boundary for Gated DeltaNet layers. It is priced in
   admission. Gate: logits after a cache hit are bit-identical to a cold
   prefill of the same tokens. Hits are recorded as the `prefix-hit` cache
   state, never mixed with cold numbers.
3. **MTP speculative decoding** (Qwen3.5 artifacts that carry the MTP
   block). Draft with the MTP head and verify with the full model in one
   batched step. Gate: greedy output token-identical to non-speculative
   decoding. Sampling ships only with exact rejection sampling. Speedups
   are measured, never assumed.
4. **Model lifecycle.** Keep-alive and idle eviction, and several resident
   models only when every load is admitted exactly. A load that does not
   fit is refused or evicts by policy; context is never truncated.
5. **Distribution.**
   - Pull from a declared source with the content hash verified before
     import.
   - An Anthropic-compatible endpoint next to the OpenAI-style one.
   - Structured output and tool calls only through templates that define
     them, never by prompt injection.

## Consequences

- Each step lands with its evidence in `docs/claims.md` and
  `docs/certification-matrix.md`. A step that cannot pass its gate stays
  ⛔ in the README.
- Steps 2-3 are engine work on the unified blocks and benefit every
  family. Steps 4-5 are supervisor and store work, outside the engine.

## Step 1 record (2026-10-27): chat for Qwen3.5

- **Pinned templates.** The two pinned templates are stored verbatim
  (`crates/manifest/src/templates/qwen35-{0.8b,2b}.jinja`; SHA-256
  `273d8e0e…` and `7f0e5290…`) and recognized by exact match.
- **Renderer.** `ChatTemplate::Qwen35` in `crates/supervisor/src/bundle.rs`
  implements the template's semantics for the text subset:
  - trimmed content (Jinja2 `trim` = Python `str.strip()`);
  - a system message first only;
  - a real user query required;
  - explicit thinking blocks after the last query;
  - the default generation prompt with thinking off.
  The template's own refusals become typed `InvalidRequest` errors, so
  `ChatTemplate::render` is now fallible.
- **Goldens.** `scripts/qwen35_chat_goldens.py` renders 15 conversations
  with Jinja2 3.1.6, configured as Hugging Face applies chat templates,
  from both artifacts' template bytes; both revisions agree on every case.
  Token ids come from pinned llama.cpp `llama-tokenize`, not from
  Bawley's encoder.
- **Verified:**
  - the renderer reproduces all 12 prompts byte for byte and all 3
    refusals;
  - the reference-first encoder reproduces the golden token ids on the
    real 0.8B and 2B;
  - `/v1/chat/completions` on the real 0.8B (unified engine, Metal)
    answers "The capital of France is Paris." and finishes at EOS.
- **Not included (refused, never approximated):** tools and tool calls,
  image or video content, and `enable_thinking`.
- **Prioritization note** (same day): the product owner asked not to
  spend effort on dense Qwen3, an older family. Steps 2-3 target Qwen3.5
  and newer families.

## Step 1 addendum (2026-11-22): chat for Gemma 3

- **Pinned template.** Both pinned Gemma 3 1B artifacts (Q8_0 and Q4_0)
  carry byte-identical `tokenizer.chat_template` bytes (1532, SHA-256
  `7de1c58e…88dd3c4`, stored verbatim at
  `crates/manifest/src/templates/gemma3.jinja`) and are recognized by
  exact match as `gemma3-turns`.
- **Renderer.** `ChatTemplate::Gemma3` in `crates/supervisor/src/bundle.rs`
  implements the turns template's semantics for the text subset:
  the template emits the BOS spelling itself (`{{ bos_token }}`), and
  chat encoding never adds a second one (llama.cpp's tokenizer adds
  the model-default BOS for Gemma, so the single-BOS invariant is
  double-checked: the served prompt's token ids begin `2, 105, …`);
  a leading system message is consumed as a prefix glued onto the
  first turn's content (`content + '\n\n'`); the loop alternates
  strictly with the template's own refusal text (a system message
  entering the loop at an odd index renders as a system turn, exactly
  as the template's guard allows); assistant turns are renamed
  `model`; every content is `trim`-filtered; the generation prompt
  appends the bare `model` header (a system-only conversation legally
  renders to just that).
- **Goldens.** `scripts/gemma3_chat_goldens.py` (committed; reproduces
  the committed JSON byte-for-byte) renders 16 conversations with
  Jinja2 3.1.6 as Hugging Face applies chat templates; token ids come
  from pinned llama.cpp `llama-tokenize`, which adds Gemma's
  model-default BOS itself, so the template's `<bos>` spelling is
  stripped before tokenizing — every golden carries exactly one
  id-2 BOS.
- **Verified:**
  - the renderer reproduces all 12 prompts byte for byte and all 4
    refusals with the template's own messages (three alternation
    raises, one empty-list raise);
  - the reference-first encoder reproduces the golden token ids on
    both pins (the parity gate accepts either
    `BAWLEY_GEMMA3_GGUF`/`BAWLEY_GEMMA3_Q40_GGUF`);
  - independently, `llama-server b11695 --jinja` on the pin returns
    our rendered prompts exactly (via `/apply-template`, which
    strips the BOS spelling from display) and its `/tokenize` on the
    bos-ful prompt yields the same ids, one BOS;
  - `/v1/chat/completions` on the real Q8_0 pin (unified engine,
    Metal) answers "Paris" for the capital-of-France conversation
    with `prompt_tokens: 21` — exactly the golden conversation's
    token count, i.e. the served prompt is the golden prompt; the
    with-system conversation reports 17, also the golden count; an
    assistant-first conversation is refused with the template's own
    alternation message as a typed `InvalidRequest`.
- **Not included (refused, never approximated):** image content (the
  template's `<start_of_image>` branch) and any other declared
  template that is not the pinned bytes.

## Step 2 record (2026-10-27): prefix cache

- **Design: bit-identical by construction.**
  - A cold prefill runs 128-token chunks aligned at position 0. Each
    request snapshots at its last chunk boundary below its length
    (`B = floor((len - 1) / 128) * 128`).
  - A later prompt that strictly extends the snapshotted prefix resumes at
    `B` and runs exactly the chunks a cold prefill would run from there.
  - Attention layers keep their KV rows below `B`: causal attention never
    reads past the current position, and the new chunks overwrite every
    row they read.
  - Gated DeltaNet layers restore their recurrent and convolution state
    from a device-side copy taken in the same command buffer as the chunk
    ending at `B`.
  - A plan is confirmed chunk by chunk. Any non-continuing chunk or step
    drops it, and `reset()` invalidates the snapshot, so a snapshot only
    ever describes tokens actually in the KV rows.
- **Code.**
  - `EngineOptions { kv, prefix_cache }`;
  - `EngineModel::begin_request`;
  - `GdnBlock` snapshot buffers;
  - the executor resumes `run_session` at the returned position, and
    engine stats report `last_prefix_hit_tokens`.
- **Admission.**
  - The engine plan adds one copy of the DeltaNet state (gated: ledger ==
    plan).
  - The planner reserves the hybrid recurrent state twice in
    `kv_bytes_for`.
  - Attention-only models need nothing extra.
- **Benchmarks.** `bawley bench` turns the cache off for BawleyCore and
  records a caveat, so warm repetitions are never hidden cache hits.
- **Gate:**
  - fixture and pinned Qwen3.5-0.8B: request B, sharing request A's first
    256 tokens after A's prefill and decode, resumes at 256. Its
    last-token logits and the next 6 greedy decode steps are bit-identical
    to a reset and cold prefill of B.
  - Divergence inside the prefix, a prompt equal to the prefix, and a
    reset all resume nothing.
  - `scripts/test.sh`: all checks passed.
- **Measured** (pinned 0.8B, M3 8 GB, `/v1/chat/completions`, 984-token
  chat prompt sharing an ~900-token system prompt, 1 output token,
  client-side, four rounds): cold 0.87-0.93 s, hit 0.33-0.37 s (896
  positions resumed). Locally-calibrated; it includes rendering,
  tokenization and HTTP.

## Step 3 record (2026-10-28): MTP speculative greedy decoding

- **Scope.** Greedy requests on Qwen3.5 artifacts that carry the MTP block
  (the pinned 0.8B does; the pinned 2B has none and is refused with a
  typed error). Opt-in with `--speculative` on `run`, `serve` and `bench`.
  Sampled requests keep plain decoding until exact rejection sampling
  lands.
- **Cycle.** The main model is at position p with the next input token
  x_p known.
  - The MTP head drafts d from the main hidden state at p-1 and the
    embedding of x_p: `eh_proj([enorm(e); hnorm(final_norm(h)))`, then
    one attention layer with its own KV rows, then the shared head.
  - The main model verifies `[x_p, d]` as one 2-row chunk with the decode
    arithmetic: per-row GEMMs (bit-identical to the GEMV, never the
    matrix-unit GEMM), the chunk cores (gated bit-identical to the decode
    cores), and per-row final norm and head.
  - It commits a0 always, and a1 when a0 == d. A rejected draft restores
    each Gated DeltaNet layer's recurrent and convolution state captured
    after token 0. The recurrence kernel writes it at `snap_t`; the conv
    history is shifted by token 0's row. Attention rows past the position
    are rewritten later.
  - One command buffer and one host read per cycle. The draft and the
    MTP rows for accepted tokens share the next cycle's buffer.
- **Prefill.** The MTP head runs over the prompt (row j pairs h(j-1) with
  token j), so its KV rows are complete when decoding starts. The prefix
  snapshot also keeps the boundary's hidden row.
- **Conventions, chosen by measured acceptance** (pinned 0.8B, 64
  tokens): `[e; h]` with h after the final norm 30/33, raw h 23/41, `[h;
  e]` 0/63 either way. Every convention stays token-identical; the MTP
  RoPE position is the hidden state's position (p-1), the one
  alternative not measured.
- **Admission.** MTP weights are artifact weights. Its KV rows,
  rollback buffers and verify scratch are workspace, outside the
  planner's served-stack KV (gated: ledger == plan, planner KV unchanged).
- **Gate:**
  - engine, fixture and pinned 0.8B: drafts from the head, always right,
    always wrong, and alternating all give the plain greedy tokens. The
    next decode step after speculation gives bit-identical logits to a
    plain session over the same tokens. Prompts of 1, 5 and 131 tokens
    (fixture) and 7 and 168 tokens (0.8B).
  - worker end to end, pinned 0.8B: a 96-token chat continuation through
    `run --speculative` equals `run` text exactly.
  - `scripts/test.sh`: all checks passed.
- **Measured** (pinned 0.8B, M3 8 GB, `bawley bench`, 512/256,
  `--ignore-eos`, f16 KV, three alternating pairs, locally-calibrated):
  decode 98.1-100.6 tok/s speculative vs 76.2-78.3 plain (≈1.30×); TTFT
  0.310-0.323 s vs 0.292-0.299 s (+4%, the MTP rows over the prompt).
  Acceptance depends on the text; the frozen synthetic workload is one
  data point, not a general speedup.
- **Not done.** Pipelined cycles (the host waits for each one), more than
  one draft token, rollback by buffer swap instead of copy, and exact
  rejection sampling for sampled requests.

## Step 4 design (2026-10-28): model lifecycle

- **Resident set.** The supervisor holds a set of loaded workers (one
  process each), most recently used last, instead of one slot. A request
  reuses a resident worker under the existing rules (loaded-model key
  plus retained allocations that fit the current plan). One generation
  runs at a time, as before.
- **Admission of the set.** Each resident is charged its load plan's full
  admitted total (R + U + H). A new load is admitted only when the
  residents' charges plus its own fit the residency budget (the runtime's
  default budget B) and the count fits `--max-loaded-models` (default 1).
  Otherwise idle residents are unloaded least recently used first until
  it fits. A plan that does not fit B alone is refused as before, so
  eviction never makes room by truncating anything.
- **Keep-alive.** `serve --keep-alive` (default 5m; `0` unloads after each
  request; `forever` never unloads). The monitor unloads idle residents
  past their keep-alive with a non-blocking lock, so control paths never
  wait on a generation. `POST /control/unload` unloads every idle
  resident now.
- **Observability.** `/control/status` lists the loaded models (artifact,
  pid, charged bytes, idle time) from a snapshot that needs no worker
  lock. Every load and unload is logged with its reason (`idle`,
  `capacity`, `budget`, `request`, `shutdown`).
- **Not in this step.** Unloading on memory-pressure signals, and
  per-request keep-alive fields (the chat schema stays the strict
  OpenAI subset).

## Step 4 record (2026-10-28): model lifecycle

- **Code.** `Runtime` holds a resident set of workers (least recently
  used first) with `RuntimeOptions { keep_alive, max_loaded_models }`;
  `serve --keep-alive 5m|0|forever --max-loaded-models N`;
  `POST /control/unload`; `loaded_models` in `/control/status`;
  `MODEL_UNLOADED` log entries with their reason.
- **Gate:**
  - isolated-worker tests: an idle model unloads after a 200 ms
    keep-alive, its process exits, and the next request reloads it.
    Keep-alive 0 unloads after every request.
  - cap 2 with a budget that fits both: alternating requests load each
    model once (generation 2, LRU order). Cap 1: every switch reloads.
    Cap 2 with a budget sized for one model: the budget unloads the
    other. `unload_idle` empties the set.
  - keep-alive parsing unit test; `scripts/test.sh`: all checks passed
    (501 tests).
- **Real model** (pinned 0.8B through `serve --keep-alive 3s`, one chat
  request): resident at 1.58 GB charged against the 2 GiB budget, then
  unloaded 2-4 s idle (2 s monitor poll), logged with reason `idle`.

## Step 4b record (2026-10-28): memory pressure and per-request keep-alive

How others do it (checked 2026-10-28):
- **Ollama:** per-request `keep_alive` (duration, seconds, 0 unloads,
  negative keeps) that sticks to the model; `/api/ps` shows `expires_at`;
  eviction picks the shortest keep-alive, not LRU; free-memory estimates
  at load; no OS memory-pressure signal.
- **llama.cpp `llama-server` (router mode):** `--models-max`, opt-in
  `--sleep-idle-seconds`; no per-request keep-alive; no pressure signal.
- **LM Studio:** per-request `ttl` (seconds) on its OpenAI-compatible API,
  auto-evict of the previous JIT model.
- **Splash:** a per-model memory plan; no documented lifecycle controls.

What Bawley does now:
- **Per-request keep-alive** on `/v1/chat/completions`: `keep_alive`
  (Ollama's forms, plus `"forever"`) or `ttl` (LM Studio's seconds), never
  both. It sticks to the model until another request changes it.
- **`POST /control/load`** preloads under the same admission as a request.
  **`POST /control/unload`** unloads one model or every idle one. Status
  shows each model's `keep_alive_ms` and `expires_in_ms`.
- **macOS memory pressure** (`kern.memorystatus_vm_pressure_level`):
  - a warning held for 5 s unloads idle models except the most recently
    used one;
  - a critical level unloads every idle model at once;
  - a load under pressure first unloads the other idle models instead of
    stacking on them;
  - a running generation is never interrupted. `serve --no-pressure-unload`
    turns this off.
- **Eviction for room** stays least recently used and budget-exact (every
  resident is charged its plan's admitted total).

Gate: isolated-worker tests for preload reuse, sticky short, forever and
zero keep-alives, targeted unload, warning (keeps the most recent),
critical (unloads all) and load under pressure; API parsing tests for
both field forms and their refusals. Real 0.8B through `serve`: preload at
2 m with a live expiry, `forever`, `ttl: 1` unloaded within 4 s, both
fields refused, targeted unload. `scripts/test.sh`: 506 tests passed.

## Note 2026-11-22 — step 3, the multi-token form

- **Shipped: drafts per cycle > 1, token identity kept.** The MTP head
  now chains `mtp_drafts` drafts per cycle — each chained row pairs the
  previous draft's embedding with the head's own output hidden (the
  surrogate for the main model's hidden at that position; draft quality
  only, served tokens never depend on it) — and one verify chunk of
  `drafts + 1` rows checks them all with the decode arithmetic. The
  cycle commits the longest accepted draft prefix plus the main model's
  own next token (the correction on a mismatch, the bonus on a full
  accept), 1..=drafts+1 tokens, each bit-for-bit what a decode step
  would choose. A rejected tail rolls the recurrent state back to the
  last accepted row: the GDN chunk kernel now snapshots every row's
  post-state into strided slots (the single-slot ABI stays: stride 0,
  `snap_t` 0), and the convolution-history slots are a pure copy
  composition of the pre-chunk ring and this block's own input rows —
  no kernel change (a first attempt added a `hist_off` constant to the
  shift kernel and measurably corrupted the live ring on the pinned
  model through a mechanism we did not fully explain; it was reverted
  in favor of the copies, which are exact by construction).
- **Bugs the gates caught before any commit:** the snapshot dispatch
  passed 9 constants where the ABI now has 10 (snap_stride unbound, the
  kernel overwrote slot 0 with the rejected draft's state — the probe
  that found it now backs the per-depth rollback assertions); and the
  history capture loop ran one row too far, whose `h - n` underflow
  wrapped the destination offset and clobbered the deepest slot's last
  row with the wrong draft's projected input.
- **Accept rates, pinned Qwen3.5-0.8B (the gate's own print):** k=1
  30/33 and 31/32 (0.91-0.97 per cycle, unchanged from the one-draft
  engine); **k=2 38/26 and 42/22 — 1.46-1.91 accepted per cycle, 2.5-2.95
  tokens per cycle; k=3 39/26 — 1.5 per cycle, 2.54 tokens** (the second
  chained draft accepts at ~0.55-0.9, the third much less: the frozen
  surrogate hidden degrades depth). The shipped default is k=2 — the
  best measured per-chain-row efficiency, and its plan fits the
  planner's 192 MiB workspaces reservation; k=3 needs 210.9 MiB and is
  refused with the typed understated-workspaces error before any GPU
  allocation unless the reservation grows (BAWLEY_MTP_DRAFTS overrides
  for experiments either way).
- **Correctness:** every accept depth forced deterministically —
  Oracle (all), Wrong (none), Partial(1)/Partial(2) (per-depth
  rollback) — plus the head's own drafts, on the fixture and the
  pinned 0.8B at k=1, 2 and 3: tokens identical to plain greedy, and
  the session afterwards within the registered state drift. The k=1
  leg reproduces the one-draft engine's accept counts exactly.
- **Speed:** loaded-machine single-engine sweep (`bench
  --speculative`, 0.8B, f16 KV, ignore-EOS): k=1 85.33 vs k=2 85.51
  tok/s decode-only — compressed to a tie by the session's load; the
  accept-rate arithmetic projects k=2 clearly ahead on a quiet
  machine (2.5-2.95 tokens per one-pass verify plus one chain row vs
  1.94 at k=1). The quiet acceptance run is the recorded follow-up.

- **Quiet acceptance verdict (2026-11-22): parity-with-noise on the
  standard workload — the default returns to 1.** The quiet
  single-engine A/B on the pinned 0.8B (`bench --speculative`, f16 KV,
  ignore-EOS, app closed): k=1 100.10 tok/s end-to-end / 113.70
  decode-only (reproducing the recorded 98.1-100.6 band exactly) vs
  k=2 99.04 / 112.38 — a -1.2% difference inside the bench's own ±1.2%
  run-to-run band. The chained accept rates measured on the gate's
  prompts (1.46-1.91 per cycle) do not transfer to the frozen
  synthetic-v1 workload; no request-level win is established for any
  k > 1, so the shipped default is the measured-safe one-draft
  configuration whose ≈1.30× record stands. The multi-token mechanism
  itself stays (token identity proven at every depth, k=2/k=3 gates
  green, the per-depth rollback qualified) and BAWLEY_MTP_DRAFTS=2+
  remains the experiment knob — on real-text workloads its accept
  headroom may pay (labeled projection, not a claim); the recorded
  follow-up would be a workload with a real-text draft-acceptance
  profile.
