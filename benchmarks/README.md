# Benchmarks

Reproducible benchmark harness and verification protocol for Bawley.

Frozen workload definition: [`standard-v1.json`](standard-v1.json).

## Rules

- **Identical inputs**: Both engines receive the exact same GGUF artifact, identical token IDs (`standard-v1`), identical context length, and declared KV cache precision.
- **Explicit cache state**: Records separate cold-load (repetition 1, including worker spawn + model load) from warm repetitions (`2..n`), and record cache state (`cold-declared`, `warm`, `prefix-hit`, or `cache-uncontrolled`).
- **Paired ABBA ordering**: `scripts/bench-baseline.sh` alternates Bawley and `llama.cpp` across rounds (A-B-B-A) and discards rounds with swap growth beyond `SWAP_DISCARD_MIB`.
- **Committed tokens only**: Speculative draft tokens are never counted as throughput; only committed output tokens count.
- **Clear definitions**: End-to-end throughput (`committed / total_time`) and decode throughput (`(committed - 1) / first_to_last_token_span`) are always reported separately.

## Running Benchmarks

### Single-engine benchmark (`bawley bench`)

```bash
bawley bench qwen3.5:2b --kernels metal
```

Writes a JSON benchmark record under `<data-dir>/records/bench/`.

### Paired ABBA comparison vs. `llama.cpp`

1. Fetch and compile the pinned `llama.cpp` reference library (`b13122`, installed into gitignored `.deps/`):

```bash
scripts/fetch-llama.sh
```

2. Run the paired ABBA benchmark against any local `.gguf` file:

```bash
scripts/bench-baseline.sh path/to/model.gguf
```

Results (JSON records, environment snapshot, and `summary.md`) are written to `benchmarks/results/<tier>/` (gitignored).

### Numerical verification (`bawley verify --reference`)

Compare teacher-forced logits and greedy text token-for-token against pinned `llama.cpp`:

```bash
export BAWLEY_LLAMA_LIB="$PWD/.deps/llama/libbawley_llama.dylib"
bawley verify qwen3.5:2b --reference --kernels metal --kv-precision f16
```
