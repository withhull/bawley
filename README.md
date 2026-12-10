# Bawley

Run Qwen, Llama, Gemma, Mistral, and other open-weight models locally on Apple Silicon Macs with a native Metal engine.

Website: [bawley.run](https://bawley.run)

## Install

Requires macOS on Apple Silicon (`arm64`) with Xcode Command Line Tools and Rust `1.96` ([rust-toolchain.toml](rust-toolchain.toml)).

### Build from source

```bash
git clone https://github.com/withhull/bawley.git
cd bawley
cargo build --release -p bawley-cli
```

### Homebrew

```bash
brew install --HEAD ./packaging/bawley.rb
```

## Quickstart

```bash
# Pull a model (SHA-256 verified)
bawley pull qwen3.5:2b

# Interactive terminal chat
bawley chat qwen3.5:2b

# Single-shot generation (installed tag or local .gguf file)
bawley run qwen3.5:2b --prompt "Explain Metal command buffers in two sentences."
bawley run ./model.gguf --prompt "Hello"

# Generate embeddings
bawley embed qwen3.5:2b --input "Paris is the capital of France."

# Start the local API server
bawley serve
```

## Models

Run `bawley pull --list` to see built-in catalog tags, or pull any Hugging Face GGUF directly (`bawley pull org/repo:file.gguf`).

| Tag | Family | Quant | Size | Command |
| --- | --- | --- | --- | --- |
| `qwen3:0.6b` | Qwen3 | `Q8_0` | ~610 MiB | `bawley pull qwen3:0.6b` |
| `qwen3:1.7b` | Qwen3 | `Q8_0` | ~1.7 GiB | `bawley pull qwen3:1.7b` |
| `qwen3.5:0.8b` | Qwen3.5 | `Q4_K_M` | ~524 MiB | `bawley pull qwen3.5:0.8b` |
| `qwen3.5:2b` | Qwen3.5 | `Q4_K_M` | ~1.2 GiB | `bawley pull qwen3.5:2b` |
| `gemma3:1b` | Gemma 3 | `Q4_0` | ~688 MiB | `bawley pull gemma3:1b` |
| `llama3.2:1b` | Llama 3.2 | `Q4_K_M` | ~770 MiB | `bawley pull llama3.2:1b` |
| `llama3.2:3b` | Llama 3.2 | `Q4_K_M` | ~1.9 GiB | `bawley pull llama3.2:3b` |

Supported architectures: `qwen3`, `qwen35`, `qwen35moe`, `qwen4exp`, `gemma3`, `llama` (Llama / Mistral / DeepSeek-Llama), `qwen2`, and `qwen3moe`.  
Supported Metal quantizations: `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K` (plus off-GPU `F8_E4M3` for `qwen4exp` PLE tables).

## API

`bawley serve` listens on `127.0.0.1:8378` by default and writes a `0600` API token to `~/Library/Application Support/Bawley/control/api-token`. Pass `--no-auth` on loopback for local tools that do not send a token.

**OpenAI SDK** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8378/v1"
export OPENAI_API_KEY="$(cat "$HOME/Library/Application Support/Bawley/control/api-token")"
```

**Anthropic SDK / Claude Code** (`/v1/messages` with tool use and SSE):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8378"
export ANTHROPIC_AUTH_TOKEN="$(cat "$HOME/Library/Application Support/Bawley/control/api-token")"
```

**Ollama clients / Open WebUI / Continue.dev** (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps`, `/api/show`):

```bash
bawley serve --port 11434 --no-auth
export OLLAMA_HOST="http://127.0.0.1:11434"
```

## CLI

```text
bawley pull <model>        Pull a GGUF from the catalog, Hugging Face, or URL
bawley list  (ls)          List installed models
bawley info  (show)        Show model metadata, geometry, and chat template
bawley alias (cp)          Create a zero-copy alias for an installed model
bawley rm <model>          Remove a model from the local store
bawley chat <model>        Interactive multi-turn chat
bawley run <model>         Single-shot generation (--kv-precision, --speculative-lookup)
bawley embed <model>       Compute L2-normalized embeddings (--json, --raw)
bawley serve               Start the local HTTP API server (--decode-slots, --memory-budget)
bawley ps                  Show models loaded in a running server
bawley unload (stop)       Unload a model (or all idle models) from a running server
bawley doctor              Check chip, memory, Metal status, and local store
```

Every command supports `--json`. See [docs/reference.md](docs/reference.md) for `inspect`, `import`, `pack`, `plan`, `verify`, `bench`, `stats`, `cache`, and the full HTTP route table.

## Benchmarks

Paired ABBA measurements on MacBook Air M3 (8 GB) against `llama.cpp` `b11695` (`512` input / `256` output tokens, context `2048`, identical artifacts and token IDs):

| Model | Quant | Decode (Bawley vs. llama.cpp) | Warm TTFT (Bawley vs. llama.cpp) |
| --- | --- | --- | --- |
| Qwen3.5 0.8B | `Q4_K_M` | 112.7 vs. 110.8 tok/s (**1.02×**) | 268 vs. 279 ms (**0.96×**) |
| Qwen3.5 2B | `Q4_K_M` | 58.4 vs. 57.6 tok/s (**1.02×**) | 622 vs. 621 ms (**1.00×**) |
| Qwen3.5 2B | `Q8_0` | 40.5 vs. 40.6 tok/s (**1.00×**) | 585 vs. 588 ms (**0.99×**) |
| Qwen3 1.7B | `Q8_0` | **0.99×** paired | 588 vs. 559 ms (1.05×) |
| Gemma 3 1B | `Q8_0` | 74.2 tok/s (**1.07×** median) | 301 vs. 289 ms (1.04×) |
| Gemma 3 1B | `Q4_0` | 95.3 vs. 102.0 tok/s (0.93×) | 312 vs. 287 ms (1.09×) |
| Llama 3.2 1B | `Q4_K_M` | 88.5 vs. 88.0 tok/s (**1.07×** paired) | 482 vs. 400 ms (1.10×) |

All records above are locally-calibrated on M3 8 GB (engineering build; nothing is certified). Raw records and workload measurements (concurrent batching, prefix caching, speculative decoding, partial GPU residency) are in [benchmarks/results/8gb/](benchmarks/results/8gb/) and [docs/reference.md](docs/reference.md).

## Documentation

- [Technical Reference](docs/reference.md) — full CLI, HTTP API, quantization, runtime features, and repository layout
- [Architecture Decisions](docs/adr/) — design contracts and engine ADRs
- [Certification Matrix](docs/certification-matrix.md) — capability status and test evidence
- [Benchmarks](benchmarks/README.md) — benchmark protocol and comparison rules

## Development

```bash
scripts/test.sh                                         # fmt, clippy, and all 588 tests
scripts/verify-harnesses.sh path/to/model.gguf 3GiB     # live Metal CLI + API suite
scripts/package-macos.sh                                # standalone arm64 release tarball
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are governed by their own licenses.
