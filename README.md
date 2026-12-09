# Chine

Run Qwen, Llama, Gemma, Mistral, and other open-weight models locally on Apple Silicon Macs with a native Metal engine.

## Install

Requires macOS on Apple Silicon (`arm64`) with Xcode Command Line Tools and Rust `1.96` ([rust-toolchain.toml](rust-toolchain.toml)).

### Build from source

```bash
git clone https://github.com/withhull/chine.git
cd chine
cargo build --release -p chine-cli
```

### Homebrew

```bash
brew install --HEAD ./packaging/chine.rb
```

## Quickstart

```bash
# Pull a model (SHA-256 verified)
chine pull qwen3.5:2b

# Interactive terminal chat
chine chat qwen3.5:2b

# Single-shot generation (installed tag or local .gguf file)
chine run qwen3.5:2b --prompt "Explain Metal command buffers in two sentences."
chine run ./model.gguf --prompt "Hello"

# Generate embeddings
chine embed qwen3.5:2b --input "Paris is the capital of France."

# Start the local API server
chine serve
```

## Models

Run `chine pull --list` to see built-in catalog tags, or pull any Hugging Face GGUF directly (`chine pull org/repo:file.gguf`).

| Tag | Family | Quant | Size | Command |
| --- | --- | --- | --- | --- |
| `qwen3:0.6b` | Qwen3 | `Q8_0` | ~610 MiB | `chine pull qwen3:0.6b` |
| `qwen3:1.7b` | Qwen3 | `Q8_0` | ~1.7 GiB | `chine pull qwen3:1.7b` |
| `qwen3.5:0.8b` | Qwen3.5 | `Q4_K_M` | ~524 MiB | `chine pull qwen3.5:0.8b` |
| `qwen3.5:2b` | Qwen3.5 | `Q4_K_M` | ~1.2 GiB | `chine pull qwen3.5:2b` |
| `gemma3:1b` | Gemma 3 | `Q4_0` | ~688 MiB | `chine pull gemma3:1b` |
| `llama3.2:1b` | Llama 3.2 | `Q4_K_M` | ~770 MiB | `chine pull llama3.2:1b` |
| `llama3.2:3b` | Llama 3.2 | `Q4_K_M` | ~1.9 GiB | `chine pull llama3.2:3b` |

Supported architectures: `qwen3`, `qwen35`, `gemma3`, `llama` (Llama / Mistral / DeepSeek-Llama), `qwen2`, and `qwen3moe`.  
Supported Metal quantizations: `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K`.

## API

`chine serve` listens on `127.0.0.1:8378` by default and writes a `0600` API token to `~/Library/Application Support/Chine/control/api-token`. Pass `--no-auth` on loopback for local tools that do not send a token.

**OpenAI SDK** (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8378/v1"
export OPENAI_API_KEY="$(cat "$HOME/Library/Application Support/Chine/control/api-token")"
```

**Anthropic SDK / Claude Code** (`/v1/messages` with tool use and SSE):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8378"
export ANTHROPIC_AUTH_TOKEN="$(cat "$HOME/Library/Application Support/Chine/control/api-token")"
```

**Ollama clients / Open WebUI / Continue.dev** (`/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/ps`, `/api/show`):

```bash
chine serve --port 11434 --no-auth
export OLLAMA_HOST="http://127.0.0.1:11434"
```

## CLI

```text
chine pull <model>        Pull a GGUF from the catalog, Hugging Face, or URL
chine list  (ls)          List installed models
chine info  (show)        Show model metadata, geometry, and chat template
chine alias (cp)          Create a zero-copy alias for an installed model
chine rm <model>          Remove a model from the local store
chine chat <model>        Interactive multi-turn chat
chine run <model>         Single-shot generation (--kv-precision, --speculative-lookup)
chine embed <model>       Compute L2-normalized embeddings (--json, --raw)
chine serve               Start the local HTTP API server (--decode-slots, --memory-budget)
chine ps                  Show models loaded in a running server
chine unload (stop)       Unload a model (or all idle models) from a running server
chine doctor              Check chip, memory, Metal status, and local store
```

Every command supports `--json`. See [docs/reference.md](docs/reference.md) for `inspect`, `import`, `pack`, `plan`, `verify`, `bench`, `stats`, `cache`, and the full HTTP route table.

## Benchmarks

Paired ABBA measurements on MacBook Air M3 (8 GB) against `llama.cpp` `b11695` (`512` input / `256` output tokens, context `2048`, identical artifacts and token IDs):

| Model | Quant | Decode (Chine vs. llama.cpp) | Warm TTFT (Chine vs. llama.cpp) |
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
