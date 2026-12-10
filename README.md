# Bawley

Run Qwen, DeepSeek, GLM, Llama, Gemma, Mistral, and other open-weight models locally on Apple Silicon Macs with a native Metal engine.

Website: [bawley.run](https://bawley.run)

## Install

Requires macOS on Apple Silicon (`arm64`).

### Install script

```bash
curl -fsSL https://bawley.run/install.sh | sh
```

### Homebrew

```bash
brew install withhull/tap/bawley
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

## Coding Agents

Connect Claude Code, Codex CLI, Hull Code, or OpenCode directly to a local model with `bawley launch`:

```bash
bawley launch claude --model qwen3.5:9b      # Claude Code (/v1/messages)
bawley launch codex --model qwen3.5:9b       # Codex CLI (/v1/responses)
bawley launch hull --model qwen3.5:9b        # Hull Code (/v1/chat/completions)
bawley launch opencode --model qwen3.5:9b    # OpenCode (/v1/chat/completions)
```

Pass `--config` to write the tool's configuration without starting it:

```bash
bawley launch codex --config --model qwen3.5:9b
```

## Models

Run `bawley pull --list` to see all 33 built-in catalog tags, or pull any Hugging Face GGUF directly (`bawley pull org/repo:file.gguf`).

| Tag | Family | Quant | Size | Command |
| --- | --- | --- | --- | --- |
| `qwen3.5:0.8b` | Qwen3.5 | `Q4_K_M` | ~524 MiB | `bawley pull qwen3.5:0.8b` |
| `qwen3.5:2b` | Qwen3.5 | `Q4_K_M` | ~1.2 GiB | `bawley pull qwen3.5:2b` |
| `qwen3.5:4b` | Qwen3.5 | `Q4_K_M` | ~2.7 GiB | `bawley pull qwen3.5:4b` |
| `qwen3.5:9b` | Qwen3.5 | `Q4_K_M` | ~5.7 GiB | `bawley pull qwen3.5:9b` |
| `qwen3.5:35b-a3b` | Qwen3.5 MoE | `Q4_K_M` | ~21 GiB | `bawley pull qwen3.5:35b-a3b` |
| `qwen3.6:35b-a3b` | Qwen3.6 MoE | `Q4_K_M` | ~21 GiB | `bawley pull qwen3.6:35b-a3b` |
| `qwen3:4b-thinking` | Qwen3 Thinking | `Q4_K_M` | ~2.5 GiB | `bawley pull qwen3:4b-thinking` |
| `qwen3-coder:30b` | Qwen3-Coder MoE | `Q4_K_M` | ~18.6 GiB | `bawley pull qwen3-coder:30b` |
| `qwen2.5-coder:7b` | Qwen2.5-Coder | `Q4_K_M` | ~4.7 GiB | `bawley pull qwen2.5-coder:7b` |
| `deepseek-r1:7b` | DeepSeek-R1 Thinking | `Q4_K_M` | ~4.7 GiB | `bawley pull deepseek-r1:7b` |
| `deepseek-r1:14b` | DeepSeek-R1 Thinking | `Q4_K_M` | ~9.0 GiB | `bawley pull deepseek-r1:14b` |
| `glm4:9b` | GLM-4 | `Q4_K_M` | ~5.7 GiB | `bawley pull glm4:9b` |
| `glm-z1:9b` | GLM-Z1 Thinking | `Q4_K_M` | ~5.7 GiB | `bawley pull glm-z1:9b` |
| `gemma3:4b` | Gemma 3 | `Q4_K_M` | ~2.5 GiB | `bawley pull gemma3:4b` |
| `llama3.2:3b` | Llama 3.2 | `Q4_K_M` | ~1.9 GiB | `bawley pull llama3.2:3b` |
| `mistral:7b` | Mistral | `Q4_K_M` | ~4.4 GiB | `bawley pull mistral:7b` |

Supported architectures: `qwen2`, `qwen2moe`, `qwen3`, `qwen3moe`, `qwen35`, `qwen35moe`, `qwen4exp`, `deepseek` (DeepSeek-MoE + DeepSeek-R1-Distill via `qwen2`/`llama`), `glm4`, `glm4moe`, `gemma3`, and `llama` (Llama / Mistral).  
Supported quantizations: `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_K`, `Q6_K` on Metal (plus off-GPU `F8_E4M3` for `qwen4exp` PLE tables), single-file and multi-shard GGUF (`-00001-of-0000N.gguf`).

## API

`bawley serve` listens on `127.0.0.1:8378` by default and writes a `0600` API token to `~/Library/Application Support/Bawley/control/api-token`. Pass `--no-auth` on loopback for local tools that do not send a token.

**OpenAI SDK & Codex CLI** (`/v1/responses`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models`):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8378/v1"
export OPENAI_API_KEY="$(cat "$HOME/Library/Application Support/Bawley/control/api-token")"
```

**Anthropic SDK / Claude Code** (`/v1/messages`, `/v1/messages/count_tokens`):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8378"
export ANTHROPIC_AUTH_TOKEN="$(cat "$HOME/Library/Application Support/Bawley/control/api-token")"
export ANTHROPIC_API_KEY=""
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
bawley launch [tool]       Configure and launch claude, codex, hull, or opencode against Bawley
bawley ps                  Show models loaded in a running server
bawley unload (stop)       Unload a model (or all idle models) from a running server
bawley doctor              Check chip, memory, Metal status, and local store
```

Every command supports `--json`. See [docs/reference.md](docs/reference.md) for the full CLI and HTTP route table.

## Documentation

- [Technical Reference](docs/reference.md) — full CLI, HTTP API, architectures, quantizations, and runtime options
- [Benchmarks](benchmarks/README.md) — reproducible benchmark harness and verification protocol
- [Contributing](CONTRIBUTING.md) — building from source, testing, and submitting pull requests

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are governed by their own licenses.
