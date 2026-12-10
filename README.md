# Bawley

Run Gemma 4, GPT-OSS, Qwen3.5 / 3.6 / 4, DeepSeek-V3 / V3.2 / V4 / V4.1 / R1, GLM-4.7 / GLM-5 / GLM-5.3, MiniMax-M2.5 / M3, Inkling 2, Kimi-K2, and other open-weight models locally on Apple Silicon Macs with a native Metal engine.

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

Run `bawley pull --list` to see all 27 built-in catalog tags, or pull any Hugging Face GGUF directly (`bawley pull org/repo:file.gguf`).

| Tag | Family | Quant | Size | Command |
| --- | --- | --- | --- | --- |
| `gemma4:e2b` | Gemma 4 (PLE) | `Q4_K_M` | ~3.1 GiB | `bawley pull gemma4:e2b` |
| `gemma4:e4b` | Gemma 4 (PLE) | `Q4_K_M` | ~5.3 GiB | `bawley pull gemma4:e4b` |
| `gemma4:26b-a4b` | Gemma 4 MoE | `UD-Q4_K_M` | ~16.8 GiB | `bawley pull gemma4:26b-a4b` |
| `gemma4:31b` | Gemma 4 Dense | `Q4_K_M` | ~18.7 GiB | `bawley pull gemma4:31b` |
| `gpt-oss:20b` | GPT-OSS MoE | `Q4_K_M` | ~11.6 GiB | `bawley pull gpt-oss:20b` |
| `gpt-oss:120b` | GPT-OSS MoE | `Q4_K_M` | ~63 GiB | `bawley pull gpt-oss:120b` |
| `qwen3.5:0.8b` | Qwen3.5 | `Q4_K_M` | ~524 MiB | `bawley pull qwen3.5:0.8b` |
| `qwen3.5:2b` | Qwen3.5 | `Q4_K_M` | ~1.2 GiB | `bawley pull qwen3.5:2b` |
| `qwen3.5:4b` | Qwen3.5 | `Q4_K_M` | ~2.7 GiB | `bawley pull qwen3.5:4b` |
| `qwen3.5:9b` | Qwen3.5 | `Q4_K_M` | ~5.7 GiB | `bawley pull qwen3.5:9b` |
| `qwen3.5:35b-a3b` | Qwen3.5 MoE | `Q4_K_M` | ~21 GiB | `bawley pull qwen3.5:35b-a3b` |
| `qwen3.6:35b-a3b` | Qwen3.6 MoE | `UD-Q4_K_M` | ~21 GiB | `bawley pull qwen3.6:35b-a3b` |
| `qwen3:4b-thinking` | Qwen3 Thinking | `Q4_K_M` | ~2.5 GiB | `bawley pull qwen3:4b-thinking` |
| `qwen3-coder:30b` | Qwen3-Coder MoE | `Q4_K_M` | ~18.6 GiB | `bawley pull qwen3-coder:30b` |
| `deepseek-r1:14b` | DeepSeek-R1 Thinking | `Q4_K_M` | ~9.0 GiB | `bawley pull deepseek-r1:14b` |
| `glm4.7:flash` | GLM-4.7-Flash MLA MoE | `Q4_K_M` | ~18 GiB | `bawley pull glm4.7:flash` |
| `minimax-m2.5` | MiniMax-M2.5 MoE | `Q4_K_M` | sharded | `bawley pull minimax-m2.5` |

Supported architectures: `gemma4`, `gpt-oss`, `deepseek4` (DeepSeek-V4 Sinkhorn mHC + CSA/LID + HCA), `deepseek41` (DeepSeek-V4.1-Flash lagged Sinkhorn mHC + shared compressed KV + off-GPU Engram PLE), `deepseek32` (DeepSeek-V3.2 DSA MLA), `deepseek2` (DeepSeek-V3/R1, GLM-4.7-Flash, Kimi-K2 MLA), `glm5-next` (GLM-5.3-Flash Sinkhorn mHC + KDA + K-Pool DSA MLA), `glm-dsa` (GLM-5 / 5.1 / 5.2 DSA MLA), `minimax-m2` (MiniMax-M2/M2.5/M2.7), `minimax-m3` (MiniMax-M3 MSA), `inkling2` & `inkling2_loop` (Inkling 2 / Looped Inkling 2 AttnRes ShortConv SiTU-MoE), `qwen4exp`, `qwen35`, `qwen35moe`, `qwen3`, `qwen3moe`, `qwen2`, `qwen2moe`, `deepseek`, `glm4`, `glm4moe`, `gemma3`, `llama`, and dedicated bidirectional embedding encoders (`bert`, `nomic-bert`).  
Supported quantizations: `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, and `MXFP4` on Metal (plus off-GPU `F8_E4M3` / host-streamed PLE/Engram tables for `gemma4`, `qwen4exp`, and `deepseek41`), single-file and multi-shard GGUF (`-00001-of-0000N.gguf`), and multimodal `mmproj` vision projectors.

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
