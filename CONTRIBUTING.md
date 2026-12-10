# Contributing to Bawley

Thank you for your interest in contributing to Bawley!

## Prerequisites

- macOS on Apple Silicon (`arm64`)
- Xcode Command Line Tools (`xcode-select --install`)
- Rust `1.96` (pinned in [rust-toolchain.toml](rust-toolchain.toml))

## Build & Test

```bash
scripts/build.sh    # cargo build --workspace + native ABI check
scripts/test.sh     # rustfmt, clippy -D warnings, and full workspace + Metal test suite
scripts/demo.sh     # end-to-end smoke run on a generated fixture
```

To run reference comparisons against pinned `llama.cpp`:

```bash
scripts/fetch-llama.sh
export BAWLEY_LLAMA_LIB="$PWD/.deps/llama/libbawley_llama.dylib"
```

## Guidelines

- Keep `scripts/test.sh` passing before opening a pull request (`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and all tests).
- Never vendor third-party model weights, secrets, or `llama.cpp` source files into the repository.
- Maintain strict same-profile execution: never silently drop experts, truncate context, substitute precision, or fall back remotely.
- Use typed `bawley_manifest::ErrorCode` errors in library crates rather than untyped error strings.
- Validate untrusted input (GGUF headers, HTTP requests, IPC frames) with checked arithmetic before allocation.
