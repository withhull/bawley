#!/bin/sh
# Multi-tier Apple Silicon paired benchmark runner (BawleyCore Metal vs. pinned llama.cpp).
#
# Automatically detects the host Mac's chip and unified memory tier (8 GB, 16 GB,
# 24 GB, 32 GB, 48 GB, 64 GB+) and runs paired standard-v1 benchmarks plus optional
# external-draft (`--draft-model`) and KV-precision (`q8_0`) sweeps without
# fabricating or extrapolating results across tiers.
#
# Usage:
#   scripts/bench-multitier.sh <model.gguf> [--draft <draft.gguf>] [--context 4096] [--kv f16|q8_0] [--reps 5]
#
# Environment:
#   BAWLEY_BIN          Path to bawley binary (default: ./target/release/bawley or PATH `bawley`)
#   BAWLEY_LLAMA_LIB    Optional path to pinned libbawley_llamaref.dylib for paired comparison
#   BAWLEY_BENCH_OUT    Directory for JSON benchmark records (default: ./bench-multitier-out)
set -eu

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <model.gguf> [--draft <draft.gguf>] [--context N] [--kv f16|q8_0] [--reps N]" >&2
    exit 2
fi

MODEL="$1"
shift
DRAFT=""
CONTEXT="4096"
KV="f16"
REPS="5"
INPUT_TOKS="512"
OUTPUT_TOKS="128"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --draft) DRAFT="$2"; shift 2 ;;
        --context) CONTEXT="$2"; shift 2 ;;
        --kv) KV="$2"; shift 2 ;;
        --reps) REPS="$2"; shift 2 ;;
        --input) INPUT_TOKS="$2"; shift 2 ;;
        --output) OUTPUT_TOKS="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

BAWLEY="${BAWLEY_BIN:-}"
if [ -z "$BAWLEY" ]; then
    if [ -x "./target/release/bawley" ]; then
        BAWLEY="./target/release/bawley"
    else
        BAWLEY="bawley"
    fi
fi

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB="$((RAM_BYTES / 1073741824))"
OUT_DIR="${BAWLEY_BENCH_OUT:-./bench-multitier-out}"
mkdir -p "$OUT_DIR"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE_NAME="$(basename "$MODEL" .gguf)"
REPORT="${OUT_DIR}/${STAMP}-${BASE_NAME}-${RAM_GB}gb-${KV}.json"

echo "=== Bawley Multi-Tier Benchmark ==="
echo "Host:    ${CHIP} (${RAM_GB} GiB unified memory)"
echo "Model:   ${MODEL}"
echo "Config:  context=${CONTEXT}, input=${INPUT_TOKS}, output=${OUTPUT_TOKS}, kv=${KV}, reps=${REPS}"
if [ -n "$DRAFT" ]; then
    echo "Draft:   ${DRAFT}"
fi

echo "--- [1/3] BawleyCore Metal baseline ---"
"$BAWLEY" bench "$MODEL" \
    --engine bawleycore --kernels metal \
    --kv-precision "$KV" \
    --context "$CONTEXT" \
    --input "$INPUT_TOKS" --output "$OUTPUT_TOKS" \
    --repetitions "$REPS" \
    --ignore-eos --json > "${REPORT%.json}.bawley.json"

if [ -n "$DRAFT" ]; then
    echo "--- [2/3] BawleyCore Metal + external draft model ---"
    "$BAWLEY" bench "$MODEL" \
        --engine bawleycore --kernels metal \
        --kv-precision "$KV" \
        --draft-model "$DRAFT" \
        --context "$CONTEXT" \
        --input "$INPUT_TOKS" --output "$OUTPUT_TOKS" \
        --repetitions "$REPS" \
        --ignore-eos --json > "${REPORT%.json}.bawley-draft.json"
else
    echo "--- [2/3] BawleyCore Metal + universal lookup speculation ---"
    "$BAWLEY" bench "$MODEL" \
        --engine bawleycore --kernels metal \
        --kv-precision "$KV" \
        --speculative-lookup \
        --context "$CONTEXT" \
        --input "$INPUT_TOKS" --output "$OUTPUT_TOKS" \
        --repetitions "$REPS" \
        --ignore-eos --json > "${REPORT%.json}.bawley-lookup.json"
fi

if [ -n "${BAWLEY_LLAMA_LIB:-}" ] && [ -f "${BAWLEY_LLAMA_LIB}" ]; then
    echo "--- [3/3] Pinned llama.cpp Metal reference baseline ---"
    "$BAWLEY" bench "$MODEL" \
        --engine llama --gpu-layers 999 \
        --kv-precision "$KV" \
        --context "$CONTEXT" \
        --input "$INPUT_TOKS" --output "$OUTPUT_TOKS" \
        --repetitions "$REPS" \
        --ignore-eos --json > "${REPORT%.json}.llama.json"
else
    echo "--- [3/3] Skipping llama.cpp baseline (set BAWLEY_LLAMA_LIB via scripts/fetch-llama.sh) ---"
fi

echo "Records written under: ${OUT_DIR}/"
