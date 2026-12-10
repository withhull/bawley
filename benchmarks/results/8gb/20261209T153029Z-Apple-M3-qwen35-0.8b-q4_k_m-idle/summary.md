# Baseline: Qwen3.5-0.8B-Q4_K_M.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: AC Power, memory 8589934592 B
- bawley `34029a3ba2ab` (dirty tree: False), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `Qwen3.5-0.8B-Q4_K_M.gguf`, 549698976 B, sha256 `ac7c9d7a1b3e3695bb3bd50f8ceaa97f9c93e99ccc3d3d1a620301b6dd6d3d86`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | ok | 2141 MiB | 0 MiB | 279 ms | 99.35 | 110.99 | 809 ms | 817 MiB |
| 1 | B | llama-metal | ok | 2523 MiB | 0 MiB | 297 ms | 79.96 | 87.83 | 753 ms | 242 MiB |
| 2 | A | llama-metal | ok | 2429 MiB | -8 MiB | 302 ms | 78.22 | 85.87 | 619 ms | 243 MiB |
| 2 | B | bawleycore-metal | ok | 2366 MiB | 0 MiB | 282 ms | 101.05 | 113.31 | 752 ms | 815 MiB |
| 3 | A | bawleycore-metal | ok | 2463 MiB | 0 MiB | 276 ms | 101.02 | 112.95 | 713 ms | 815 MiB |
| 3 | B | llama-metal | ok | 2460 MiB | -8 MiB | 298 ms | 76.93 | 84.19 | 650 ms | 240 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 279 ms | 101.02 | 112.95 | 815 MiB |
| llama-metal | 3 | 298 ms | 78.22 | 85.87 | 242 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 1.320 over 3 paired rounds (1.264, 1.320, 1.342)
- warm TTFT ratio (higher = slower prefill): median 0.94 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 1820.78 ± 20.63 | MTL,BLAS |
| tg256 | 108.99 ± 0.22 | MTL,BLAS |
- `/usr/bin/time -l`: 737984512  maximum resident set size
- `/usr/bin/time -l`: 238552504  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/Qwen3.5-0.8B-Q4_K_M.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
