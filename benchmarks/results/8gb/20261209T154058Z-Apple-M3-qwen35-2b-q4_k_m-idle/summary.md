# Baseline: Qwen3.5-2B-Q4_K_M.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: AC Power, memory 8589934592 B
- bawley `34029a3ba2ab` (dirty tree: False), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `Qwen3.5-2B-Q4_K_M.gguf`, 1280835840 B, sha256 `aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | ok | 2397 MiB | 0 MiB | 660 ms | 49.12 | 56.02 | 1562 ms | 1556 MiB |
| 1 | B | llama-metal | ok | 3232 MiB | 0 MiB | 650 ms | 44.55 | 50.05 | 1560 ms | 247 MiB |
| 2 | A | llama-metal | ok | 2648 MiB | 0 MiB | 647 ms | 44.79 | 50.33 | 1005 ms | 248 MiB |
| 2 | B | bawleycore-metal | ok | 3018 MiB | 0 MiB | 733 ms | 48.80 | 56.51 | 1578 ms | 1555 MiB |
| 3 | A | bawleycore-metal | ok | 2988 MiB | 0 MiB | 768 ms | 47.76 | 55.53 | 1323 ms | 1556 MiB |
| 3 | B | llama-metal | ok | 2963 MiB | 0 MiB | 750 ms | 43.17 | 49.25 | 1212 ms | 248 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 733 ms | 48.80 | 56.02 | 1556 MiB |
| llama-metal | 3 | 650 ms | 44.55 | 50.05 | 248 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 1.123 over 3 paired rounds (1.119, 1.123, 1.128)
- warm TTFT ratio (higher = slower prefill): median 1.02 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 738.09 ± 23.73 | MTL,BLAS |
| tg256 | 15.98 ± 8.47 | MTL,BLAS |
- `/usr/bin/time -l`: 1379532800  maximum resident set size
- `/usr/bin/time -l`: 251545520  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/Qwen3.5-2B-Q4_K_M.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
