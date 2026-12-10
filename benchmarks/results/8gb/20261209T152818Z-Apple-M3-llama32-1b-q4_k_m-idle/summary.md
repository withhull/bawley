# Baseline: Llama-3.2-1B-Instruct-Q4_K_M.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: AC Power, memory 8589934592 B
- bawley `34029a3ba2ab` (dirty tree: False), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `Llama-3.2-1B-Instruct-Q4_K_M.gguf`, 807694464 B, sha256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | ok | 2088 MiB | 0 MiB | 543 ms | 63.15 | 72.63 | 1362 ms | 1068 MiB |
| 1 | B | llama-metal | ok | 2583 MiB | 0 MiB | 407 ms | 77.03 | 87.49 | 1071 ms | 225 MiB |
| 2 | A | llama-metal | ok | 2474 MiB | 0 MiB | 409 ms | 76.75 | 87.19 | 682 ms | 227 MiB |
| 2 | B | bawleycore-metal | ok | 2547 MiB | 0 MiB | 545 ms | 63.14 | 72.68 | 1039 ms | 1068 MiB |
| 3 | A | bawleycore-metal | ok | 2588 MiB | 0 MiB | 536 ms | 63.21 | 72.57 | 1067 ms | 1068 MiB |
| 3 | B | llama-metal | ok | 2524 MiB | 0 MiB | 404 ms | 77.07 | 87.44 | 761 ms | 224 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 543 ms | 63.15 | 72.63 | 1068 MiB |
| llama-metal | 3 | 407 ms | 77.03 | 87.44 | 225 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 0.830 over 3 paired rounds (0.830, 0.834, 0.830)
- warm TTFT ratio (higher = slower prefill): median 1.33 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 1270.04 ± 26.97 | MTL,BLAS |
| tg256 | 96.14 ± 1.76 | MTL,BLAS |
- `/usr/bin/time -l`: 958939136  maximum resident set size
- `/usr/bin/time -l`: 199149032  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/Llama-3.2-1B-Instruct-Q4_K_M.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
