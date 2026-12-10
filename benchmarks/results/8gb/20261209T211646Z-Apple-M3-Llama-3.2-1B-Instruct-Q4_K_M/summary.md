# Baseline: Llama-3.2-1B-Instruct-Q4_K_M.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: Battery Power, memory 8589934592 B
- bawley `8dccbad97bc9` (dirty tree: True), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `Llama-3.2-1B-Instruct-Q4_K_M.gguf`, 807694464 B, sha256 `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | discarded-swap | 1579 MiB | 165 MiB | n/a | n/a | n/a | n/a | n/a |
| 1 | A | bawleycore-metal | ok | 2166 MiB | -16 MiB | 434 ms | 81.49 | 94.20 | 1289 ms | 1068 MiB |
| 1 | B | llama-metal | ok | 2380 MiB | 0 MiB | 396 ms | 77.71 | 88.00 | 1332 ms | 225 MiB |
| 2 | A | llama-metal | ok | 2067 MiB | -8 MiB | 400 ms | 78.53 | 89.20 | 716 ms | 229 MiB |
| 2 | B | bawleycore-metal | ok | 2125 MiB | -32 MiB | 482 ms | 75.22 | 87.50 | 1083 ms | 1068 MiB |
| 3 | A | bawleycore-metal | discarded-swap | 1992 MiB | 190 MiB | n/a | n/a | n/a | n/a | n/a |
| 3 | A | bawleycore-metal | ok | 2721 MiB | -48 MiB | 585 ms | 73.80 | 88.49 | 1168 ms | 1069 MiB |
| 3 | B | llama-metal | ok | 2774 MiB | -192 MiB | 553 ms | 67.93 | 79.32 | 1205 ms | 225 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 482 ms | 75.22 | 88.49 | 1068 MiB |
| llama-metal | 3 | 400 ms | 77.71 | 88.00 | 225 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 1.070 over 3 paired rounds (1.070, 0.981, 1.116)
- warm TTFT ratio (higher = slower prefill): median 1.10 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 1235.78 ± 33.43 | MTL,BLAS |
| tg256 | 63.32 ± 2.36 | MTL,BLAS |
- `/usr/bin/time -l`: 910524416  maximum resident set size
- `/usr/bin/time -l`: 198870528  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/Llama-3.2-1B-Instruct-Q4_K_M.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
