# Baseline: gemma-3-1b-it-Q4_0.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: AC Power, memory 8589934592 B
- bawley `34029a3ba2ab` (dirty tree: False), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `gemma-3-1b-it-Q4_0.gguf`, 721918496 B, sha256 `27ee88e03be02e9ba73def9a819d570d8ad73716e50769e87f374ae394b0276e`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | ok | 2110 MiB | 0 MiB | 327 ms | 81.57 | 90.71 | 857 ms | 941 MiB |
| 1 | B | llama-metal | ok | 2417 MiB | 0 MiB | 303 ms | 72.79 | 79.39 | 725 ms | 199 MiB |
| 2 | A | llama-metal | ok | 2243 MiB | 0 MiB | 299 ms | 73.50 | 80.13 | 641 ms | 200 MiB |
| 2 | B | bawleycore-metal | ok | 2426 MiB | 0 MiB | 322 ms | 82.47 | 91.66 | 763 ms | 941 MiB |
| 3 | A | bawleycore-metal | ok | 2407 MiB | 0 MiB | 330 ms | 81.50 | 90.73 | 780 ms | 941 MiB |
| 3 | B | llama-metal | ok | 2410 MiB | 0 MiB | 318 ms | 73.05 | 80.06 | 640 ms | 199 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 327 ms | 81.57 | 90.73 | 941 MiB |
| llama-metal | 3 | 303 ms | 73.05 | 80.06 | 199 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 1.143 over 3 paired rounds (1.143, 1.144, 1.133)
- warm TTFT ratio (higher = slower prefill): median 1.07 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 1711.71 ± 53.00 | MTL,BLAS |
| tg256 | 40.64 ± 14.77 | MTL,BLAS |
- `/usr/bin/time -l`: 886145024  maximum resident set size
- `/usr/bin/time -l`: 179291600  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/gemma-3-1b-it-Q4_0.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
