# Baseline: Qwen3-1.7B-Q8_0.gguf on Apple M3 (8gb)

Label: **locally-calibrated** (measured on this machine; thermals and background load uncontrolled). Not a claim; see `docs/claims.md`.

- macOS 27.0.1 (26A434), power: AC Power, memory 8589934592 B
- bawley `34029a3ba2ab` (dirty tree: False), llama.cpp b11695 (pinned, scripts/fetch-llama.sh)
- artifact `Qwen3-1.7B-Q8_0.gguf`, 1834426016 B, sha256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`
- shape: 512 in / 256 out, 3 repetitions per invocation, context 2048, 3 ABBA rounds; frozen synthetic token ids (standard-v1), identical for both harness engines
- warm = repetitions 2..n of an invocation; cold-load = repetition 1 (includes worker spawn + model load; page cache uncontrolled)

## Runs (ABBA order)

| round | slot | engine | status | reclaimable before | swap delta | warm TTFT | warm e2e tok/s | warm decode tok/s | cold-load TTFT | footprint peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | bawleycore-metal | discarded-swap | 1998 MiB | 445 MiB | n/a | n/a | n/a | n/a | n/a |
| 1 | A | bawleycore-metal | ok | 3361 MiB | -8 MiB | 1211 ms | 33.13 | 39.12 | 2180 ms | 2236 MiB |
| 1 | B | llama-metal | ok | 3327 MiB | -8 MiB | 1461 ms | 29.37 | 35.20 | 1989 ms | 381 MiB |
| 2 | A | llama-metal | ok | 2888 MiB | 0 MiB | 1250 ms | 25.36 | 28.84 | 1045 ms | 382 MiB |
| 2 | B | bawleycore-metal | discarded-swap | 3071 MiB | 182 MiB | n/a | n/a | n/a | n/a | n/a |
| 2 | B | bawleycore-metal | ok | 3147 MiB | -8 MiB | 1387 ms | 32.07 | 37.30 | 2272 ms | 2236 MiB |
| 3 | A | bawleycore-metal | ok | 3418 MiB | -8 MiB | 1530 ms | 23.99 | 27.90 | 1988 ms | 2236 MiB |
| 3 | B | llama-metal | ok | 3366 MiB | 0 MiB | 1407 ms | 24.82 | 28.64 | 2010 ms | 381 MiB |

## Medians across valid rounds

| engine | rounds | warm TTFT | warm e2e tok/s | warm decode tok/s | footprint peak |
| --- | --- | --- | --- | --- | --- |
| bawleycore-metal | 3 | 1387 ms | 32.07 | 37.30 | 2236 MiB |
| llama-metal | 3 | 1407 ms | 25.36 | 28.84 | 381 MiB |

## Paired ratios (BawleyCore / llama.cpp, same round)

- warm decode tok/s ratio: median 1.111 over 3 paired rounds (1.111, 1.293, 0.974)
- warm TTFT ratio (higher = slower prefill): median 1.09 over 3 paired rounds

## Vendor tool: pinned llama-bench (own prompt tokens; not identity-matched)

| test | tokens/s (avg ± stddev) | backend |
| --- | --- | --- |
| pp512 | 610.86 ± 36.38 | MTL,BLAS |
| tg256 | 28.27 ± 0.22 | MTL,BLAS |
- `/usr/bin/time -l`: 1950105600  maximum resident set size
- `/usr/bin/time -l`: 235948192  peak memory footprint

## MLX

available: False — mlx 0.32.4, mlx-lm 0.32.2; mlx-lm cannot load the identical GGUF artifact (NotADirectoryError: [Errno 20] Not a directory: 'artifacts-local/Qwen3-1.7B-Q8_0.gguf/config.json'); an MLX-format conversion would be a different artifact, so no MLX row is recorded
