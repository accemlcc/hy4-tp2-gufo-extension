# Hy4 Flash benchmarks

turboderp's EXL3 `sc_4.00bpw` (8-bit EXL3 Engram) with AngelSlim's `DFly2-B6`
drafter, on AMD Strix Halo `gfx1151`, 128 GB unified memory. Measured through
`gufo serve llm` with Gufo's `model-bench`: greedy, thinking off, one timed run per cell after
a warm-up. The settings are in [bench.json](artifacts/bench.json) and the full
results in [benchmarks.json](benchmarks.json). There is no llama.cpp reference.

Earlier measurements of other builds are in [../BENCHMARKS.md](../BENCHMARKS.md).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

| Depth (tokens) | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 4,096 | 786 | 21.1 |
| 8,192 | 783 | 21.1 |
| 16,384 | 759 | 21.0 |
| 32,768 | 726 | 20.8 |

## Single user, DFly2-B6

Mixed is prose; repetitive copies a passage of the prompt, the best case for
drafting.

| Depth (tokens) | Decode, mixed (tok/s) | Decode, repetitive (tok/s) |
| ---: | ---: | ---: |
| 4,096 | 28.6 | 57.4 |
| 8,192 | 27.8 | 56.0 |
| 16,384 | 25.6 | 56.2 |
| 32,768 | 23.9 | 48.6 |

## Multiple users, autoregressive

The same prompt and reply lengths, context 4,096 per user. Every session is
prefilled before the timed decoding; rates are summed over the users.

| Users | Decode, all users (tok/s) |
| ---: | ---: |
| 1 | 21.1 |
| 2 | 34.9 |
| 4 | 61.4 |
| 6 | 80.9 |
| 8 | 99.1 |

## Multiple users, DFly2-B6

| Users | Mixed, all users (tok/s) | Repetitive, all users (tok/s) |
| ---: | ---: | ---: |
| 1 | 24.6 | 57.4 |
| 2 | 38.1 | 62.9 |
| 4 | 33.5 | 69.0 |
| 6 | 80.6 | 59.1 |
| 8 | 98.8 | 74.8 |

With 3 or more users, `DFly2-B6` on EXL3 can be slower than no drafter: drafts
make passes longer than 8 tokens, which the EXL3 kernels decode slowly. At 4
users on prose it gives 33.5 tok/s instead of 61.4. For several users, serve
EXL3 without `--dfly-model`.

## Loading time

Cold model files to HTTP readiness.

Ready in 44.0 s.

## Memory occupation

Peak device memory in use, vision tower included.

| Workload | Device memory (GiB) |
| --- | ---: |
| pp2048 + tg128 | 87.6 |
| 16K prefix, pp4096 + tg128 | 93.8 |
