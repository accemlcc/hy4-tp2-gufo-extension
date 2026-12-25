# Hy4.1 Flash benchmarks

AngelSlim `Q4_K_M` GGUF (FP8 Engram) with Tencent's DFly2.1 drafter, on AMD
Strix Halo `gfx1151`, 128 GB unified memory. Measured through `gufo serve llm`
with Gufo's `model-bench`: greedy, thinking off, one timed run per cell after
a warm-up. The settings are in [bench.json](artifacts/bench.json) and the full
results in [benchmarks.json](benchmarks.json). There is no llama.cpp reference.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

| Depth (tokens) | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 4,096 | 772 | 20.6 |
| 8,192 | 768 | 20.6 |
| 16,384 | 758 | 20.5 |
| 32,768 | 727 | 20.3 |

## Single user, DFly2.1

Mixed is prose; repetitive copies a passage of the prompt, the best case for
drafting.

| Depth (tokens) | Decode, mixed (tok/s) | Decode, repetitive (tok/s) |
| ---: | ---: | ---: |
| 4,096 | 30.7 | 89.3 |
| 8,192 | 27.7 | 96.0 |
| 16,384 | 25.3 | 90.1 |
| 32,768 | 25.3 | 81.9 |

## Multiple users, autoregressive

The same prompt and reply lengths, context 4,096 per user. Every session is
prefilled before the timed decoding; rates are summed over the users.

| Users | Decode, all users (tok/s) |
| ---: | ---: |
| 1 | 20.6 |
| 2 | 36.3 |
| 4 | 62.5 |
| 6 | 80.8 |
| 8 | 94.6 |

## Multiple users, DFly2.1

| Users | Mixed, all users (tok/s) | Repetitive, all users (tok/s) |
| ---: | ---: | ---: |
| 1 | 28.6 | 93.5 |
| 2 | 47.5 | 118.0 |
| 4 | 78.4 | 135.9 |
| 6 | 80.5 | 120.7 |
| 8 | 94.2 | 139.1 |

Above 5 users DFly2.1 stops drafting, so prose decodes as without a drafter.

## Loading time

Cold model files to HTTP readiness.

Ready in 18.6 s.

## Memory occupation

Peak device memory in use, vision tower included.

| Workload | Device memory (GiB) |
| --- | ---: |
| pp2048 + tg128 | 101.9 |
| 16K prefix, pp4096 + tg128 | 108.0 |
