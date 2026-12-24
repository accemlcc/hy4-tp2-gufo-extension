# Hy4 Flash benchmarks

turboderp's EXL3 `sc_4.00bpw` (8-bit EXL3 Engram) with AngelSlim's `DFly2-B6`
drafter, on AMD Strix Halo `gfx1151`, 128 GB unified memory. Measured through
`gufo serve llm` with Gufo's `model-bench`: greedy, thinking off, one timed run per cell after
a warm-up. The settings are in [bench.json](artifacts/bench.json). There is no
llama.cpp reference.

Earlier measurements of other builds are in [../BENCHMARKS.md](../BENCHMARKS.md).

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens.

<!-- bench:single-ar -->
<!-- /bench -->

## Single user, DFly2-B6

Mixed is prose; repetitive copies a passage of the prompt, the best case for
drafting.

<!-- bench:single-drafter -->
<!-- /bench -->

## Multiple users, autoregressive

The same prompt and reply lengths, context 4,096 per user. Every session is
prefilled before the timed decoding; rates are summed over the users.

<!-- bench:multi-ar -->
<!-- /bench -->

## Multiple users, DFly2-B6

<!-- bench:multi-drafter -->
<!-- /bench -->

## Loading time

Cold model files to HTTP readiness.

<!-- bench:loading -->
<!-- /bench -->

## Memory occupation

Peak device memory in use, vision tower included.

<!-- bench:memory -->
<!-- /bench -->
