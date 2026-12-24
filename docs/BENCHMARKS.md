# Benchmarks

The release benchmarks, one card per model:

- [Hy4.1 Flash](hy4.1-flash/BENCHMARKS.md): AngelSlim `Q4_K_M` with DFly2.1
- [Hy4 Flash](hy4-flash/BENCHMARKS.md): turboderp EXL3 `sc_4.00bpw` with
  `DFly2-B6`

The rest of this page compares Hy4 Flash builds and drafters on older versions
of the extension (0.4.0). Each table was measured in one session: compare
within a table, not with the cards above. The llama.cpp comparison of November
2026 is in the [0.5.0 tag](https://github.com/franzmoca/hy4-gufo-extension/blob/v0.5.0/docs/BENCHMARKS.md).

## EXL3 (`sc_4.00bpw`) and `DFly2-B6`

Measured on AMD Strix Halo `gfx1151` comparing
[turboderp/Hy4-flash-exl3](https://huggingface.co/turboderp/Hy4-flash-exl3)
(`sc_4.00bpw`, native `K=4/6/8` trellis kernels) against Xylolabs `Q4_K_M`
GGUF, with both [AngelSlim/Hy4-flash-DFly2-B6](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6)
(3 MoE layers + attentive correction, quantized to 2.0 GiB resident) and
`tencent-dfly2` (5 dense layers, 0.85 GiB resident).

### Autoregressive & quality (`hy4_eval_probe`, warm)

| Metric | EXL3 `sc_4.00bpw` | GGUF `Q4_K_M` | Delta |
| --- | ---: | ---: | ---: |
| Resident GPU weights | 76.12 GiB | 91.09 GiB | -14.97 GiB |
| Prefill `pp2048` | 802.6 tok/s | 906.4 tok/s | -11.5% |
| Prefill `pp4096` | 825.2 tok/s | 944.2 tok/s | -12.6% |
| Decode `tg128` (d=2048) | 20.37 tok/s | 18.68 tok/s | +9.0% |
| Perplexity (`--ppl 4096`, 2 chunks of `EXPERIMENTS.md`) | 18.7371 | 19.2026 | -0.4655 |

### Speculative decoding (`gufo serve llm`, 250 tok max, thinking off)

| Prompt | EXL3 4bpw + `DFly2-B6` | EXL3 4bpw + `tencent-dfly2` | GGUF `Q4_K_M` + `DFly2-B6` | GGUF `Q4_K_M` + `tencent-dfly2` |
| --- | ---: | ---: | ---: | ---: |
| Python code (`T=0`) | **46.7 tok/s** (76.0% acc) | 40.0 tok/s (70.9% acc) | 44.1 tok/s (77.9% acc) | 38.3 tok/s (70.0% acc) |
| Repetitive copy (`T=0`) | 60.9 tok/s (100.0% acc) | **62.6 tok/s** (84.6% acc) | 57.0 tok/s (100.0% acc) | 62.5 tok/s (92.9% acc) |
| Math word problem (`T=0`) | **40.4 tok/s** (63.5% acc) | 38.5 tok/s (66.4% acc) | 36.9 tok/s (61.0% acc) | 36.2 tok/s (72.9% acc) |
| Creative story (`T=0.7`) | **26.7 tok/s** (39.4% acc) | 23.5 tok/s (60.4% acc) | 23.3 tok/s (33.8% acc) | 21.1 tok/s (55.7% acc) |
| Total GPU resident | 78.1 GiB | 77.0 GiB | 93.1 GiB | 91.9 GiB |

## bartowski imatrix `Q4_K_L` (2026-12-06)

Measured on AMD Strix Halo `gfx1151` on the same build (`hy4_eval_probe`, warm
second pass of `--repeat 2 --gen 128` on `docs/EXPERIMENTS.md`) against
Xylolabs `Q4_K_M` and EXL3 `sc_4.00bpw`:

| Metric | EXL3 `sc_4.00bpw` | Xylolabs `Q4_K_M` | bartowski `Q4_K_L` |
| --- | ---: | ---: | ---: |
| Resident GPU weights | **76.12 GiB** | 91.09 GiB | 98.68 GiB |
| Load time | 37–41 s | 16–20 s | **17.1 s** |
| Warm `pp2048` | 841.8 tok/s | 909.2 tok/s | **911.0 tok/s** |
| Warm `pp4096` | 865.6 tok/s | **929.0 tok/s** | 882.4 tok/s |
| Cold `pp2048` Engram gather | 0.338 s | 0.377 s | **0.298 s** (`Q5_0` 66 B/row) |
| Decode `tg128` (d=2048) | **20.45 tok/s** | 18.66 tok/s | **18.81 tok/s** |
| Decode `tg128` (d=4096) | **20.41 tok/s** | 18.65 tok/s | **18.80 tok/s** |

`bartowski Q4_K_L` edges out Xylolabs `Q4_K_M` in single-user AR decode despite
being 7.6 GiB larger resident because its LM head is `Q8_0` (~1.72 ms/tok)
rather than `F16` (~3.3 ms/tok), more than offsetting the 20 `Q6_K` MoE layers
and 3 `Q5_K` layers with fused mixed `Q4_K`+`Q6_K` kernels. With `gufo serve llm`
and `DFly2-B6` (100.7 GiB resident together, 21.5 s load), `bartowski Q4_K_L`
decodes at **36.5 tok/s** on Python code (62.4% acc), **41.1 tok/s** on math
(69.0% acc), and **80.5 tok/s** on verbatim copy (98.0% acc). See
[QUALITY.md](QUALITY.md#bartowski-imatrix-gguf-q4_k_l-2026-12-06) for the
four-corpus perplexity comparison with `Q5_0` vs `FP8` Engram tables.
