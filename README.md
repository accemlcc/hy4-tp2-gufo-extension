# Hy4 Flash TP=2 for Gufo (`hy4flash_tp2`)

The two-machine (`TP=2`) Gufo extension for Tencent's
[Hy4 Flash](https://huggingface.co/tencent/Hy4-flash) and
[Hy4.1 Flash](https://huggingface.co/tencent/Hy4.1-flash) (`hy_v4_flash`) on
two Linux x86-64 / Strix Halo (`gfx1151`) machines joined by USB4 RDMA.
For one machine, use upstream
[franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension).

**Status:** experimental. `gufo serve llm` serves chat, tool calls, reasoning,
image input and the prompt cache (RAM and disk), and drafts with DFly2 and
DFly2.1. Supports both single-machine (`TP=1`) and two-machine USB4 RDMA
tensor parallelism (`TP=2` for GGUF models, `46.5 GiB` resident backbone per
box on Hy4.1 Flash `Q4_K_M`, +38% to +49% decode speed with DFly2.1).
Concurrent requests decode together.

Based on [franzmoca/hy4-gufo-extension](https://github.com/franzmoca/hy4-gufo-extension)
`v0.6.0` (upstream maintainer: Francesco Moca, [@franzmoca](https://github.com/franzmoca)),
adding `TP=2` support and `IQ4_NL` / `Q8_0` Engram dequantization kernels.

## Model files

Hy4.1 Flash has Hy4 Flash's architecture with retrained weights. Use each
drafter and vision sidecar with the model version it was made for.

| Model | Build | Resident | Notes |
| --- | --- | ---: | --- |
| Hy4.1 Flash | [AngelSlim `Q4_K_M`](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) | 90.8 GiB | GGUF, FP8 Engram |
| Hy4 Flash | [turboderp EXL3 `sc_4.00bpw`](https://huggingface.co/turboderp/Hy4-flash-exl3) | 76.1 GiB | safetensors directory, 8-bit EXL3 Engram |

| Drafter (`--dfly-model`) | For | Resident |
| --- | --- | ---: |
| DFly2.1, `model-00132-of-00132.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4.1-flash) | Hy4.1 Flash | about 0.7 GiB |
| [AngelSlim `DFly2-B6`](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6) | Hy4 Flash | 2.0 GiB |
| DFly2, `model-00148-of-00148.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4-flash) | Hy4 Flash | 0.85 GiB |

Images need the BF16 vision sidecar of the same model version, from the
Xylolabs GGUF repositories (`mmproj-Hy4.1-flash-BF16.gguf`,
`mmproj-Hy4-flash-BF16.gguf`).

The Engram table (33 to 65 GB, depending on the build) is read from disk while
serving, so keep it on a fast SSD. It must sit beside the first GGUF shard, or
be the `ngram_embedding.safetensors` of an EXL3 directory. EXL3 loads with
trellis widths of 2 to 8 bits.

### Earlier tested builds

These Hy4 Flash GGUFs were tested with earlier releases and are still
supported, but were not tested again for 0.6.0. Their speeds are from the
0.4.0 comparison, for one user without a drafter.

| Build | Resident | Prefill `pp2048` | Decode | Notes |
| --- | ---: | ---: | ---: | --- |
| [Xylolabs `Q4_K_M`](https://huggingface.co/Xylolabs/Hy4-flash-GGUF) | 91.1 GiB | 909 tok/s | 18.7 tok/s | the first target build; FP8 Engram |
| [AngelSlim `Q4_K_M`](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) | 90.8 GiB | not measured | not measured | BF16 LM head; its extra draft layer stays on disk |
| [bartowski `Q4_K_L`](https://huggingface.co/bartowski/Hy4-flash-GGUF) | 98.7 GiB | 911 tok/s | 18.8 tok/s | imatrix, `Q5_0` Engram |

Comparisons between them, EXL3 and the drafters are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md), and their perplexity in
[docs/QUALITY.md](docs/QUALITY.md).

bartowski's builds quantize the Engram table to `Q5_0`, which costs 1 to 7%
perplexity ([docs/QUALITY.md](docs/QUALITY.md)). To use Xylolabs' FP8 table
instead, for no extra memory:

```sh
python3 tools/engram_split.py Hy4-flash-Q4_K_M-00002-of-00002.gguf \
  Hy4-flash-Q4_K_L-00002-of-00005.gguf --shard 2 --of 5
```

## Build with Gufo

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
./result/bin/gufo diagnose --section extensions
```

Without Nix, from a Gufo checkout at the revision pinned in `flake.lock`:

```sh
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/hy4-tp2-gufo-extension
cmake --build --preset release --parallel 4
```

## Install as a standalone module (Gufo 0.45.0)

`hy4flash_tp2` is not built into Gufo (no `--replace-builtin` needed), and uses
its own extension name (`hy4flash_tp2`), provider ID (`hy4flash-tp2`), model
IDs, and version line (`0.1.0+`) so it does not collide with upstream
`hy4flash`.

Because both extensions handle `gguf:hy_v4_flash` files, Gufo rejects installing
both into the **same** extension directory. Install `hy4flash_tp2` into its own
`GUFO_EXTENSIONS_DIR` on **both** machines (with Gufo 0.45.0 and its
[SDK](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/extensions.md#what-a-module-build-needs))
so an existing upstream `hy4flash` installation stays completely untouched:

```sh
GUFO_EXTENSIONS_DIR=~/.local/share/gufo/extensions-hy4-tp2 \
  gufo extension install --yes \
    https://github.com/accemlcc/hy4-tp2-gufo-extension@v0.1.0
```

This builds a loadable module pinned to Gufo 0.45.0 (extension API `0.3.138`)
and bundles Gufo 0.45.0's MIT RDMA pair communicator (`pair/`) so it works on
any Gufo 0.45.0 build regardless of which built-in extensions are compiled in.
After a Gufo update, run `GUFO_EXTENSIONS_DIR=... gufo extension update`.

## Serve (TP=2 pair with dedicated `GUFO_EXTENSIONS_DIR`)

```sh
export GUFO_EXTENSIONS_DIR=~/.local/share/gufo/extensions-hy4-tp2

# Two machines over USB4 RDMA (TP=2, keep --tp-transport tcp)
# Rank 0 (serves HTTP)
gufo serve --port 8356 --sessions 4 llm \
  -m Hy4.1-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj mmproj-Hy4.1-flash-BF16.gguf \
  --dfly-model /path/to/hy4.1-flash-dfly21 \
  --context 262144 \
  --tp-world-size 2 --tp-transport tcp --tp-rank 0 --tp-bind 192.0.2.1:29610 \
  --tp-rdma-device usb4_rdma0 --tp-gid-index 1 --tp-token-file tp.token

# Rank 1 (worker)
gufo serve --sessions 4 llm \
  -m Hy4.1-flash-Q4_K_M-00001-of-00002.gguf \
  --mmproj mmproj-Hy4.1-flash-BF16.gguf \
  --dfly-model /path/to/hy4.1-flash-dfly21 \
  --context 262144 \
  --tp-world-size 2 --tp-transport tcp --tp-rank 1 --tp-peer 192.0.2.1:29610 \
  --tp-rdma-device usb4_rdma0 --tp-gid-index 1 --tp-token-file tp.token
```

(Without `--tp-world-size 2`, `hy4flash_tp2` also runs on a single machine as
TP=1; for single-machine daily use, upstream `hy4flash` in the default
extension store stays untouched.)

**Keep `--tp-transport tcp`** on both ranks so high-frequency control/cache
messages stay on the LAN while tensor AllReduces run over USB4 RDMA (avoids a
PSN-leak stall in the `donnerkeule` USB4 RDMA driver under sustained load).

### Verified Hy4.1 Flash `Q4_K_M` + DFly2.1 + Vision (TP=2 vs TP=1)

| Workload | TP=1 (1 box) | **TP=2 (2 boxes, BF16 AllReduce)** | Speedup |
| --- | ---: | ---: | ---: |
| Thinking + code (`temp=0.6`) | 32.9 tok/s | **45.4 tok/s** *(peak 77.4)* | **+38%** |
| Pure code (greedy) | 48.2 tok/s | **67.9 tok/s** *(peak 94.7)* | **+41%** |
| Tool call (`write_file`, greedy) | 44.7 tok/s | **66.5 tok/s** *(peak 86.9)* | **+49%** |
| Vision cold / warm (256x256 PNG) | 32.1 / 30.8 tok/s | **43.6 / 45.4 tok/s** (`0.48 s` TTFT) | **+36–47%** |
| 4x concurrent batch (`batched-w4`) | — | **93.1 tok/s** aggregate *(~107 peak)* | 4-way active |
| Resident backbone per box | 90.8 GiB | **46.5 GiB** | **-49% RAM** |

- **Context:** 32,768 tokens per session unless `--context` says otherwise. The
  model's full 1,048,576 tokens fit on a 128 GB Strix Halo beside the drafter
  and vision.
- **Drafter:** `--dfly-model` takes the safetensors file or its directory.
  DFly2 and DFly2.1 draft up to 7 tokens and stop when their confidence head
  expects a rejection; `DFly2-B6` adapts its length, up to 5, to recent
  acceptance. `--dfly-draft-tokens` lowers the limit.
- **Images:** without `--mmproj`, a single `mmproj*.gguf` beside the model is
  used. An image takes (h/32)·(w/32 + 1) tokens after resizing to 4K to 4M
  pixels (`detail: low`: at most 512²), so a 2048² image takes 4,160.
- **Seeds:** with a BF16 LM head (the AngelSlim GGUFs), decoding computes only
  the head rows that can win. A fixed `seed` is repeatable but gives another
  reply than the full head; `HY4_HEAD_SCREEN=0` restores that one, about 2 to
  5% slower.

## License and credits

[MIT](LICENSE). Upstream `hy4flash` extension (`v0.6.0`) by Francesco Moca
([@franzmoca](https://github.com/franzmoca)); vendored `pair/` RDMA
communicator from [Gufo](https://github.com/gufo-org/gufo) `0.45.0` (MIT).
TP=2 extension maintained by [@accemlcc](https://github.com/accemlcc).
