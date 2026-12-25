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

![Interactive December cat window scene written by Hy4.1 Flash TP=2](docs/cat-tp2.jpg)

*One prompt, one cat.* Hy4.1 Flash `Q4_K_M` + DFly2.1 + BF16 Vision on two Strix Halo machines (`hy4flash_tp2 0.1.1`, `TP=2` over USB4 RDMA) wrote this 1,435-line interactive canvas scene at **49 tok/s** (21.6K tokens), averaging **45 tok/s** decode (**37 tok/s** incl. prefill) across 24 agent turns, 8 screenshots (up to 69K context), and 41.7K generated tokens in **19 min** active LLM time (~33% faster decode than `TP=1` on one box: 34 tok/s decode, 26 min).

## Benchmarks: Hy4.1 Flash `Q4_K_M` + DFly2.1 + Vision (TP=2 vs TP=1)

Measured on two Strix Halo (`gfx1151`, 128 GB) machines over USB4 RDMA (`--tp-transport tcp`, `256K` context, `4` sessions, AngelSlim `Q4_K_M` + DFly2.1 + BF16 Vision):

| Metric | TP=1 (1 box) | **TP=2 (2 boxes, BF16 AllReduce)** | Speedup |
| --- | ---: | ---: | ---: |
| **PP** — 16K cold prompt (16,676 tok) | 842 tok/s (19.8 s) | **859 tok/s** *(969 first 2K chunk; 19.6 s)* | +2% |
| **PP** — 16K warm cache hit (16,684/16,704) | — | **0.31 s TTFT** | live hit |
| **TG** — Thinking + code (`temp=0.6`, 1024 tok) | 32.9 tok/s | **45.4 tok/s** *(peak 77.4)* | **+38%** |
| **TG** — Pure code (greedy, 1024 tok) | 48.2 tok/s | **67.9 tok/s** *(peak 94.7)* | **+41%** |
| **TG** — Tool call (`write_file`, greedy) | 44.7 tok/s | **66.5 tok/s** *(peak 86.9)* | **+49%** |
| **TG** — Vision cold / warm (256x256 PNG) | 32.1 / 30.8 tok/s (0.94 s TTFT) | **43.6 / 45.4 tok/s** (**0.48 s** TTFT) | **+36–47%** |
| **TG** — 4x concurrent batch (`batched-w4`) | — | **93.1 tok/s** aggregate *(~107 peak)* | 4-way active |
| **Memory** — Resident backbone per box | 90.8 GiB | **46.5 GiB** | **-49% RAM** |

*Note: PP is compute-bound (throttled to the slower box's power cap in TP=2, plus 2,048-token chunked RDMA host staging when `--sessions 4` leaves idle slots); TG is bandwidth-bound and scales cleanly (+38% to +49%). Greedy replies are bit-exact repeatable across cached runs.*

## Model files

Hy4.1 Flash has Hy4 Flash's architecture with retrained weights. Use each
drafter and vision sidecar with the model version it was made for.

| Model | Build | Resident | Notes |
| --- | --- | ---: | --- |
| Hy4.1 Flash | [AngelSlim `Q4_K_M`](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) | **46.5 GiB/box (TP=2)** · 90.8 GiB (TP=1) | GGUF, FP8 Engram (TP=2 & TP=1) |
| Hy4 Flash | [turboderp EXL3 `sc_4.00bpw`](https://huggingface.co/turboderp/Hy4-flash-exl3) | 76.1 GiB (TP=1 only) | safetensors directory, 8-bit EXL3 Engram |

| Drafter (`--dfly-model`) | For | Resident |
| --- | --- | ---: |
| DFly2.1, `model-00132-of-00132.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4.1-flash) | Hy4.1 Flash | ~0.9 GiB |
| [AngelSlim `DFly2-B6`](https://huggingface.co/AngelSlim/Hy4-flash-DFly2-B6) | Hy4 Flash | 2.0 GiB |
| DFly2, `model-00148-of-00148.safetensors` of [Tencent's checkpoint](https://huggingface.co/tencent/Hy4-flash) | Hy4 Flash | 0.85 GiB |

Images need the BF16 vision sidecar of the same model version, from the
Xylolabs GGUF repositories (`mmproj-Hy4.1-flash-BF16.gguf`,
`mmproj-Hy4-flash-BF16.gguf`).

The Engram table (33 to 65 GB, depending on the build; supports `F8_E4M3`,
`Q5_0`, `IQ4_NL`, `Q8_0`, and EXL3) is read from disk while serving, so keep it
on a fast SSD beside the first GGUF shard on both machines.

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
    https://github.com/accemlcc/hy4-tp2-gufo-extension@v0.1.1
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
