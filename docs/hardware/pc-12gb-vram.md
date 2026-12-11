# PC with 12 GB VRAM

12 GB cards with 16, 32 and 64 GB of RAM. Status: **measured on RTX 4070 Ti 12 GB / 32 GB RAM** (CUDA backend, [2026-12-07-cuda-final-sweep-rtx4070ti.md](../../research/measurements/2026-12-07-cuda-final-sweep-rtx4070ti.md)), **budget emulated** on RX 9060 XT (`TONA_VRAM_GB=12`), and **concept only** for AMD 12 GB and Intel Arc cards. Method and source marks:
[README.md](README.md#how-the-files-estimate).

## Typical cards

| Card | Arch / target | Bandwidth | PCIe | Backend | Mark |
|---|---|---:|---|---|---|
| RTX 3060 12 GB | Ampere | 360 GB/s | 4.0 x16 | CUDA backend | [K] |
| RTX 4070 / 4070 Super | Ada | 504 GB/s | 4.0 x16 | CUDA backend | [K] |
| RTX 5070 | Blackwell | 672 GB/s | 5.0 x16 | CUDA backend | [K] |
| RX 7700 XT | RDNA3 gfx1101 | 432 GB/s | 4.0 x16 | new HIP backend; gfx1101 is on ROCm's support list | [V] list, [K] bandwidth |
| RX 6700 XT | RDNA2 gfx1031 | 384 GB/s | 4.0 x16 | not on ROCm's consumer list; unofficial only | [V] list, [K] bandwidth |
| Arc B580 | Xe2 | 456 GB/s | 4.0 x8 | SYCL or Vulkan backend, no ROCm | [K] |

ROCm support list: <https://rocm.docs.amd.com/en/latest/release/gpu_os_support.html> [V], 2026-11-11.

## Budget

| | Value | Source |
|---|---|---|
| VRAM usable with a desktop on the card | about 9.6 GB (12 GB minus 1.4 GB desktop, minus 1.0 GB `TONA_VRAM_RESERVE_MB`) | derived from hip-rx9060xt.md |
| VRAM usable on a headless or iGPU-driven machine | about 11.3 GB | derived |
| Large model: fixed VRAM | 3.52 GB dense (4.11 GB in the GGUF, hyper-connection weights as Q8_0), 1.5 GB KV and buffers (estimate) | [M] gguf_info; KV estimate |
| Large model: VRAM left for experts | about 4.6 GB = 18% of 25.15 GB | derived |
| RAM | as in [pc-16gb-vram.md](pc-16gb-vram.md#budget): 1.93 GB fixed, 25.15 GB if all experts are pinned | [M] ram-limit |

## Model tier

| RAM | Large (58.4 GB) | Medium | Small |
|---|---|---|---|
| 64 GB | yes, all pinned, 18% of experts in VRAM | not needed | not needed |
| 32 GB | page cache plus NVMe, slow | Gyro-Coder (21.4 GB): 10 GB VRAM plus 12 GB RAM; 27B IQ3_XXS (10.1 GB) only at 32K context or less (KV 1.07 GB) | Groot-19B IQ4_XS (10.9 GB) with 2 GB in RAM; Ornith IQ3_XXS (15.3 GB) with 5 GB in RAM |
| 16 GB | not recommended | Gyro-Coder possible with 10 GB in RAM | recommended: Groot IQ4_XS; Ornith IQ3_XXS |

Measured on RTX 4070 Ti 12 GB / 32 GB RAM ([2026-12-07-cuda-final-sweep-rtx4070ti.md](../../research/measurements/2026-12-07-cuda-final-sweep-rtx4070ti.md)): Ornith 1.5 (164 tok/s decode, 2,069 tok/s 4K prefill), Qwen4 35B-A3B (124 tok/s decode, 2,356 tok/s 4K prefill), Bienenelfe 1.1 `IQ2_XS` (116 tok/s clean `csv` decode, 2,103 tok/s 4K prefill), Nemotron 3.5 Bolt 74B (78 tok/s decode, 1,555 tok/s 4K prefill), Inkling 2 Mini + DSpark (60 tok/s decode, 932 tok/s 4K prefill), and Ministral 3 14B (55 tok/s decode, 2,691 tok/s 4K prefill, 100% resident). On 8 GB cards, Ornith 1.5 runs via MoE offload (39 tok/s decode on RTX 4060 Ti 8 GB, [2026-12-03-cuda-rtx4060ti-8gb.md](../../research/measurements/2026-12-03-cuda-rtx4060ti-8gb.md)).

### Measured 12 GB cap spot checks (`TONA_VRAM_GB=12`)

Measured on RX 9060 XT (`hip-gfx1200`, [2026-12-07-final-sweep-rx9060xt.md](../../research/measurements/2026-12-07-final-sweep-rx9060xt.md)) and RTX 4090 (`cuda`, 2026-12-07 release-candidate sweep, 4K warm prefill and server E2E greedy decode):

| Model + drafter | RX 9060 XT 12 GB VRAM | RX 9060 XT 12 GB E2E decode (tok/s) | RX 9060 XT 12 GB 4K prefill (tok/s) | RTX 4090 12 GB VRAM | RTX 4090 12 GB E2E decode (tok/s) | RTX 4090 12 GB 4K prefill (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (embedded MTP) | 11.06 GB | 122.8 | 5,056 | 11.97 GB | 134.2 | 637 |
| Qwen4 35B-A3B (`mtp-Q8_0`) | 11.01 GB | 104.0 | 4,188 | 11.86 GB | 144.6 | 2,998 |
| Bienenelfe 1.1 (`IQ2_XS`, direct) | 11.88 GB | 80.9 | 3,738 | - | - | - |
| Inkling 2 Mini (`DSpark`) | 10.85 GB | 67.2 | 2,178 | 10.93 GB | 30.7 | 735 |
| Ministral 3 14B (direct) | 10.69 GB | 34.2 | 1,117 | 10.65 GB | 99.6 | 5,504 |

On 12 GB CUDA cards, `tona setup` disables DSpark by default on Inkling 2 Mini because plain decode (`94.3 tok/s` raw `w=1` under `TONA_VRAM_GB=12` on RTX 4090, `81 tok/s` on RTX 4070) outperforms PCIe-offloaded DSpark verification (`30.7 tok/s`).

## Expert strategy

- **Large, 64 GB:** all experts pinned in RAM, 18% in VRAM slots. Almost one expert in three is computed by the CPU.
- **Large, 16/32 GB:** page cache and NVMe; hit rates below 33% of experts are not covered by our curve.
- **Small and medium:** shared experts and dense weights in VRAM, routed experts split between VRAM and pinned RAM with
  the same slot and miss machinery (llama.cpp's `--n-cpu-moe` is the static version).

## Estimates

Method: hit rate at 18% of experts cached extrapolated to about 70% (curve anchored at 33%, unchecked below), CPU path
58 GB/s, calibration 0.58 and 2.5 tokens per pass ([README](README.md#how-the-files-estimate)).

| Case | GPU part | CPU part | Passes/s | Decode (estimate) |
|---|---|---|---:|---:|
| RX 9060 XT with 12 GB limit (emulation), 64 GB RAM | (3.52 + 0.69) / 315 = 13.4 ms | 0.29 GB / 58 = 5.1 ms | 54 | about 78 tok/s |
| RTX 3060, 64 GB DDR5 | 11.7 ms | 5.1 ms | 60 | about 86 |
| RTX 3060, 64 GB DDR4-3200 (about 40 GB/s [K]) | 11.7 ms | 7.4 ms | 52 | about 76 |
| RTX 4070 | 8.4 ms | 5.1 ms | 74 | about 108, upper bound |
| 32 GB RAM, 9060 XT limit | 13.4 ms | CPU 5 ms plus SSD about 23 ms | 24 | about 30 to 40 |
| 16 GB RAM, 9060 XT limit | 13.4 ms | CPU 5 ms plus SSD about 66 ms | 12 | about 12 to 20 |

SSD terms: at 32 GB RAM about 20 of 25 GB of experts stay cached, so 20% of the 0.29 GB missed per token (0.06 GB) is
read at 2.65 GB/s; at 16 GB about 10 GB stay cached and 60% (0.17 GB) is read. The RX 9060 XT machine measured 39.7 and 50.3 tok/s
at 20 and 26 GB limits with 16 GB VRAM ([M] 2026-10-27-ram-limit), which anchors the 32 GB row; the 16 GB row is below
every measurement.

Prefill (estimate): a chunk of a few thousand tokens touches all 25 GB, which pass through the VRAM window over PCIe: 25 GB
at 55 GB/s (5.0 x16) is 0.46 s, at 25 GB/s (4.0 x16) 1.0 s per chunk. With 64 GB RAM expect **about 1,000 to 1,500 tok/s**
on the 9060 XT (the RX 9060 XT machine with a third of the experts in VRAM measured 1,741), lower on PCIe 4.0. With 32 or 16 GB RAM
the NVMe term of 3 to 9 s per chunk dominates: **about 200 to 700 tok/s**.

Third-party numbers (llama.cpp, their setups): RTX 3060 12 GB, Xeon E5-2650 v4, 31 GB DDR4, Qwen3.6-35B-A3B IQ3_XXS
(13.2 GB), 64K context: 22.9 tok/s at `-ncmoe 25`, 19.7 at `-ncmoe 35`, prefill mixed in ([V], jeanfbrito.github.io,
2026-05-09). RTX 3060 12 GB, Ryzen 7 5700X, gpt-oss-20b MXFP4, `-ncmoe 2`, 16K: about 64 tok/s (llama.cpp discussion
15396, [V]); llama-bench on a 3060 with tensor override: pp2048 2,230, tg128 30.6. A 3B-active model is the small tier; our
6B-active large and medium models are slower per token.

## What we can reproduce, what only real hardware shows

| Reproducible | Only real hardware shows |
|---|---|
| VRAM budget of 12 GB with `TONA_VRAM_GB=12` on the 9060 XT; slot count, pin rule, miss path | bandwidth of the card (315 against 360 to 672 GB/s) |
| RAM 16/32 GB with `MemoryMax` | PCIe 4.0 or x8 behavior of prefill streaming |
| CPU-side path with AVX-512 on Zen 5 | AVX2-only CPUs, DDR4, Intel hybrid cores |
| | ISA-specific kernels (gfx110x WMMA, Ampere/Ada tensor cores) |


## First steps for a contributor

1. Emulation: run `bench-set.py` on a 16 GB card with `TONA_VRAM_GB=12`, RAM 64 GB, then 32 GB and 16 GB (`MemoryMax`);
   three rounds, plan first. Fill the table above.
2. Own a 12 GB card: run the micro-benchmarks of `research/measurements/2026-10-22-micro.md` (bandwidth, WMMA throughput,
   PCIe, in-kernel sync), then follow [backends/README.md](../backends/README.md) for an experimental backend.
3. 12 GB with 16 GB RAM: start with the small tier (qwen35moe path), the only tier without SSD in the decode loop.
