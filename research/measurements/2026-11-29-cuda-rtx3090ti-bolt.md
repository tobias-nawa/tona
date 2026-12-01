# 2026-11-29: CUDA Bolt 74B (`sm_86`) on RTX 3090 Ti 24 GB — Correctness & Head-to-Head vs `llama.cpp` (#40)

Verification and head-to-head benchmark record for the NVIDIA CUDA backend (`engine/backend/cuda/`, `cuda-sm86`,
`nemotron_h_moe`) on official `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (`22.02 GB` = `20.51 GiB`, 74B total / 9B
active Mamba-2 + GQA + uneven Latent MoE with NVFP4 + IQ2_XXS weights, **100 % resident in 24 GB VRAM**) on an NVIDIA
GeForce RTX 3090 Ti 24 GB (`sm_86`, GA102, 84 SMs, **6 MiB L2**, `957.6 GB/s` measured GDDR6X read from
[Phase 0](2026-11-29-cuda-phase0-rtx3090ti.md)), compared head-to-head against `llama.cpp` `b11822` (`-ngl 99 -fa 1`).

## Plan (written before the run)

**Scope.**

1. **Gate 1 — Rule 3 Quality & Width/Cut Determinism (`tona-check --prefill 42 --widths 42 --ref 12`,
   `TONA_CUDA_PREFILL_MIN=1`, `TONA_DETERMINISTIC=1`, plus `tona-bolt-bench --check-widths 2,3,4`):**
   - Verify decode top-1 vs CPU FP32 oracle (`cpu/ref_nemotron_h.cpp`), 0 width mismatches across `B = 1..8`,
     byte-equal cut invariance across 3 rounds, Tensor-Core FlashAttention-2 prefill `mean |d nll| < 0.01 nats`, and
     post-prefill decode top-1 matches on both `a772aedd` and `a772aedd + bolt_opt2.patch`.
2. **Gate 2 — Resident Fit, `a772aedd` Baseline vs `+bolt_opt2.patch` A/B, Width Scaling (`B = 1, 2, 4, 8`), and
   Head-to-Head Prefill / Plain Decode vs `llama.cpp` `b11822` (`-ngl 99 -fa 1`):**
   - Formal prefill at 2K (`2046` tok, 1+5 reps), 8K (`8190` tok, 1+5 reps), 16K (`16382` tok, 1+5 reps + 128-tok plain
     decode), and 32K (`32766` tok, 1+3 reps + 64-tok plain decode).
   - Short-context plain decode (`prompt 64`, `gen 128`, 7 repeats) and width scaling `B = 1, 2, 4, 8` (`ctx = 4096`).
   - Head-to-head `llama-bench` (`llama.cpp` `b11822`, `-ngl 99 -fa 1 -t 12`): `tg128` (7 reps), `pp2048/8192/16384/32768`
     (5 reps), `tg128 @ d2048/8192/16384` (5 reps), and `tg64 @ d32768` (3 reps).

**Expectations (derived from [Phase 0](2026-11-29-cuda-phase0-rtx3090ti.md)).**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Expert residency (`ctx = 4096..34000`) | 100 % VRAM resident | exact | 20.51 GiB weights + ~0.5-1.2 GiB Mamba-2/KV/prefill <= 23.05 GiB usable |
| Rule 3 prefill `mean \|d nll\|` | `< 1e-3` nats | `< 0.01` nats | `m16n8k16` HD=128 FlashAttention-2 + `CUBLAS_COMPUTE_32F` |
| Plain decode `B = 1` (short ctx) | 80-95 tok/s | 70-105 tok/s | 957.6 GB/s GDDR6X over ~9B active NVFP4/IQ2_XXS weights (~5-6 GB/token) |
| Prefill 2K / 8K / 16K / 32K | 1,200-1,600 tok/s | 1,000-2,000 tok/s | 74.3 TFLOPS `cuBLASLt` under 280 W host power cap + 4-stream MoE prefill |

**Active tooling.** `nvcc 13.2.86` (`-DTONA_CUDA_ARCHS=86`, `-O3`), `g++ 13.3.0` (`-DTONA_MARCH=znver1`, without
`-mtune=znver5`), `libcublasLt.so.13`, `CUDA_VISIBLE_DEVICES=0`, `TONA_BACKEND=cuda`, `TONA_DETERMINISTIC=1`,
`TONA_VRAM_RESERVE_MB=512` (headless default). No profiler attached.

## Test conditions

From `python3 tools/hw_report.py` on the measurement host (containerized Linux environment with direct exclusive GPU
passthrough):

- CPU: AMD Ryzen Threadripper 1920X 12-Core Processor, 12 cores / 24 threads (Zen 1, AVX2)
- GPU: NVIDIA GeForce RTX 3090 Ti (`sm_86`, 84 SMs, 6 MiB L2, 24.0 GiB VRAM, `24,113 MiB` free), 0.0 GiB held by others,
  0 % GPU utilization before and after every run
- GPU power limit: **280 W host-configured cap** (`450 W` hardware max)
- RAM: 125.7 GiB, 120.8-121.2 GiB available before the runs (`MemoryMax=85.3G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-147-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.112.07`
- `TONA_*` variables: `TONA_BACKEND=cuda`, `TONA_DETERMINISTIC=1`
- Quiet checks (all runs `ok -> ok`, 0 % GPU util, 1 MiB VRAM used, 0.0-0.2 % CPU busy):
  - `a772aedd` + `llama.cpp` `b11822` run: before `ok` (`2026-11-29 10:10:04`, load `2.75`) -> after `ok` (`2026-11-29 10:21:22`).
  - `a772aedd + bolt_opt2.patch` run: before `ok` (`2026-11-29 10:24:09`, load `5.70`, `0.0 %` CPU busy) -> after `ok` (`2026-11-29 10:28:42`).
- Optimizations in `bolt_opt2.patch` (on top of `a772aedd`): 1-warp `k_router_sigmoid_topk`, fused `k_rmsnorm_q8<16>` +
  `k_relu_sq_q8` + `k_add2_residual`, multi-block `k_latent_moe_combine`, 4-stream MoE prefill (`kLtWsSlices = 4`),
  parallel `k_mamba_conv_silu_batch`.

## Results

### Gate 1 — Rule 3 Quality & Width/Cut Determinism

Command: `TONA_BACKEND=cuda TONA_CUDA_PREFILL_MIN=1 TONA_DETERMINISTIC=1 tona-check <bolt> "Write a Python function that computes Fibonacci numbers." -n 12 --backend cuda --prefill 42 --widths 42 --ref 12`

| Build | Initial decode top-1 vs CPU FP32 | Widths `--widths 42` (`B = 1..8`) | `--check-widths 2,3,4` | Cut invariance (3 rounds) | Prefill `mean \|d nll\|` vs FP32 oracle | Decode `mean \|d nll\|` vs FP32 oracle | Post-prefill decode top-1 | Gate (`< 0.01 nats`) |
|---|---|---|---|---|---:|---:|---|---|
| `a772aedd` | **12/12** (`rel 9.88e-03`) | **0/46 diffs** (`10` passes) | **0/16, 0/15, 0/16** | **byte-equal** (3/3) | **`5.747e-04` nats** | `1.656e-02` nats | **8/8** (`rel 7.45e-03`) | **PASS** |
| `a772aedd + bolt_opt2.patch` | **12/12** (`rel 1.60e-02`) | **0/46 diffs** (`10` passes) | **0/16, 0/15, 0/16** | **byte-equal** (3/3) | **`5.747e-04` nats** | **`9.383e-03` nats** | **8/8** (`rel 8.93e-03`) | **PASS** |

- `bolt_opt2.patch` preserves prefill accuracy identically (`5.747e-04 nats`, 17x below the 0.01-nat gate) and improves
  decode `mean |d nll|` from `1.656e-02` to `9.383e-03 nats` with 12/12 initial and 8/8 post-prefill top-1 matches.

### Gate 2 — Prefill (2K / 8K / 16K / 32K), Plain Decode, & Width Scaling vs `llama.cpp` `b11822`

All Tona runs are **100 % VRAM resident** (`0` CPU misses, `0 MB` PCIe reloads).

#### Prefill head-to-head

| Prompt | Tona `a772aedd` Warm Median | Tona `+bolt_opt2` Cold | Tona `+bolt_opt2` Warm Median (range) | `llama.cpp` `b11822` (`-ngl 99 -fa 1`) | `+bolt_opt2` vs `a772aedd` | Tona `+bolt_opt2` vs `llama.cpp` |
|---|---:|---:|---|---:|---:|---:|
| **2K** (`2046` tok, 5 warm) | 1,226 | 1,365 | **1,470** (`1,463-1,477`) | 1,370.2 ± 58.8 | **+19.9 %** | **+7.3 %** |
| **8K** (`8190` tok, 5 warm) | 1,212 | 1,424 | **1,422** (`1,416-1,442`) | 1,340.6 ± 16.0 | **+17.3 %** | **+6.1 %** |
| **16K** (`16382` tok, 5 warm) | 1,191 | 1,399 | **1,378** (`1,376-1,389`) | 1,378.6 ± 1.7 | **+15.7 %** | **0.0 % (tied)** |
| **32K** (`32766` tok, 3 warm) | 1,152 | 1,370 | **1,359** (`1,358-1,361`) | 1,351.3 ± 1.2 | **+18.0 %** | **+0.6 %** |

#### Plain decode & width scaling (`B = 1, 2, 4, 8`, no drafter)

| Context / Mode | Tona `a772aedd` (tok/s) | Tona `+bolt_opt2` (tok/s) | `llama.cpp` `b11822` (`-ngl 99 -fa 1`) | `+bolt_opt2` vs `a772aedd` | Tona `+bolt_opt2` vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| Short ctx (`prompt 64`, 7 reps) | 78.18 (`78.09-78.41`, σ `0.10`) | **89.36** (`87.56-89.75`, σ `0.73`) | 85.58 ± 0.38 | **+14.3 %** | **+4.4 %** |
| `B = 1` teacher-forced (`prompt 128`) | 78.03 (`12.81 ms/pass`) | **89.73** (`11.14 ms/pass`) | 85.58 ± 0.38 | **+15.0 %** | **+4.8 %** |
| `B = 2` teacher-forced (`prompt 128`) | 131.52 (`15.21 ms/pass`) | **145.10** (`13.78 ms/pass`) | — | **+10.3 %** | — |
| `B = 4` teacher-forced (`prompt 128`) | 194.21 (`20.60 ms/pass`) | **214.02** (`18.69 ms/pass`) | — | **+10.2 %** | — |
| `B = 8` teacher-forced (`prompt 128`) | 268.46 (`29.80 ms/pass`) | **288.85** (`27.70 ms/pass`) | — | **+7.6 %** | — |
| 2K depth (`gen 128`) | 76.51 | **88.44** | 86.13 ± 0.53 | **+15.6 %** | **+2.7 %** |
| 8K depth (`gen 128`) | 74.43 | **84.33** | 84.24 ± 0.42 | **+13.3 %** | **+0.1 %** |
| 16K depth (`gen 128`) | 72.09 | **81.50** | 82.93 ± 0.36 | **+13.1 %** | -1.7 % |
| 32K depth (`gen 64`) | 67.17 | **76.73** | 81.77 ± 0.80 | **+14.2 %** | -6.2 % |

- Deterministic short-decode hash across all 7 repeats: `9f661d59c0503cf1` (7/7 identical).

## Cross-platform takeaways (`sm_86` Ampere)

1. **`bolt_opt2.patch` transfers cleanly to `sm_86` Ampere (84 SMs, 6 MiB L2):** lifts plain decode **`+13.1 %` to
   `+15.6 %`** across 0–32K context (overtaking `llama.cpp` `b11822` at 0 / 2K / 8K by `+0.1 %` to `+4.8 %`) and lifts
   prefill **`+15.7 %` to `+19.9 %`** across 2K–32K (overtaking or matching `llama.cpp` at every length: `+7.3 %` at
   2K, `+6.1 %` at 8K, `0.0 %` at 16K, `+0.6 %` at 32K).
2. **280 W power cap & 6 MiB L2 explain the smaller prefill jump vs RTX 4090 (`+18 %` vs `+57 %`):** On RTX 3090 Ti,
   4-stream MoE prefill quickly saturates the 74.3 TFLOPS `cuBLASLt f16 -> f32` ceiling under the 280 W power limit
   (note 16K/32K cold round 0 at `1,399 / 1,370 tok/s` slightly outperforms thermal/power-steady rounds 1–5 at
   `1,378 / 1,359 tok/s`).
3. **Long-context KV decode (`16K / 32K`):** Same pattern as Ornith — Tona's `k_gqa_split_256` / Bolt HD=128 split-K
   decode trails `llama.cpp` by `-1.7 %` at 16K and `-6.2 %` at 32K on the 6 MiB L2 GPU, making FlashDecoding KV-tile
   fusion / `kAttnSplits` tuning the next shared decode target across both architectures.
4. **Future Ampere-specific opportunity (`int4 -> i32` Tensor Cores):** Phase 0 showed `sm_86` has native **655 TOPS**
   INT4 Tensor Cores (8.8x `cuBLASLt f16 -> f32`), whereas Blackwell `sm_120` has `mxf4` FP4 (430 TFLOPS). Bolt's
   NVFP4 weights (`type 40`) could target `mxf4` on `sm_120a` while keeping FP16 `cuBLASLt` on `sm_86`/`sm_89`.
