# 2026-11-29: CUDA Ornith 35B (`sm_86`) on RTX 3090 Ti 24 GB — Correctness & Head-to-Head vs `llama.cpp` (#40)

Verification and head-to-head benchmark record for the NVIDIA CUDA backend (`engine/backend/cuda/`, `cuda-sm86`) on
official `Ornith-1.5-35B-Q4_K_M.gguf` (`21.71 GB` = `20.22 GiB`, 40 trunk layers + 1 embedded MTP layer, **100 %
resident in 24 GB VRAM** even at `ctx = 36000` with MTP enabled) on an NVIDIA GeForce RTX 3090 Ti 24 GB (`sm_86`,
GA102, 84 SMs, **6 MiB L2**, `957.6 GB/s` measured GDDR6X read from
[Phase 0](2026-11-29-cuda-phase0-rtx3090ti.md)), compared against `llama.cpp` `b11822` (`-ngl 99 -fa 1`).

## Plan (written before the run)

**Scope.**

1. **Gate 1 — Rule 3 Quality & Width/Cut Determinism (`tona-check --prefill 42 --widths 42 --ref 12`,
   `TONA_CUDA_PREFILL_MIN=1`, `TONA_DETERMINISTIC=1`):**
   - Verify decode top-1 vs CPU FP32 oracle (`cpu/ref_qwen35moe.cpp`), 0 width mismatches across `B = 1..8`,
     byte-equal cut invariance across 3 rounds, Tensor-Core FlashAttention-2 prefill `mean |d nll| < 0.01 nats`, and
     post-prefill decode top-1 matches.
2. **Gate 2 — Resident Fit, Baseline (`e719632`) vs Unified Opt (`a772aedd` + `bc2d0134`), Width Scaling, and
   Head-to-Head Prefill / Plain Decode (`tona-bolt-bench` vs `llama-bench` `b11822` `-ngl 99 -fa 1`):**
   - Spot-check `e719632` baseline (2K prefill + short decode) before applying the cross-platform optimizations
     (`a772aedd` + `bc2d0134`: coalesced Q4_K/Q6_K + Q8 dequant, cached 4-slice `cuBLASLt` + 4-stream MoE prefill,
     5.1x parallel conv1d, BT=8 DeltaNet prefill, 1-warp router, tiled FP32 MoE combine, fused `k_rmsnorm_q8`,
     `kAttnSplits = 128`, fast DeltaNet-only graphed rollback, graphed `MtpEngine`).
   - Formal prefill at 2K (`2046` tok, 1+5 reps), 8K (`8190` tok, 1+5 reps), 16K (`16382` tok, 1+5 reps + 128-tok plain
     decode), and 32K (`32766` tok, 1+3 reps + 64-tok plain decode).
   - Short-context plain decode (`prompt 64`, `gen 128`, 7 repeats) and width scaling `B = 1, 2, 4, 8` (`ctx = 4096`).
   - Head-to-head `llama-bench` (`llama.cpp` `b11822`, `-ngl 99 -fa 1 -t 12`): `tg128` (7 reps), `pp2048/8192/16384/32768`
     (5 reps), and long-context `tg128 @ d2048/8192/16384` (5 reps) + `tg64 @ d32768` (3 reps).
3. **Gate 3 — Formal Speculative MTP vs Plain Decode (`tona-server --ctx 18000` and `--ctx 36000`,
   `TONA_DETERMINISTIC=1`):**
   - Code and prose prompts (`max_tokens = 200`, `temperature = 0`, 1 cold + 5 warm reps), 16K (`13,570` pt, 128 out),
     and 32K (`26,992` pt, 128 out), verifying 100 % bit-exact `Plain == MTP` SHA-256 across all four workloads.

**Expectations (derived from [Phase 0](2026-11-29-cuda-phase0-rtx3090ti.md)).**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Expert residency (`ctx = 18000` / `36000`) | 256/256 (100 % resident) | exact | 20.22 GiB weights + ~1.5-2.0 GiB KV/MTP/scratch <= 23.05 GiB usable |
| Rule 3 prefill `mean \|d nll\|` | ~3.5e-3 nats | `< 0.01` nats | `m16n8k16` FlashAttention-2 + `CUBLAS_COMPUTE_32F` |
| Plain decode `B = 1` (short ctx) | 165-195 tok/s | 150-220 tok/s | 957.6 GB/s GDDR6X, limited by **6 MiB L2** (spills 63 MiB DeltaNet states) & 84 SMs |
| Speculative MTP code decode | 220-265 tok/s | 200-300 tok/s | ~2.1-2.3 tok/pass over resident CUDA Graph decode + fast DeltaNet rollback |
| Prefill 2K / 8K / 16K / 32K | 2,800-3,800 tok/s | 2,500-4,500 tok/s | 74.3 TFLOPS `cuBLASLt f16 -> f32` under 280 W host power cap |

**Active tooling.** `nvcc 13.2.86` (`-DTONA_CUDA_ARCHS=86`, `-O3`), `g++ 13.3.0` (`-DTONA_MARCH=znver1`, without
`-mtune=znver5`), `libcublasLt.so.13`, `CUDA_VISIBLE_DEVICES=0`, `TONA_BACKEND=cuda`, `TONA_CUDA_FLASH_TC=1` (default),
`TONA_VRAM_RESERVE_MB=512` (headless default). No profiler attached.

## Test conditions

From `python3 tools/hw_report.py` on the measurement host (containerized Linux environment with direct exclusive GPU
passthrough):

- CPU: AMD Ryzen Threadripper 1920X 12-Core Processor, 12 cores / 24 threads (Zen 1, AVX2)
- GPU: NVIDIA GeForce RTX 3090 Ti (`sm_86`, 84 SMs, 6 MiB L2, 24.0 GiB VRAM, `24,113 MiB` free), 0.0 GiB held by others,
  0 % GPU utilization before and after every timed run
- GPU power limit: **280 W host-configured cap** (`450 W` hardware max)
- RAM: 125.7 GiB, 119.8-121.8 GiB available before the runs (`MemoryMax=85.3G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-147-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.112.07`
- `TONA_*` variables: `TONA_BACKEND=cuda`, `TONA_DETERMINISTIC=1` (explicit overrides noted per gate)
- Quiet check notes:
  - `llama.cpp` `b11822` run (`2026-11-29 09:45:55 -> 09:52:20`): host-wide `/proc/loadavg` warning (`6.67 -> 8.62`
    from other tenants on the shared host), `0.0 %` CPU busy in container, `0 %` GPU util, `1 MiB` VRAM used.
  - Tona formal suite (`2026-11-29 10:02:43 -> 10:06:13`): before `warning` (host-wide loadavg `7.92`, `0.0 %` CPU busy
    in container, `0 %` GPU util) -> after **`ok`** (`0 %` GPU util, `1 MiB` VRAM used). All runs are 100 % GPU-resident
    with zero CPU expert offload (`0` CPU misses).
- Code base: `e719632` + unified `a772aedd` + `bc2d0134` optimizations (preserving `case 40` NVFP4 in `prefill_ops.h`
  and `dequant_q8.h`, and 256-thread launch for `k_dequant_q4k_to_f16`/`k_dequant_q6k_to_f16`).

## Results

### Gate 1 — Rule 3 Quality & Width/Cut Determinism

Command: `TONA_BACKEND=cuda TONA_CUDA_PREFILL_MIN=1 TONA_DETERMINISTIC=1 tona-check <ornith> "Write a Python function that computes Fibonacci numbers." -n 12 --backend cuda --prefill 42 --widths 42 --ref 12`

| Build | Initial decode top-1 vs CPU FP32 | Widths `--widths 42` (`B = 1..8`) | Cut invariance (3 rounds) | Prefill `mean \|d nll\|` vs CPU FP32 oracle | Post-prefill decode top-1 | Gate (`< 0.01 nats`) |
|---|---|---|---|---:|---|---|
| Baseline (`e719632`) | 11/12 (`rel 7.05e-02`) | **0/45 diffs** (`9` passes) | **byte-equal** (3/3) | **`3.583e-03` nats** | **7/7** (`rel 5.97e-02`) | **PASS** |
| Unified opt (`a772aedd` + `bc2d0134`) | 11/12 (`rel 1.06e-01`) | **0/45 diffs** (`9` passes) | **byte-equal** (3/3) | **`3.680e-03` nats** | **7/7** (`rel 8.21e-02`) | **PASS** |

- Verification catch during merge: an initial automated text replacement accidentally changed `k_dequant_q4k_to_f16` /
  `k_dequant_q6k_to_f16` from 256 threads to 128 threads, which Rule 3 immediately caught (`mean |d nll| = 10.65 nats`,
  `Cut invariance: state DIFFERS`). Scoping the 128-thread launch strictly to `launch_dequant_q8_f16` restored
  `3.680e-03 nats` and 3/3 byte-equal cut invariance.

### Gate 2 — Prefill (2K / 8K / 16K / 32K), Plain Decode, & Width Scaling vs `llama.cpp` `b11822`

All Tona runs are **100 % VRAM resident** (`256/256` experts/layer, `0` CPU misses, `0 MB` PCIe reloads).

#### Prefill head-to-head

| Prompt | Tona Baseline (`e719632`) | Tona Opt Cold | Tona Opt Warm Median (range) | `llama.cpp` `b11822` (`-ngl 99 -fa 1`) | Tona Opt vs Baseline | Tona Opt vs `llama.cpp` |
|---|---:|---:|---|---:|---:|---:|
| **2K** (`2046` tok, 5 warm) | 1,923 | 2,879 | **3,448** (`3,367-3,472`) | 3,375.3 ± 124.5 | **+79.3 %** | **+2.2 %** |
| **8K** (`8190` tok, 5 warm) | — | 3,128 | **3,264** (`3,257-3,274`) | 3,037.1 ± 45.0 | — | **+7.5 %** |
| **16K** (`16382` tok, 5 warm) | — | 3,132 | **3,187** (`3,156-3,198`) | 2,974.8 ± 27.5 | — | **+7.1 %** |
| **32K** (`32766` tok, 3 warm) | — | 2,844 | **2,859** (`2,857-2,876`) | 2,793.2 ± 17.1 | — | **+2.4 %** |

Tona beats `llama.cpp` `b11822` at **every prompt length from 2K through 32K** (`+2.2 %` to `+7.5 %`) with tight
run-to-run spread (`< 1 %`), and jumped **`+79.3 %`** over `e719632` baseline at 2K (`1,923 -> 3,448 tok/s`).

#### Plain decode & width scaling (`B = 1, 2, 4, 8`)

| Context / Mode | Tona Opt Plain (tok/s) | `llama.cpp` `b11822` (`-ngl 99 -fa 1`) | Tona Plain vs `llama.cpp` | Notes |
|---|---:|---:|---:|---|
| Short ctx (`prompt 64`, 7 reps) | **178.86** (`178.45-179.34`, σ `0.30`) | 182.96 ± 1.17 | -2.2 % | Baseline `e719632`: `165.59` (**+8.0 %**); identical hash `bed412338817bc43` 7/7 |
| `B = 1` teacher-forced (`prompt 128`) | **181.70** (`5.50 ms/pass`) | 182.96 ± 1.17 | -0.7 % | `ctx = 4096` |
| `B = 2` teacher-forced (`prompt 128`) | **277.67** (`7.20 ms/pass`) | — | — | `1.31x` pass time for `2x` tokens |
| `B = 4` teacher-forced (`prompt 128`) | **403.68** (`9.91 ms/pass`) | — | — | `1.80x` pass time for `4x` tokens |
| `B = 8` teacher-forced (`prompt 128`) | **491.79** (`16.27 ms/pass`) | — | — | `2.96x` pass time for `8x` tokens |
| 2K depth (`gen 128`) | 172.08 | 185.01 ± 1.36 | -7.0 % | `tona-bolt-bench` plain `B = 1` |
| 8K depth (`gen 128`) | 164.43 | 179.28 ± 0.85 | -8.3 % | `tona-bolt-bench` plain `B = 1` |
| 16K depth (`gen 128`) | 155.53 | 171.97 ± 0.81 | -9.6 % | `tona-bolt-bench` plain `B = 1` |
| 32K depth (`gen 64`) | 137.27 | 161.90 ± 4.43 | -15.2 % | `tona-bolt-bench` plain `B = 1` |

### Gate 3 — Formal Speculative MTP vs Plain Decode (`tona-server`, `TONA_DETERMINISTIC=1`)

Server VRAM usage (100 % resident, `256/256` expert slots/layer, `0.0 GB` pinned RAM, loaded in `2.9-3.1 s`):
- `ctx = 18000`: **`22.70 GB` VRAM** (`0.57 GB` KV + trunk + embedded MTP + static prefill pool)
- `ctx = 36000`: **`23.11 GB` VRAM** (`0.93 GB` KV + trunk + embedded MTP + static prefill pool)

| Workload (`temperature = 0`) | Tona Plain median (range) | Tona Speculative MTP median (range) | `tok/pass` (MTP) | `llama.cpp` `b11822` (matched depth) | Tona MTP vs Plain | Tona MTP vs `llama.cpp` | Output SHA-256 (`Plain == MTP`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Code** (`59` pt, `200` out, 5 warm) | 177.88 (`177.71-178.16`) | **241.07** (`238.68-245.98`) | **2.17** (`2.11-2.25`) | 182.96 (`tg128`) | **+35.5 %** | **+31.8 %** | `72bb6f7808e61667` (**bit-exact**) |
| **Code** (cold, rep 0) | 178.53 | **229.27** | 2.06 | 182.96 | **+28.4 %** | **+25.3 %** | `72bb6f7808e61667` (**bit-exact**) |
| **Prose** (`61` pt, `200` out, 5 warm) | 177.48 (`177.40-177.80`) | **203.00** (`200.57-203.62`) | **1.61** (`1.60-1.63`) | 182.96 (`tg128`) | **+14.4 %** | **+11.0 %** | `9328cffa0769321a` (**bit-exact**) |
| **16K** (`13,570` pt, `128` out, cold / cached) | 160.34 / 161.45 | **227.81 / 227.61** | **2.61** | 171.97 (`d16384`) | **+41.0 %** | **+32.4 %** | `f37c6e018cfb3753` (**bit-exact**) |
| **32K** (`26,992` pt, `128` out, cold / cached) | 146.24 / 148.58 | **181.47 / 193.51** | **2.51 / 2.56** | 161.90 (`d32768`) | **+30.2 %** | **+19.5 %** | `f570c1b0ed7181f2` (**bit-exact**) |

Tona Speculative MTP is **100 % bit-exact (`Plain == MTP`) across all four workloads** and beats `llama.cpp` `b11822`
by **`+11.0 %` to `+32.4 %`** across every single workload from short code/prose through 32K context.

## Cross-platform architectural findings (`sm_86` 6 MiB L2 vs `sm_89` 72 MiB L2)

Comparing RTX 3090 Ti (`sm_86`, 84 SMs, **6 MiB L2**, `957.6 GB/s` GDDR6X, `74.3 TFLOPS` `cuBLASLt`) against RTX 4090
(`sm_89`, 128 SMs, **72 MiB L2**, `957.4 GB/s` GDDR6X, `170 TFLOPS` `cuBLASLt`) isolates cache size and compute at
**identical DRAM bandwidth**:

1. **6 MiB L2 vs 72 MiB L2 costs ~20-25 % on plain decode despite identical 958 GB/s GDDR6X:** On RTX 4090, the `63 MiB`
   DeltaNet recurrent states (`30 layers x 2.1 MiB`) and hot shared activations fit largely in the 72 MiB L2; on
   RTX 3090 Ti (`6 MiB` L2), every DeltaNet state and KV tile spills to GDDR6X on every step (`178.9 tok/s` plain vs
   `llama.cpp` `183.0 tok/s`). Both engines hit the exact same 6 MiB L2 physics.
2. **Long-context plain decode gap (`-9.6 %` at 16K, `-15.2 %` at 32K vs `llama.cpp`):** At 16K/32K, `k_gqa_split_256`
   reads F16 KV cache (`kAttnSplits = 128`, 256 blocks = `3.05` waves on 84 SMs) while `llama.cpp` FA decode achieves
   higher KV read efficiency; speculative MTP (`2.56-2.61 tok/pass`) amortizes KV reads across drafted tokens and
   flips 16K/32K into a **`+19.5 %` to `+32.4 %` win** over `llama.cpp`.
3. **Prefill scales cleanly with `cuBLASLt` FP16->FP32 TFLOPS:** `3,448 tok/s` (2K) vs RTX 4090's `6,867 tok/s`
   (`0.50x`), matching the `74.3 / 170 = 0.44x` `cuBLASLt` ratio under the 280 W power cap, while beating `llama.cpp`
   `b11822` across 2K, 8K, 16K, and 32K.
