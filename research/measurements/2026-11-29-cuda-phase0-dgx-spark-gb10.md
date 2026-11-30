# 2026-11-29: CUDA Phase 0 microbenchmarks on DGX Spark GB10 (#40)

Hardware inventory for the NVIDIA CUDA backend on Grace Blackwell Unified Memory ([docs/backends/blueprint.md](../../docs/backends/blueprint.md), [docs/backends/cuda.md](../../docs/backends/cuda.md)). Tool: `bench/cuda/phase0_micro.cu` compiled with `nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -ldl`, plus a standalone Unified Memory allocator/reclaim probe (`cudaMalloc`, `cudaHostAllocMapped`, `cudaMallocManaged`, pageable `malloc`) and `mxf4` FP4 probe (`__CUDA_ARCH_FEAT_SM121_ALL`). All GPU runs used `CUDA_VISIBLE_DEVICES=0`. Bandwidth is decimal GB/s ($10^9$ B/s).

### Test conditions

Output of `python3 tools/hw_report.py` on the measurement host (containerized Linux aarch64 environment with direct GB10 GPU passthrough):

- CPU: ARM Grace GB10 (10x Cortex-X925 up to 3.90 GHz + 10x Cortex-A725 up to 2.81 GHz, 20 cores / 20 threads, `aarch64`, SVE2/BF16/I8MM; `hw_report.py` reports `unknown, unknown cores / 20 threads`)
- GPU: NVIDIA GB10 (`10de:2e12`, `sm_121`, CC 12.1, Blackwell integrated SoC), `121.69 GiB` (`130,661,007,360 B`) Unified Memory
- RAM: 121.7 GiB total, 117.3 GiB available before the run (shared Unified Memory pool)
- OS: Ubuntu 24.04.5 LTS, kernel `7.0.0-1022-nvidia` (`aarch64`)
- Driver and toolkit: KMD `620.70.06`, CUDA UMD `13.5` (`13050`), `nvcc 13.2` (`V13.2.86`, runtime `13020`), `g++ 13.3.0`
- TONA_* variables: none set
- cgroup limits of this shell: `MemoryMax=116.8G`, `MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): 0.21, 0.37, 0.26
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- sandbox: yes (`/.dockerenv` exists; bare-metal GPU passthrough)
- Commit: `c9de66b` (clean tree)
- Quiet check before and after `phase0_micro` + UM probe (`2026-11-29 08:12:40` -> `08:13:05`): `ok -> ok`
- Quiet check before and after `mxf4` FP4 + page-cache reclaim probe (`2026-11-29 08:15:04` -> `08:15:18`): `ok -> ok`

## Plan (written before the run)

**Scope.** Measure the Phase 0 inventory on NVIDIA GB10 (`sm_121`, ARM64 Linux, 121.7 GiB Unified Memory):

1. Device attributes (`cudaDeviceGetAttribute`: SMs, L2, shared memory, cooperative launch, kernel exec timeout, Unified Memory attributes).
2. Memory bandwidth: `cudaMalloc` read/write/copy (`1` to `1024 MiB`, zeros compression control) plus Unified Memory allocator comparison (`cudaMalloc`, `cudaHostAllocMapped`, `cudaMallocManaged`, pageable `malloc`, 1 GiB random read, 5 reps each) and `cudaMemGetInfo` vs `/proc/meminfo` `MemAvailable` page-cache reclaim test (`cudaMalloc(92 GiB)` while `MemFree < 92 GiB`).
3. Compute peaks: vector FMA f32, PTX `mma.sync` (`f16 -> f32`, `f16 -> f16`, `bf16 -> f32`, `int8 -> i32`, `int4 -> i32`, `fp8 e4m3 -> f32/f16`, `mxf4 fp4 -> f32` on `sm_121a`), and `cuBLASLt` 4096x4096 GEMMs, 5 reps each after 0.4-0.5 s warm-up.
4. Launch overhead, 200/1,000-node CUDA Graphs (empty and dependent), cooperative `grid.sync()` and atomic barriers (`48` to `288` blocks), block-to-block and CPU-GPU pinned flag RTT, 5 reps each.
5. Host-Device `cudaMemcpyAsync` throughput (`64 KiB` to `256 MiB`, pinned, pageable, bidirectional) and clock ramp after `0.1` to `1,000` ms idle gaps (3 trials each).

**Expectations.**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| LPDDR5X read (`cudaMalloc`, 1 GiB) | 240 GB/s | 215-260 GB/s | 80-95 % of 273.1 GB/s LPDDR5X-8533 (256-bit) |
| L2 cache read (16-24 MiB) | ~2,000 GB/s | 1,200-3,000 GB/s | Blackwell GB10 24 MiB L2 |
| PTX `f16 -> f32` / `f16 -> f16` | ~120 / ~120 TFLOPS | +-15 % | 48 SMs x ~2.4 GHz Blackwell datacenter/workstation Tensor Cores |
| PTX `fp8` / `mxf4 fp4` | ~240 / ~480 TFLOPS | +-15 % | 2x / 4x scaling over `f16` |
| CUDA Graph dependent node | 0.5-1.5 us | 0.3-2.5 us | Measured 0.603 us on RTX 5060 Ti `sm_120` |
| CPU-GPU pinned flag half RTT | 0.3-0.8 us | 0.2-1.5 us | Coherent Grace-Blackwell NVLink-C2C SoC |
| `cudaMemGetInfo` free vs `MemAvailable` | `cudaMemGetInfo` < `MemAvailable` | qualitative | Linux UMA reports `MemFree`, excludes page cache |
| `cudaDevAttrKernelExecTimeout` | 0 | exact | Headless Linux compute GPU |

**Active tooling.** `nvcc 13.2.86` (`-O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a`), no profiler attached, no `TONA_*` variables set.

## Results

### Device inventory

| Attribute | Measured value |
|---|---|
| GPU | NVIDIA GB10 (`sm_121`, CC 12.1, Blackwell integrated SoC) |
| SMs / max threads per SM | 48 SMs / 1,536 threads per SM (6,144 FP32 cores) |
| Shared memory per SM / opt-in per block | 100 KiB (`102,400 B`) / 99 KiB (`101,376 B`) |
| L2 cache | 24 MiB (`25,165,824 B`) |
| Unified Memory (CUDA total / cgroup cap) | `130,661,007,360 B` (`121.69 GiB`) / `116.8 GiB` cgroup `MemoryMax` |
| Memory bus / clock / vendor peak | 256-bit LPDDR5X @ `8,533 MT/s` = **273.1 GB/s** |
| Boost clock (attr) | `2,418 MHz` |
| `cudaDevAttrIntegrated` / `UnifiedAddressing` | `1` / `1` |
| `cudaDevAttrManagedMemory` / `ConcurrentManagedAccess` | `1` / `1` |
| `cudaDevAttrCanMapHostMemory` / `PageableMemoryAccess` | `1` / `1` (`hostPageTables=1`, `directManagedHost=0`) |
| `cudaDevAttrCooperativeLaunch` | `1` (`6 blocks/SM x 48 SMs = 288 blocks` at 256 threads/block) |
| `cudaDevAttrKernelExecTimeout` | `0` (no OS watchdog) |
| `cudaDevAttrHostNativeAtomicSupported` | `1` |
| Driver / CUDA UMD / Runtime | KMD `620.70.06` / UMD `13.5` (`13050`) / Runtime `13.2` (`13020`) |
| Persistence mode / idle state | Enabled / P0, `33-34 C`, `7-11 W` |

### Unified Memory, L2 cache, and allocator bandwidth

Resident grid: `288 blocks x 256 threads` (`6 blocks/SM`), 5 repetitions each.

| Measurement | Working set (MiB) | Median (GB/s) | Min-Max (GB/s) | sigma | Share of 273.1 GB/s |
|---|---:|---:|---:|---:|---:|
| `phase0_micro` read zeros (control) | 1,024 | 229.3 | 224.1-235.8 | 4.31 | 84.0 % |
| `phase0_micro` read random | 1 | 7,051 | 7,035-7,066 | 11.5 | 25.8x (L1+L2) |
| `phase0_micro` read random | 2 | 10,016 | 10,012-10,022 | 4.72 | 36.7x (L1+L2) |
| `phase0_micro` read random | 4 | 11,759 | 11,757-11,823 | 28.8 | 43.1x (L1+L2) |
| `phase0_micro` read random | 8 | 7,032 | 6,734-7,277 | 204 | 25.7x (L2) |
| `phase0_micro` read random | 16 | 2,184 | 2,017-2,186 | 72.7 | 8.00x (L2) |
| `phase0_micro` read random | 24 | 2,088 | 2,061-2,093 | 13.0 | 7.65x (L2) |
| `phase0_micro` read random | 32 | 758.7 | 718.3-836.9 | 45.8 | 2.78x (cliff) |
| `phase0_micro` read random | 48 | 232.7 | 230.5-236.1 | 2.09 | 85.2 % |
| `phase0_micro` read random | 64 | 236.1 | 226.9-238.1 | 4.68 | 86.5 % |
| `phase0_micro` read random | 128 | 237.2 | 229.3-237.5 | 3.55 | 86.9 % |
| `phase0_micro` read random | 256 | 235.9 | 235.6-236.1 | 0.18 | 86.4 % |
| `phase0_micro` read random | 1,024 | **235.9** | 229.4-236.5 | 3.72 | **86.4 %** |
| `phase0_micro` copy (read+write) | 16 / 64 / 1,024 | 237.0 / 234.1 / 222.3 | 217.4-237.1 | 2.28-3.19 | 81.4 % (1 GiB) |
| `phase0_micro` write | 1,024 | 196.9 | 196.6-197.0 | 0.17 | 72.1 % |

Unified Memory allocator comparison (1 GiB random read, 4 passes, `288 x 256`, 5 repetitions each):

| Allocator | Median (GB/s) | Min-Max (GB/s) | sigma | Share of `cudaMalloc` |
|---|---:|---:|---:|---:|
| `cudaMalloc` | **245.9** | 240.7-246.3 | 2.33 | 100.0 % (90.0 % of LPDDR5X) |
| `cudaHostAllocMapped` (zero-copy) | **242.2** | 241.8-243.9 | 0.93 | **98.5 %** |
| `malloc` (pageable HMM) | 168.1 | 167.8-168.2 | 0.14 | 68.3 % (-31.7 %) |
| `cudaMallocManaged` (CPU-touched) | 161.7 | 152.2-161.9 | 4.31 | 65.8 % (-34.2 %) |
| `cudaMallocManaged` (GPU-touched) | 161.3 | 152.3-161.9 | 4.15 | 65.6 % (-34.4 %) |

Unified Memory `cudaMemGetInfo` vs `/proc/meminfo` page-cache reclaim probe:

- Initial state with `32.50 GiB` in Linux page cache (`Cached: 34,075,748 kB`):
  - `cudaMemGetInfo`: `free = 85.72 GiB`, `total = 121.69 GiB` (matches `MemFree = 85.72 GiB` and excludes reclaimable page cache).
  - `/proc/meminfo`: `MemAvailable = 116.55 GiB` (`122,212,840 kB`), cgroup `MemoryMax = 116.8 GiB`.
- Reclaim test: with `cudaMemGetInfo` reporting `free = 86.16 GiB`, `cudaMalloc(92 GiB)` succeeded (`cudaSuccess`), touching both ends via `cudaMemset`, leaving `free = 26.06 GiB` while allocated and `118.93 GiB` after `cudaFree`.
- **Architecture rule for GB10:** Use `cudaMalloc` (or `cudaHostAllocMapped` for zero-copy) for all weights; never `cudaMallocManaged` or pageable HMM (32-34 % bandwidth loss). For VRAM budgeting on integrated UMA devices (`cudaDevAttrIntegrated == 1`), `cudaMemGetInfo` under-reports usable memory whenever GGUF files sit in Linux page cache; use `min(total_vram, backend::free_ram_bytes())` so page cache is reclaimed while cgroup `MemoryMax` is still respected.

### Compute peaks (PTX `mma.sync` and `cuBLASLt` 4096x4096)

5 repetitions each after 0.4-0.5 s warm-up. Note: `nvcc` targeting `sm_121a` defines `__CUDA_ARCH_FEAT_SM121_ALL` (not `__CUDA_ARCH_FEAT_SM120_ALL`), so `bench/cuda/phase0_compute.h` was updated to check both macros for `k_mma_fp4_f32`.

| Kernel / GEMM | Median | Min-Max | sigma | Unit | Ratio vs `f16 -> f32` |
|---|---:|---:|---:|---|---:|
| PTX FMA f32 (vector) | 29.02 | 29.02-29.03 | 0.005 | TFLOPS | 0.24x |
| PTX MMA `f16 -> f32` (`m16n8k16`) | **121.94** | 121.92-121.94 | 0.010 | TFLOPS | **1.00x** |
| PTX MMA `bf16 -> f32` (`m16n8k16`) | 121.94 | 121.92-121.96 | 0.014 | TFLOPS | 1.00x |
| PTX MMA `f16 -> f16` (`m16n8k16`) | **121.98** | 121.97-121.99 | 0.010 | TFLOPS | **1.00x** |
| PTX MMA `int8 -> i32` (`m16n8k32`) | **243.95** | 243.92-243.96 | 0.012 | TOPS | **2.00x** |
| PTX MMA `int4 -> i32` (`m16n8k64`) | 46.10 | 46.10-46.10 | 0.003 | TOPS | 0.38x (slow) |
| PTX MMA `fp8 e4m3 -> f32` (`m16n8k32`) | **243.82** | 243.79-243.85 | 0.028 | TFLOPS | **2.00x** |
| PTX MMA `fp8 e4m3 -> f16` (`m16n8k32`) | 243.92 | 243.88-243.93 | 0.019 | TFLOPS | 2.00x |
| PTX MMA `mxf4 fp4 -> f32` (`m16n8k64`, `sm_121a`) | **491.26** | 491.19-491.39 | 0.076 | TFLOPS | **4.03x** |
| `cuBLASLt` f32 (4096x4096) | 20.12 | 19.36-20.15 | 0.337 | TFLOPS | 0.17x |
| `cuBLASLt` tf32 (4096x4096) | 38.52 | 38.24-38.85 | 0.247 | TFLOPS | 0.32x |
| `cuBLASLt` `f16 -> f32` (4096x4096) | **84.98** | 74.42-85.69 | 4.747 | TFLOPS | **0.70x** |
| `cuBLASLt` `f16 -> f16` (4096x4096) | 84.76 | 84.44-85.48 | 0.392 | TFLOPS | 0.70x |
| `cuBLASLt` `bf16 -> f32` (4096x4096) | 84.57 | 84.07-86.02 | 0.801 | TFLOPS | 0.69x |
| `cuBLASLt` `fp8 e4m3 -> f32` (4096x4096, TN) | **189.96** | 189.54-190.21 | 0.242 | TFLOPS | **1.56x** |

Key finding: Unlike GeForce RTX 5060 Ti (`sm_120`), which throttles `f16 -> f32` and `fp8 -> f32` to 1/2 rate (`53.9` and `107.8 TFLOPS`), GB10 (`sm_121`) runs **full-rate FP32 accumulation** on every Tensor-Core mode (`f16 -> f32 == f16 -> f16 == 121.9 TFLOPS`, `fp8 -> f32 == fp8 -> f16 == 243.9 TFLOPS`, `cuBLASLt f16 -> f32 == 85.0 TFLOPS`). Tona's default FP32-accumulated Tensor-Core prefill (`CUBLAS_COMPUTE_32F`) therefore incurs zero throughput penalty on GB10.

### Launch overhead, CUDA Graphs, synchronization, copy engine, and clock ramp

5 repetitions each (clock ramp: 3 trials each).

| Measurement | Size / blocks | Median | Min-Max | sigma | Unit |
|---|---:|---:|---:|---:|---|
| `launch + cudaStreamSynchronize` (round trip) | 1 | **5.982** | 5.197-6.322 | 0.457 | us |
| back-to-back empty / dependent launches | 1 | 1.746 / 1.551 | 1.551-1.776 | 0.016-0.020 | us/kernel |
| CUDA Graph replay, empty | 200 / 1,000 nodes | 0.429 / **0.419** | 0.419-0.429 | 0.000 | us/node |
| CUDA Graph replay, serial dependent | 1,000 nodes | **0.689** | 0.688-0.689 | 0.000 | us/node |
| cooperative `grid.sync()` | 48 / 96 / 192 / 288 | 0.617 / 0.622 / 0.729 / 0.940 | 0.617-0.942 | 0.001-0.113 | us/barrier |
| custom atomic barrier (cooperative) | 48 / 96 / 192 / 288 | 1.151 / 1.164 / 1.202 / 1.268 | 1.149-1.290 | 0.002-0.010 | us/barrier |
| block-to-block ping-pong (half RTT) | 2 blocks | 0.452 | 0.452-0.453 | 0.001 | us |
| CPU-GPU pinned flag (round trip / half RTT) | 1 block | **0.996** / **0.498** | 0.990-1.000 | 0.004 | us |
| `cudaMemcpyAsync` H2D / D2H pinned | 64 KiB | 28.90 / 39.16 | 28.41-39.22 | 0.22-1.55 | GB/s |
| `cudaMemcpyAsync` H2D / D2H pinned | 4 MiB | 57.80 / 58.08 | 57.77-58.09 | 0.01-0.02 | GB/s |
| `cudaMemcpyAsync` H2D / D2H pinned | 64 MiB | **59.34** / **59.27** | 54.56-59.35 | 0.01-2.10 | GB/s |
| `cudaMemcpyAsync` H2D / D2H pageable | 64 / 256 MiB | 59.11 / 59.39 | 50.13-59.41 | 0.01-4.10 | GB/s |
| bidirectional pinned (sum) | 64 / 256 MiB | 59.32 / 59.12 | 55.70-59.34 | 0.01-1.53 | GB/s |
| Clock ramp `k1 / k5` after `0.1 / 1 / 10 / 100 / 1000` ms idle | short kernel | 0.215 / 0.215 / 0.246 / 0.257 / 0.282 vs 0.212 ms | +2 to +70 us | - | ms |

## Comparison: DGX Spark GB10 (`sm_121`) vs RTX 5060 Ti 16 GB (`sm_120`)

| Property | RTX 5060 Ti 16 GB (`sm_120`) | DGX Spark GB10 (`sm_121`) | Ratio (GB10 / 5060 Ti) |
|---|---:|---:|---:|
| SMs / FP32 cores | 36 / 4,608 | **48 / 6,144** | 1.33x |
| Usable GPU memory | 15.48 GiB GDDR7 | **116.8 GiB** UMA (cgroup) / 121.7 GiB total | **7.55x** |
| L2 cache size / read BW | 32 MiB / 2,260 GB/s | 24 MiB / 2,184 GB/s | 0.75x / 0.97x |
| Main memory read BW (1 GiB `cudaMalloc`) | **427.2 GB/s** (GDDR7) | 235.9-245.9 GB/s (LPDDR5X) | **0.55-0.58x** |
| PTX `f16 -> f32` Tensor peak | 53.9 TFLOPS (1/2-rate) | **121.9 TFLOPS** (full-rate) | **2.26x** |
| `cuBLASLt f16 -> f32` (4096) | 52.7 TFLOPS | **85.0 TFLOPS** | **1.61x** |
| `cuBLASLt fp8 e4m3 -> f32` (4096) | 191.9 TFLOPS | 190.0 TFLOPS | 0.99x |
| PTX `mxf4 fp4 -> f32` | 430.3 TFLOPS (`sm_120a`) | **491.3 TFLOPS** (`sm_121a`) | 1.14x |
| CUDA Graph dependent node | 0.603 us/node | 0.689 us/node | 1.14x |
| CPU-GPU pinned flag half RTT | 0.802 us | **0.498 us** | **0.62x** (faster) |
| H2D/D2H copy bandwidth | 14.27 GB/s (PCIe 4.0 x8) | **59.34 GB/s** (UMA copy engine) | **4.16x** |

## Evaluation against the plan and ceilings

| Metric | Planned | Measured | Verdict |
|---|---|---|---|
| LPDDR5X read (1 GiB `cudaMalloc`) | 215-260 GB/s | **235.9-245.9 GB/s** (86.4-90.0 %) | inside |
| `cudaHostAllocMapped` vs `cudaMallocManaged` | measure | **242.2** vs **161.3 GB/s** | finding: avoid managed/HMM (-34 %) |
| `cudaMemGetInfo` vs `MemAvailable` | `cudaMemGetInfo` < `MemAvailable` | `85.7` vs `116.6 GiB`; `92 GiB` `cudaMalloc` succeeded | confirmed: budget from `free_ram_bytes()` on UMA |
| PTX `f16 -> f32` / `f16 -> f16` | ~120 / ~120 TFLOPS | **121.9 / 122.0 TFLOPS** | inside; full-rate FP32 accum (2.26x 5060 Ti) |
| PTX `fp8` / `mxf4 fp4` | ~240 / ~480 TFLOPS | **243.8 / 491.3 TFLOPS** | inside (`sm_121a` uses `__CUDA_ARCH_FEAT_SM121_ALL`) |
| CUDA Graph dependent | 0.3-2.5 us/node | **0.689 us/node** | inside |
| CPU-GPU pinned flag half RTT | 0.2-1.5 us | **0.498 us** | inside |

**Ceiling summary (AGENTS.md rule):**
- **Capacity advantage (100 % residency):** With `116.8 GiB` usable Unified Memory, BOTH **Ornith 1.5 35B Q4_K_M** (`21.7 GB` total) and **Coder IQ1_M + external `mtp-q8_0`** (`58.4 + 4.1 = 62.5 GB` total) fit **100 % resident in GPU memory** (`256/256` experts, **0 CPU misses**, **0 offload transfers**), eliminating the PCIe + CPU offload bottleneck completely.
- **Decode bandwidth ceiling:** The LPDDR5X ceiling is **273.1 GB/s** vendor (**245.9 GB/s** measured `cudaMalloc` read, 90.0 %):
  - **Ornith 1.5 35B Q4_K_M** (~`2.55 GB` active weights/pass at `B=1`): theoretical pure-BW ceiling **96.4 tok/s** plain (`10.4 ms/pass`), up to **~240+ tok/s** with embedded MTP speculation.
  - **Coder IQ1_M** (~`4.50 GB` active weights/pass at `B=1`): theoretical pure-BW ceiling **54.6 tok/s** plain (`18.3 ms/pass`), up to **~135+ tok/s** with resident `mtp-q8_0` speculation (and 0 offload stalls vs 16 GB discrete cards!).
- **Prefill compute ceiling:** With **85.0 TFLOPS** sustained `cuBLASLt f16 -> f32` (**1.61x** RTX 5060 Ti) and **zero PCIe expert streaming** (100 % resident!), prefill on GB10 is purely compute- and LPDDR5X-bound, targeting well above RTX 5060 Ti's offloaded prefill speeds. The next step is Phase 1: UMA memory budgeting + ARM64 Linux build on `sm_121` and 100 %-resident benchmarks against `llama.cpp`.
