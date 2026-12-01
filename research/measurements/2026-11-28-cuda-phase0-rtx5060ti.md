# 2026-11-28: CUDA Phase 0 microbenchmarks on RTX 5060 Ti 16 GB (#40)

Hardware inventory for the NVIDIA CUDA backend ([docs/backends/blueprint.md](../../docs/backends/blueprint.md),
[docs/backends/cuda.md](../../docs/backends/cuda.md)). Tool: `bench/cuda/phase0_micro.cu` compiled with
`nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -ldl`. All GPU runs used `CUDA_VISIBLE_DEVICES=0`
(idle discrete RTX 5060 Ti 16 GB). Bandwidth is decimal GB/s ($10^9$ B/s).

### Test conditions

Output of `python3 tools/hw_report.py` on the measurement host (containerized Linux environment with direct GPU
passthrough; two identical RTX 5060 Ti cards present, all runs pinned to GPU 0):

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (Zen 2, AVX2, no AVX-512)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM (`16,311 MiB` total, `15,849 MiB` free), 0.0 GiB held by others before the run
- RAM: 503.5 GiB, 372.5 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2 (V13.2.86), NVIDIA driver 595.104.02 (`libcublasLt.so.13.4.1.3`)
- TONA_* variables: none set
- cgroup limits of this shell: MemoryMax=241.7G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 0.71, 1.13, 1.05
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- sandbox: yes (`/.dockerenv` exists; bare-metal GPU passthrough, measured directly on GPU 0)
- Commit: `45a1d78` (clean tree)
- Quiet check before the run (`2026-11-28 20:10:58`): `ok` (CPU busy 0.0 %, load 1.58 on 128 threads, GPU busy 0 %, swap 0)
- Quiet check before and after the run (`2026-11-28 20:11:45`): `ok -> ok`, unchanged (CPU busy 0.0 %, GPU busy 0 %, swap 0)

## Plan (written before the run)

**Scope.** Measure every row of the Phase 0 inventory table in [docs/backends/blueprint.md](../../docs/backends/blueprint.md)
on the RTX 5060 Ti 16 GB (`sm_120`):

1. Device attributes (`cudaDeviceGetAttribute`: SMs, L2, shared memory, cooperative launch, kernel exec timeout, clocks, bus width).
2. VRAM read, write, copy (`16`, `64`, `1024 MiB`), zeros compression control, and L2 cache sweep (`1` to `1024 MiB`), 7 repetitions each.
3. Compute peaks: vector FMA f32, PTX `mma.sync` (`f16 -> f32`, `f16 -> f16`, `bf16 -> f32`, `int8 -> i32`, `int4 -> i32`, `fp8 e4m3 -> f32/f16`, `mxf4 fp4 -> f32`), and `cuBLASLt` 4096x4096 GEMMs, 7 repetitions each after 0.4-0.5 s warm-up, with `nvidia-smi` telemetry at 200 ms intervals.
4. Kernel launch + sync round-trip, back-to-back empty and dependent launches, and 200-node / 1,000-node CUDA Graphs (empty and dependent), 7 repetitions each.
5. In-kernel sync: cooperative max grid size, `grid.sync()` and custom atomic barrier across grid sizes, block-to-block ping-pong, and CPU-GPU pinned host-flag ping-pong with a hard 100 ms `globaltimer` safety cap, 7 repetitions each.
6. Clock ramp after idle gaps of `0.1`, `1`, `10`, `30`, `100`, `1,000` ms (3 trials each) plus a follow-up check at `100`, `1,000`, `5,000` ms with a 10.5 ms kernel.
7. PCIe 4.0 x8 link: pinned H2D/D2H (`64 KiB` to `256 MiB`), pageable H2D/D2H (`4`, `64`, `256 MiB`), and simultaneous bidirectional pinned (`4`, `64`, `256 MiB`), 7 repetitions each.
8. Host CPU RAM bandwidth (AVX2, 1 to 64 threads, 2 GiB buffers, 5 repetitions) and NVMe SSD (`O_DIRECT` `pread`: 16 MiB sequential QD 1/4, 2.05 MB and 0.68 MB and 4 KiB random QD 1/16, 4 GiB test file deleted after the run, 3 repetitions).

**Expectations.**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| VRAM read (1 GiB) | 415 GB/s | 380-440 GB/s | 85-98 % of 448 GB/s GDDR7 (128-bit x 28 Gbps) |
| L2 cache read (16-32 MiB) | ~2,000 GB/s | 1,200-3,000 GB/s | Blackwell GB206 32 MiB L2 |
| FMA f32 | ~24 TFLOPS | 21-28 TFLOPS | 36 SMs x 128 cores x 2 x ~2.6-2.9 GHz |
| Tensor f16 -> f32 / f16 -> f16 | ~50 / ~100 TFLOPS | +-15 % | GeForce Ada/Blackwell 1/2-rate FP32 accumulate |
| Tensor int8 / fp8 / fp4 | ~200 / ~200 / ~400 TOPS | +-15 % | 2x/4x/8x scaling over f16 -> f32 |
| CUDA Graph dependent node | 0.5-1.5 us | 0.3-2.5 us | NVIDIA hardware command processor |
| Cooperative `grid.sync()` | 0.5-1.0 us | 0.4-1.5 us | Reference gfx1200 measured 0.75 us |
| CPU-GPU pinned flag half RTT | 0.7-1.5 us | 0.5-3.0 us | Reference gfx1200 measured 0.73 us over PCIe |
| PCIe 4.0 x8 pinned H2D/D2H | 14.0 GB/s | 12.5-14.8 GB/s | ~90 % of 15.75 GB/s PCIe 4.0 x8 |
| `cudaDevAttrKernelExecTimeout` | 0 | exact | Headless compute GPU on Linux |

**Active tooling.** `nvcc 13.2.86` (`-O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a`), `g++ 13.3.0` (`-O3 -mavx2 -fopenmp`), `nvidia-smi` telemetry sampler during compute block only. No profiler attached, no `TONA_*` variables set.

## Results

### Device inventory

| Attribute | Measured value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti (`sm_120`, CC 12.0, GB206) |
| SMs / max threads per SM | 36 SMs / 1,536 threads per SM (4,608 FP32 cores) |
| Shared memory per SM / opt-in per block | 100 KiB (`102,400 B`) / 99 KiB (`101,376 B`) |
| L2 cache | 32 MiB (`33,554,432 B`) |
| VRAM | `16,619,667,456 B` (`15.48 GiB` CUDA usable; `16,311 MiB` total in `nvidia-smi`) |
| Memory bus / clock / vendor peak | 128-bit GDDR7 @ `14,001 MHz` (`28 Gbps`) = **448.0 GB/s** |
| Boost clock (attr) / sustained compute clock | `2,662 MHz` attr (`3,180 MHz` max) / **2,910 MHz** median (`2,797-2,925 MHz`, 54 active samples) |
| Power limit / sustained compute draw / max temp | `180 W` (`190 W` max) / `80.7 W` median (`125.0 W` max) / `49 C` max |
| PCIe link (host-limited) | PCIe 4.0 x8 (card supports PCIe 5.0 x8; EPYC 7742 host is PCIe 4.0) |
| `cudaDevAttrCooperativeLaunch` | `1` (max cooperative grid: `6 blocks/SM x 36 SMs = 216 blocks` at 256 threads/block) |
| `cudaDevAttrKernelExecTimeout` | `0` (headless Linux compute GPU; no OS watchdog active) |
| `cudaDevAttrHostNativeAtomicSupported` | `0` (standard `volatile` + `__threadfence_system()` flags work over PCIe) |
| Driver / CUDA runtime | NVIDIA `595.104.02` / CUDA `13.2` (`13020`) |
| Persistence mode / idle P-state | Enabled / P8 (`270 MHz` SM, `405 MHz` mem, `7.42 W`) |

### VRAM and L2 cache bandwidth

Resident grid: `216 blocks x 256 threads` (`6 blocks/SM`), 7 repetitions each.

| Measurement | Working set (MiB) | Median (GB/s) | Min-Max (GB/s) | sigma | Share of 448 GB/s |
|---|---:|---:|---:|---:|---:|
| read zeros (control) | 1,024 | 426.8 | 426.2-427.3 | 0.34 | 95.3 % |
| read random | 1 | 6,945 | 6,565-6,975 | 147 | 15.5x (L1+L2) |
| read random | 2 | 8,974 | 8,947-9,001 | 21.7 | 20.0x (L1+L2) |
| read random | 4 | 9,571 | 9,532-10,013 | 168 | 21.4x (L1+L2) |
| read random | 8 | 5,414 | 5,277-5,510 | 83.9 | 12.1x (L2) |
| read random | 16 | 2,260 | 2,259-2,263 | 1.57 | 5.04x (L2) |
| read random | 24 | 2,239 | 2,234-2,241 | 2.13 | 5.00x (L2) |
| read random | 32 | 2,245 | 2,186-2,247 | 22.4 | 5.01x (L2) |
| read random | 48 | 434.3 | 428.2-620.6 | 85.8 | 96.9 % (cliff) |
| read random | 64 | 429.6 | 427.7-441.3 | 6.26 | 95.9 % |
| read random | 128 | 427.1 | 426.9-427.7 | 0.31 | 95.3 % |
| read random | 256 | 427.0 | 426.6-427.1 | 0.17 | 95.3 % |
| read random | 1,024 | **427.2** | 426.9-427.4 | 0.16 | **95.4 %** |
| write | 1,024 | 423.1 | 422.7-424.1 | 0.44 | 94.4 % |
| copy (read+write) | 16 | 1,729 | 1,700-1,746 | 17.2 | 3.86x (L2) |
| copy (read+write) | 64 | 383.3 | 383.2-384.8 | 0.57 | 85.6 % |
| copy (read+write) | 1,024 | 382.2 | 381.9-382.3 | 0.13 | 85.3 % |

Zeros and random 1 GiB reads match (`426.8` vs `427.2 GB/s`): hardware memory compression does not distort the measurement. The 32 MiB L2 delivers **2.25 TB/s** (5.3x GDDR7, and 1.9x faster than the reference RX 9060 XT's 32 MiB Infinity Cache at 1.18 TB/s).

### Compute peaks (PTX `mma.sync` and `cuBLASLt` 4096x4096)

Sustained SM clock during compute: **2,910 MHz** median (`2,797-2,925 MHz`), memory `13,801 MHz`, `80.7 W` median (`125.0 W` max), `49 C` max. 7 repetitions each.

| Kernel / GEMM | Median | Min-Max | sigma | Unit | Ratio vs `f16 -> f32` |
|---|---:|---:|---:|---|---:|
| PTX FMA f32 (vector) | 25.56 | 25.56-25.56 | 0.003 | TFLOPS | 0.47x |
| PTX MMA `f16 -> f32` (`m16n8k16`) | **53.92** | 53.91-53.92 | 0.003 | TFLOPS | 1.00x |
| PTX MMA `bf16 -> f32` (`m16n8k16`) | 53.90 | 53.90-53.91 | 0.003 | TFLOPS | 1.00x |
| PTX MMA `f16 -> f16` (`m16n8k16`) | **107.74** | 107.71-107.75 | 0.014 | TFLOPS | **2.00x** |
| PTX MMA `int8 -> i32` (`m16n8k32`) | **215.48** | 215.44-215.52 | 0.027 | TOPS | **4.00x** |
| PTX MMA `int4 -> i32` (`m16n8k64`) | 40.63 | 40.62-40.90 | 0.102 | TOPS | 0.75x (slow) |
| PTX MMA `fp8 e4m3 -> f32` (`m16n8k32`) | 107.84 | 107.83-107.86 | 0.011 | TFLOPS | 2.00x |
| PTX MMA `fp8 e4m3 -> f16` (`m16n8k32`) | **215.50** | 215.49-215.53 | 0.020 | TFLOPS | **4.00x** |
| PTX MMA `mxf4 fp4 -> f32` (`m16n8k64`, `sm_120a`) | **430.26** | 428.56-430.82 | 1.109 | TFLOPS | **7.98x** |
| `cuBLASLt` f32 (4096x4096) | 18.13 | 17.94-18.14 | 0.090 | TFLOPS | 0.34x |
| `cuBLASLt` tf32 (4096x4096) | 25.57 | 25.57-25.58 | 0.003 | TFLOPS | 0.47x |
| `cuBLASLt` `f16 -> f32` (4096x4096) | 52.72 | 52.71-52.73 | 0.007 | TFLOPS | 0.98x |
| `cuBLASLt` `bf16 -> f32` (4096x4096) | 52.77 | 52.76-52.78 | 0.008 | TFLOPS | 0.98x |
| `cuBLASLt` `f16 -> f16` (4096x4096) | **97.48** | 97.43-97.52 | 0.031 | TFLOPS | **1.81x** |
| `cuBLASLt` `fp8 e4m3 -> f32` (4096x4096, TN) | **191.92** | 191.54-192.72 | 0.366 | TFLOPS | **3.56x** |
| `cuBLASLt` `int8 -> i32` (4096x4096, col-major) | unsupported | - | - | - | `CUBLAS_STATUS_NOT_SUPPORTED` (rc=15) |

Key compute findings:
- GeForce `sm_120` throttles FP32-accumulated FP16/BF16 Tensor Cores to **53.9 TFLOPS** (0.58x of the reference RX 9060 XT's 92.7 TFLOPS), while FP16-accumulated MMA reaches **107.7 TFLOPS** (2.00x).
- `int8 -> i32` runs at full **215.5 TOPS** (4.00x `f16 -> f32`), answering open question 5 of [docs/backends/cuda.md](../../docs/backends/cuda.md). Standard column-major `cuBLASLt` INT8 returned `rc=15` (`CUBLAS_STATUS_NOT_SUPPORTED`) in CUDA 13.2 on `sm_120`; custom PTX `mma.sync` unlocks the full 215.5 TOPS.
- `cuBLASLt` FP8 `e4m3` reaches **191.9 TFLOPS** sustained (89 % of the 215.5 TFLOPS `fp8 -> f16` ceiling) out of the box using fast-accumulate kernels.
- `int4 -> i32` compiles on `sm_120` but measures only **40.6 TOPS** (0.19x of INT8): Blackwell `sm_120` has no fast integer INT4 tensor path.
- Block-scaled `mxf4` FP4 (`kind::mxf4.block_scale.scale_vec::2X`) reaches **430.3 TFLOPS** (8.0x `f16 -> f32`), and requires `-gencode arch=compute_120a,code=sm_120a` (base `sm_120` rejects `.block_scale` in `ptxas`).

### Launch overhead, CUDA Graphs, and in-kernel synchronization

7 repetitions each.

| Measurement | Size / blocks | Median | Min-Max | sigma | Unit |
|---|---:|---:|---:|---:|---|
| `launch + cudaStreamSynchronize` (round trip) | 1 | **6.583** | 6.484-6.596 | 0.039 | us |
| back-to-back empty launches | 1 | 2.846 | 2.835-2.865 | 0.009 | us/kernel |
| back-to-back dependent launches | 1 | 2.894 | 2.865-2.907 | 0.015 | us/kernel |
| CUDA Graph replay, empty | 200 nodes | 0.389 | 0.389-0.390 | 0.000 | us/node |
| CUDA Graph replay, empty | 1,000 nodes | **0.381** | 0.381-0.381 | 0.000 | us/node |
| CUDA Graph replay, serial dependent | 1,000 nodes | **0.603** | 0.603-0.603 | 0.000 | us/node |
| cooperative `grid.sync()` | 36 blocks (1/SM) | **0.534** | 0.532-0.535 | 0.001 | us/barrier |
| cooperative `grid.sync()` | 72 blocks (2/SM) | 0.536 | 0.534-0.537 | 0.001 | us/barrier |
| cooperative `grid.sync()` | 144 blocks (4/SM) | 0.539 | 0.538-0.541 | 0.001 | us/barrier |
| cooperative `grid.sync()` | 216 blocks (6/SM, max) | **0.780** | 0.777-0.781 | 0.001 | us/barrier |
| custom atomic barrier (cooperative) | 36 / 72 / 144 / 216 | 0.975 / 0.994 / 1.027 / 1.074 | 0.973-1.075 | 0.002 | us/barrier |
| block-to-block ping-pong (half RTT) | 2 blocks | 0.393 | 0.389-0.394 | 0.002 | us |
| CPU-GPU pinned `volatile` flag (round trip) | 1 block | **1.604** | 1.601-1.610 | 0.003 | us |
| CPU-GPU pinned `volatile` flag (half RTT) | 1 block | **0.802** | 0.800-0.805 | 0.002 | us |

CUDA Graph dependent replay (**0.603 us/node**) is virtually tied with cooperative `grid.sync()` (**0.534-0.780 us/barrier**), unlike HIP Graphs on gfx1200 (2.08 us/node vs 0.75 us `grid.sync()`). A 1,000-node dependent decode graph has only **0.60 ms** total dispatch overhead and avoids Windows TDR timeout risk and cooperative grid occupancy limits.

### Clock ramp after idle

Idle GPU sits in P8 (`270 MHz` SM, `405 MHz` mem, `7.42 W`, Persistence Mode Enabled).

| Idle gap (ms) | Short kernel `k1` / `k5` (ms, 3 trials) | 10.5 ms kernel `k1` / `k5` (ms) | Slowdown `k1/k5` |
|---:|---:|---:|---:|
| 0.1 | 0.355 / 0.352 | - | 1.009x (+3 us) |
| 1 | 0.356 / 0.352 | - | 1.011x (+4 us) |
| 10 | 0.356 / 0.352 | - | 1.011x (+4 us) |
| 30 | 0.355 / 0.352 | - | 1.009x (+3 us) |
| 100 | 0.369 / 0.352 | 10.51 / 10.51 | 1.001x (+17 us) |
| 1,000 | 0.372 / 0.352 | 10.53 / 10.51 | 1.002x (+20 us) |
| 5,000 | - | 10.53 / 10.51 | 1.002x (+20 us) |

No clock-hold spin kernel is needed: ramp overhead is **~20 us** even after 5 s idle in P8 (compared to +237 ms on RX 9060 XT and 3.3x for ~16 ms on Apple M1 Max).

### Watchdog and timeout

- **Measured on this headless Linux system:** `cudaDevAttrKernelExecTimeout = 0` (no OS kernel execution timeout).
- **Windows (any display GPU):** WDDM TDR resets the GPU after **2 s** for non-preemptible GPU work, bug-checking after five hangs in a minute ([V], Microsoft Learn).
- **Linux with a desktop on the same GPU:** `cudaDevAttrKernelExecTimeout` reports whether the display watchdog is active (typically a few seconds under X11; Wayland behavior varies by driver).
- **Safety rule:** Every device wait loop enforces a hard `globaltimer` cap well below 2 s (`TONA_CUDA_WAIT_MS = 100 ms`, 20x margin below Windows TDR), and long prefill submissions are split below `250 ms` per kernel launch.

### PCIe 4.0 x8 host link

7 repetitions each. RTX 5060 Ti silicon supports PCIe 5.0 x8 (~28 GB/s usable on a PCIe 5.0 motherboard); this EPYC 7742 host links at PCIe 4.0 x8 (15.75 GB/s theoretical).

| Transfer | Block size | Median (GB/s) | Min-Max (GB/s) | sigma |
|---|---:|---:|---:|---:|
| H2D pinned | 64 KiB | 11.94 | 11.91-11.94 | 0.013 |
| D2H pinned | 64 KiB | 13.99 | 13.99-14.00 | 0.004 |
| H2D pinned | 256 KiB | 13.61 | 13.60-13.61 | 0.002 |
| D2H pinned | 256 KiB | 14.13 | 14.13-14.13 | 0.002 |
| H2D pinned | 1 MiB | 14.08 | 14.08-14.08 | 0.001 |
| D2H pinned | 1 MiB | 14.14 | 14.14-14.14 | 0.001 |
| H2D pinned | 4 MiB | 14.22 | 14.22-14.22 | 0.001 |
| D2H pinned | 4 MiB | 14.14 | 14.14-14.14 | 0.001 |
| H2D pinned | 16 MiB | 14.26 | 14.25-14.26 | 0.002 |
| D2H pinned | 16 MiB | 14.14 | 14.14-14.14 | 0.001 |
| H2D pinned | 64 MiB | 14.26 | 14.26-14.27 | 0.002 |
| D2H pinned | 64 MiB | 14.14 | 14.14-14.14 | 0.002 |
| H2D pinned | 256 MiB | **14.27** | 14.26-14.27 | 0.002 |
| D2H pinned | 256 MiB | **14.14** | 14.14-14.14 | 0.001 |
| H2D pageable | 4 / 64 / 256 MiB | 11.86 / 13.91 / 14.06 | 11.73-14.08 | 0.015-0.079 |
| D2H pageable | 4 / 64 / 256 MiB | 8.92 / 10.53 / 10.57 | 8.79-10.61 | 0.028-0.051 |
| bidirectional pinned (sum) | 4 / 64 / 256 MiB | 20.63 / 20.80 / **20.82** | 20.58-20.83 | 0.012-0.026 |

Pinned H2D saturates at **14.27 GB/s** (90.6 % of PCIe 4.0 x8) from 4 MiB upward; pageable D2H drops 25 % (`10.57` vs `14.14 GB/s`). Bidirectional sum reaches **20.82 GB/s** (1.46x unidirectional, not 2x).

### Host CPU RAM (AVX2) and NVMe SSD (`O_DIRECT`)

CPU RAM: AMD EPYC 7742 (8-channel DDR4, Zen 2, AVX2, 2 GiB buffers, 5 repetitions). Note: consumer desktop PCs have dual-channel DDR5 (`58-72 GB/s`) or DDR4 (`~40 GB/s`).

| Threads | AVX2 read median (GB/s) | AVX2 copy median (GB/s) |
|---:|---:|---:|
| 1 | 20.0 | 35.9 |
| 2 | 37.9 | 68.6 |
| 4 | 62.4 | 79.3 |
| 8 | 101.3 | 126.2 |
| 16 | 114.3 | 122.7 |
| 32 | **130.0** | **136.6** |
| 64 | 127.2 | 51.4 |

NVMe SSD (`O_DIRECT = 1`, 4 GiB random test file deleted after run, 3 repetitions, dual WD_BLACK SN850X host storage):

| Pattern | QD | Median (GB/s) | Min-Max (GB/s) | p50 latency | p99 latency |
|---|---:|---:|---:|---:|---:|
| 16 MiB sequential | 1 | 6.09 | 6.01-6.24 | 2.55 ms | 4.78 ms |
| 16 MiB sequential | 4 | **13.57** | 12.31-13.67 | 4.89 ms | 6.39 ms |
| 2.05 MB random (packed expert) | 1 | 4.50 | 4.14-4.53 | 439 us | 623 us |
| 2.05 MB random (packed expert) | 16 | **14.30** | 13.98-14.41 | 2.29 ms | 3.32 ms |
| 0.68 MB random (single matrix) | 1 | 1.83 | 1.79-1.88 | 372 us | 473 us |
| 0.68 MB random (single matrix) | 16 | 13.72 | 13.03-13.93 | 755 us | 1.27 ms |
| 4 KiB random | 1 | 0.080 (19.5k IOPS) | 0.078-0.081 | 50.1 us | 63.8 us |
| 4 KiB random | 16 | 0.996 (243k IOPS) | 0.902-1.009 | 56.8 us | 96.1 us |

### Memory budget (16 GB VRAM class)

- Headless RTX 5060 Ti 16 GB: `15.48 GiB` (`16.62 GB`) CUDA usable (`15.85 GB` free in `nvidia-smi`).
- Desktop RTX 5060 Ti 16 GB: ~13.6 GB usable after ~1.4 GB compositor + `1024 MB` `TONA_VRAM_RESERVE_MB` ([docs/hardware/pc-16gb-vram.md](../../docs/hardware/pc-16gb-vram.md)).
- Coder IQ1_M fixed footprint: `3.52 GB` dense + `~1.5 GB` KV/buffers = `~5.0 GB`, leaving `~8.6 GB` (desktop) to `~10.5 GB` (headless) for expert slots (`34-42 %` of 25.15 GB experts).

## Evaluation against the plan and ceilings

| Metric | Planned | Measured | Verdict |
|---|---|---|---|
| VRAM read (1 GiB) | 380-440 GB/s | **427.2 GB/s** (95.4 %) | inside (upper end) |
| L2 cache (16-32 MiB) | 1,200-3,000 GB/s | **2,245-2,260 GB/s** | inside |
| PTX `f16 -> f32` / `f16 -> f16` | ~50 / ~100 TFLOPS | **53.9 / 107.7 TFLOPS** | inside; confirms 1/2-rate FP32 accum |
| PTX `int8` / `fp8->f16` / `mxf4` | ~200 / ~200 / ~400 | **215.5 / 215.5 / 430.3** | inside; `int4` is **40.6 TOPS** (finding) |
| `cuBLASLt` `fp8 e4m3` | ~180-200 TFLOPS | **191.9 TFLOPS** | inside; `int8` col-major unsupported (finding) |
| CUDA Graph dependent | 0.3-2.5 us/node | **0.603 us/node** | inside; ties `grid.sync()` (`0.53-0.78 us`) |
| CPU-GPU pinned flag half RTT | 0.5-3.0 us | **0.802 us** | inside |
| PCIe 4.0 x8 pinned H2D | 12.5-14.8 GB/s | **14.27 GB/s** | inside (90.6 %) |
| Clock ramp after 5 s idle | - | **+20 us** (`1.002x`) | finding: no spin-hold needed |

**Ceiling summary (AGENTS.md rule):**
- **Decode bandwidth ceiling:** The GDDR7 ceiling is **448 GB/s** vendor (**427.2 GB/s** measured, 95.4 %); we are at **0 tok/s** (Phase 0 inventory complete); for Coder IQ1_M (`3.52 GB` dense + `0.98 GB` experts = `4.50 GB/pass`), the pure VRAM bandwidth ceiling is **94.9 passes/s** (`10.5 ms/pass`, up to **~138 tok/s** at 2.5 tok/pass x 0.58 with desktop CPU offload, vs 89.2 tok/s on the 315 GB/s reference). The next step is **Phase P approval** followed by **M0 Kernels** targeting `>= 70 %` of 427.2 GB/s (`>= 299 GB/s`) on GGUF quant matvecs.
- **Prefill compute and PCIe ceiling:** The tensor compute ceiling is **191.9 TFLOPS** (`cuBLASLt` FP8) / **215.5 TOPS** (PTX INT8) / **430.3 TFLOPS** (`mxf4` FP4 on `sm_120a`), while FP16-accumulate is **107.7 TFLOPS** and FP32-accumulate is only **53.9 TFLOPS**. For offloaded 16 GB models on PCIe 4.0 x8 (**14.27 GB/s**), streaming ~16.5 GB of non-resident Coder experts costs **1.16 s** per prefill window, capping 13K prefill unless overlapped with double-buffered pinned H2D copies and layered chunking. The next step is the architecture proposal in [research/43-cuda-backend-proposal.md](../43-cuda-backend-proposal.md).
