# 2026-11-29: CUDA Phase 0 microbenchmarks on RTX 3090 Ti 24 GB (`sm_86`, #40)

Hardware inventory for the NVIDIA CUDA backend on Ampere `sm_86` ([docs/backends/blueprint.md](../../docs/backends/blueprint.md),
[docs/backends/cuda.md](../../docs/backends/cuda.md)). Tool: `bench/cuda/phase0_micro.cu` compiled with
`nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 -ldl` (after guarding `fp8` PTX MMA kernels under
`__CUDA_ARCH__ >= 890` and runtime `cc >= 89`). All GPU runs used `CUDA_VISIBLE_DEVICES=0` on an idle discrete
RTX 3090 Ti 24 GB. Bandwidth is decimal GB/s ($10^9$ B/s).

### Test conditions

Output of `python3 tools/hw_report.py` on the measurement host (containerized Linux environment with direct GPU
passthrough):

- CPU: AMD Ryzen Threadripper 1920X 12-Core Processor, 12 cores / 24 threads (Zen 1, AVX2, no AVX-512)
- GPU: NVIDIA GeForce RTX 3090 Ti, 24.0 GiB VRAM (`24,564 MiB` total in `nvidia-smi`, `25,285,099,520 B` = `23.55 GiB` CUDA usable), 0.0 GiB held by others before the run
- GPU power limit: **280 W host-configured cap** (`450 W` hardware max; affects peak sustained compute clocks/power)
- RAM: 125.7 GiB, 120.0 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-147-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2` (V13.2.86), NVIDIA driver `595.112.07`
- `TONA_*` variables: none set
- cgroup limits of this shell: `MemoryMax=85.3G`, `MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): `0.11, 0.13, 0.10`
- CPU use by other programs over 0.5 s: `0.0 %` of all threads, swap in use `0.0 GiB`
- sandbox: yes (`/.dockerenv` exists; direct GPU passthrough)
- Commit: `e719632` + local `sm_86` `phase0_compute.h` guard
- Quiet check before the run (`2026-11-29 09:14:35`): `ok`
- Quiet check after the run (`2026-11-29 09:15:01`): `ok`

## Plan (written before the run)

**Scope.** Measure the Phase 0 GPU hardware inventory on the RTX 3090 Ti 24 GB (`sm_86` Ampere):

1. Device attributes (`cudaDeviceGetAttribute`: SMs, L2, shared memory, cooperative launch, kernel exec timeout, clocks, bus width).
2. VRAM read, write, copy (`16`, `64`, `1024 MiB`), zeros compression control, and L1+L2 cache sweep (`1` to `1024 MiB`), 7 repetitions each.
3. Compute peaks: vector FMA f32, PTX `mma.sync` (`f16 -> f32`, `f16 -> f16`, `bf16 -> f32`, `int8 -> i32`, `int4 -> i32`; `fp8`/`mxf4` skipped on `sm_86`), and `cuBLASLt` 4096x4096 GEMMs, 7 repetitions each after 0.4-0.5 s warm-up, with `nvidia-smi` telemetry at 200 ms intervals.
4. Kernel launch + sync round-trip, back-to-back empty and dependent launches, and 200-node / 1,000-node CUDA Graphs (empty and dependent), 7 repetitions each.
5. In-kernel sync: cooperative max grid size, `grid.sync()` and custom atomic barrier across grid sizes (`84`, `168`, `336`, `504` blocks), block-to-block ping-pong, and CPU-GPU pinned host-flag ping-pong with a hard 100 ms `globaltimer` safety cap, 7 repetitions each.
6. Clock ramp after idle gaps of `0.1`, `1`, `10`, `30`, `100`, `1,000` ms (3 trials each).
7. PCIe 3.0 x16 link: pinned H2D/D2H (`64 KiB` to `256 MiB`), pageable H2D/D2H (`4`, `64`, `256 MiB`), and simultaneous bidirectional pinned (`4`, `64`, `256 MiB`), 7 repetitions each.

**Expectations.**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| VRAM read (1 GiB) | 920 GB/s | 850-970 GB/s | 85-96 % of 1,008 GB/s GDDR6X (384-bit x 21 Gbps) |
| L1+L2 cliff | 16-24 MiB | exact step | 84 SMs x 128 KiB L1 (10.5 MiB) + 6 MiB L2 |
| FMA f32 | ~38-42 TFLOPS | 32-44 TFLOPS | 84 SMs x 128 cores x 2 x ~1.8-2.0 GHz (280 W cap) |
| Tensor `f16 -> f32` / `f16 -> f16` | ~80 / ~160 TFLOPS | +-20 % | GeForce Ampere 1/2-rate FP32 accumulate, 280 W cap |
| Tensor `int8` / `int4` | ~320 / ~640 TOPS | +-20 % | Ampere native INT8 (4x) and INT4 (8x) Tensor Cores |
| CUDA Graph dependent node | 0.7-1.2 us | 0.5-2.0 us | Ampere hardware command processor (vs 0.60 us on `sm_120`) |
| Cooperative `grid.sync()` | 0.6-1.5 us | 0.4-2.0 us | 84 to 504 blocks across 84 SMs |
| PCIe 3.0 x16 pinned H2D | 12.5-13.5 GB/s | 11-14 GB/s | ~80-86 % of 15.75 GB/s PCIe 3.0 x16 |
| `cudaDevAttrKernelExecTimeout` | 0 | exact | Headless compute GPU on Linux |

**Active tooling.** `nvcc 13.2.86` (`-O3 -std=c++17 -gencode arch=compute_86,code=sm_86`), `nvidia-smi` telemetry sampler during compute block only. No profiler attached, no `TONA_*` variables set.

## Results

### Device inventory

| Attribute | Measured value |
|---|---|
| GPU | NVIDIA GeForce RTX 3090 Ti (`sm_86`, CC 8.6, GA102) |
| SMs / max threads per SM | **84 SMs** / 1,536 threads per SM (10,752 FP32 cores) |
| Shared memory per SM / opt-in per block | 100 KiB (`102,400 B`) / 99 KiB (`101,376 B`) |
| L2 cache | **6 MiB** (`6,291,456 B`) |
| VRAM | `25,285,099,520 B` (`23.55 GiB` CUDA usable; `24,564 MiB` total in `nvidia-smi`) |
| Memory bus / clock / vendor peak | 384-bit GDDR6X @ `10,501 MHz` (`21 Gbps`) = **1,008.1 GB/s** |
| Boost clock (attr) / sustained compute clock | `1,860 MHz` attr (`2,100 MHz` max) / **2,025 MHz** median (`1,830-2,025 MHz`, 34 active samples) |
| Power limit / sustained compute draw / max temp | **280 W cap** (`450 W` max) / `227.2 W` median (`263.6 W` max) / `69 C` max |
| PCIe link | PCIe 3.0 x16 (`15.75 GB/s` unidirectional theoretical) |
| `cudaDevAttrCooperativeLaunch` | `1` (max cooperative grid: `6 blocks/SM x 84 SMs = 504 blocks` at 256 threads/block) |
| `cudaDevAttrKernelExecTimeout` | `0` (headless Linux compute GPU; no OS watchdog active) |
| `cudaDevAttrHostNativeAtomicSupported` | `0` (`volatile` + `__threadfence_system()` flags work over PCIe) |
| Driver / CUDA runtime | NVIDIA `595.112.07` / CUDA `13.2` (`13020`) |
| Persistence mode / idle P-state | Enabled / P8 (`210 MHz` SM, `405 MHz` mem, `26.07 W`) |

### VRAM and L1/L2 cache bandwidth

Resident grid: `504 blocks x 256 threads` (`6 blocks/SM`), 7 repetitions each.

| Measurement | Working set (MiB) | Median (GB/s) | Min-Max (GB/s) | sigma | Share of 1,008 GB/s |
|---|---:|---:|---:|---:|---:|
| read zeros (control) | 1,024 | 957.8 | 957.6-958.3 | 0.27 | 95.0 % |
| read random | 1 | 6,336 | 6,298-6,384 | 30.2 | 6.29x (L1+L2) |
| read random | 2 | 8,098 | 8,035-8,224 | 61.1 | 8.03x (L1+L2) |
| read random | 4 | 10,620 | 10,460-10,700 | 82.6 | 10.5x (L1+L2) |
| read random | 8 | **12,630** | 12,130-12,680 | 191 | 12.5x (L1+L2) |
| read random | 16 | 8,595 | 8,322-9,039 | 232 | 8.53x (L1+L2) |
| read random | 24 | **977.5** | 976.4-977.7 | 0.53 | 97.0 % (hard cliff) |
| read random | 32 | 966.9 | 966.4-968.4 | 0.65 | 95.9 % |
| read random | 48 | 958.0 | 957.6-958.7 | 0.39 | 95.0 % |
| read random | 64 | 958.0 | 957.6-958.5 | 0.33 | 95.0 % |
| read random | 128 | 956.5 | 955.6-956.7 | 0.42 | 94.9 % |
| read random | 256 | 957.6 | 957.4-958.0 | 0.24 | 95.0 % |
| read random | 1,024 | **957.6** | 956.5-958.3 | 0.58 | **95.0 %** |
| write | 1,024 | 911.6 | 908.4-914.0 | 1.83 | 90.4 % |
| copy (read+write) | 16 | 850.5 | 849.7-851.5 | 0.58 | 84.4 % (exceeds 6 MiB L2) |
| copy (read+write) | 64 | 886.7 | 885.9-887.4 | 0.55 | 88.0 % |
| copy (read+write) | 1,024 | 884.0 | 882.9-886.0 | 0.95 | 87.7 % |

Key memory findings:
- **957.6 GB/s sustained GDDR6X read (2.24x RTX 5060 Ti's 427.2 GB/s, 3.12x RX 9060 XT's 307 GB/s):** zeros and random controls match (`957.8` vs `957.6 GB/s`), confirming no memory-compression distortion.
- **Small 6 MiB L2 vs 10.5 MiB aggregate L1:** Because GA102 has `84 SMs x 128 KiB = 10.5 MiB` L1 + `6 MiB` L2, read-only sets up to `16 MiB` stay on-chip (`8.6-12.6 TB/s`), then hit a sharp cliff to VRAM at `24 MiB` (`977.5 GB/s`). Unlike RTX 5060 Ti (32 MiB L2, `1,729 GB/s` 16 MiB copy), a `16 MiB` read+write copy (`32 MiB` footprint) already spills L2 completely (`850.5 GB/s`). DeltaNet recurrent states (`63 MiB` across 30 layers) and large KV/MoE tiles cannot rely on L2 residency on `sm_86`.

### Compute peaks (PTX `mma.sync` and `cuBLASLt` 4096x4096)

Sustained SM clock during compute: **2,025 MHz** median (`1,830-2,025 MHz`), memory `10,251 MHz`, `227.2 W` median (`263.6 W` max under 280 W cap), `67 C` median (`69 C` max). 7 repetitions each.

| Kernel / GEMM | Median | Min-Max | sigma | Unit | Ratio vs `f16 -> f32` |
|---|---:|---:|---:|---|---:|
| PTX FMA f32 (vector) | **40.62** | 40.61-40.73 | 0.044 | TFLOPS | 0.47x |
| PTX MMA `f16 -> f32` (`m16n8k16`) | **86.91** | 86.90-86.92 | 0.008 | TFLOPS | 1.00x |
| PTX MMA `bf16 -> f32` (`m16n8k16`) | 86.92 | 86.91-86.93 | 0.008 | TFLOPS | 1.00x |
| PTX MMA `f16 -> f16` (`m16n8k16`) | **171.0** | 169.0-171.8 | 1.22 | TFLOPS | **1.97x** |
| PTX MMA `int8 -> i32` (`m16n8k32`) | **319.9** | 319.9-337.9 | 7.32 | TOPS | **3.68x** (power-capped) |
| PTX MMA `int4 -> i32` (`m16n8k64`) | **655.2** | 645.6-665.6 | 6.85 | TOPS | **7.54x** |
| PTX MMA `fp8` / `mxf4` | n/a (`sm_86`) | - | - | - | requires `sm_89+` / `sm_120a` |
| `cuBLASLt` f32 (4096x4096) | 13.91 | 13.49-26.14 | 4.57 | TFLOPS | 0.16x |
| `cuBLASLt` tf32 (4096x4096) | 36.90 | 36.88-36.91 | 0.011 | TFLOPS | 0.42x |
| `cuBLASLt` `f16 -> f32` (4096x4096) | **74.31** | 74.27-74.35 | 0.026 | TFLOPS | 0.86x |
| `cuBLASLt` `bf16 -> f32` (4096x4096) | 74.17 | 74.14-74.19 | 0.019 | TFLOPS | 0.85x |
| `cuBLASLt` `f16 -> f16` (4096x4096) | **117.7** | 117.5-117.9 | 0.115 | TFLOPS | **1.35x** |
| `cuBLASLt` `int8 -> i32` / `fp8` | unavailable | - | - | - | no heuristic on `sm_86` |

Key compute findings:
- GeForce Ampere `sm_86` has the same 1/2-rate FP32-accumulated FP16/BF16 Tensor Core throttling as Ada/Blackwell GeForce (**86.9 TFLOPS** `f16 -> f32` vs **171.0 TFLOPS** `f16 -> f16`), delivering **1.61x** the `f16 -> f32` Tensor Core throughput of RTX 5060 Ti (`53.9 TFLOPS`) even under the 280 W cap (`cuBLASLt` `f16 -> f32`: `74.3` vs `52.7 TFLOPS`, **1.41x**).
- **Native INT4 Tensor Cores (`655.2 TOPS`):** Unlike Blackwell `sm_120` (where `int4 -> i32` degraded to `40.6 TOPS`), Ampere `sm_86` executes `mma.sync.aligned.m16n8k64.s32.s4.s4.s32` at full 8x rate (`655 TOPS`, 2x INT8).
- **280 W power limit signature:** `int8 -> i32` shows `319.9` median (`337.9` peak) and `f16 -> f16` shows `169.0-171.8` TFLOPS as the card touches `263.6 W` / `1,830 MHz` during heavy Tensor Core loops.

### Launch overhead, CUDA Graphs, and in-kernel synchronization

7 repetitions each.

| Measurement | Size / blocks | Median | Min-Max | sigma | Unit |
|---|---:|---:|---:|---:|---|
| `launch + cudaStreamSynchronize` (round trip) | 1 | **5.016** | 5.002-5.030 | 0.008 | us |
| back-to-back empty launches | 1 | 2.128 | 2.122-2.136 | 0.005 | us/kernel |
| back-to-back dependent launches | 1 | 2.136 | 2.134-2.158 | 0.008 | us/kernel |
| CUDA Graph replay, empty | 200 nodes | 0.560 | 0.560-0.560 | 0.000 | us/node |
| CUDA Graph replay, empty | 1,000 nodes | **0.558** | 0.558-0.558 | 0.000 | us/node |
| CUDA Graph replay, serial dependent | 1,000 nodes | **0.860** | 0.860-0.860 | 0.000 | us/node |
| cooperative `grid.sync()` | 84 blocks (1/SM) | **0.616** | 0.615-0.616 | 0.000 | us/barrier |
| cooperative `grid.sync()` | 168 blocks (2/SM) | 0.622 | 0.622-0.623 | 0.000 | us/barrier |
| cooperative `grid.sync()` | 336 blocks (4/SM) | 0.950 | 0.950-0.951 | 0.001 | us/barrier |
| cooperative `grid.sync()` | 504 blocks (6/SM, max) | **1.513** | 1.511-1.513 | 0.001 | us/barrier |
| custom atomic barrier (cooperative) | 84 / 168 / 336 / 504 | 1.028 / 1.521 / 1.951 / 2.052 | 1.028-2.052 | 0.003 | us/barrier |
| block-to-block ping-pong (half RTT) | 2 blocks | 0.400 | 0.399-0.400 | 0.000 | us |
| CPU-GPU pinned `volatile` flag (round trip) | 1 block | **3.122** | 3.121-3.125 | 0.001 | us |
| CPU-GPU pinned `volatile` flag (half RTT) | 1 block | **1.561** | 1.560-1.562 | 0.001 | us |

CUDA Graph dependent replay (**0.860 us/node**) adds only `~0.86 ms` per 1,000 nodes (`+0.26 us/node` vs RTX 5060 Ti's `0.603 us/node`), while remaining faster than full-grid cooperative `grid.sync()` (`1.513 us/barrier` at 504 blocks) and keeping decode fully preemptible.

### PCIe 3.0 x16 transfer bandwidth

7 repetitions each.

| Direction / memory | Transfer size | Median (GB/s) | Min-Max (GB/s) | sigma |
|---|---:|---:|---:|---:|
| H2D pinned | 64 KiB | 10.11 | 10.10-10.11 | 0.002 |
| H2D pinned | 256 KiB | 12.28 | 12.27-12.28 | 0.001 |
| H2D pinned | 1 MiB | 12.94 | 12.94-12.94 | 0.000 |
| H2D pinned | 4 MiB | 13.14 | 13.14-13.14 | 0.000 |
| H2D pinned | 16 MiB | 13.19 | 13.19-13.19 | 0.001 |
| H2D pinned | 64-256 MiB | **13.21** | 13.20-13.21 | 0.002 |
| D2H pinned | 64 KiB | 6.04 | 6.02-6.04 | 0.007 |
| D2H pinned | 1 MiB | 6.51 | 6.50-6.51 | 0.003 |
| D2H pinned | 64-256 MiB | **6.55** | 6.55-6.55 | 0.001 |
| H2D pageable | 4 / 64 / 256 MiB | 11.59 / 12.54 / 12.69 | 11.55-12.71 | 0.036 |
| D2H pageable | 4 / 64 / 256 MiB | 5.56 / 6.31 / 6.36 | 5.55-6.36 | 0.003 |
| Bidirectional pinned (sum) | 4 / 64 / 256 MiB | **9.44** / 9.43 / 9.44 | 9.40-9.45 | 0.015 |

- H2D pinned reaches **13.21 GB/s** (`83.9 %` of PCIe 3.0 x16), already `12.94 GB/s` at 1 MiB (important if streaming experts).
- D2H pinned is asymmetric at **6.55 GB/s** on the Threadripper 1920X (Zen 1) PCIe root complex, and bidirectional sum is `9.44 GB/s`. Both Ornith 35B (`21.71 GB`) and Bolt 74B (`22.02 GB`) fit 100 % resident in 24 GB VRAM, so PCIe is used only at model load time and for tiny scalar token/logit transfers.

### Clock ramp after idle

Idle GPU sits in P8 (`210 MHz` SM, `405 MHz` mem, `26.07 W`, Persistence Mode Enabled).

| Idle gap (ms) | `k1` / `k5` median (ms, 3 trials) | Slowdown `k1/k5` |
|---:|---:|---:|
| 0.1 | 0.510 / 0.508 | 1.004x (+2 us) |
| 1 | 0.512 / 0.508 | 1.008x (+4 us) |
| 10 | 0.512 / 0.507 | 1.010x (+5 us) |
| 30 | 0.513 / 0.508 | 1.010x (+5 us) |
| 100 | 0.516 / 0.507 | 1.019x (+9 us) |
| 1,000 | 0.563 / 0.556 | 1.013x (+7 us, ~10 % lower boost during initial 1 s ramp) |

No clock-hold spin kernel is needed on `sm_86`.

## Cross-platform takeaways for `engine/backend/cuda/`

1. **`phase0_micro.cu` portability fix:** Guarding `k_mma_fp8_f32`/`k_mma_fp8_f16` under `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890` and checking runtime `g_cc >= 89` / `g_cc >= 120` lets Phase 0 compile and run cleanly on `sm_80`/`sm_86` Ampere without emitting bogus stub metrics.
2. **Decode roofline on 24 GB RTX 3090 Ti:** With **957.6 GB/s** sustained GDDR6X read (`2.24x` RTX 5060 Ti) and `23.55 GiB` usable VRAM, both **Ornith 35B (`21.71 GB`)** and **Bolt 74B (`22.02 GB`)** can run **100 % resident** (zero CPU offload!) with `~2x` higher theoretical decode ceiling than RTX 5060 Ti — **watch out for launch/kernel-grid scaling across 84 SMs** (vs 36 SMs on RTX 5060 Ti) and the **small 6 MiB L2**!
3. **Prefill roofline:** `cuBLASLt f16 -> f32` delivers **74.3 TFLOPS** (`1.41x` RTX 5060 Ti) and `mma.sync.aligned.m16n8k16` Tensor-Core FlashAttention-2 runs natively on `sm_86` (`__CUDA_ARCH__ >= 800`), with zero PCIe expert-streaming stall for resident Ornith and Bolt.
