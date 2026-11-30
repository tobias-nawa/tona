# 43: NVIDIA CUDA backend (`sm_120`, `sm_89`): architecture proposal (#40)

Result of Phase 0 on an NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, CUDA 13.2, PCIe 4.0 x8, headless Linux), for
decision by the maintainer. Nothing in `engine/backend/cuda/` is implemented yet. Measured numbers come from
[2026-11-28-cuda-phase0-rtx5060ti.md](measurements/2026-11-28-cuda-phase0-rtx5060ti.md); external claims and estimates
are marked. Platform notes: [docs/backends/cuda.md](../docs/backends/cuda.md),
[docs/backends/blueprint.md](../docs/backends/blueprint.md).

## Decisions asked for

| # | Decision | Proposal | Disadvantage |
|---|---|---|---|
| D1 | Kernels | Own CUDA/PTX kernels in `engine/backend/cuda/kernels/` for decode matvecs (GGUF IQ/K/Q formats), attention, DeltaNet, Mamba-2, norms/RoPE; `cuBLASLt` (dynamic load) only for large dense/FP8 prefill GEMMs; no `ggml-cuda` runtime | Higher upfront kernel engineering effort than wrapping `ggml-cuda` |
| D2 | Pass structure | **CUDA Graph** decode by default (dependent node **0.603 us** vs `grid.sync()` **0.534-0.780 us**); per-layer async overlap + bounded host-flag wait (`TONA_CUDA_WAIT_MS=100`) for CPU-offloaded misses; cooperative megakernel kept as an opt-in M2 experiment only on headless Linux | Offloaded 16 GB passes split or wait at miss boundaries instead of one fused persistent kernel |
| D3 | Tensor Core precision | Prefill avoids half-rate `f16 -> f32` (53.9 TFLOPS): use `f16 -> f16` (107.7 TFLOPS PTX / 97.5 `cuBLASLt`), PTX `int8 -> i32` (215.5 TOPS), and `cuBLASLt` FP8 `e4m3` (191.9 TFLOPS); skip slow `int4` (40.6 TOPS); defer `mxf4` FP4 (430.3 TFLOPS, `sm_120a`) to a later lossy ASK | `f16 -> f16` and FP8 require Δ-NLL quality verification (`< 0.01 nats`) and a bit-exact `TONA_DETERMINISTIC=1` path |
| D4 | Expert offload (16 GB) | Shared `engine/backend/budget.h` pinning + VRAM slot arena; **CPU computes decode misses** (shared AVX-512/AVX2 path); **pinned double-buffered async H2D** streams experts for prefill on PCIe 4.0 x8 (14.27 GB/s) | PCIe 4.0 x8 still limits large-model prefill streaming (~1.16 s per 16.5 GB non-resident window) |
| D5 | Watchdog and safety | Query `cudaDevAttrKernelExecTimeout`; cap all device waits at `TONA_CUDA_WAIT_MS=100` ms via `globaltimer`; split prefill launches below 250 ms (8x below Windows 2 s TDR); checkpoint and recover (`EXIT_GPU_STALLED` after 2 errors/min) | Extra launch splitting overhead on huge prefill chunks on Windows/display GPUs |
| D6 | Arch portability | Single fatbinary targeting `sm_80`, `sm_89`, `sm_120`; common PTX `mma.sync` for f16/bf16/int8; FP8 gated on `__CUDA_ARCH__ >= 890`; `mxf4` FP4 gated on `sm_120a` (`__CUDA_ARCH_FEAT_SM120_ALL`); `info().name` reports `"cuda-sm120"` / `"cuda-sm89"` | Longer build time for multi-arch fatbinary; `sm_80` lacks FP8 |
| D7 | Build and loading | `-DTONA_BACKEND_CUDA=OFF` by default; static library in `engine/backend/cuda/` registered in `engine/backend/registry.h` (`--backend cuda\|auto`); reference `engine/gpu/` untouched | No runtime `dlopen` plugin yet (matches Metal D6 decision until multi-backend packaging ships) |
| D8 | Order of work | M0 quant matvec + attention microbenchmarks -> M1 resident model (Ornith `qwen35moe` Q4_K_M on 16 GB) -> M2 offloaded Coder IQ1_M -> M3 MTP speculation and FP8/INT8 prefill -> M4 Bolt (`nemotron_h_moe`) and `offer.json` | Coder IQ1_M arrives at M2 instead of M1 because it does not fit resident in 16 GB |

## Starting point (measured, RTX 5060 Ti 16 GB)

| Quantity | RTX 5060 Ti (`sm_120`) | Reference RX 9060 XT (`gfx1200`) | Ratio |
|---|---:|---:|---:|
| VRAM read (1 GiB random) | **427.2 GB/s** (95.4 % of 448) | 315 GB/s (97.8 % of 322) | **1.36x** |
| L2 / last-level cache (16-32 MiB) | **2,245-2,260 GB/s** (32 MiB L2) | 1,182 GB/s (32 MiB IC) | **1.91x** |
| Vector FMA f32 | 25.56 TFLOPS | 24.3 TFLOPS | 1.05x |
| Tensor `f16 -> f32` / `bf16 -> f32` | **53.92 / 53.90 TFLOPS** | 92.7 / 96.5 TFLOPS | 0.58x |
| Tensor `f16 -> f16` | **107.7 TFLOPS** (`cuBLASLt` 97.5) | 95.7 TFLOPS | 1.13x |
| Tensor `int8 -> i32` | **215.5 TOPS** (PTX) | 183 TOPS | 1.18x |
| Tensor `fp8 e4m3` | **191.9 TFLOPS** (`cuBLASLt`) / **215.5** (`f16` acc) | 186 TFLOPS (`f32` acc) | 1.03-1.16x |
| Tensor `int4 -> i32` | 40.6 TOPS (emulated/slow) | 341 TOPS | 0.12x |
| Tensor `mxf4 fp4 -> f32` (`sm_120a`) | **430.3 TFLOPS** | none | - |
| `launch + sync` round-trip | **6.58 us** | 17.7 us | 2.69x faster |
| Back-to-back stream launch | 2.85-2.89 us/kernel | 2.17 us/kernel | 0.76x |
| Graph replay (dependent) | **0.603 us/node** (1,000 nodes) | 2.08 us/node (HIP Graph) | **3.45x faster** |
| Cooperative `grid.sync()` | **0.534-0.780 us/barrier** (36-216 blks) | 0.75 us/barrier (128 blks) | ~1.0x |
| CPU-GPU pinned flag (half RTT) | **0.802 us** (1.604 us RTT) | 0.73 us | ~0.91x |
| Idle clock ramp (after 5 s in P8) | **+20 us** (`1.002x`) | +237 ms over 5 kernels | no spin needed |
| PCIe pinned H2D / D2H / bidir | **14.27 / 14.14 / 20.82 GB/s** (4.0 x8) | 55.7 / 55.6 / 60.8 GB/s (5.0 x16) | 0.26x |

## D1: own CUDA/PTX kernels plus dynamic `cuBLASLt`

- Wrapping `ggml-cuda` (llama.cpp) would pull in a second allocator, graph scheduler, and KV layout beside Tona's
  slot arena and shared `server/` speculation loop. Its kernels are MIT: we may inspect and adapt specific dequant
  inner loops (for example `mmq` / `mul_mat_vec_q` bit-unpack patterns) with a license check and origin note in the
  file header.
- Own CUDA/PTX kernels match the contract "one call, one whole pass" ([docs/backends/README.md](../docs/backends/README.md)),
  read experts directly from our slot arena, fuse norm + RoPE + residual + router steps, and guarantee fixed reduction
  order for `TONA_DETERMINISTIC=1` across `B = 1..8`.
- Large dense prefill projections (`T >= 64`) can call `cuBLASLt` (loaded via `dlopen("libcublasLt.so.13")` or linked
  when present) to capture **191.9 TFLOPS** FP8 and **97.5 TFLOPS** FP16-accum without reimplementing TMA/warp-specialized
  GEMM scheduling for every SM generation.

## D2: CUDA Graph decode over persistent megakernel

Phase 0 overturned the reference assumption that a persistent cooperative megakernel is mandatory for fast decode:

- On gfx1200, HIP Graphs cost `2.08 us/node` (no faster than stream launches), making `grid.sync()` (`0.75 us`) a 2.8x win.
- On RTX 5060 Ti (`sm_120`), **CUDA Graph dependent replay costs `0.603 us/node`** (and `0.381 us/node` empty),
  matching cooperative `grid.sync()` (`0.534 us` at 1-4 blocks/SM, `0.780 us` at 6 blocks/SM). A 1,000-step decode pass
  spends only **0.60 ms** in graph dispatch (~5-6 % of a 10.5 ms pass).
- **Advantages of CUDA Graph as the default path:**
  1. **Windows TDR 2 s and Linux display safety:** Short per-op kernels inside a graph are preemptible between nodes
     and never risk tripping the 2 s WDDM watchdog.
  2. **No occupancy cap:** `cudaLaunchCooperativeKernel` caps grid size at `6 blocks/SM` (`216` blocks on 36 SMs).
     Regular graph nodes can launch full grids (`>= 1,024` blocks) for small-batch attention, norms, and wide matvecs.
  3. **Composable with `cuBLASLt` and conditional nodes:** Prefill and large dense ops mix naturally without forcing
     all op families into one register-heavy megakernel translation unit.
- **Offloaded 16 GB miss handling:** On models with CPU-computed misses (Coder IQ1_M on 16 GB), `launch + sync` is
  `6.58 us` (`48 layers x 6.58 us = 0.32 ms/pass`) and a pinned-flag wait kernel node is `0.80 us` half-RTT
  (`0.08 ms/pass`), both small relative to a ~14 ms pass. In M2 we launch per-layer graph segments overlapped with the
  CPU miss worker via pinned host flags (bounded by `TONA_CUDA_WAIT_MS = 100 ms`). A cooperative persistent decode
  megakernel remains an opt-in M2/M3 experiment on headless Linux (`exec_timeout == 0`) only if profiling shows > 1 ms/pass
  of inter-segment overhead.
- **No clock-hold spin kernel:** After 5 s idle in P8 (`270 MHz`), RTX 5060 Ti ramps in ~20 us (`1.002x`).

## D3: Tensor Core precision and quant formats

- **Decode (`B = 1..8`, bandwidth-bound at 427.2 GB/s):** Fused dequant-matvec kernels per GGUF type (`Q4_K`, `Q6_K`,
  `Q8_0`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `IQ2_XXS`). On `sm_89`/`sm_120`, `dp4a` (`__dp4a`)
  and FP16/FP32 register dequant run well below ALU saturation while targeting `>= 70 %` of 427.2 GB/s (`>= 299 GB/s`).
  Keep hot activations, router weights, and shared-expert tiles inside the **32 MiB L2** (`2.25 TB/s`).
- **Prefill (`B >= 64`, compute-bound):**
  - Never default to `f16 -> f32` MMA (**53.9 TFLOPS**): GeForce consumer silicon halves FP32-accumulated FP16/BF16 rate.
  - **FP16 path (`f16 -> f16`):** **107.7 TFLOPS** PTX / **97.5 TFLOPS** `cuBLASLt` (2.0x `f16 -> f32`); validate
    Δ-NLL `< 0.01 nats` against f32 reference (`TONA_DETERMINISTIC=1` uses `f32` accumulation if needed for bit-identity).
  - **INT8 path (`mma.sync.m16n8k32.s32.s8.s8.s32`):** **215.5 TOPS** (4.0x) via custom PTX kernels (since col-major
    `cuBLASLt` INT8 returned `NOT_SUPPORTED` on `sm_120`); exact integer accumulation with per-group scaling for Q4_K/Q8_0
    prefill.
  - **FP8 path (`e4m3`):** **191.9 TFLOPS** sustained in `cuBLASLt` (3.6x `f16 -> f32`, 89 % of `fp8 -> f16` peak) for
    dense and expert prefill GEMMs on `sm_89` and `sm_120`.
  - **INT4 (`m16n8k64.s4`):** **40.6 TOPS** on `sm_120` — skipped.
  - **MXFP4 / NVFP4 (`sm_120a`):** **430.3 TFLOPS** (8.0x) — deferred to a later lossy requantization proposal (requires
    human ASK and quality check).

## D4: expert offload and PCIe 4.0 x8 strategy (16 GB class)

- **Budget:** On a 16 GB card, usable VRAM is ~13.6 GB (desktop) to 15.48 GiB (headless). Coder IQ1_M holds dense
  weights (`3.52 GB`) + KV/buffers (`~1.5 GB`) + `8.6-10.5 GB` of expert slots (`34-42 %` of 25.15 GB experts, ~85-88 %
  decode hit rate). All 25.15 GB of experts are pinned in host RAM (`cudaHostAlloc`) when host RAM >= 48-64 GB
  (following `engine/backend/budget.h`).
- **Decode misses -> CPU compute:** Streaming a missed 2.05 MB expert over PCIe 4.0 x8 (`14.27 GB/s`) takes `144 us`
  per expert plus slot eviction churn. Computing misses on the CPU with Tona's shared AVX-512 / AVX2 expert kernels
  (130 GB/s on EPYC 7742; 58-72 GB/s desktop DDR5; ~40 GB/s DDR4) is **2.8x-9x faster** than PCIe 4.0 x8 transfer and
  keeps the VRAM slot cache hot.
- **Prefill expert streaming -> pinned double-buffered H2D:** Non-resident Coder experts (~16.5 GB at 34 % resident)
  take **1.16 s** over PCIe 4.0 x8 (`14.27 GB/s`) per full-layer sweep (or **~0.59 s** on a PCIe 5.0 x8 motherboard at
  ~28 GB/s). Use two pinned staging buffers and a dedicated non-blocking copy stream (`cudaMemcpyAsync`) so H2D
  transfers overlap with Tensor Core GEMMs (`192-215 TFLOPS/TOPS`). Never use pageable host buffers: pageable D2H loses
  25 % (`10.57` vs `14.14 GB/s`) and forces synchronous staging copies.
- **24 GB and 32 GB cards:** RTX 4090 (24 GB, 1,008 GB/s, PCIe 4.0 x16 ~25 GB/s) holds ~68 % of experts (~94 % hits);
  RTX 5090 (32 GB, 1,792 GB/s, PCIe 5.0 x16) holds all Coder experts resident with zero offload.

## D5: watchdog, timeout, and safety

1. Query `cudaDevAttrKernelExecTimeout` at startup (`0` on headless Linux, `1` on display GPUs / Windows).
2. Any device polling loop (host-flag wait) checks `%globaltimer` against `TONA_CUDA_WAIT_MS` (default **100 ms**, 20x
   below Windows 2 s TDR), sets a mapped error flag, and exits voluntarily; the host signals abort before timeout.
3. Prefill chunks are split so no single kernel submission exceeds **250 ms** on display GPUs (`8x` margin below 2 s).
4. Never call a blocking runtime function (`cudaDeviceSynchronize`, `cudaMalloc`, pageable `cudaMemcpy`) while a
   host-polling kernel is live on any stream.
5. On an aborted pass, KV and DeltaNet/Mamba state stay at the pre-pass checkpoint (`recover()` restores clean state).
   After a real `cudaErrorLaunchTimeout`, recreate the stream once; a second error within 60 s stops the backend with
   `EXIT_GPU_STALLED` (`engine/backend/stall.h`).

## D6, D7, D8: portability, build, and order of work

- **Multi-arch build (D6):** Compile `-gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120`.
  Keep all core decode/prefill PTX (`m16n8k16` f16/bf16, `m16n8k32` int8) portable across Ampere, Ada, and Blackwell;
  gate FP8 on `__CUDA_ARCH__ >= 890` and MXFP4 on `__CUDA_ARCH_FEAT_SM120_ALL` (`sm_120a`).
- **Build option (D7):** `-DTONA_BACKEND_CUDA=OFF` by default; `engine/backend/cuda/CMakeLists.txt` builds one static
  library registered in `engine/backend/registry.h` (`--backend cuda|auto`). Zero changes to `engine/gpu/`.
- **Order of work (D8):**

| Step | Scope | Gate |
|---|---|---|
| **M0 Kernels** | `bench/cuda/` matvec microbenchmarks (`Q4_K`, `Q6_K`, `Q8_0`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `IQ2_XXS`) at `B = 1, 2, 4, 8`; FlashAttention + DeltaNet step; dequant bit-exact vs `engine/model/quant.cpp` | Every kernel measured with % of 427.2 GB/s (`>= 70 %` target); resident-pass estimate rewritten from measured kernels |
| **M1 Resident** | `engine/backend/cuda/` implementing `Backend` for resident Ornith `qwen35moe` Q4_K_M (or Groot-19B / Qwen3.8-27B) with CUDA Graph decode | `tona-check` vs `cpu/ref_*.cpp`; `TONA_DETERMINISTIC=1` bit-identical at `B = 1..8`; Δ-NLL `< 0.01 nats`; decode `>= 70 %` of bandwidth bound |
| **M2 Offload** | Coder IQ1_M (`qwen4exp`) on 16 GB VRAM + pinned RAM + CPU miss compute + `budget.h` + wait cap / recovery | Bit-identical to resident run (`TONA_DETERMINISTIC=1`); 0 aborts in R8; decode/prefill with spread |
| **M3 Speculation & Prefill** | MTP drafter (`B = 2..8`); `prefill_chunk() > 0` with FP8 (`191.9 TFLOPS`) / INT8 (`215.5 TOPS`) / FP16-accum (`107.7 TFLOPS`) + double-buffered pinned H2D | Bit-identity at `B = 1..8`; Δ-NLL `< 0.01 nats`; code/text decode and prefill rates with spread |
| **M4 More models** | Bolt (`nemotron_h_moe`) + multi-card verification (RTX 4090 / 5090 when available) + `docs/hardware/` and `BENCHMARKS.md` | M1 checks per model; one `BENCHMARKS.md` row per model and rate |

## Expected rates (estimates)

Method of [docs/hardware/README.md](../docs/hardware/README.md#how-the-files-estimate) (Coder IQ1_M: `3.52 GB` dense +
`0.98 GB` experts = `4.50 GB/pass`; MTP `2.5 tok/pass`; upper bound uses calibrated `0.58` efficiency factor, lower
bound adds `12 ms` fixed per-pass cost).

| Card & tier | VRAM BW (measured / spec) | Decode (est., MTP 2.5 tok/pass) | Prefill (est., 13K-30K prompt) | Limiting factor |
|---|---:|---:|---:|---|
| **RTX 5060 Ti 16 GB**, Coder IQ1_M (34-40 % slots, CPU misses) | **427.2 GB/s** [M] | **~110-130 tok/s** (10.3 ms GPU + 1.5-2.4 ms CPU; lower ~105, upper ~138) | **~1,200-1,600 tok/s** on PCIe 4.0 x8 (1.16 s H2D per 16.5 GB window); **~2,200-2,800 tok/s** on PCIe 5.0 x8 | Decode: GDDR7 BW; Prefill: PCIe 4.0 x8 H2D streaming |
| **RTX 5060 Ti 16 GB**, Ornith Q4_K_M (resident / partial) | **427.2 GB/s** [M] | **~145-165 tok/s** (short ctx; ~1.36x reference 114 tok/s) | **~3,500-4,800 tok/s** (FP8/INT8 192-215 TFLOPS) | Decode: GDDR7 BW; Prefill: Tensor Core + attention |
| **RTX 4090 24 GB**, Coder IQ1_M (68 % slots, 94 % hits) | 1,008 GB/s [K] | **~145-265 tok/s** (4.5 ms GPU + 1.0 ms CPU) | **~3,000-4,500 tok/s** (PCIe 4.0 x16 ~25 GB/s, 0.35 s/chunk) | Decode: fixed pass cost vs BW; Prefill: compute/PCIe |
| **RTX 5090 32 GB**, Coder IQ1_M (100 % resident) | 1,792 GB/s [K] | **~175-500+ tok/s** (2.5 ms GPU BW bound, 0 misses) | **~6,000-10,000+ tok/s** (no streaming, ~1 PFLOPS FP8) | Decode: fixed per-pass latency (graph 0.6 ms + syncs) |

## Risks

1. **IQ dequant ALU bound at `B = 1`:** Complex IQ2/IQ3 lookup tables may fall below 70 % of 427.2 GB/s on 36 SMs if
   shared-memory LUTs or register pressure limit occupancy; M0 measures every quant type before M1 begins.
2. **PCIe 4.0 x8 prefill bottleneck:** On PCIe 4.0 motherboards, 14.27 GB/s caps offloaded Coder prefill regardless of
   Tensor Core speed; layered prefill and async double-buffering must hide as much of the 1.16 s H2D window as possible.
3. **Half-rate FP32 accumulate on GeForce:** Any prefill kernel accidentally emitting `f16 -> f32` MMA loses 2x compute
   (53.9 vs 107.7 TFLOPS); M3 must verify SASS/PTX instruction selection and Δ-NLL quality on `f16 -> f16`, INT8, and FP8.
4. **Windows TDR and desktop preemption:** Headless Linux (`exec_timeout = 0`) cannot reproduce WDDM 2 s TDR or desktop
   compositor VRAM contention; Windows validation requires a separate desktop machine before moving from Tier 3 to Tier 2.
5. **AVX2 vs AVX-512 host CPUs:** Many RTX 4060/5060 Ti desktops lack AVX-512 (Zen 2/3, Intel 12th-14th gen); M2 must
   ensure the shared CPU miss path has an optimized AVX2 fallback so CPU misses do not bottleneck decode.
