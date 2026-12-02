# CUDA backend (NVIDIA)

Experimental backend (`engine/backends/cuda/`, `-DTONA_BACKEND_CUDA=ON`) for NVIDIA RTX 30 / 40 / 50 series GPUs
(Ampere `sm_80`, Ada `sm_89`, Blackwell `sm_120`; 16 GB+ VRAM and 32 GB+ RAM recommended) on Linux and Windows.
Signed releases are built for both platforms (`linux-x86_64-cuda` and `windows-x86_64-cuda`, [install.md](../install.md#linux-nvidia)).
Runs Coder, Ornith, and Bolt (with MTP/DFlash/LiLiCorr drafters); every matrix runs in our own CUDA GEMM kernels
(no `cuBLASLt` dependency). Default fatbinary: `-DTONA_CUDA_ARCHS="80;89;120"`. Build, checks, and safety rules:
`engine/backends/cuda/AGENTS.md`.

Phase 0 was measured on an RTX 5060 Ti 16 GB (`sm_120`, CUDA 13.2, headless Linux, PCIe 4.0 x8) in
[2026-11-28-cuda-phase0-rtx5060ti.md](../../research/measurements/2026-11-28-cuda-phase0-rtx5060ti.md); architecture
proposal: [43-cuda-backend-proposal.md](../../research/43-cuda-backend-proposal.md). Marks: [V] read, [S] search result only, [M] measured by us, [K]
general knowledge (2026-11-28).

Toolkit: CUDA 13.0 is the minimum (`find_package(CUDAToolkit 13.0 REQUIRED)`); the backend was built and tested with 13.0.88 (RTX 4090 VM), 13.2 (RTX 5060 Ti VM), 13.4 and 13.5 (GB10), and no older toolkit.

Classes: [pc-12gb-vram.md](../hardware/pc-12gb-vram.md), [pc-16gb-vram.md](../hardware/pc-16gb-vram.md),
[pc-24gb-and-larger.md](../hardware/pc-24gb-and-larger.md).

## State of the art, 2026-11

| Topic | Finding | Mark |
|---|---|---|
| Persistent decode megakernel on NVIDIA | Cohere runs the decode loop of a 30B MoE as one persistent CUDA kernel, one block per SM, spin barriers; H100, BF16, batch 1 to 8; an RTX Blackwell version with FP8/FP4 announced; no license stated. <https://cohere.com/blog/megakernels> | [V] |
| Megakernel compiler for consumer cards | AutoMegaKernel (arXiv 2606.09682): Llama-family model as one persistent cooperative kernel for sm_80, sm_90, sm_120; int8 W8A16 beats CUDA-graphed cuBLAS bf16 at batch 1 on L4, L40S, A10G, RTX 5090, trails on A100 and H100 (cross-SM sync); largest model 1.1B, dense, position 0 only | [V] abstract |
| Numbers on the 3060 | 22.9 tok/s (`-ncmoe 25`), 35B-A3B IQ3_XXS; see [pc-12gb-vram.md](../hardware/pc-12gb-vram.md) | [V] |
| llama.cpp CUDA backend | the yardstick: CUDA graphs for decode, `mmq` integer kernels, flash attention, tensor-core paths. MIT: kernels may be adapted with an origin note | [K] |

## What transfers from the HIP backend

| Reference technique | On CUDA | Notes |
|---|---|---|
| Megakernel, one launch per pass | yes, with cooperative launch | `cudaLaunchCooperativeKernel` guarantees residency (`cudaDevAttrCooperativeLaunch = 1` [M], max `6 blks/SM = 216 blks` on 36 SMs); `grid.sync()` measured **0.534-0.780 us/barrier** [M] (reference: 0.75 us on 32 CUs) |
| CPU to GPU flag in host memory | yes (pinned mapped memory, `volatile` + `__threadfence_system()`) | measured **0.802 us** half-RTT / 1.604 us RTT [M]; forbids any blocking runtime call meanwhile; enforce `TONA_CUDA_WAIT_MS=100` ms `globaltimer` cap |
| Expert pinning, slots in VRAM, AVX-512/AVX2 CPU path | yes, shared logic in `engine/core/memory/budget.h` | PCIe 4.0 x8 measured **14.27 GB/s** pinned H2D, 14.14 D2H, 20.82 bidir [M] (pageable D2H drops 25 % to 10.57 GB/s); CPU computes decode misses, pinned double-buffered async H2D streams prefill |
| WMMA f16 / bf16 | `nvcuda::wmma` or `mma.sync` (PTX), Ampere and later | GeForce `sm_120` measured **53.9 TFLOPS** `f16/bf16 -> f32` (1/2-rate FP32 accum) vs **107.7 TFLOPS** `f16 -> f16` (`cuBLASLt` 97.5) [M] |
| int8 matrix units | `mma.sync` s8 (`m16n8k32`), Ampere and later | measured **215.5 TOPS** (4.0x `f16 -> f32`) via PTX [M]; col-major `cuBLASLt` INT8 returned `NOT_SUPPORTED` on `sm_120` |
| FP8 | Ada and later (`e4m3`, `e5m2` `mma`), Hopper wgmma | measured **191.9 TFLOPS** (`cuBLASLt` `e4m3`) and **215.5 TFLOPS** PTX `fp8 -> f16` (107.8 `fp8 -> f32`) [M] |
| FP4 / NVFP4 | Blackwell only (`-gencode arch=compute_120a,code=sm_120a`) | `mxf4` measured **430.3 TFLOPS** [M]; requires `sm_120a` (rejected on base `sm_120`); deferred lossy requantization target |
| Int4 matrix path (reference: 341 TOPS on gfx1200) | slow / emulated on Blackwell `sm_120` | `m16n8k64.s4` compiles on `sm_120` but measures only **40.6 TOPS** (0.19x INT8) [M]; do not use |
| Launch cost 2.1 us per kernel | CUDA graphs cut it to **0.603 us/node** dependent [M] | 0.381 us/node empty (1,000 nodes), `launch+sync` 6.58 us, back-to-back 2.89 us [M]; ties `grid.sync()` without TDR risk |

The HIP backend's int8/fp8 choices (`k_wide`, int8 dense path) follow RDNA4 throughput ratios; derive yours from the phase 0
compute peaks.

## Watchdog and timeouts

- **Windows:** TDR, 2 s for a task the scheduler cannot preempt, bug-check after five hangs in a minute [V]
  ([Microsoft Learn](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/timeout-detection-and-recovery)).
  A persistent kernel on a display GPU is at risk: short launches there, or a GPU without a display.
- **Linux, display on the same GPU:** `cudaDevAttrKernelExecTimeout` reports the limit; old driver notes say a few seconds
  with a display and none without [S]. Whether Wayland triggers it with current drivers is **unchecked**; phase 0 queries
  the attribute and runs a throwaway long kernel only after warning the user.
- **Linux, headless or compute-only GPU:** no limit reported [S]; the engine's wait cap still applies.
- Design: a wait cap and pause like the HIP backend (kernel ends voluntarily, host restarts from the step), or short launches
  in a CUDA graph; decide from the measured limit.

## Offload switches (CUDA)

| Variable | Default | Effect |
|---|---|---|
| `TONA_CUDA_PREFETCH` | per engine (Ornith 2, Bolt 4, Coder 3) | Experts of layer l + 1 that are copied while layer l runs, chosen by the router of l + 1 applied to the input of l; `0` switches it off. Placement only, tokens are bit-identical. Off by itself when a CPU expert call is cheap (all misses run on the CPU) and while the copy of one expert costs more than 0.3 times the time of a layer (measured per pass width) or more than half of the CPU price of the same expert (both from the start-up calibration) |
| `TONA_CUDA_PREFETCH_GATE` | 1 | `0` lets the prefetch run where the rule above pauses it (for A/B runs) |
| `TONA_CUDA_PREFETCH_RANK` | 8 | Only candidates of rank below this value (per token) are copied |
| `TONA_LA_STATS` | off | `1` prints how many misses the candidates cover (diagnostic) |
| `TONA_ROUTE_TRACE` | off | File that gets one line per layer pass: routed experts with hit or miss, then the candidates (diagnostic, set `TONA_CUDA_PREFETCH=0` and `TONA_CUDA_LOOKAHEAD=1` to see the unhidden misses) |
| `TONA_ROUTE_WAIT` | off | `1` prints the host wait on the route event of a layer (microseconds per layer plan, every 4000 plans; diagnostic) |
| `TONA_CUDA_LOOKAHEAD` | off | `1` computes the candidates without copying (for the two diagnostics above) |

The split of the misses between CPU and copies follows the load of the CPU while the engine runs: the measured time of the CPU expert calls against the calibrated one scales the CPU prices (a factor of 2 for 3 calls in a row moves it; while it is high one miss per 200 layer plans goes to the CPU as a probe), so a load that starts after the start-up calibration moves the misses to the copies, and the CPU takes them back when the load ends.

Measurements: `research/measurements/2026-11-30-cuda-expert-cache-4090.md`.

## Inkling-2-Mini

`inkling2_loop` runs resident (all weights in VRAM, 11.4 GB for the IQ3_S file; the context is what the card leaves,
about 40K tokens on 16 GB). One sequence, no drafter; a token is one replayed CUDA graph. Passes of 2 to 8 tokens
(verification) run the same kernels with a token axis and are bit-identical to single steps. Wider passes (prefill,
chunks of 512, 1,024 or 2,048 tokens by the context that fits, one replayed graph per chunk size; `TONA_IK_PREFILL_CHUNK` forces one) take another path: the dense matrices and the experts run as
F16 tensor-core GEMMs (`kernels/ik_gemm.h`; weights decoded with the matvec decoders, activations F16, sums F32, experts
grouped so that each is read once per chunk), the controllers and the convolutions have tiled variants, and the attention runs on tensor cores (`k_ik_attn_tc`, FlashAttention-2 style with the rank-16 bias as a second small GEMM, the 3 query heads of a KV head in one block, K and V tiles copied asynchronously; `TONA_IK_ATTN_SIMT=1` selects the SIMT kernel; `TONA_IK_BM` sets the rows of an expert tile).
The activations of a wide pass are F16 instead of int8 per 32 values, so its numbers differ from the narrow passes in
the rounding of the activations; the check is the prefill-against-decode and against-oracle NLL of `tona-check
--prefill`. Test switches (not for
production): `TONA_IK_PROF=1` prints GPU time per part of a visit, `=2` per kind of kernel (events; the table is
written when the program ends); `TONA_IK_GRAPH_OFF=1` runs the kernels one by one instead of the graph.
`tona-ik-dump` (`engine/backends/cuda/tools/`) writes logits and per-visit traces for `tools/logits_compare.py` and
`tools/trace_compare.py`, and times decode (`--time N`).

## Open questions

1. Grid barrier cost and launch overhead per SM count: measured on RTX 5060 Ti (36 SMs, `sm_120`): `grid.sync()` **0.534-0.780 us/barrier**, CUDA Graph dependent **0.603 us/node** [M]. Still open on Ada 46-84 SMs (RTX 4070 / 4090).
2. Is a persistent kernel acceptable with a desktop on the card (attribute, TDR)? Headless Linux reports `cudaDevAttrKernelExecTimeout = 0` [M], and CUDA Graph dependent replay (0.603 us/node) matches `grid.sync()`, so the proposal chooses CUDA Graphs by default for Windows TDR and desktop safety. Wayland desktop timeout remains unchecked.
3. Do IQ and K-quant matvecs reach 70 % of bandwidth (299 GB/s on RTX 5060 Ti) with our block layout? Compare llama.cpp's `mmq` in M0.
4. 12 GB and PCIe 4.0: is CPU compute of missing experts faster than streaming (DDR4 about 40 GB/s [K])? PCIe 4.0 x8 measured **14.27 GB/s** [M], so even DDR4 CPU compute beats streaming by ~2.8x.
5. Which int8 against f16 tensor-core ratio do consumer cards give at sustained clock? Measured on RTX 5060 Ti (2,910 MHz) [M]: `int8 -> i32` **215.5 TOPS** vs `f16 -> f32` **53.9 TFLOPS** (4.0x) and `f16 -> f16` **107.7 TFLOPS** (2.0x); `cuBLASLt` FP8 **191.9 TFLOPS**; `mxf4` FP4 **430.3 TFLOPS** (`sm_120a`).

## First steps

1. `python3 tools/hw_report.py`; open the class file for your VRAM and RAM.
2. Phase 0 micro-benchmarks in `bench/cuda/` (list of `research/measurements/2026-10-22-micro.md`): bandwidth, `mma` peaks
   for f16, int8, fp8 where present, launch, cooperative grid barrier, host flag latency, PCIe, kernel timeout attribute.
3. Write the proposal; the human decides between persistent kernel and graph.
4. M0: expert and dense matvec for your model's formats; compare with llama.cpp `mmq` on the same card (setup named).
5. M1 on the small tier that fits resident; the gates in the blueprint.
