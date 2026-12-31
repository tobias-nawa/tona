# CUDA backend (NVIDIA)

Supported backend (`engine/backends/cuda/`, `-DTONA_BACKEND_CUDA=ON`) for NVIDIA RTX 30 / 40 / 50 series GPUs
(Ampere `sm_80` / `sm_86`, Ada `sm_89`, Blackwell `sm_120`; 8-32 GB VRAM and 16 GB+ RAM) on Linux and Windows.
Signed releases are built for both platforms (`linux-x86_64-cuda` and `windows-x86_64-cuda`, [install.md](../install.md#linux-nvidia)).
Runs all seven supported models (Coder, Ornith 1.5, Qwen4 35B-A3B, Nemotron 3.5 Bolt, Inkling 2 Mini + DSpark, Ministral 3 14B, and
Bienenelfe 1.1); every matrix runs in our own CUDA GEMM kernels (no `cuBLASLt` dependency). Default fatbinary:
`-DTONA_CUDA_ARCHS="80;86;89;120"`. Build, checks, and safety rules: `engine/backends/cuda/AGENTS.md`.

Phase 0 was measured on an RTX 5060 Ti 16 GB (`sm_120`, CUDA 13.2, headless Linux, PCIe 4.0 x8) in
[2026-11-28-cuda-phase0-rtx5060ti.md](../../research/measurements/2026-11-28-cuda-phase0-rtx5060ti.md); architecture
proposal: [43-cuda-backend-proposal.md](../../research/43-cuda-backend-proposal.md). Marks: [V] read, [S] search result only, [M] measured by us, [K]
general knowledge.

Toolkit: CUDA 12.6 is the minimum (`find_package(CUDAToolkit 12.6 REQUIRED)`); the backend is tested across CUDA 12.6, 12.8, 13.0, 13.2, 13.4, and 13.5.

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
| Megakernel, one launch per pass | yes, with cooperative launch | `cudaLaunchCooperativeKernel` guarantees residency (`cudaDevAttrCooperativeLaunch = 1` [M], max `6 blks/SM = 216 blks` on 36 SMs); `grid.sync()` measured 0.534-0.780 us/barrier [M] (reference: 0.75 us on 32 CUs) |
| CPU to GPU flag in host memory | yes (pinned mapped memory, `volatile` + `__threadfence_system()`) | measured 0.802 us half-RTT / 1.604 us RTT [M]; forbids any blocking runtime call meanwhile; enforce `TONA_CUDA_WAIT_MS=100` ms `globaltimer` cap |
| Expert pinning, slots in VRAM, AVX-512/AVX2 CPU path | yes, shared logic in `engine/core/memory/budget.h` | PCIe 4.0 x8 measured 14.27 GB/s pinned H2D, 14.14 D2H, 20.82 bidir [M] (pageable D2H drops 25% to 10.57 GB/s); CPU computes decode misses, pinned double-buffered async H2D streams prefill |
| WMMA f16 / bf16 | `nvcuda::wmma` or `mma.sync` (PTX), Ampere and later | GeForce `sm_120` measured 53.9 TFLOPS `f16/bf16 -> f32` (1/2-rate FP32 accum) vs 107.7 TFLOPS `f16 -> f16` (`cuBLASLt` 97.5) [M] |
| int8 matrix units | `mma.sync` s8 (`m16n8k32`), Ampere and later | measured 215.5 TOPS (4.0x `f16 -> f32`) via PTX [M]; col-major `cuBLASLt` INT8 returned `NOT_SUPPORTED` on `sm_120` |
| FP8 | Ada and later (`e4m3`, `e5m2` `mma`), Hopper wgmma | measured 191.9 TFLOPS (`cuBLASLt` `e4m3`) and 215.5 TFLOPS PTX `fp8 -> f16` (107.8 `fp8 -> f32`) [M] |
| FP4 / NVFP4 | Blackwell only (`-gencode arch=compute_120a,code=sm_120a`) | `mxf4` measured 430.3 TFLOPS [M]; requires `sm_120a` (rejected on base `sm_120`); deferred lossy requantization target |
| Int4 matrix path (reference: 341 TOPS on gfx1200) | slow / emulated on Blackwell `sm_120` | `m16n8k64.s4` compiles on `sm_120` but measures only 40.6 TOPS (0.19x INT8) [M]; do not use |
| Launch cost 2.1 us per kernel | CUDA graphs cut it to 0.603 us/node dependent [M] | 0.381 us/node empty (1,000 nodes), `launch+sync` 6.58 us, back-to-back 2.89 us [M]; ties `grid.sync()` without TDR risk |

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
| `TONA_PREFETCH` | per engine (Ornith 2, Bolt 4, Coder 3) | Experts of layer l + 1 that are copied while layer l runs, chosen by the router of l + 1 applied to the input of l; `0` switches it off. Placement only, tokens are bit-identical. Off by itself when a CPU expert call is cheap (all misses run on the CPU) and while the copy of one expert costs more than 0.3 times the time of a layer (measured per pass width) or more than half of the CPU price of the same expert (both from the start-up calibration) |
| `TONA_CUDA_PREFETCH_GATE` | 1 | `0` lets the prefetch run where the rule above pauses it (for A/B runs) |
| `TONA_CUDA_PREFETCH_RANK` | 8 | Only candidates of rank below this value (per token) are copied |
| `TONA_LA_STATS` | off | `1` prints how many misses the candidates cover (diagnostic) |
| `TONA_ROUTE_TRACE` | off | File that gets one line per layer pass: routed experts with hit or miss, then the candidates (diagnostic, set `TONA_PREFETCH=0` and `TONA_CUDA_LOOKAHEAD=1` to see the unhidden misses) |
| `TONA_ROUTE_WAIT` | off | `1` prints the host wait on the route event of a layer (microseconds per layer plan, every 4000 plans; diagnostic) |
| `TONA_CUDA_LOOKAHEAD` | off | `1` computes the candidates without copying (for the two diagnostics above) |
| `TONA_CUDA_FP8` | `1` on `sm_89+` | Ada/Blackwell FP8 E4M3 tensor-core dense prefill (`m16n8k32`, FP32 accum) on Ministral 3, Nemotron Bolt 74B, and Inkling 2 Mini; `0` forces FP16-F32 for Rule 3 NLL checks |
| `TONA_CUDA_NO_GRAPH` | off | `1` disables resident CUDA Graph decode capture on Bienenelfe 1.1 (diagnostic) |

The split of the misses between CPU and copies follows the load of the CPU while the engine runs: the measured time of the CPU expert calls against the calibrated one scales the CPU prices (a factor of 2 for 3 calls in a row moves it; while it is high one miss per 200 layer plans goes to the CPU as a probe), so a load that starts after the start-up calibration moves the misses to the copies, and the CPU takes them back when the load ends.

Measurements: `research/measurements/2026-11-30-cuda-expert-cache-4090.md`.

## KV split (Ornith, Bolt, Coder)

The cache holds int8 rows, the row of HIP (`engine/models/kv_int8.h`): K and V of every head as int8 with one F32 scale
per 32 values, 1,152 bytes per layer for Ornith and the Coder, 576 for Bolt (F16 needs 2,048 and 1,024). The attention
kernels dequantize on the load; the write kernels quantize with the same functions as the CPU oracle. The MTP head's cache
follows the format of the trunk (one layer of 1,152 bytes per position at int8 instead of 2,048), and the head's rows go
into the stash with the chat, so a switch between chats recomputes nothing.

When the whole cache does not fit next to the weights, the first cells of every attention layer stay in VRAM and the rest
sit in mapped pinned RAM, which the kernels read in place over PCIe (`kernels/kv_split.h`, plan in `kv_plan.h`). The cold
cells hold the same rows, so int8 also cuts the link traffic by 1.78. The context is no longer cut by VRAM; free RAM limits
it (the pinned bytes are counted before the experts are pinned). Contexts that fit run unsplit. Positions below the split
are as fast as before; beyond it, decode pays the link rate for the cold cells. `/status` and `/v1/models` report the
cells that stay in VRAM as `kv_fast_ctx` next to `n_ctx`. A stored conversation of the other row format is refused (the
prompt-cache fingerprint contains the row size). Inkling, Ministral 3 and Bienenelfe have no split.

| Variable | Default | Effect |
|---|---|---|
| `TONA_KV_SPLIT` | `auto` | `0` never splits, `1` splits by the HIP policy at every context, `auto` splits only when the cache does not fit |
| `TONA_KV_VRAM_GB` | off | VRAM for the cache in GB (sets the split point; for tests) |
| `TONA_KV_FORMAT` | `int8` | `f16` keeps F16 K and V tensors (bit-exact with the CPU F16 path, 1.78 times the bytes) |

Plan and numbers: `research/measurements/2026-12-22-cuda-kv-split.md`; check: `scripts/cuda-kv-split-check.sh`.

The cache rule (`cache_rule.h`) chooses how many cells stay in VRAM by what a chat of an agent's usual length costs
(`kAgentPromptTokens`, 20,000 tokens), so a head that holds that chat costs no cold reads and the last slots must gain
more than the cold reads they cause; the loss limit still compares a chat at the base context. Cold cells are priced at
1.7 times the bytes-over-link time (`kQwen4ExpColdReadFactor`), measured at 100,000 tokens on a 16 GB card with
Qwen4-35B-A3B (the numbers are in `engine/models/qwen4exp/model_data.h`).

With the head as a variant (`core/memory/cache_choice.h`) both variants are measured against one base: the faster whole
start at the base context. The chosen start is never more than 10% slower than that base (`test_moe_cache_models`,
"head promise", 6 to 32 GB, 1 to 3 agents). A head that fits makes the base faster and can lower the context of the plain
start: Ornith on an 8 GB card (1 agent) has a base of 11.96 ms with the head (the plain start 15.33 ms, which also
sets the limit for the plain candidate, 13.29 ms), reaches 131,072 cells at a 14.0 ms short chat, while the plain start
reached 137,216 cells before the head's cache moved to int8 rows (1,152 instead of 2,048 bytes per cell) and the head did
not fit. The loss is 4.5% of the context against about 20% more speed.

## Moving-page VMM pool (Ornith, Coder, Bolt)

Expert slots and KV cache can share one pool of physical CUDA device pages (`engine/backends/cuda/vmm/`,
`engine/core/memory/page_pool.h`) instead of sitting in fixed separate allocations:

- **Shared physical pages:** `CudaPagePool` (`vmm/page_pool.h`) queries
  `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` and the card's minimum allocation granule
  (`cuMemGetAllocationGranularity` with `CU_MEM_ALLOC_GRANULARITY_MINIMUM`), loading the driver entry points through the
  CUDA runtime so nothing links `libcuda`. It allocates one `cuMemCreate` handle per granule at load time and reserves
  virtual address ranges once with `cuMemAddressReserve`, so base pointers never change.
- **No free or create during decode:** Between two passes (after synchronizing compute and copy streams), `KvPages`
  (`vmm/kv_pages.h`) grows a conversation's KV ranges by moving existing page handles from the free list first and then
  from the expert slots of the last layers first (`core/memory/page_take.h`, down to each layer's minimum slot count),
  unmapping from one range and mapping the same handle into another (`cuMemUnmap`, `cuMemMap`, `cuMemSetAccess`) with
  rollback on failure. Shrinking a chat returns tail pages to the free list and regrows expert slots from the first
  layer first (`regrow()`).
- **Packed slot records:** `SlotPool` (`vmm/slot_pool.h`) reserves one range per MoE layer for 16-byte-aligned expert
  slot records (`core/memory/slot_record.h`). Uniform models distribute pages across layers with
  `core/memory/page_split.h`; uneven MoE models use `SlotPool::init_uneven`.
- **Sizing:** `grow_plan` and `grow_choose` (`core/memory/grow_plan.h`, `apply_grow_choice` in
  `cache_rule/cache_choice.h`) pick the largest context whose full cache (with page rounding via `paged_model`) still
  leaves the minimum expert slots per layer, while starting expert slots take what the first KV step (`kv_step_init`)
  leaves free.
- **Models covered:**
  - Ornith (`qwen35moe`): `vmm/weights_pool.cu`, `models/qwen35moe/backend.cu` (`ornith_apply_grow`), 3-part records
    (`gate`, `up`, `down`). Falls back if layer record strides differ.
  - Coder / Qwen4 (`qwen4exp`): `models/qwen4exp/q4_weights_pool.cu`, `q4_seq_pages.cu`, `q4_backend.cu`
    (`q4_apply_grow`), 3-part records (`gate`, `up`, `down`). Falls back if layer record strides differ.
  - Bolt (`nemotron_h`): `models/nemotron_h/nh_weights_pool.cu`, `nh_seq_pages.cu`, `nh_backend.cu` (`nh_apply_grow`),
    2-part records (`up`, `down`) with uneven per-layer specs (`SlotPool::init_uneven`).
- **Controls and fallback:** `TONA_NO_PAGE_POOL=1` disables the pool and falls back to fixed-split arenas and
  `ornith_apply` / `q4_apply` / `nh_apply`. Windows (`kPagesMoveOnWindows = false` in `backends/cuda/vmm/pool_support.h`) and
  drivers without `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` use the fallback automatically.
- **Status:** Compile-verified only on Linux CUDA until the 12 GB card run (`V1`-`V6`) records measured numbers.

## Inkling-2-Mini

`inkling2_loop` keeps the K and V of its global visits as int8 rows with one f32 scale per 32 values (18,432 bytes per
position over the 8 global visits, F16 would be 32,768; `models/kv_int8.h`; the rings of the local visits and the
drafter keep F16; `TONA_KV_FORMAT=f16|int8|int4` selects the format on every backend; the 4-bit rows are written by the even lane of two
neighbors with one byte store and read with a bit-field extract, PTX `bfe`). CUDA starts with int4 (`kKvDefaultCuda` in `models/inkling/kv_platform.h`; `TONA_KV_FORMAT=int8` selects the 8-bit rows). The plan (`ik_vram_plan.h`) is the planner of
HIP (`models/inkling/vram_plan.h`): all experts in VRAM when they fit with the wanted context, else the offload when it
holds more context. The drafter's own KV (4,096 bytes per position) is counted per position. The kernels are not
yet compiled or measured on NVIDIA. `inkling2_loop` uses zero-copy mapped host-RAM expert spill on 8/12 GB GPUs
(prioritizing looped core layers in VRAM). One sequence, with the optional 3-layer DSpark speculative drafter
(`ik_draft.h`), disabled by default on `<= 12 GB` CUDA cards (and skipped automatically when drafter VRAM would evict
looped core experts; `TONA_CUDA_FORCE_DRAFTER=1` overrides; then `config.drafter` of `/tona/v1/status` is `none` and `config.drafter_skipped` gives the reason); a token is one replayed CUDA graph. Passes of 2 to 8 tokens
(verification) run the same kernels with a token axis and are bit-identical to single steps. Wider passes (prefill,
chunks of 512, 1,024 or 2,048 tokens by the context that fits, one replayed graph per chunk size; `TONA_PREFILL_CHUNK` forces one) take another path: the dense matrices and the experts run as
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
3. Do IQ and K-quant matvecs reach 70% of bandwidth (299 GB/s on RTX 5060 Ti) with our block layout? Compare llama.cpp's `mmq` in M0.
4. 12 GB and PCIe 4.0: is CPU compute of missing experts faster than streaming (DDR4 about 40 GB/s [K])? PCIe 4.0 x8 measured **14.27 GB/s** [M], so even DDR4 CPU compute beats streaming by ~2.8x.
5. Which int8 against f16 tensor-core ratio do consumer cards give at sustained clock? Measured on RTX 5060 Ti (2,910 MHz) [M]: `int8 -> i32` **215.5 TOPS** vs `f16 -> f32` **53.9 TFLOPS** (4.0x) and `f16 -> f16` **107.7 TFLOPS** (2.0x); `cuBLASLt` FP8 **191.9 TFLOPS**; `mxf4` FP4 **430.3 TFLOPS** (`sm_120a`).

## Build and test

```sh
cmake -S engine -B work/build/cuda -G Ninja -DTONA_BACKEND_HIP=OFF -DTONA_BACKEND_CUDA=ON
cmake --build work/build/cuda
ctest --test-dir work/build/cuda -R cuda --output-on-failure
```

- Run `python3 tools/hw_report.py` and compare against the class file for your VRAM and RAM.
- Do not start a second CUDA backend; contribute to `engine/backends/cuda/` through its issue.
- Selection: `engine/core/registry.h` (`--backend cuda|auto`, `TONA_BACKEND`); details in [backends/README.md](README.md#selection).

## Architecture and implementation notes

- **Model directories (`models/<arch>/`):** `qwen35moe` (Ornith 1.5 + embedded MTP), `qwen4exp` (Coder IQ1_M + external
  `Q4MtpEngine`, 4-stream hyper-connections, host-mmap PLE, deterministic ascending `k_qsa_topk_blocks`, fast GPU-only
  partial-commit rollback), `nemotron_h` (Nemotron 3.5 Bolt 74B-A9B: 40 Mamba-2 SSM with 32-thread FP32
  `k_mamba_scan_warp_128` + 8 GQA + 40 uneven Latent MoE with NVFP4 type 40), `inkling2` (Inkling 2 Mini + DSpark,
  100% VRAM fast path on 16/24 GB and zero-copy mapped host-RAM expert spill on 8/12 GB), `ministral3` (14B dense GQA),
  `kolibri1` (sliding-window + sparse attention + MoE), `granite_docling` (vision OCR), and `qwen3_embed` (embeddings).
- **Custom GEMM and prefill (`gemm/`, `prefill.cu`, `kernels/prefill_ops.h`, `kernels/flash_attn_tc.h`):** All dense
  projections and MoE expert GEMMs run through native CUDA tensor-core kernels (no `cuBLASLt` dependency), with
  coalesced 128-byte `uint4` dequantization (`k_dequant_q8_to_f16`), FP16 input / FP32 accumulation default, Tensor-Core
  FlashAttention-2 (`TONA_CUDA_FLASH_TC=1`), and tail-layer workspace borrowing (`Weights::borrow_arena_`) in offloaded
  mode.
- **Contiguous VRAM arenas (`DevBuf::bind`):** NVIDIA rounds small `cudaMalloc` allocations to 2 MiB slabs (~725 MiB
  lost across ~850 tensors on 48-layer `qwen4exp`). Pack layer weights into contiguous `weight_arena_` and tail-layer
  borrowable experts into `borrow_arena_`, binding non-owning `DevBuf` views into them.
- **Memory lent to the page reader and the image encoder (`Backend::lend_scratch`):** Ornith, Coder and Bolt lend the
  expert slots of their last layers (`cache_rule/lend_block.h`), as does Bienenelfe when its experts are offloaded. A
  loan only costs the misses that refill the evicted layers. Ministral and Inkling lend their KV cache: one block holds
  the cache (Inkling: the global layers only), the rows of every resident conversation go to host RAM and come back to
  the same addresses (`core/memory/state_block.h`, every part of the block has a save rule, and a block with an
  unlisted byte stops the start). Inkling's cache covers the 1.35 GB streamed reader from about 128K positions; with
  less memory to lend the reader runs fewer sequences at once, then on the CPU, and logs the bytes it needed and the
  bytes that could be lent. Without room in host RAM nothing is lent.
- **Compile-time quant LUTs (`kernels/dequant_elem.h`, `kernels/dequant_q8.h`):** Keep quant LUTs as
  `__device__ constexpr DevTbl<T, N>`, never `static __device__` mutable arrays in shared headers
  (`CUDA_SEPARABLE_COMPILATION OFF` causes `__cudaRegisterVar` symbol collisions).
- **Dynamic KV and decode splits:** Sequence state uses Stepped Dynamic `KvPool` (`engine/core/memory/kv_pool.h`).
  Decode GQA picks one split count per kernel family at startup (`split_pick.h`, `attn_calib.cu`; `TONA_CUDA_ATTN_SPLITS`
  and `TONA_CUDA_QSA_SPLITS` override; `TONA_DETERMINISTIC=1` skips calibration) so output widths stay bit-identical.
- **Context that does not fit:** The KV cache of Ornith, Qwen4, the Coder and Bolt sits in VRAM next to the weights, per
  conversation. When the dense weights and the cache for the requested context do not fit, the start lowers the context
  to the largest one that does (`ctx_fit.h`, steps of 256 positions, at least 2,048), prints `context lowered from X to Y`
  and the server reports the gap in `/status`; below 2,048 the start fails with `dense weights + KV require ...`. The
  setup plans the context and the agents from the same rows (`engine/core/memory/kv_rows.h`, `installer/core/setup/kv_plan.cpp`)
  and writes the context the card holds, not a step; for Inkling it calls the engine's planners
  (`models/inkling/vram_plan.h`, `ik_vram_plan.h`) and shows the context the engine will give. One agent comes first; a
  second only if both keep 65,536 positions.
- **Embedded MTP (`mtp.cu`, `kernels/mtp_ops.h`):** Enabled automatically when the model carries an MTP layer
  (`TONA_NO_MTP=1` disables), using `backend::MtpVocabMap` (`MtpList::Wide` 41,500 static rows + `TONA_MTP_DYN=8192`
  dynamic ring, or `TONA_MTP_VOCAB=full`) and calibrated `pass_costs()`.
- Current decode and prefill rates per model and GPU live in [BENCHMARKS.md](../../BENCHMARKS.md).
