# AGENTS.md: CUDA backend

Read the root [AGENTS.md](../../../AGENTS.md) and [docs/backends/blueprint.md](../../../docs/backends/blueprint.md) first.
Architecture proposal and decisions: `research/43-cuda-backend-proposal.md` (D1 to D8), platform notes:
[docs/backends/cuda.md](../../../docs/backends/cuda.md).

## Platform

NVIDIA GPUs through CUDA (`sm_80;sm_86;sm_89;sm_120`: Ampere, Ada, Blackwell; Linux and Windows; requires `CUDAToolkit
12.6+`, `#360`). Developed and measured across RTX 4060 Ti 8 GB, RTX 4070 12 GB, RTX 5060 Ti 16 GB, and RTX 4090 24 GB.
`info().name` reports `cuda-sm<major><minor>`, e.g. `cuda-sm120` or `cuda-sm89`.

## Build

```sh
cmake -S engine -B work/build/cuda -G Ninja -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DCMAKE_BUILD_TYPE=Release
ninja -C work/build/cuda tona-check tona-server tona-bolt-bench
```

- Off by default (`-DTONA_BACKEND_CUDA=OFF`); the AMD/HIP build and CI CPU builds are untouched.
- `TONA_CUDA_ARCHS` defaults to `"80;89;120"` in CMake (release fatbinaries add `sm_86`: `"80;86;89;120"`); pass a single
  SM such as `-DTONA_CUDA_ARCHS=120` for faster local iteration.
- Statically linked into `tona-server`, `tona-check`, and `tona-bolt-bench` as `tona_backend_cuda`, registered via
  `register.cpp` into `engine/core/registry.h` (invoked by `register_builtin()` in `engine/backends/builtin.h`) under `"cuda"`.
- Host planning tests without GPU or CUDA toolkit: `ctest -L unit` (includes `cuda_plan` and `test_inkling_cuda_plan`).

## Safety

- Query `cudaDevAttrKernelExecTimeout` at startup (`0` on headless Linux, `1` on display GPUs and Windows WDDM).
- Cap any device polling wait at `TONA_CUDA_WAIT_MS` (default `100` ms, clamped to `[10, 500]` ms when a display
  watchdog is active, 20x below the 2 s Windows TDR limit).
- Never call a blocking CUDA runtime call (`cudaDeviceSynchronize`, `cudaMalloc`, pageable `cudaMemcpy`) while a
  host-polling kernel is live on any stream.
- Decode runs inside per-`(slot, nb)` CUDA Graphs of short kernels (`~0.6 us` node launch overhead on `sm_120`), which
  remain preemptible between nodes and never risk tripping display watchdogs.
- On an aborted or timed-out pass, `recover()` resets the sequence state; two timeout aborts within 60 s stop with
  `EXIT_GPU_STALLED`.

## Memory

- Resident path (`slots_per_layer == n_expert`) uploads all `qwen35moe` tensors into VRAM and executes a single
  per-`(slot, nb)` CUDA Graph.
- Offload path (`slots_per_layer < n_expert`, planned by `plan.h` / `q4_plan.h` honoring `TONA_VRAM_GB`, `TONA_RAM_GB`,
  `TONA_VRAM_RESERVE_MB`, and optional `TONA_EXPERT_SLOTS`) holds dense weights, KV cache, and an LRU expert slot
  arena in VRAM, pins all experts (plus zero-copy `cudaHostAllocMapped` `tok_embd_` when `TONA_CUDA_HOST_EMBD=1`,
  default on) in host RAM when budget allows (`engine/core/memory/budget.h`), computes cache misses on the CPU with
  `tona::cpu::experts_ffn_fix` (bit-exact AVX2 / AVX-512) overlapped with GPU hits and shared experts, combines both
  sides in fixed-point `int64_t` (`det::to_fix` / `det::from_fix`) for placement-invariant bit-identity, and promotes
  up to `TONA_CUDA_FILL_K` (default `2`, boosted to `8` for empty slots) missed experts per layer asynchronously on a
  non-blocking copy stream.
- **Stepped Dynamic `KvPool` (`engine/core/memory/kv_pool.h`, `backend.cu`, `#353`):** sizes KV cache dynamically to
  the active sequence budget instead of pinning a fixed maximum context up front.
- **Contiguous VRAM arenas (`q4_weights.cu`, `DevBuf::bind`):** NVIDIA's driver rounds small `cudaMalloc` allocations to
  2 MiB slabs (~725 MiB lost across ~850 tensors on 48-layer `qwen4exp`). Pack layer weights into one contiguous
  `weight_arena_` and tail-layer borrowable experts into `borrow_arena_`, binding non-owning `DevBuf` views into them.
- **Compile-time quant LUTs (`kernels/dequant_elem.h`, `kernels/dequant_q8.h`):** Never define `static __device__`
  mutable lookup arrays in headers included across multiple `.cu` TUs (`CUDA_SEPARABLE_COMPILATION OFF` collides symbols
  in `__cudaRegisterVar`). Keep all 7 quant LUTs as `__device__ constexpr DevTbl<T, N>`.
- **`qwen4exp` (Coder IQ1_M + external `mtp-q8_0`, `q4_*.{h,cu}`, `kernels/q4_ops.h`, `kernels/q4_qsa_ops.h`):**
  4-stream hyper-connections, host-mmap PLE table (`fill_ple_host`), 36 DeltaNet + 12 QSA sparse-attention layers
  (deterministic ascending `k_qsa_topk_blocks`, never `atomicAdd` emission), 256-expert mixed-IQ MoE, external
  `Q4MtpEngine` drafter, `Q4PrefillEngine` (`chunk = 1024`, borrowing 2-3 tail expert layers), and fast GPU-only
  partial-commit rollback (`Q4Runner::replay_recurrent`, 11.7 MiB pending buffers captured in `nb > 1` CUDA Graphs,
  `~0.8 ms` vs `~50 ms` full re-run). On 16 GB RTX 5060 Ti (`ctx = 18000`): 113 expert slots/layer without MTP (80 with
  2.65 GB `mtp-q8_0`), 2K/8K/16K prefill `790 / 721 / 653 tok/s` (after coalesced dequant + cached cuBLASLt; `662 / 621 / 570` in initial M4b), server MTP `25.68 / 23.68 / 22.49 tok/s` (code / prose / 16K, 100 % bit-exact `Plain == MTP`), no-MTP `33.62 tok/s`.
- **`nemotron_h_moe` (Nemotron 3.5 Bolt 74B-A9B 22.02 GB, `nh_*.{h,cu}`, `kernels/mamba2.h`, `kernels/nh_ops.h`):**
  88 blocks (40 Mamba-2 SSM + 8 plain GQA `HD = 128` + 40 uneven Latent MoE with `240–496` `IQ2_XXS` experts,
  `latent = 1024`, sigmoid+bias top-K routing, ungated squared-ReLU, `NVFP4` `type 40` dense/shared weights with bit-exact
  3-instruction `ue4m3_half_dev`). Unified 32-thread warp-only FP32 `k_mamba_scan_warp_128` (`sv[8][4]` in registers,
  zero FP64, zero `__syncthreads()`, bit-identical across decode `B = 1..8`, GPU-only `replay_recurrent`, and prefill),
  `k_gqa_prefill_tc_128` Tensor-Core FA2 + 64-split F16-tile decode, 2-arena VRAM packing with 32 MiB staged `PinnedBuf`
  H2D upload, and `chunk = 2048` default prefill (`NhPrefillEngine`, tail-borrowed workspace). On 16 GB RTX 5060 Ti
  (`ctx = 18000`, 150 min slots/layer): 2K/8K/16K/32K prefill **`1,333 / 1,461 / 1,472 / 1,404 tok/s`** (`+82.5–102.7 %`
  vs `llama.cpp -ncmoe 38`), warm `tona-bolt-bench` decode **`40.72 tok/s`** (`B = 2/4/8`: `69.7 / 113.3 / 162.8 tok/s`),
  `tona-server` plain `24.28–28.40 tok/s` (100 % bit-exact `Plain == History-Drafts`), Rule 3 prefill `mean |d nll|`
  **`4.617e-04 nats`**, 100 % placement-invariant across GPU/CPU expert splits.
- **`inkling` (Inkling 2 Mini IQ3_S + DSpark `dflash`, `ik/ik_*.{h,cu}`, `ik/ik_vram_plan.h`):**
  preserves the 100 % VRAM fast path (`exp_ptrs == nullptr`) on 16/24 GB GPUs and spills cold routed MoE experts to
  zero-copy mapped host RAM via per-layer device pointer tables on 8/12 GB GPUs (`#369`), keeping CUDA Graphs active
  for decode and DSpark verify with placement-invariant bit-identity.
- **`ministral3` (Ministral 3 14B Instruct `Q4_K_M`, `models/ministral3/`, `#359`):**
  dense GQA with YaRN RoPE and Llama-4 query temperature scaling; fits 100 % in 12 GB VRAM (`~9.0 GiB` peak).
- **`kolibri1` (Kolibri 1.1 `Q4_K_M`, `models/kolibri1/`, `#326`):**
  sliding-window + sparse attention and NVFP4/quantized MoE (`kernels_sliding.h`, `kernels_sparse.h`,
  `kernels_norm_moe.h`, `offload.cu`).
- **Coalesced prefill dequant & cached `CublasLt::LtPlan` (`kernels/prefill_ops.h`, `cublaslt.h`):**
  `k_dequant_q8_to_f16` stages 4 warps in 8 KiB `__shared__` for coalesced 128-byte `uint4` global stores (0 bit diffs,
  all 12 block-quant formats including NVFP4 `type 40`), and `CublasLt` caches matmul descriptors + layouts alongside
  heuristic algos per `(m, n, k, fp16_acc)` (boosting Ornith 35B 2K/8K/16K prefill to `2,277 / 2,373 / 2,294 tok/s` on
  RTX 5060 Ti).
- Small 1D norm, bias, decay, and depthwise conv1d tensors are dequantized to f32 once at load time.
- Per-slot sequence state (`TONA_SEQS` slots, 1 to `SMAX`, default 1): DeltaNet state and conv1d window stored three
  times (`live`, `backup` for `commit(m < nb)`, `saved` for `save_state`/`load_state`); F16 KV cache stored once per
  gated-attention layer for `max_ctx` positions. Decode GQA uses one split count per kernel family and process, chosen
  before the first pass by a model of SM count, memory bandwidth and head layout (`split_pick.h`) and checked by a
  timing at start (`attn_calib.cu`; `TONA_CUDA_ATTN_SPLITS` and `TONA_CUDA_QSA_SPLITS` pin it, `TONA_CUDA_ATTN_CAL=0`
  and `TONA_DETERMINISTIC=1` skip the timing), with F16 `TileC = 16` shared tiles (`kernels/attn.h`); one count for the
  whole process keeps the output width bit-identical.
- Embedded MTP speculative drafter (`mtp.h`, `mtp.cu`, `kernels/mtp_ops.h`): enabled automatically when the model carries
  an embedded MTP layer (`TONA_CUDA_MTP=0` to disable). Uploads the MTP layer and a truncated LM head copied in VRAM from
  `output.weight` (`backend::MtpVocabMap`, `MtpList::Wide` 41,500 static rows + `TONA_MTP_DYN=8192` dynamic ring rows, or
  `TONA_MTP_VOCAB=full`), runs chained single-token draft steps via per-slot CUDA Graphs, and exposes calibrated
  `pass_costs()` (`cuda_pass_costs_qwen35`) so the shared `Generator` picks the optimal draft depth.
- Chunked Tensor-Core prefill (`prefill.h`, `prefill.cu`, `prefill_moe.cu`, `cublaslt.h`, `kernels/prefill_ops.h`,
  `kernels/flash_attn_tc.h`): dynamically loads `libcublasLt.so` at runtime (`dlopen`, no `cublasLt.h` build dependency)
  and prefills prompts of at least `TONA_CUDA_PREFILL_MIN` tokens (default `64`) in chunks of `choose_prefill_chunk()`
  (default `2048` when usable VRAM >= 12 GiB, `512` otherwise; override with `TONA_CUDA_PREFILL_CHUNK`). Dense
  projections and MoE expert GEMMs run in FP16 input with FP32 accumulation (`CUBLAS_COMPUTE_32F`,
  `TONA_CUDA_PREFILL_FP16_ACC=1` opt-in diagnostic only); GQA prefill runs Tensor-Core FlashAttention-2
  (`k_gqa_prefill_tc_256`, `mma.sync.aligned.m16n8k16`, 48 KiB swizzled shared memory, `TONA_CUDA_FLASH_TC=1` default);
  in offloaded mode the aliased `~234 MiB` prefill workspace borrows the tail layer(s) of the VRAM expert arena
  (`Weights::borrow_arena_`, zero static pool during decode, cleanly evicted via `OffloadEngine::evict_tail_layers`);
  missing experts stream in double-buffered batches of 8 over `copy_stream_` with `int64_t` fixed-point MoE
  accumulation; MTP prompt KV rows are prefilled in batched Tensor-Core GEMMs (`run_mtp_kv_batch`).

## Checks that must pass before a change here

1. `tona-check MODEL.gguf "PROMPT" -n 16 --backend cuda` against the model's FP32 CPU reference (e.g.
   `engine/models/qwen35moe/ref/ref_qwen35moe.cpp`): top-1 equal in every step.
2. Bit-identity across pass widths, slots, rollback, save points, stash, and plain vs speculative MTP:
   `TONA_DETERMINISTIC=1 tona-check MODEL.gguf "PROMPT" -n 24 --backend cuda --widths 42 --ref 8` (and with
   `TONA_SEQS=2`): zero rows differing from width-1; `tona-server` with `TONA_SPEC_OFF=1` vs default (`TONA_SPEC_OFF=0`)
   under `TONA_DETERMINISTIC=1`: identical output SHA-256 on code and prose.
3. Quality check: teacher-forced Δ-NLL upper 95% confidence bound `< 0.01 nats` against the CPU reference and between
   widths (`B = 1` vs `B = 4`), plus `tona-check --prefill 42 --ref 12` (`TONA_CUDA_PREFILL_MIN=1`) with prefill
   `mean |d nll| < 0.01 nats` against the FP32 oracle and 16/16 post-prefill decode top-1 matches.
4. Speed with spread (5-7 runs, quiet machine before and after, `tools/hw_report.py`): decode tok/s (plain and
   speculative MTP), prefill tok/s (2K/8K/16K), and % of measured VRAM bandwidth (`427.2 GB/s` on RTX 5060 Ti).
5. Host unit tests and gates: `ctest -L unit` (`cuda_plan`, `test_inkling_cuda_plan`) and all pre-commit gates green.

## Do not

- change `engine/core/`, `engine/backends/` shared code, or other shared modules without a before/after measurement on
  the affected supported profiles (`AGENTS.md` rule 1);
- copy third-party code without license check and origin note;
- write hostnames, IP addresses, ports, home paths, or running program names into repository files.
