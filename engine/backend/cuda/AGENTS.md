# AGENTS.md: CUDA backend

Read the root [AGENTS.md](../../../AGENTS.md) and [docs/backends/blueprint.md](../../../docs/backends/blueprint.md) first.
Architecture proposal and decisions: `research/43-cuda-backend-proposal.md` (D1 to D8), platform notes:
[docs/backends/cuda.md](../../../docs/backends/cuda.md).

## Platform

NVIDIA GPUs through CUDA (`sm_80`, `sm_89`, `sm_120`). Developed and measured on an NVIDIA GeForce RTX 5060 Ti 16 GB
(`sm_120`, CUDA 13.2, PCIe 4.0 x8, Linux). Tier 3 (experimental). `info().name` reports `cuda-sm<major><minor>`, e.g.
`cuda-sm120` or `cuda-sm89`.

## Build

```sh
cmake -S engine -B work/build/cuda -G Ninja -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DCMAKE_BUILD_TYPE=Release
ninja -C work/build/cuda tona-check tona-server tona-bolt-bench
```

- Off by default (`-DTONA_BACKEND_CUDA=OFF`); the reference AMD/HIP build and CI CPU builds are untouched.
- `TONA_CUDA_ARCHS` defaults to `"80;89;120"` for a single multi-arch fatbinary; pass `-DTONA_CUDA_ARCHS=120` for
  faster local iteration on Blackwell.
- Statically linked into `tona-server`, `tona-check`, and `tona-bolt-bench` as `tona_backend_cuda`, registered in
  `engine/backend/builtin.h` under `"cuda"`.
- Host planning tests without GPU or CUDA toolkit: `ctest -L unit` (includes `cuda_plan`).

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
- Offload path (`slots_per_layer < n_expert`, planned by `plan.h` honoring `TONA_VRAM_GB`, `TONA_RAM_GB`,
  `TONA_VRAM_RESERVE_MB`, and optional `TONA_EXPERT_SLOTS`) holds dense weights, KV cache, and an LRU expert slot
  arena in VRAM, pins all experts in host RAM when budget allows (`backend/budget.h`), computes cache misses on the CPU
  with `tona::cpu::experts_ffn_fix` (bit-exact AVX2 / AVX-512) overlapped with GPU hits and shared experts, combines
  both sides in fixed-point `int64_t` (`det::to_fix` / `det::from_fix`) for placement-invariant bit-identity, and
  promotes up to `TONA_CUDA_FILL_K` (default `2`) missed experts per layer asynchronously on a non-blocking copy
  stream.
- Small 1D norm, bias, decay, and depthwise conv1d tensors are dequantized to f32 once at load time.
- Per-slot sequence state (`TONA_SEQS` slots, 1 to `SMAX`, default 1): DeltaNet state and conv1d window stored three
  times (`live`, `backup` for `commit(m < nb)`, `saved` for `save_state`/`load_state`); F16 KV cache stored once per
  gated-attention layer for `max_ctx` positions.
- Embedded MTP speculative drafter (`mtp.h`, `mtp.cu`, `kernels/mtp_ops.h`): enabled automatically when the model carries
  an embedded MTP layer (`TONA_CUDA_MTP=0` to disable). Uploads the MTP layer and a truncated LM head copied in VRAM from
  `output.weight` (`backend::MtpVocabMap`, `MtpList::Wide` 41,500 static rows + `TONA_MTP_DYN=8192` dynamic ring rows, or
  `TONA_MTP_VOCAB=full`), runs chained single-token draft steps via per-slot CUDA Graphs, and exposes calibrated
  `pass_costs()` (`cuda_pass_costs_qwen35`) so the shared `Generator` picks the optimal draft depth.
- Chunked Tensor-Core prefill (`prefill.h`, `prefill.cu`, `prefill_moe.cu`, `cublaslt.h`, `kernels/prefill_ops.h`):
  dynamically loads `libcublasLt.so` at runtime (`dlopen`, no `cublasLt.h` build dependency) and prefills prompts of at
  least `TONA_CUDA_PREFILL_MIN` tokens (default `64`) in chunks of `choose_prefill_chunk()` (default `2048` when usable
  VRAM >= 12 GiB, `512` otherwise; override with `TONA_CUDA_PREFILL_CHUNK`). Dense projections and MoE expert GEMMs run
  in FP16 input with FP32 accumulation (`CUBLAS_COMPUTE_32F`, `TONA_CUDA_PREFILL_FP16_ACC=1` opt-in diagnostic only);
  missing offloaded experts stream from pinned host RAM in double-buffered batches of 8 over `copy_stream_` overlapped
  with GPU dequant + GEMM, and MoE outputs accumulate in `int64_t` fixed-point for placement-invariant bit-identity.
  MTP prompt KV rows are prefilled in batched Tensor-Core GEMMs (`run_mtp_kv_batch`) rather than 8-token decode loops.

## Checks that must pass before a change here

1. `tona-check MODEL.gguf "PROMPT" -n 16 --backend cuda` against `cpu/ref_qwen35moe.cpp`: top-1 equal in every step.
2. Bit-identity across pass widths, slots, rollback, save points, stash, and plain vs speculative MTP:
   `TONA_DETERMINISTIC=1 tona-check MODEL.gguf "PROMPT" -n 24 --backend cuda --widths 42 --ref 8` (and with
   `TONA_SEQS=2`): zero rows differing from width-1; `tona-server` with `TONA_SPEC_OFF=1` vs default (`TONA_SPEC_OFF=0`)
   under `TONA_DETERMINISTIC=1`: identical output SHA-256 on code and prose.
3. Quality check: teacher-forced Δ-NLL upper 95% confidence bound `< 0.01 nats` against the CPU reference and between
   widths (`B = 1` vs `B = 4`), plus `tona-check --prefill 42 --ref 12` (`TONA_CUDA_PREFILL_MIN=1`) with prefill
   `mean |d nll| < 0.01 nats` against the FP32 oracle and 16/16 post-prefill decode top-1 matches.
4. Speed with spread (5-7 runs, quiet machine before and after, `tools/hw_report.py`): decode tok/s (plain and
   speculative MTP), prefill tok/s (2K/8K/16K), and % of measured VRAM bandwidth (`427.2 GB/s` on RTX 5060 Ti).
5. Host unit tests and gates: `ctest -L unit` (`cuda_plan`) and all pre-commit gates green.

## Do not

- change `engine/gpu/` or shared code without a before/after measurement on the reference platform;
- copy third-party code without license check and origin note;
- write hostnames, IP addresses, ports, home paths, or running program names into repository files.
