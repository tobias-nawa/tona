# AGENTS.md: CUDA backend

Read the root [AGENTS.md](../../../AGENTS.md) and [docs/backends/blueprint.md](../../../docs/backends/blueprint.md) first.
Architecture notes, offload switches, and hardware findings: [docs/backends/cuda.md](../../../docs/backends/cuda.md) and
`research/43-cuda-backend-proposal.md`.

## Platform

NVIDIA GPUs through CUDA (`sm_80;sm_86;sm_89;sm_120`: Ampere, Ada, Blackwell; Linux and Windows; requires
`CUDAToolkit 12.6+`, `#360`). `info().name` reports `cuda-sm<major><minor>` (e.g. `cuda-sm120`, `cuda-sm89`).

## Build

```sh
cmake -S engine -B work/build/cuda -G Ninja -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DCMAKE_BUILD_TYPE=Release
ninja -C work/build/cuda tona-check tona-server tona-cuda-bench
```

- Off by default (`-DTONA_BACKEND_CUDA=OFF`); `TONA_CUDA_ARCHS` defaults to `"80;86;89;120"`.
- Registered statically as `tona_backend_cuda` via `register.cpp` into `engine/core/registry.h` under `"cuda"`.
  `tona-cuda-bench` builds from shared `engine/apps/tona_backend_bench.cpp`.
- Host unit tests without GPU or CUDA toolkit: `ctest -L unit` (includes `cuda_plan`, `test_inkling_cuda_plan`).

## Safety

- Query `cudaDevAttrKernelExecTimeout` at startup (`0` headless Linux, `1` display GPUs and Windows WDDM).
- Cap any device polling wait at `TONA_CUDA_WAIT_MS` (default `100` ms, clamped to `[10, 500]` ms when a display
  watchdog is active, 20x below the 2 s Windows TDR limit).
- Never call a blocking CUDA runtime call (`cudaDeviceSynchronize`, `cudaMalloc`, pageable `cudaMemcpy`) while a
  host-polling kernel is live on any stream.
- Keep decode inside per-`(slot, nb)` CUDA Graphs of short kernels so passes stay preemptible between nodes.
- On an aborted or timed-out pass, `recover()` resets sequence state; two timeout aborts within 60 s exit with
  `EXIT_GPU_STALLED`.

## Layout and invariants

- Shared backend code: `backend.cu`, `offload.{h,cu}`, `prefill*.{h,cu}`, `mtp.{h,cu}`, `seq.{h,cu}`, `weights.{h,cu}`,
  `gemm/` (native tensor-core GEMM kernels; no `cuBLASLt` dependency), `kernels/`, `tools/`, `tests/`.
- Per-model directories under `models/`: `qwen35moe/`, `qwen4exp/`, `nemotron_h/`, `inkling2/`, `ministral3/`,
  `kolibri1/`, `granite_docling/`, `qwen3_embed/`.
- **Bit-exact offload & arenas:** Offload combines GPU hits and CPU misses (`tona::cpu::experts_ffn_fix`) in `int64_t`
  fixed-point (`det::to_fix` / `det::from_fix`) for placement-invariant bit-identity. Pack layer weights into contiguous
  arenas (`DevBuf::bind`) to avoid 2 MiB `cudaMalloc` slab waste.
- **No mutable `__device__` header LUTs:** Keep all quant LUTs as `__device__ constexpr DevTbl<T, N>` in
  `kernels/dequant_*.h` (`CUDA_SEPARABLE_COMPILATION OFF` causes `__cudaRegisterVar` symbol collisions).
- **Dynamic KV, VRAM pressure, and decode splits:** Use Stepped Dynamic `KvPool` (`engine/core/memory/kv_pool.h`) and
  idle VRAM polling via `vram_tick.h` wrapping `backend::VramPressureMonitor` (`engine/core/memory/vram_monitor.h`).
  Pick one decode GQA split count per kernel family at startup (`split_pick.h`, `attn_calib.cu`; frozen under
  `TONA_DETERMINISTIC=1`) so all pass widths stay bit-identical.
- **Images in chat:** Ornith, Coder, and Bolt take image rows in prefill and decode with the drafter on. The image
  encoder and the page reader borrow memory through `Backend::lend_scratch`; no pass runs while a loan is open.

## Checks

1. Top-1 parity against FP32 CPU oracle: `tona-check MODEL.gguf "PROMPT" -n 16 --backend cuda`.
2. Bit-identity across pass widths, slots, rollback, stash, and plain vs. speculative MTP:
   `TONA_DETERMINISTIC=1 tona-check MODEL.gguf "PROMPT" -n 24 --backend cuda --widths 42 --ref 8` (and `TONA_SEQS=2`),
   plus `tona-server` `TONA_SPEC_OFF=1` vs. `0` identical SHA-256.
3. Quality: teacher-forced Δ-NLL upper 95% confidence bound `< 0.01 nats` vs. CPU oracle and across widths (`B=1` vs.
   `B=4`), plus `tona-check --prefill 42 --ref 12` (`TONA_CUDA_PREFILL_MIN=1`) with `mean |d nll| < 0.01 nats` and 16/16
   post-prefill top-1 matches. Inkling and Ministral scatter more between prefill and decode on every backend: there the
   95% confidence bounds of the signed mean stay within `0.01 nats`, and `mean |d nll|` and top-1 agreement are no worse
   than in the same comparison on another backend. Report all three.
4. Speed with spread (5 to 7 runs, quiet machine before/after, `tools/hw_report.py`): decode (plain + speculative),
   prefill (2K/8K/16K), and % of measured VRAM bandwidth.
5. Host unit tests (`ctest -L unit`) and all pre-commit gates green.
