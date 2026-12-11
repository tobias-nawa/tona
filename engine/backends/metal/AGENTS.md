# AGENTS.md: Metal backend

Read the root [AGENTS.md](../../../AGENTS.md) and [docs/backends/blueprint.md](../../../docs/backends/blueprint.md) first.
Design decisions, measurements, and opt-in arena/memory switches: [docs/backends/metal.md](../../../docs/backends/metal.md)
and `research/40-mac-backend-proposal.md`.

## Platform and models

Apple Silicon GPUs through Metal (MSL 3.2, macOS 15+, 16 GB+ unified memory, M1 to M5, arm64 host; `info().name` is
`metal-<device>`). All seven launch models live under
`models/{qwen4exp,qwen35moe,nemotron_h,kolibri1,inkling2,ministral3,granite_docling}/`; shared runtime, arena, matmul,
environment switches (`switches.h`), and `.metal` kernels stay at top level and under `kernels/`.

## Build

```sh
cmake -S engine -B work/build/mtl -G Ninja -DTONA_BACKEND_METAL=ON -DCMAKE_BUILD_TYPE=Release
ninja -C work/build/mtl tona-check tona-server
```

- Statically linked into `tona-server` and `tona-check` via `register.mm` (`tona::metal::register_backend()` into
  `engine/core/registry.h`).
- Kernels (`kernels/all.metal`) compile at build time into `tona.metallib` (needs `xcodebuild -downloadComponent MetalToolchain`).
- Development only: `TONA_METAL_SOURCES=engine/backends/metal/kernels` compiles sources at startup. Never run A/B speed
  comparisons with this set: both binaries would read the same sources.
- Host tests without GPU/model: `ctest -L unit` (includes `metal_host`).

## Safety

- **Command buffers <= 0.5 s:** macOS aborts buffers around 5 s (`kIOGPUCommandBufferCallbackErrorTimeout`); buffers
  over ~2 s trigger 0.1 to 0.3 s inter-submission stalls. Keep prefill chunks around 0.1 s/layer.
- **Stop waits (`models/qwen4exp/runner_cold.mm`, `stop_wait.h`):** Never block the CPU thread that signals a shared event. Give up only
  on command-buffer error, completion without stop, or 10 s of waiting-thread CPU time (never a short wall-clock timer
  that breaks under profilers). Test stop flags "at or past", never for equality.
- **Shared machine & script deadlines:** Keep test runs short. Every script waiting on `/health`, a file, or a process
  must enforce a deadline (e.g. 10 min for server start) and check that the child process is still alive.

## Memory invariants

- Matrices stay in the GGUF mapping (no-copy buffers); small 1D tensors dequantize to f32 once; `per_layer_token_embd`
  stays in host page cache via per-pass staging (never a GPU buffer).
- Sequence state uses Stepped Dynamic `KvPool` (`engine/core/memory/kv_pool.h`, `models/qwen4exp/backend.mm`); recurrent state keeps
  three copies (`live`, `backup`, `saved`).
- Models exceeding `MTLDevice.recommendedMaxWorkingSetSize` use the expert arena (`arena.h`, blocks <= 32 MB, misses
  streamed from SSD at layer stops). All opt-in arena/governor/keepalive/KV-FP16 flags are documented in
  [docs/backends/metal.md](../../../docs/backends/metal.md#arena-and-memory-switches).

## Checks

1. Top-1 parity vs. FP32 CPU oracle: `tona-check MODEL.gguf "PROMPT" -n 200 --ctx 1024` (plus `tools/make_mini_model.py`
   for kernel changes).
2. Width bit-identity: `TONA_DETERMINISTIC=1 tona-check ... --widths SEED` (and `TONA_SEQS=2`). Mat-vec shapes must
   depend on the matrix only, never on pass width.
3. Prefill cut invariance: `TONA_PREFILL_CHUNK=64 tona-check ... --prefill SEED` on mini and real shapes. Reduce GEMM
   output rows over K alone, never across tile tokens (`docs/use/prompt-cache.md`).
4. MTP head (`--mtp MTP.gguf`): `tona-check ... --mtp MTP.gguf --golden FILE` against a HIP golden; keep reused layer
   encoders free of `m_.layers()`.
5. Single struct definition: `kernels/params.h` is shared by host and MSL; edit it, never a copy. For FP16 KV changes,
   run `tests/test_metal_fp16_audit.mm`.
