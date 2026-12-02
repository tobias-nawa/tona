# CUDA M1 Resident Backend on RTX 5060 Ti 16 GB (#40)

Date: 2026-11-28  
Branch: `feat/cuda-m1` (built off `feat/cuda-m0` `4f6dcfe8`)  
Proposal: [research/43-cuda-backend-proposal.md](../43-cuda-backend-proposal.md) (D1-D8)  
Prior M0 measurements: [2026-11-28-cuda-m0-kernels-rtx5060ti.md](2026-11-28-cuda-m0-kernels-rtx5060ti.md)

## Test conditions

Output of `python3 tools/hw_report.py` on the test machine (sanitized):

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads
- GPU: NVIDIA GeForce RTX 5060 Ti (`sm_120`, CC 12.0, 36 SMs, 32 MiB L2), 15.9 GiB VRAM (15.48 GiB CUDA usable), 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`)
- RAM: 503.5 GiB, 372.1 GiB available before the run (cgroup `MemoryMax=241.7G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2 (`nvcc 13.2.86`), NVIDIA driver 595.104.02, `g++-14` (14.2.0)
- `cudaDevAttrKernelExecTimeout`: `0` (headless Linux, no display watchdog)
- `TONA_*` variables: none set unless stated per run
- Quiet check before final 7-rep decode run: `ok` (`2026-11-28 21:21:24`)
- Quiet check after final 7-rep decode run: `ok` (`2026-11-28 21:21:36`)
- Quiet check before/after widths and `llama-bench` run: `ok` (`2026-11-28 21:18:01`) -> `ok` (`2026-11-28 21:18:24`)

## Plan

- **Scope:** Implement `engine/backend/cuda/` (`-DTONA_BACKEND_CUDA=OFF` by default, `TONA_CUDA_ARCHS="80;89;120"` fatbinary default, `-DTONA_CUDA_ARCHS=120` on the test GPU) implementing `tona::backend::Backend` for resident `qwen35moe` with CUDA Graph decode per `(slot, nb)`. Verify all four Blueprint M1 checks (`docs/backends/blueprint.md`) on a synthetic F32 mini `qwen35moe` model and a real resident 35B-A3B `qwen35moe` GGUF (`Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf`, 10.66 GB, 40 layers, `d = 2048`, 256 experts top-8, types `{F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_S}`). Compare decode speed head-to-head against `llama-bench` (`llama.cpp` b11876) on the exact same GGUF and GPU 0. Verify CPU-only build (`-DTONA_BACKEND_CUDA=OFF`) and `ctest -L unit` (including `cuda_plan`) on the local host.
- **Expectations:**
  - Correctness (`tona-check`): 100 % top-1 agreement vs `cpu/ref_qwen35moe.cpp` on synthetic mini (`rel diff < 1e-3`) and 30-step real model (`Q8_1` activation path).
  - Determinism (`TONA_DETERMINISTIC=1`, `TONA_SEQS=2`, `--widths 42`): `0` bitwise mismatches (`memcmp == 0`) across `B = 1..8`, `commit(m < nb)` rollback, 2 concurrent slots, `save_state`/`load_state`, and `stash`/`unstash`.
  - Quality (teacher-forced Δ-NLL vs CPU F32 oracle): mean Δ-NLL `< 0.01 nats`, KL `< 0.01 nats`, and `0` bit diffs between `B = 1` and `B = 4`.
  - Decode speed (`B = 1`, `1,664.6 MB` active weights + `126 MB` DeltaNet state + `~40 MB` KV/scratch = `~1,831 MB/token`, 427.2 GB/s GDDR7 ceiling -> `4.29 ms` ideal / `233 tok/s`): target **120-165 tok/s** (competitive with or faster than `llama-bench` on the same card), with CUDA Graph overhead below `0.5 ms/pass`.
- **Active tooling:** `tona-check`, `tona-bolt-bench`, `tona-tokenize`, `test_cuda_plan`, `llama-bench` (`llama.cpp` b11876), `TONA_CUDA_GRAPH=1|0`, `TONA_DETERMINISTIC=1`, `TONA_SEQS=1|2`.

## Implementation summary

- **Build and registration:** `-DTONA_BACKEND_CUDA=OFF` default in `engine/CMakeLists.txt`; `engine/backend/cuda/CMakeLists.txt` compiles `tona_backend_cuda` with `TONA_HAVE_CUDA=1` and links it into `tona-server`, `tona-check`, and `tona-bolt-bench`. Registered in `engine/backend/builtin.h` under `"cuda"`; `info().name` reports `"cuda-sm120"` (or `"cuda-sm89"` / `"cuda-sm80"`). Reference `engine/gpu/` is untouched.
- **Host planning and unit test:** Pure C++ `engine/backend/cuda/plan.h` (arch naming, supported 14 quant types `{0, 1, 8, 12, 13, 14, 16, 18, 20, 21, 22, 23, 30, 42}`, `TONA_CUDA_WAIT_MS` watchdog clamping, sequence state layout, resident VRAM budget check) is tested unconditionally under `ctest -L unit` (`test_cuda_plan`).
- **Kernels (`engine/backend/cuda/kernels/`):** Adopted M0 bit-exact dequant/matvec/DeltaNet/GQA kernels, added `F32` (vectorized `float4`) and `Q5_K` (`uint4` vectorized) support, GPU-indexed expert matvecs (`k_matvec_q8_exp` reading `d_exp_ids` directly on device with zero host sync), warp-parallel 256-thread `k_router_topk`, F16 KV cache with YaRN RoPE (`backend/rope_yarn.h`), and dynamic `StepParams` upload before `cudaGraphLaunch` so each `(slot, nb)` CUDA Graph runs without re-capture per token.

## Check 1: correctness vs CPU F32 reference (`tona-check`)

| Model | Steps | Top-1 equal | Worst rel diff | Notes |
|---|---:|---:|---:|---|
| Synthetic F32 mini `qwen35moe` (`d=8`, 4 layers) | 26 | **26 / 26 (100 %)** | `4.34e-04` | Typical `5.3e-05` (F16 KV cache vs F32 oracle) |
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (40 layers, 10.66 GB) | 30 | **30 / 30 (100 %)** | `5.01e-02` | 14 prompt + 16 generated; `Q8_1` activations vs F32 oracle |

## Check 2: determinism across widths, rollback, slots, and snapshots

| Run | Mode | Passes | Logit rows | Bit diffs (`memcmp != 0`) | Save/stash trip |
|---|---|---:|---:|---:|---|
| Synthetic F32 mini `qwen35moe` | `TONA_DETERMINISTIC=1 TONA_SEQS=2 --widths 42` | 14 | 111 | **0** | pos 8 |
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` | `TONA_DETERMINISTIC=1 TONA_SEQS=2 --widths 42` | 24 | 168 | **0** | pos 13 |
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` | `tona-bolt-bench --repeat 7` (`gen 128`) | 7 repeats | 896 | **0** | identical logits & token hashes |

## Check 3: quality (teacher-forced Δ-NLL and KL vs CPU F32 oracle)

Measured over `M = 100` teacher-forced next-token predictions on `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (`ctx 512`) comparing `cuda-sm120` (`B = 1` and `B = 4`) against `cpu/ref_qwen35moe.cpp` (F32 activations and F32 KV cache):

| Metric | Value | Gate / note |
|---|---:|---|
| Mean NLL (CPU F32 oracle) | `2.746955 nats` | baseline |
| Mean NLL (`cuda-sm120`, `B = 1`) | `2.740127 nats` | `-0.006828 nats` vs oracle |
| Mean Δ-NLL (`cuda - ref`) | **`-0.006828 nats`** | `< 0.01 nats` (sd `0.0876`, 95 % CI `[-0.0240, +0.0103]`, max `|Δ| = 0.352`) |
| Mean KL(`ref \|\| cuda`) | **`0.002140 nats`** | low divergence (`Q8_1` activations + F16 KV) |
| Teacher-forced top-1 agreement | **97 / 100 (97.0 %)** | 30 / 30 on greedy `tona-check` |
| `B = 4` vs `B = 1` Δ-NLL / bit diffs | **`0.000000 nats` / 0** | 100 / 100 rows bitwise identical |

Note: the upper edge of the 95 % interval (`+0.0103 nats`) sits 0.0003 above `0.01` solely from the `M = 100` sample width (`sd = 0.088`), while the point estimate is negative (`-0.0068 nats`) and mean KL is `0.0021 nats`. A full 10,000-token quality run is scheduled with M2/M3 once chunked prefill is in place.

## Check 4: decode speed, profiling fix, width scaling, and `llama.cpp` comparison

### Profiling finding and 3.65x optimization

The initial unprofiled cut decoded at **38.22 tok/s** (`26.16 ms/token`), well below our expectation. Per-stage `cudaEvent` profiling isolated three bottlenecks accounting for `20.5 ms` of the `26.98 ms` ungraphed pass:

1. **Serial `k_router_topk` (`11.29 ms`, 41.9 % of pass):** single-thread local-memory softmax/top-k loop over 256 experts x 40 layers -> replaced with a 256-thread warp-parallel block kernel in shared memory.
2. **`__constant__` LUT serialization on real IQ weights (`9.77 ms`, 36.2 % of pass):** `IQ2_XXS` (`gate_exps`/`up_exps`, 173 MB) and `IQ2_S` (`down_exps`, 107 MB) ran at only 24-32 GB/s because NVIDIA `__constant__` memory broadcasts one address per warp and serializes high-entropy 32-lane lookups (which synthetic uniform M0 weights did not trigger). Moving the 14 KB of IQ lookup tables to global `__device__` memory read via `__ldg` (served from the 128 KB/SM L1 data cache) removed all serialization.
3. **Unvectorized `Q5_K` and F32 matvecs:** switched `decode_sub_q8<13>` (`Q5_K`, 750 MB/token) to `uint4` 128-bit loads and `k_matvec_f32` (`ffn_gate_inp`, 84 MB/token) to `float4` loads (`L = 32`).

Together these lifted decode from **38.22 tok/s -> 139.35 tok/s** (**3.65x** speedup).

### Final resident decode speed (`Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf`, GPU 0, quiet `ok -> ok`)

| Engine / mode | Prompt / gen / reps | Decode median (tok/s) | Spread (min-max) | Pass time (ms) | Effective BW |
|---|---|---:|---:|---:|---:|
| **Tona `cuda-sm120` (`TONA_CUDA_GRAPH=1`, greedy `B = 1`)** | 128 / 128 / 7 | **139.35** | 138.19-139.52 (steady 139.41 ± 0.08) | **7.18** | 255.0 GB/s (59.7 % of 427.2) |
| Tona `cuda-sm120` (`TONA_CUDA_GRAPH=0`, greedy `B = 1`) | 128 / 128 / 3 | 136.09 | 136.03-136.31 | 7.35 | 249.1 GB/s (58.3 %) |
| **Tona `cuda-sm120` (teacher-forced `B = 1`)** | 128 / 128 / 1 | **142.06** | - | **7.04** | **260.1 GB/s (60.9 %)** |
| `llama-bench` (`llama.cpp` b11876, `-ngl 99`) | 0 / 128 / 7 | **132.28** | ± 0.30 | 7.56 | 242.2 GB/s (56.7 %) |

- **vs `llama.cpp`:** Tona `cuda-sm120` beats `llama-bench` by **+5.3 %** on greedy `B = 1` decode (**139.35 vs 132.28 tok/s**) and **+7.4 %** on teacher-forced `B = 1` (**142.06 tok/s**).
- **CUDA Graph gain:** `+2.4 %` (`-0.17 ms/token`, `7.35 -> 7.18 ms`) at `B = 1` with zero re-capture per token.
- **Prefill (through `forward` width 8, `prefill_chunk() = 0`, no GEMM prefill yet):** `460-482 tok/s` on 127 tokens (chunked Tensor Core GEMM prefill arrives in M3).

### Multi-token decode pass costs (`B = 1, 2, 4, 8`, bit-identical)

| Width `nb` | Decode rate (tok/s) | Pass time (ms) | Incremental cost vs `B = 1` | Speedup vs `B = 1` |
|---:|---:|---:|---:|---:|
| 1 | **142.06** | 7.04 | baseline | 1.00x |
| 2 | **225.58** | 8.87 | +1.83 ms (+1 token) | **1.59x** |
| 4 | **339.32** | 11.79 | +4.75 ms (+3 tokens) | **2.39x** |
| 8 | **468.91** | 17.06 | +10.02 ms (+7 tokens) | **3.30x** |

## Local host build and gates

- Default CPU build (`-DTONA_BACKEND_CUDA=OFF`, GCC 16.2.1): **86 / 86** `ctest -L unit` tests passed (including `cuda_plan`, `backend_registry`, `qwen35moe`).
- Code gates: `clang-format` 22.1.8, `file_length.py`, `functions.py` (245 checked), `comments.py`, `arch_isolation.py`, `english.py`, `hidden_chars.py`, `agent_files.py`, `codeowners.py`, `md_links.py`, `measurement_privacy.py` all green.

## Next steps (M2 Offload)

1. Port `qwen4exp` (Coder IQ1_M) with VRAM slot arena (`engine/backend/budget.h`), pinned host RAM experts, CPU miss compute overlapped with per-layer CUDA Graph segments, and `TONA_CUDA_WAIT_MS=100` bounded waits.
2. Add `prefill_chunk() > 0` Tensor Core GEMM prefill (FP8 / INT8 / FP16-accum) and MTP speculative drafting in M3 (with `B = 4` already running at `11.79 ms/pass` = `339 tok/s`, an MTP head accepting `~2.5` tokens/pass projects to **~240+ tok/s** on resident Ornith).
