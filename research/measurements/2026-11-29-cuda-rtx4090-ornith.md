# 2026-11-29: CUDA Ornith 35B (`sm_89`) on RTX 4090 24 GB — Correctness, Baseline vs `llama.cpp`, and Cross-Platform 128-SM Optimization (#40)

Verification, head-to-head benchmark against `llama.cpp` `b11876`, and cross-platform 128-SM optimization record for
the NVIDIA CUDA backend (`engine/backend/cuda/`, `cuda-sm89`) on official `Ornith-1.5-35B-Q4_K_M.gguf` (`21.71 GB` =
`20.22 GiB`, 40 trunk layers + 1 embedded MTP layer, 100 % resident in 24 GB VRAM) on an NVIDIA GeForce RTX 4090 24 GB
(`sm_89`, AD102, 128 SMs, 72 MiB L2, `957.4 GB/s` measured GDDR6X read from
[Phase 0](2026-11-29-cuda-phase0-rtx4090.md)).

## Plan (written before the run)

**Scope.**

1. **Gate 1 — Rule 3 Quality & Width Bit-Identity (`tona-check --prefill 42 --widths 42 --ref 12`,
   `TONA_CUDA_PREFILL_MIN=1`, `TONA_DETERMINISTIC=1`):**
   - Verify decode top-1 vs CPU FP32 oracle (`cpu/ref_qwen35moe.cpp`), 0 width mismatches across `B = 1..8`,
     Tensor-Core FlashAttention-2 prefill `mean |d nll| < 0.01 nats`, and 16/16 post-prefill decode top-1 matches.
2. **Gate 2 — Resident Fit, Width Scaling (`B = 1, 2, 4, 8`), and Head-to-Head Prefill (2K / 8K / 16K / 32K) + Plain
   Decode (`tona-bolt-bench` vs `llama-bench` `b11876` `-ngl 99 -fa 1`):**
   - Verify VRAM residency (target: 256/256 experts resident in 24 GB VRAM at `ctx = 18000` and `ctx = 36000`).
   - Measure `B = 1, 2, 4, 8` decode scaling (`ctx = 4096`, `prompt 128`, `gen 128`).
   - Measure prefill at 2K (`2046` tok, 1+5 reps), 8K (`8190` tok, 1+5 reps), 16K (`16382` tok, 1+5 reps + 128-tok plain
     decode), and 32K (`32766` tok, 1+3 reps + 64-tok plain decode).
   - Run `llama-bench` (`llama.cpp` `b11876`, `-ngl 99 -fa 1 -t 8 -r 5`) at matching `pp2048/8192/16384/32768` and
     `tg128` at depths `0 / 2048 / 8192 / 16384 / 32768`.
3. **Gate 3 — Formal Speculative MTP vs Plain Decode (`tona-server --ctx 18000` and `--ctx 36000`,
   `TONA_DETERMINISTIC=1`):**
   - Code and prose prompts (`max_tokens = 200`, `temperature = 0`, 1 cold + 5 warm reps), verifying `Plain == MTP`
     bit-exact SHA-256.
   - 16K (`13,577` pt) and 32K (`27,220` pt) long-context speculative MTP decode (`128` generated tokens).
4. **Gate 4 — 128-SM Profiling & Cross-Platform Tuning:**
   - Profile per-kernel decode and prefill time with `nsys`, identify the real bottlenecks on 128 SMs, implement
     cross-platform optimizations that also benefit `sm_120` (RTX 5060 Ti) and `sm_121` (DGX Spark), and re-verify
     Gates 1-3 on the final tree.

**Expectations (derived from [Phase 0](2026-11-29-cuda-phase0-rtx4090.md) and
[M4a RTX 5060 Ti](2026-11-28-cuda-m4a-opt-rtx5060ti.md)).**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Expert residency (`ctx = 18000` / `36000`) | 256/256 (100 % resident) | >= 248/256 | 20.22 GiB weights + ~1.4-1.8 GiB KV/MTP/scratch <= 23.1 GiB usable |
| Rule 3 prefill `mean \|d nll\|` | ~2.6e-3 nats | < 0.01 nats | Same `m16n8k16` + `CUBLAS_COMPUTE_32F` path as M4a |
| Plain decode `B = 1` (short ctx) | 220-280 tok/s | 180-320 tok/s | 957 GB/s GDDR6X (2.24x 5060 Ti) + 100 % resident (~2.4 GB/pass, limited by 128-SM occupancy on small grids) |
| Speculative MTP code decode | 350-500 tok/s | 280-600 tok/s | ~2.5-2.6 tok/pass MTP over resident CUDA Graph decode |
| Prefill 2K / 8K / 16K / 32K | 6,000-10,000 tok/s | 4,000-12,000 tok/s | 170 TFLOPS `cuBLASLt` (3.22x 5060 Ti) + 0 PCIe streaming |

**Active tooling.** `nvcc 13.4` (`-arch=sm_89`, `-O3`), `g++ 13.3.0` (`-march=sapphirerapids`), `libcublasLt.so.13`,
`CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=8`, `TONA_BACKEND=cuda`, `TONA_CUDA_FLASH_TC=1` (default),
`TONA_VRAM_RESERVE_MB=512` (headless default). `nsys` used only during separate profiling passes (never during timed
benchmark runs).

## Test conditions

Output of `python3 tools/hw_report.py` on the measurement host (containerized Linux environment with direct GPU
passthrough, pinned to GPU 0):

- CPU: Intel(R) Xeon(R) w9-3475X, 36 cores / 72 threads (Sapphire Rapids, AVX-512 F/BW/DQ/VL/VNNI/VBMI + AVX-VNNI + AMX; cgroup quota `9.87` cores)
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM (`24,564 MiB` total, `23.60 GiB` CUDA usable), 0.0 GiB held by others before the run
- RAM: 219.7 GiB host, 194.9 GiB available before the run (cgroup `MemoryMax=79.7G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-149-generic (x86_64)
- Driver and toolkit: CUDA 13.4 (`V13.4.92`), NVIDIA driver `615.71.10`, `libcublasLt.so.13`
- TONA_* variables: none set (benchmark-specific overrides noted per section)
- cgroup limits of this shell: `MemoryMax=79.7G`, `MemorySwapMax=0.0G`, `cpu.max=987428 100000`
- Load average (1, 5, 15 min): 3.70, 3.80, 4.94 (host-wide; 0.0 % busy in shell)
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.23 GiB
- sandbox: yes (`/.dockerenv` exists; bare-metal GPU passthrough, measured directly on GPU 0)
- Base commit: `3fb04fc` (`origin/feat/cuda-spark`); optimized tree built on top in `feat/cuda-4090`
- Baseline `llama.cpp`: build `b11876` (`459a1ba549fe009a12b4806d20383b719da5dac7`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`)
- Model: `Ornith-1.5-35B-Q4_K_M.gguf` (`21.71 GB`, SHA-256 `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f`)
- Quiet checks across all runs:
  - Baseline Gates 1-2 (`2026-11-29 08:49:17` -> `08:53:06`): `ok -> ok`
  - Baseline Gate 3 (`2026-11-29 08:54:35` -> `08:55:39`): `ok -> ok`
  - Optimized Gates 1-3 (`2026-11-29 09:18:41` -> `09:20:47`): `ok -> ok`
  - Final `kLtWsSlices = 4` confirmation (`2026-11-29 09:22:01` -> `09:23:06`): `ok -> ok`

## Baseline findings (against Plan)

The unoptimized baseline (`3fb04fc`) hit 100 % VRAM residency (`256/256` slots/layer, `0.0 GB` pinned RAM, `22.69 GB`
VRAM at `ctx = 18000` and `23.09 GB` at `ctx = 36000`, `3.1-3.2 s` load) and passed Rule 3 (`5.674e-04 nats`), but three
metrics landed far below the plan expectations — all three turned out to be major software bottlenecks exposed by `nsys`:

1. **Prefill (`2,833 tok/s` vs `6,000-10,000` expected, `3.09x` behind `llama.cpp` `8,760`):** `nsys` on a 2K chunk
   showed `k_dequant_q8_to_f16` consumed **48.9 %** of total GPU kernel time (`656.7 ms` across 2 rounds: `Q4_K`
   `10.76 us/call`, `Q6_K` `11.41 us/call`) because each thread unpacked 32 weights with a 64-byte stride — yielding only
   ~196 GB/s (20 % of GDDR6X peak). Sequential `k_dn_conv_silu` took `807 us/call` (3.6 %), `k_deltanet_prefill_128`
   launched only 32 blocks on 128 SMs (`2.14 ms/call`, 9.5 %), `cuBLASLt` recreated descriptors/heuristics on every
   expert GEMM, and all 256 small expert GEMMs ran serially on a single stream.
2. **Speculative MTP (`245.8 tok/s` code, `194.1 tok/s` prose — prose was slower than plain `196.0`!):**
   `Runner::commit(m)` (`runner_state.cu`) re-ran the entire 40-layer model (`run_slot(..., m)`) on every speculative
   rejection (`m < pending_nb`), whereas `Q4Runner` already replayed only the 30 DeltaNet recurrences from saved QKV/beta
   buffers. In addition, `MtpEngine::run_pass` was not captured in CUDA Graphs and `cuda_pass_costs_qwen35` still used
   5060 Ti offload timings on a 100 %-resident 957 GB/s GPU.
3. **Plain decode (`198.94 tok/s` vs `231.50` on `llama.cpp`):** `nsys` (`TONA_CUDA_GRAPH=0`) showed `k_router_topk`
   (`9.05 us/call`, 6.7 %) and `k_moe_combine` (`9.22 us/call`, 6.8 %) dominated overhead because GeForce Ada throttles
   FP64 to 1/64 rate and both ran single-block reductions with 16 `__syncthreads()`, while `k_rmsnorm` (`4.11 us`) +
   `k_quantize_x_q8` (`1.12 us`) ran un-fused 81 times per token.

## Cross-platform optimizations implemented

Every change lives in `engine/backend/cuda/` (plus removing a redundant `-mtune=znver5` for non-Zen5 `-DTONA_MARCH`
builds in `engine/CMakeLists.txt`). `engine/gpu/` is untouched. All optimizations apply across `sm_89` (RTX 4090),
`sm_120` (RTX 5060 Ti), and `sm_121` (DGX Spark):

1. **Fast DeltaNet-only rollback on `Runner::commit(m < nb)`** (`kernels/deltanet.h`, `runner.h`, `runner.cu`,
   `runner_state.cu`): Saves per-layer `pend_dn_qkv_` / `pend_dn_ba_` during speculative verify (`nb > 1`) and replays
   only the 30 DeltaNet layers inside cached CUDA Graphs (`graphs_replay_`), eliminating the full 40-layer re-run on
   every rejected draft (~20x faster rollback).
2. **CUDA Graphs for `MtpEngine::run_pass` + bandwidth-scaled `cuda_pass_costs_qwen35`** (`device.h`, `mtp.h`, `mtp.cu`,
   `plan.h`, `backend.cu`): Captures single-token and batched MTP draft passes per `(seq, nb)` via shared
   `launch_or_capture_graph`, and scales resident pass-cost hints by measured VRAM bandwidth (`957 GB/s` on 4090).
3. **Decode kernel fusion & GeForce FP64 removal** (`kernels/ops.h`, `kernels/moe_ops.h`, `kernels/dequant_q8.h`,
   `kernels/matvec.h`, `kernels/attn.h`):
   - `k_router_topk`: 1-warp (32-thread) register-resident top-k selection on raw logits + parallel FP64 `exp()` over only
     the `k` winners (exact mathematical equivalence since the full-256 denominator cancels on top-k renormalization;
     zero shared memory, zero `__syncthreads()`). **`9.05 us -> 4.65 us` (`1.95x`)**.
   - `k_moe_combine`: FP32 `sh_gate_inp` dot product + multi-block `blockIdx.y` tiling (`dim3(nb, ceil(d/256))`, 8 blocks
     for `d = 2048`). **`9.22 us -> 3.98 us` (`2.32x`)**.
   - `k_rmsnorm_q8`: Single-read register-cached fused RMSNorm + Q8_1 quantization (eliminates 81 launches + 81 global
     read-after-write trips per pass).
   - `dispatch_q8_lanes`: `threads = 128` (bit-exact; doubles threadblocks for 128 SMs).
   - `kAttnSplits = 128` in `kernels/attn.h` (256 blocks = 2 blocks/SM on RTX 4090, 7.1/SM on RTX 5060 Ti).
4. **Prefill dequant, conv, DeltaNet, and 4-stream `cuBLASLt` MoE** (`kernels/prefill_fast.h`, `cublaslt.h`,
   `prefill.h`, `prefill.cu`, `prefill_moe.cu`):
   - Warp-coalesced 1-warp-per-super-block `k_dequant_q4k_to_f16` (16-byte `uint4` stores, **`10.76 -> 2.41 us`,
     `4.46x`**) and `k_dequant_q6k_to_f16` (**`11.41 -> 2.62 us`, `4.36x`**).
   - Parallel `k_dn_conv_silu_batch` + `k_dn_conv_save_state` (**`807 -> 158 us`, `5.10x`**).
   - 256-block `BT = 8` batched-smem `k_deltanet_prefill_128_fast` (**`2.14 -> 1.04 ms`, `2.05x`**).
   - Cached `CublasLt` matrix/matmul descriptors & heuristic algos per `(m, n, k, c_f16, slice)` + 4 concurrent worker
     streams (`kLtWsSlices = 4`, 8 MiB workspace each) with bit-exact fixed-point `atomicAdd` scatter (`k_moe_scatter_add_atomic`).

## Results

### Gate 1 — Rule 3 quality & width/rollback determinism

Command: `TONA_BACKEND=cuda TONA_CUDA_PREFILL_MIN=1 TONA_DETERMINISTIC=1 tona-check <ornith> --prefill 42 --widths 42 --ref 12`.

| Build | Initial decode top-1 vs CPU FP32 | Widths `--widths 42` (`B = 1..8`) | Prefill `mean \|d nll\|` vs CPU FP32 oracle | Post-prefill decode top-1 | Gate (`< 0.01 nats`) |
|---|---|---|---:|---|---|
| Baseline (`3fb04fc`, `FLASH_TC=1`) | 10/12 (`rel 1.05e-1`) | **0/106 diffs** | `5.674e-04 nats` | **16/16** | PASS |
| Baseline control (`FLASH_TC=0`) | 10/12 (`rel 1.05e-1`) | — | `1.038e-02 nats` | 16/16 | (control) |
| Intermediate FP32-`expf` router (reverted) | 11/12 | 0/106 diffs | `1.027e-02 nats` | 16/16 | REJECTED |
| **Final optimized (`feat/cuda-4090`)** | **11/12** (`rel 1.46e-1`) | **0/106 diffs** (`23 passes, 106 rows`) | **`3.658e-04 nats`** | **16/16** | **PASS (27x margin)** |

Note: replacing FP64 `exp()` with FP32 `expf()` in `k_router_topk` regressed Rule 3 `mean |d nll|` from `5.674e-04` to
`1.027e-02 nats` (just over the `0.01` gate) because tight MoE top-k tie-breaks flipped one expert. Selecting top-k on
raw logits first and computing FP64 `exp()` only on the `k` winners in parallel across 8 lanes restored full precision
(`3.658e-04 nats`, even tighter than baseline) while cutting kernel time in half (`9.05 -> 4.65 us`).

### Gate 2A — Width scaling (`B = 1, 2, 4, 8`, short context plain decode)

Command: `tona-bolt-bench <ornith> --ctx 4096 --prompt 128 --gen 128 --repeat 1 --widths 1,2,4,8` (`100 %` resident, `0`
misses, `0` CPU experts).

| Width `B` | Baseline decode (tok/s) | Baseline pass (ms) | Optimized decode (tok/s) | Optimized pass (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| `1` | 198.94 | 5.03 | **212.48** | **4.71** | **+6.8 %** |
| `2` | 327.13 | 6.11 | **346.37** | **5.77** | **+5.9 %** |
| `4` | 527.09 | 7.59 | **550.15** | **7.27** | **+4.4 %** |
| `8` | 752.33 | 10.63 | **773.66** | **10.34** | **+2.8 %** |

### Gate 2B — Prefill (2K / 8K / 16K / 32K) and long-context plain decode vs `llama.cpp` `b11876`

Tona: `tona-bolt-bench` (`chunk = 2048`, 2K/8K/16K 1 cold + 5 warm reps + 128-tok plain decode; 32K 1 cold + 3 warm
reps + 64-tok plain decode). `llama.cpp`: `llama-bench -ngl 99 -fa 1 -t 8 -r 5`.

**Prefill (warm median tok/s, `[min-max]`):**

| Prompt | Baseline Tona (`3fb04fc`) | Final Tona (`kLtWsSlices=4`) | Speedup vs Base | `llama.cpp` `b11876` (`-ngl 99 -fa 1`) | Tona / `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **2K** (`2046` / `pp2048`) | 2,833 `[2,832-2,834]` (cold 2,425) | **6,867** `[6,725-6,934]` (cold 5,200) | **2.42x** | 8,760.4 ± 57.2 | 78.4 % |
| **8K** (`8190` / `pp8192`) | 2,829 `[2,828-2,829]` (cold 2,731) | **6,806** `[6,737-6,911]` (cold 6,333) | **2.41x** | 8,374.8 ± 26.0 | 81.3 % |
| **16K** (`16382` / `pp16384`) | 2,783 `[2,783-2,796]` (cold 2,751) | **6,603** `[6,578-6,694]` (cold 6,291) | **2.37x** | 8,122.0 ± 21.7 | 81.3 % |
| **32K** (`32766` / `pp32768`) | 2,709 `[2,709-2,709]` (cold 2,690) | **6,103** `[6,067-6,227]` (cold 6,144) | **2.25x** | 7,599.2 ± 35.4 | 80.3 % |

**A/B ablation — MoE `cuBLASLt` concurrent streams (`kLtWsSlices = 4` vs `8`):**

| Prompt | `kLtWsSlices = 4` (8 MiB/slice, `max_slice_nt = 512`) | `kLtWsSlices = 8` (4 MiB/slice, `max_slice_nt = 256`) | Delta (`8` vs `4`) |
|---|---:|---:|---:|
| 2K warm median | **6,867 tok/s** | 6,835 tok/s | -0.5 % |
| 8K warm median | **6,806 tok/s** | 6,758 tok/s | -0.7 % |
| 16K warm median | **6,603 tok/s** | 6,436 tok/s | -2.5 % |
| 32K warm median | **6,103 tok/s** | 5,971 tok/s | -2.2 % |

`kLtWsSlices = 4` wins at every prompt length because halving the per-stream `cuBLASLt` workspace from 8 MiB to 4 MiB
cuts `max_slice_nt` from 512 to 256 and restricts split-K algorithm choices. Kept `kLtWsSlices = 4`.

**Long-context plain decode (`width 1`, no drafter, tok/s):**

| Context depth | Baseline Tona (`3fb04fc`) | Final Tona (`feat/cuda-4090`) | Speedup vs Base | `llama.cpp` `b11876` (`tg128`) | Tona Plain / `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| `d0` / `d128` | 198.94 | **212.48** | +6.8 % | 231.50 ± 0.26 | 91.8 % |
| `d2048` | 187.07 | **199.29** (OPT2: 200.81) | +6.5 % | 229.42 ± 0.56 | 86.9 % |
| `d8192` | 180.06 | **194.38** (OPT2: 194.91) | +8.0 % | 220.60 ± 0.68 | 88.1 % |
| `d16384` | 172.41 | **187.96** (OPT2: 188.05) | +9.0 % | 211.86 ± 0.55 | 88.7 % |
| `d32768` | 157.32 | **173.32** (OPT2: 173.70) | **+10.2 %** | 195.59 ± 0.68 | 88.6 % |

### Gate 3 — Formal Speculative MTP vs Plain Decode (`tona-server`, `TONA_DETERMINISTIC=1`)

All runs `100 %` VRAM resident (`256/256` slots/layer, `0.0 GB` pinned RAM, `22.70 GB` VRAM at `ctx = 18000` and
`23.11 GB` at `ctx = 36000`). **100 % bit-exact `Plain == MTP`** on every single prompt and repetition.

| Workload (`ctx`, `pt -> ct`) | Baseline Plain (med) | Baseline MTP (med) | Final Plain (med `[min-max]`) | **Final MTP (med `[min-max]`)** | MTP vs Base | MTP vs Plain | `llama.cpp` `b11876` | **Tona MTP vs `llama.cpp`** | Bit-exact SHA (`Plain == MTP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Code** (`18K`, `48 -> 200`, 5 warm) | 196.0 (wall 195.4) | 245.8 (wall 244.9, `2.60` t/p) | 210.3 `[210.2-210.4]` (wall 209.6) | **306.4** `[306.1-314.1]` (wall **305.2**, `2.63-2.70` t/p) | **+24.7 %** | **+45.7 %** | 231.50 | **+32.4 %** | `6a5141dd7d30fcb0` |
| **Prose** (`18K`, `38 -> 200`, 5 warm) | 196.0 (wall 195.5) | 194.1 (wall 193.6, `1.89` t/p) | 210.5 `[210.2-210.6]` (wall 209.8) | **242.4** `[240.5-243.6]` (wall **241.7**, `1.84-1.88` t/p) | **+24.9 %** | **+15.2 %** | 231.50 | **+4.7 %** | `b3673ec8925c6835` |
| **16K code** (`18K`, `13,577 -> 128`) | 180.5 / 180.8 (pf `5.1 s`) | 218.3 / 211.2 (`2.40/2.35` t/p) | 196.1 / 195.8 (pf `2.2 s`) | **262.9** cold / **253.2** cached (`2.31/2.23` t/p, pf `2.2 s`) | **+20.4 %** | **+34.1 %** | 211.86 (`d16384`) | **+24.1 %** | `0651c482327bf849` |
| **32K code** (`36K`, `27,220 -> 128`) | — | 193.8 / 188.0 (`2.37/2.42` t/p, pf `10.4 s`) | — | **248.5** cold / **253.0** cached (`2.49/2.54` t/p, pf `4.6 s`) | **+34.6 %** | — | 195.59 (`d32768`) | **+29.3 %** | `d009e4fad28affce` |

### Gate 4 — `nsys` per-kernel profile (before vs after)

**Prefill 2K chunk (`cuda_gpu_kern_sum`, 2 chunks):**

| Kernel | Baseline avg (us) | Baseline share | Optimized avg (us) | Optimized share | Speedup |
|---|---:|---:|---:|---:|---:|
| `k_dequant_q4k` (`Q4_K` -> F16) | 10.76 | 40.3 % | **2.41** | 16.1 % | **4.46x** |
| `k_dequant_q6k` (`Q6_K` -> F16) | 11.41 | 8.6 % | **2.62** | 3.5 % | **4.36x** |
| `k_deltanet_prefill_128` | 2,139.8 | 9.5 % | **1,041.7** | 8.3 % | **2.05x** |
| `k_dn_conv_silu` | 806.7 | 3.6 % | **158.1** | 1.3 % | **5.10x** |
| `cuBLASLt` expert + dense GEMMs + splitK | ~4.25 (small) | 27.6 % | ~4.37 (4-stream overlapped) | 50.8 % | overlapped |
| `k_gqa_prefill_tc_256` (`m16n8k16`) | 375.7 | 0.6 % | 378.6 | 1.0 % | 1.00x |

**Decode `B = 1` (`TONA_CUDA_GRAPH=0` to expose per-kernel times, 128 tokens):**

| Kernel | Baseline avg (us) | Baseline total (ms) | Optimized avg (us) | Optimized total (ms) | Speedup |
|---|---:|---:|---:|---:|---:|
| `k_router_topk` | 9.05 | 49.23 | **4.65** | **25.32** | **1.95x** |
| `k_moe_combine` | 9.22 | 50.14 | **3.98** | **21.65** | **2.32x** |
| `k_rmsnorm` + `k_quantize_x_q8` (11,024 fused) | 4.11 + 1.12 | 57.63 | **4.96** (fused) | **54.66** (1 launch) | -11,024 launches |
| `k_matvec_q8` (`Q4_K`, `Q6_K`, experts) | 5.10 / 8.19 / 34.6 | 398.9 | 5.07 / 8.21 / 34.3 | 397.8 | unchanged (BW-bound) |
| `k_deltanet_128<1>` | 7.71 | 29.60 | 7.76 | 29.78 | unchanged |

## Ceiling summary & next steps

- **Plain decode `B = 1`:** Ornith reads ~`2.35 GB` of active weights + states per token. At `957.4 GB/s` measured GDDR6X
  bandwidth, the pure memory-bandwidth ceiling is **`407 tok/s`** (`2.45 ms/tok`). We are at **`212.5 tok/s`**
  (`4.71 ms/tok`, **52.2 %** of the raw BW ceiling; `llama.cpp` is at `231.5 tok/s`, 56.9 %). The gap to `llama.cpp`'s
  plain decode (~0.39 ms/tok) is almost entirely launch/occupancy overhead on small `n = 512 / 2048` matvecs across 128
  SMs (`k_matvec_q8` + `k_matvec_q8_exp` = `398 ms` of `682 ms` total kernel time, `58.4 %`), plus `k_gqa_split_256`
  (`11.1 ms` + `9.0 ms` combine). The next step for plain decode is a fused multi-expert Q4_K/Q6_K matvec kernel
  (computing all `k = 8` active experts in a single grid launch across all 128 SMs instead of 8 sequential launches per
  gate/up/down projection).
- **Speculative MTP decode:** With DeltaNet-only rollback + graphed `MtpEngine::run_pass`, we are at **`306.4 tok/s`**
  code (`+32.4 %` faster than `llama.cpp`), **`242.4 tok/s`** prose (`+4.7 %`), **`262.9 tok/s`** at 16K (`+24.1 %`),
  and **`253.0 tok/s`** at 32K (`+29.3 %`), all 100 % bit-exact. The next step is fusing the multi-expert matvec above
  (which scales `B = 4` verify passes directly toward `~400 tok/s` code).
- **Prefill (2K-32K):** At `170.0 TFLOPS` `cuBLASLt` `f16 -> f32` and `957.4 GB/s` GDDR6X, our dequant + `cuBLASLt`
  architecture is at **`6,867 / 6,806 / 6,603 / 6,103 tok/s`** (**78.4-81.3 %** of `llama.cpp` `8,760 / 8,375 / 8,122 /
  7,599 tok/s`, **`2.25x-2.42x`** faster than baseline). The remaining ~20 % gap to `llama.cpp` comes from two places
  visible in `nsys`: (1) separate global-memory `k_dequant -> F16 -> cuBLASLt` (`19.6 %` dequant + `10.7 %` gather/scatter
  = `30.3 %` of kernel time, whereas `llama.cpp`'s fused `mmq` dequantizes quantized blocks on-the-fly in shared memory),
  and (2) `k_deltanet_prefill_128_fast` (`8.3 %`, sequential token scan vs chunked WY representation).
- **Cross-platform transfer (`sm_120` RTX 5060 Ti & `sm_121` DGX Spark):** Every optimization here is pure portable CUDA
  with zero `sm_89`-only paths. On RTX 5060 Ti (`sm_120`, offloaded Ornith) and DGX Spark (`sm_121`, unified memory),
  DeltaNet-only rollback will yield an even larger MTP win than `+25 %` because a rejected draft previously re-ran 40
  layers of offloaded/slower-BW matvecs; coalesced Q4_K/Q6_K dequant + 4-stream cached `cuBLASLt` + fast DeltaNet/conv
  prefill transfer directly to both platforms.
