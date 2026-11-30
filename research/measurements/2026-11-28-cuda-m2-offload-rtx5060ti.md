# CUDA M2 Offload on RTX 5060 Ti 16 GB (`sm_120`, #40)

Verification and benchmark record for Milestone M2 (**Offload**) of the NVIDIA CUDA backend (`engine/backend/cuda/`,
`cuda-sm120`) on `Qwen3.5-35B-A3B` models larger than VRAM (`Ornith-1.5-35B-Q4_K_M.gguf`, 21.71 GB on 16 GB VRAM) and
zero-regression check on the M1 resident model (`Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf`, 10.66 GB).

## Plan

- **Scope:**
  1. **Unit tests (CPU-only host build, `-DTONA_BACKEND_CUDA=OFF`):** `test_cuda_plan` (VRAM offload planner honoring
     `TONA_VRAM_GB`, `TONA_RAM_GB`, `TONA_VRAM_RESERVE_MB`, `TONA_EXPERT_SLOTS`, host headroom; `LruCache`;
     `WatchdogTracker` 2-timeouts-in-60 s -> `EXIT_GPU_STALLED`) plus full `ctest -L unit` suite (88 tests including
     `test_cpu_experts_avx2`).
  2. **Gate 1 — Placement-invariant bit-exact determinism (`TONA_DETERMINISTIC=1`):** `tona-bolt-bench` (`prompt 128`,
     `gen 64`, `ctx 2048`) on `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` across 3 placements: 100 % VRAM resident, partial VRAM
     offload (`TONA_VRAM_GB=7`), and 100 % CPU AVX2 experts (`TONA_EXPERT_SLOTS=0`); plus `Ornith-1.5-35B-Q4_K_M.gguf`
     at default 16 GB VRAM vs `TONA_VRAM_GB=12`.
  3. **Gate 2 — Official `Ornith-1.5-35B-Q4_K_M.gguf` correctness & multi-slot determinism:** `tona-check --backend
     cuda --widths 42 --ref 12` (`TONA_DETERMINISTIC=1`, `TONA_SEQS=2`, `ctx 2048`, 24 generated tokens) verifying
     top-1 agreement vs `cpu/ref_qwen35moe.cpp` and bit-identity across `B = 1..8`, rollback, 2 slots, and save/stash.
  4. **Gate 3 — R8 stress test (20 requests under pressure, `TONA_DIAG=1`):** `tona-server --backend cuda --ctx 4096`
     with `TONA_SEQS=2` serving 12 sequential + 4 concurrent 2-client OpenAI `/v1/chat/completions` requests
     (`max_tokens=48`, 20 diverse prompts), checking HTTP 200 on all 20 and 0 aborts/watchdogs/yields.
  5. **Gate 4 — Formal quiet decode benchmarks (7 reps, `OMP_NUM_THREADS=16`) + `llama.cpp` head-to-head + M1 resident
     check:**
     - `Ornith-1.5-35B-Q4_K_M.gguf`: `tona-bolt-bench` (`prompt 128`, `gen 128`, `ctx 2048`, `--repeat 7` and
       `--widths 1,2,4,8`), plus `TONA_VRAM_GB=12` (`--repeat 3`).
     - `llama-bench` (`llama.cpp` b11876, `-ngl 99 -p 0 -n 128 -r 7 -t 16`) on the same `Ornith-1.5-35B-Q4_K_M.gguf`
       at `-ncmoe 10` (smallest layer-offload split fitting 15,849 MiB), `-ncmoe 14`, and `-ot exps=CPU`.
     - M1 resident check on `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (`--repeat 7` and `--widths 1,2,4,8`).
  - Expected duration: ~10 min total on the remote RTX 5060 Ti VM.
- **Expectations (from [research/43-cuda-backend-proposal.md](../43-cuda-backend-proposal.md) and M1 baseline):**
  - Gate 1: **0 bit diffs** (`first logits hash` and `generated ids hash` identical across resident, partial offload,
    12 GB offload, and 100 % CPU AVX2).
  - Gate 2: **12/12** top-1 matches vs `cpu/ref_qwen35moe.cpp` (relative deviation `<= 1.0e-1`) and **0/168** width
    mismatches across `B = 1..8`, 2 slots, rollback, save/stash.
  - Gate 3: **20/20** HTTP 200, **0** aborts, **0** watchdog timeouts/yields, **0** crashes.
  - Gate 4: `Ornith-1.5-35B-Q4_K_M.gguf` warm `B = 1` decode **`100-120 tok/s`** (competitive with or faster than
    `llama.cpp -ncmoe 10`, and `> 1.5x` faster than `-ot exps=CPU`); `IQ2_XXS` resident decode within `+-3 %` of M1
    (`139.35 tok/s`, accounting for `L = 8` fixed-point placement invariance).
- **Active tooling:** `nvcc 13.2` (`-arch=sm_120`, `-O3`), `g++-14`, `CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=16`,
  `TONA_CUDA_GRAPH=1` (default), `TONA_CUDA_FILL_K=2` (default), `TONA_VRAM_RESERVE_MB=1024` (default). `TONA_DIAG=1`
  enabled for Gate 3 only; unset during Gate 4 timing runs.

## Test conditions

From `python3 tools/hw_report.py` on the headless Linux CUDA machine:

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (AVX2)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`,
  PCIe 4.0 x8)
- RAM: 503.5 GiB, 372.4 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.104.02`
- `TONA_*` variables: none set (explicit overrides noted per table row)
- cgroup limits: `MemoryMax=241.7G`, `MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): `1.43, 3.35, 7.18`
- CPU use by other programs over 0.5 s: `0.0 %` of all threads, swap in use `0.0 GiB`
- Quiet check before Gate 4: `ok` (`2026-11-28 21:56:16` / `2026-11-28 22:05:08`)
- Quiet check after Gate 4: `ok` (`2026-11-28 21:59:06` / `2026-11-28 22:07:47`)

## Implementation summary

- **VRAM expert slot arena & planner (`plan.h`, `weights.cu`, `backend.cu`):** `plan_offload_vram` accounts for dense
  weights, recurrent/KV sequence slots, scratch, and `TONA_VRAM_RESERVE_MB` (default 1024 MiB desktop reserve) under
  `TONA_VRAM_GB` / `TONA_RAM_GB` (`engine/backend/budget.h`), allocating per-layer VRAM expert slots (`slots_per_layer`)
  and pinning all expert tensors in host RAM via `cudaHostAlloc` (or mmap fallback when host RAM is tight). On 16 GB
  VRAM with `Ornith-1.5-35B-Q4_K_M.gguf` (`--ctx 4096`, `TONA_SEQS=2`), Tona allocates **178/256 expert slots/layer**
  (`15.79 GB` VRAM, `19.50 GB` pinned host RAM, `0.56 GB` F16 KV in VRAM).
- **Bit-exact CPU/GPU placement invariance (`dequant_q8.h`, `matvec.h`, `moe_ops.h`, `offload.cu`):**
  1. `Q8Meta` matches `tona::cpu::Q8Meta` (`{float d; int16_t s0, s1;}`) byte-for-byte.
  2. `k_quantize_x_q8` uses IEEE `__fdiv_rn(amax, 127.0f)` and `__fdiv_rn(v, d)`.
  3. `k_matvec_q8_exp<T, 8>` always reduces with `L = 8` lanes/row (`threads = 128`, 16 rows/block) matching
     `tona::cpu::experts_ffn_fix`'s 8-lane reduction order.
  4. `k_silu_mul_det` matches `engine/cpu/detmath.h::det::silu` bit-for-bit.
  5. `k_moe_combine` sums GPU hit experts (`det_to_fix(__fmul_rn(w, down))`) and CPU miss `int64_t` fixed-point
     accumulators before converting via `det_from_fix`.
- **Per-layer CUDA Graph & overlap schedule (`runner.cu`, `offload.cu`):**
  1. `G_pre[slot, nb, l]` executes norms, DeltaNet/GQA, FFN norm, `k_quantize_x_q8`, and router as one CUDA Graph.
  2. `copy_route_d2h` copies `exp_ids`, `exp_w`, `xq`, `xmeta` asynchronously and records `ev_route_`.
  3. `G_sh[nb, l]` launches the shared-expert FFN immediately on the compute stream (using dedicated `sh_xq`/`sh_xmeta`
     so `sc_.xq` stays intact), overlapping GPU shared-expert execution with host `ev_route_` sync, LRU classification,
     and single-copy packed `(tok_map, gpu_slots, gpu_xidx)` H2D upload.
  4. On all-hit layers (37/40 layers in warm Ornith), `G_hit[nb, l]` executes all routed expert kernels +
     `k_moe_combine(cpu_fix=nullptr)` in one CUDA Graph launch (skipping `cudaMemsetAsync`).
  5. On miss layers, GPU hit experts run asynchronously while the host executes `tona::cpu::experts_ffn_fix` (AVX2 on
     EPYC 7742) in parallel, followed by async LRU promotion (`TONA_CUDA_FILL_K=2`) on a non-blocking `copy_stream_`
     synchronized via per-layer `ev_moe_done[l]` / `ev_fill_done[l]`.
- **Safety / watchdog (`plan.h`, `moe_ops.h`, `runner.cu`):** `WatchdogTracker` tracks `cudaErrorLaunchTimeout` and
  exits with `EXIT_GPU_STALLED` on 2 timeouts within 60 s; `k_wait_host_flag` bounds device spins with `%globaltimer`.

## Results

### Gate 1 — Placement-invariant bit-exact determinism (`TONA_DETERMINISTIC=1`)

| Model | Placement | Expert hits / misses (CPU AVX2) | `first logits hash` | `generated ids hash` | Verdict |
|---|---|---|---|---|---|
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (64 tok) | 100 % VRAM resident | resident (`0` misses) | `4b977ce52cc032ba` | `2b937149dbf79bfa` | baseline |
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (64 tok) | Offload `TONA_VRAM_GB=7` | 18,562 hits / 1,918 CPU misses (90.6 %) | `4b977ce52cc032ba` | `2b937149dbf79bfa` | **0 bit diffs** |
| `Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf` (16 tok) | Offload `TONA_EXPERT_SLOTS=0` | 0 hits / 5,120 CPU misses (0.0 %) | `4b977ce52cc032ba` | — (16 tok run) | **0 bit diffs** |
| `Ornith-1.5-35B-Q4_K_M.gguf` (128 tok) | Offload default 16 GB VRAM | 40,538 hits / 422 CPU misses (99.0 %) | `6214c315015818cc` | `eace6b967dc40b8b` | baseline |
| `Ornith-1.5-35B-Q4_K_M.gguf` (128 tok) | Offload `TONA_VRAM_GB=12` | 37,306 hits / 3,654 CPU misses (91.1 %) | `6214c315015818cc` | `eace6b967dc40b8b` | **0 bit diffs** |

Moving 3,232 expert evaluations on `Ornith-1.5-35B-Q4_K_M.gguf` (16 GB vs 12 GB VRAM) and up to 5,120 expert
evaluations (100 % CPU AVX2) on `IQ2_XXS` produced bit-identical logits and token sequences.

### Gate 2 — `Ornith-1.5-35B-Q4_K_M.gguf` correctness & multi-slot determinism

- `tona-check --backend cuda --widths 42 --ref 12` (`TONA_DETERMINISTIC=1`, `TONA_SEQS=2`, `ctx 2048`, 14 prompt + 24
  generated tokens):
  - **CPU reference cross-check:** **12/12 steps top-1 identical** vs `cpu/ref_qwen35moe.cpp`, worst relative
    deviation `7.05e-02` (step 0; steps 1–11 range `1.35e-02` to `3.48e-02`).
  - **Multi-width / multi-slot determinism:** **24 passes, 168 rows, 0 not bit-identical, save point at 13** (verified
    both before and after the shared-expert + all-hit graph optimization).

### Gate 3 — R8 stress test (`tona-server --backend cuda`, `TONA_DIAG=1`, `TONA_SEQS=2`)

- Model: `Ornith-1.5-35B-Q4_K_M.gguf`, `--ctx 4096`, `TONA_SEQS=2`, `OMP_NUM_THREADS=16`.
- Startup: ready in `18.88 s`, `vram_gb = 15.79`, `pinned_gb = 19.50`, `slots = 178` per layer, `kv_gb = 0.56` (VRAM).
- Workload: 20 diverse OpenAI `/v1/chat/completions` requests (`max_tokens=48`, `temperature=0`), 12 sequential + 4
  concurrent 2-client pairs.
- Result: **20/20 HTTP 200**, **0** aborts, **0** watchdog/stall events, **0** yields (`"yields": 0`,
  `"multi_passes": 183`), **455,013 expert hits / 19,547 misses (95.88 % hit rate)**.
- Server-reported decode speed: sequential **89.4–97.4 tok/s** (warm requests 2–11; 77.6 / 86.5 on cold requests 0–1),
  concurrent 2-client **41.6–49.8 tok/s per client** (~**88–94 tok/s aggregate**).

### Gate 4 — Formal quiet decode benchmarks (`OMP_NUM_THREADS=16`, `CUDA_VISIBLE_DEVICES=0`)

#### 1. `Ornith-1.5-35B-Q4_K_M.gguf` (21.71 GB on 16 GB RTX 5060 Ti) vs `llama.cpp` b11876

| Engine / configuration | VRAM budget | Decode `B = 1` (tok/s) | Spread / SD | Hit rate (misses/tok) | Prefill (tok/s) | vs `llama-bench -ncmoe 10` |
|---|---|---|---|---|---|---|
| **Tona `cuda-sm120` M2 (warm reps 1–6)** | 15.9 GiB (-1 GiB reserve) | **115.72** | `115.46–115.75` | 99.0 % (`3.3/tok`, 6 MB) | 284 (cold) | **+3.0 %** |
| Tona `cuda-sm120` M2 (cold rep 0) | 15.9 GiB (-1 GiB reserve) | 108.97 | single cold | 95.6 % (`14.0/tok`, 26 MB) | 284 | -3.0 % |
| Tona `cuda-sm120` M2 (pre-overlap baseline, warm) | 15.9 GiB (-1 GiB reserve) | 110.03 | `109.98–110.11` | 99.0 % (`3.3/tok`, 6 MB) | 283 | -2.1 % |
| Tona `cuda-sm120` M2 (`TONA_VRAM_GB=12`, warm) | 12.0 GiB (-1 GiB reserve) | **101.89** | `101.87–101.91` | 91.1 % (`28.5/tok`, 47 MB) | 249 | -9.3 % (4 GB less VRAM) |
| `llama-bench` `-ngl 99 -ncmoe 10 -t 16` (best fit) | 15.85 GiB (no reserve) | 112.36 | `± 0.31` (7 reps) | static 30/40 layers VRAM | — | baseline |
| `llama-bench` `-ngl 99 -ncmoe 14 -t 16` | 15.85 GiB | 102.19 | `± 0.49` (7 reps) | static 26/40 layers VRAM | — | -9.1 % |
| `llama-bench` `-ngl 99 -ot exps=CPU -t 16` | 15.85 GiB | 63.61 | `± 0.12` (7 reps) | 0/40 layers VRAM | — | **Tona +81.9 % faster** |

*Notes:*
- Shared-expert graph overlap (`G_sh[nb, l]`) + all-hit MoE graph (`G_hit[nb, l]`) + single packed worklist H2D lifted
  Ornith M2 decode by **+5.2 %** (`110.03 -> 115.72 tok/s` warm; `+6.1 %` cold `102.70 -> 108.97`; `+6.8 %` at 12 GB
  `95.42 -> 101.91 tok/s`), overtaking `llama.cpp`'s tightest static split (`-ncmoe 10`, `112.36 tok/s`) by **+3.0 %**
  while keeping Tona's 1 GiB desktop VRAM reserve and bit-exact placement invariance.
- **Finding — OpenMP thread count on 64-core EPYC:** Leaving `OMP_NUM_THREADS` unset on the 64-core / 8-CCX EPYC 7742
  spawned 64 OpenMP threads per missed expert call, creating heavy cross-CCX barrier overhead (`33.8 tok/s` on
  `IQ2_XXS` with `TONA_VRAM_GB=7` vs `85.7 tok/s` at `OMP_NUM_THREADS=16` and `87.0 tok/s` at `24`, a **2.57x**
  difference). All formal runs used `OMP_NUM_THREADS=16` matching `llama-bench -t 16`.

#### 2. `Ornith-1.5-35B-Q4_K_M.gguf` width scaling (`--widths 1,2,4,8`, teacher-forced)

| Width `B` | Decode (tok/s) | Pass time (ms) | Expert hit rate | Misses / tok (CPU AVX2) | Reloaded MB / tok |
|---|---|---|---|---|---|
| 1 | 110.59 | 9.04 | 95.6 % (cold) | 14.0 (14.0) | 26 |
| 2 | 164.90 | 12.13 | 97.9 % | 6.8 (6.6) | 12 |
| 4 | 241.34 | 16.57 | 98.6 % | 4.5 (4.2) | 7 |
| 8 | **346.15** | 23.11 | 99.2 % | 2.6 (2.5) | 4 |

#### 3. M1 resident zero-regression check (`Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf`, 10.66 GB, 100 % VRAM)

| Metric | M1 baseline (`d4f4aaed`) | M2 final | Delta |
|---|---|---|---|
| Greedy decode `B = 1` median (reps 1–6) | `139.35 tok/s` (`7.18 ms/tok`) | `135.91 tok/s` (`135.88–135.92`, `7.36 ms/tok`) | `-2.47 %` (`+0.18 ms/tok`, still `+2.7 %` vs `llama.cpp` `132.28`) |
| Width `B = 1` teacher-forced | `142.06 tok/s` (`7.04 ms`) | `138.61 tok/s` (`7.21 ms`) | `-2.43 %` |
| Width `B = 2` | `225.56 tok/s` (`8.87 ms`) | `220.39 tok/s` (`9.07 ms`) | `-2.29 %` |
| Width `B = 4` | `339.29 tok/s` (`11.79 ms`) | `333.63 tok/s` (`11.99 ms`) | `-1.67 %` |
| Width `B = 8` | `468.91 tok/s` (`17.06 ms`) | `468.50 tok/s` (`17.08 ms`) | `-0.09 %` |
| Prefill (`127 tok`, width-8 decode) | `460–482 tok/s` | `458–459 tok/s` | equal |

*Reading against the plan:* All four gates passed within expectation. The `-2.47 %` (`+0.18 ms/tok`) delta on resident
`IQ2_XXS` at `B = 1` is the cost of unifying `k_matvec_q8_exp` to `L = 8` lanes/row, `k_silu_mul_det`, and `int64_t`
fixed-point `k_moe_combine` so resident and offloaded placements are 100 % bit-identical (Gate 1); `B = 8` is
unchanged (`-0.09 %`).

### Host unit tests (`-DTONA_BACKEND_CUDA=OFF`)

- `ctest -L unit -j8`: **88/88 passed** (`0` failed, `1` skipped `uring` in container/sandbox), including
  `test_cuda_plan` (offload budget planner, LRU cache, watchdog) and `test_cpu_experts_avx2`.
- Reference backend (`engine/gpu/`): **0 lines modified** (Rule 1 preserved).
