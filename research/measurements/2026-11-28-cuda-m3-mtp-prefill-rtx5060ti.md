# CUDA M3 Speculation (MTP) & Tensor-Core Prefill on RTX 5060 Ti 16 GB (`sm_120`, #40)

Verification and benchmark record for Milestone M3 (**Speculation & Tensor-Core Prefill**) of the NVIDIA CUDA backend
(`engine/backend/cuda/`, `cuda-sm120`) on official `Ornith-1.5-35B-Q4_K_M.gguf` (21.71 GB on 16 GB VRAM, 40 trunk
layers + 1 embedded MTP layer).

## Plan

- **Scope:**
  1. **Unit tests (CPU-only host build, `-DTONA_BACKEND_CUDA=OFF`):** `test_cuda_plan` (MTP VRAM budgeting,
     `choose_prefill_chunk()`, `estimate_prefill_scratch()`, `cuda_pass_costs_qwen35()` monotonicity, offload planning)
     plus full `ctest -L unit` suite (88 tests).
  2. **Gate 1 — Formal Tensor-Core prefill (2K / 8K / 16K) & 16K decode (`tona-bolt-bench`, default `chunk = 2048`,
     `CUBLAS_COMPUTE_32F` FP32 accumulate):**
     - 2K (`2047` tokens, 1 cold + 5 warm rounds, `ctx = 4096`)
     - 8K (`8191` tokens, 1 cold + 3 warm rounds, `ctx = 10240`)
     - 16K (`16383` tokens, 1 cold + 2 warm rounds, `ctx = 18000`) + 128-token plain 16K decode (`width 1`, no drafter)
     - Comparison against `llama-bench` (`llama.cpp` b11876, `-ngl 99 -n 0 -t 16`, `-ncmoe 12` — smallest layer split
       that fits `pp16384` on 16 GB VRAM since `-ncmoe 10` and `-ncmoe 11` OOM — and `-ot exps=CPU`) and M2 decode-path
       prefill (`284 tok/s`).
  3. **Gate 2 — Embedded MTP speculative decode vs plain decode (`tona-server`, `TONA_DETERMINISTIC=1`, `ctx = 18000`):**
     - Bit-exact SHA-256 verification: `TONA_SPEC_OFF=1` (plain) vs `TONA_SPEC_OFF=0` (speculative MTP) on code and
       prose (`max_tokens = 200`, greedy `temperature = 0`).
     - 1 cold + 5 warm repetitions each on code and prose, recording client wall tok/s, server `dec_tps`, and
       `tokens_per_pass`.
     - 16K long-context speculative MTP (`15,989` prompt tokens, 97 generated tokens, cold + cached-prompt warm) to verify
       batched Tensor-Core MTP KV prefill (`run_mtp_kv_batch`) and 16K speculative decode.
  4. **Gate 3 — Rule 3 Quality Gate (`tona-check --prefill 42 --ref 12` with `TONA_CUDA_PREFILL_MIN=1`):**
     - Verify `mean |d nll|` of Tensor-Core prefill against the CPU FP32 oracle (`cpu/ref_qwen35moe.cpp`) is below
       `0.01 nats`, plus 12/12 initial decode and 16/16 post-prefill decode top-1 agreement.
     - Document FP32 accumulate (`CUBLAS_COMPUTE_32F`, default) vs FP16 accumulate (`TONA_CUDA_PREFILL_FP16_ACC=1`).
  - Expected duration: ~6 min on the remote RTX 5060 Ti VM.
- **Expectations (from [research/43-cuda-backend-proposal.md](../43-cuda-backend-proposal.md) and
  [M2 offload](2026-11-28-cuda-m2-offload-rtx5060ti.md)):**
  - Unit tests: 88/88 host unit tests green including `test_cuda_plan`.
  - Prefill: `>= 1,400 tok/s` at 2K (`>= 5x` M2's `284 tok/s` and faster than `llama.cpp -ncmoe 12` across 2K/8K/16K).
  - Speculative MTP: 100 % bit-exact output SHA-256 (`Plain == MTP`), `>= 2.2 tok/pass` and `>= +25 %` decode speedup on
    code, net win (`> +5 %`) on prose, `0` yields.
  - Rule 3 quality: prefill `mean |d nll| < 0.01 nats` vs FP32 CPU oracle and 16/16 post-prefill decode top-1 matches.
- **Active tooling:** `nvcc 13.2` (`-arch=sm_120`, `-O3`), `g++-14`, `libcublasLt.so.13` (`dlopen`), `CUDA_VISIBLE_DEVICES=0`,
  `OMP_NUM_THREADS=16`, `TONA_CUDA_GRAPH=1` (default), `TONA_CUDA_PREFILL_CHUNK=2048` (default for >= 12 GiB usable
  VRAM), `TONA_CUDA_PREFILL_MIN=64` (default; set to `1` only for `tona-check --prefill`).

## Test conditions

From `python3 tools/hw_report.py` on the headless Linux CUDA machine (commit `46b3018`, clean tree):

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (AVX2)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`,
  PCIe 4.0 x8)
- RAM: 503.5 GiB, 369.7 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.104.02`
- `TONA_*` variables: none set (explicit overrides noted per gate)
- cgroup limits: `MemoryMax=241.7G`, `MemorySwapMax=0.0G`
- Load average (1, 5, 15 min): `7.42, 3.29, 2.17` (immediately following Ninja build; CPU by others `0.0 %`)
- CPU use by other programs over 0.5 s: `0.0 %` of all threads, swap in use `0.0 GiB`
- Quiet check before the run: `ok` (`2026-11-28 22:54:57`)
- Quiet check after the run: `ok` (`2026-11-28 23:00:03`)

## Implementation summary

- **Embedded MTP speculative drafter (`mtp.h`, `mtp.cu`, `kernels/mtp_ops.h`, `weights.cu`, `plan.h`):**
  - Uploads the embedded MTP layer (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, gated-attention QKV/O, and
    256-expert MoE) plus a truncated LM head copied directly in VRAM from `output.weight` (`k_copy_head_rows`, zero disk
    I/O) using shared `backend::MtpVocabMap` (`MtpList::Wide` 41,500 static rows + `TONA_MTP_DYN=8192` dynamic ring rows,
    ~85 MB instead of ~417 MB).
  - Captures per-slot CUDA Graphs (`step_graphs_[SMAX]`) for chained `mtp_step()` calls, executes two-phase GPU argmax +
    softmax probability (`k_mtp_pick_p1` / `k_mtp_pick_p2`), and stores per-slot trunk hidden states (`trunk_h_`
    `[SMAX * BMAX, d]`) for multi-slot safety.
  - Exposes calibrated `cuda_pass_costs_qwen35(bool offload)` via `pass_costs()` so `Generator` chooses the draft depth
    matching CUDA verify-pass scaling.
- **Chunked Tensor-Core prefill (`prefill.h`, `prefill.cu`, `prefill_moe.cu`, `cublaslt.h`, `kernels/prefill_ops.h`):**
  - Loads `libcublasLt.so` at runtime via `dlopen` with a per-`(M, N, K, fp16_acc)` heuristic cache and 32 MiB workspace
    (no compile-time `cublasLt.h` header dependency).
  - Dequantizes quantized weights to FP16 on the fly at full GDDR7 bandwidth (`k_dequant_q8_to_f16<T>` reusing
    `decode_sub_q8<T>` across all Tona quant types) and runs FP16-input / FP32-accumulate Tensor-Core GEMMs
    (`CUBLAS_COMPUTE_32F`).
  - Streams missing offloaded experts from pinned host RAM in double-buffered async batches of 8 (`kStageBatch = 8`,
    `copy_stream_`, `ev_stage_[2]` / `ev_free_[2]`) overlapped with GPU dequant and `cuBLASLt` expert GEMMs, with one
    flat packed H2D bucket upload per layer.
  - Accumulates MoE expert outputs in `int64_t` fixed-point (`k_moe_scatter_add` / `k_moe_prefill_finish`) so prefill is
    invariant to which experts reside in VRAM vs host RAM.
  - Prefills MTP prompt KV rows in batched Tensor-Core GEMMs (`run_mtp_kv_batch`) rather than sequential 8-token decode
    passes (~2 ms/chunk vs ~380 ms/chunk).

## Results

### 1. Unit tests (`ctest -L unit`)

- Local CPU-only build (`-DTONA_BACKEND_CUDA=OFF`): **88/88 passed** (`0` failed, `1` skipped `uring`), including
  expanded `test_cuda_plan` (`test_mtp_and_prefill_plan`).
- Remote CUDA machine: `test_cuda_plan` -> `cuda plan: ok`.

### 2. Tensor-Core prefill (2K / 8K / 16K) & 16K decode (`Ornith-1.5-35B-Q4_K_M.gguf`)

| Prompt | Tona M3 cold (prefill tok/s) | Tona M3 warm median (range) | Tona M2 (decode-path prefill) | `llama.cpp` `-ncmoe 12` (prefill tok/s) | `llama.cpp` `-ot exps=CPU` (prefill tok/s) | Tona M3 vs `llama.cpp -ncmoe 12` |
|---|---|---|---|---|---|---|
| 2K (`2047` tok, 5 warm) | 1,495 | **1,657** (`1,657-1,659`) | 284 | 992.41 ± 8.04 | 418.74 | **+67.0 %** (`5.83x` M2) |
| 8K (`8191` tok, 3 warm) | 1,384 | **1,413** (`1,412-1,415`) | — | 980.48 ± 4.70 | 409.29 | **+44.1 %** |
| 16K (`16383` tok, 2 warm) | 1,143 | **1,149.5** (`1,149-1,150`) | — | 967.22 ± 0.81 | — | **+18.8 %** |
| 16K server w/ MTP KV (`15,989` tok) | **1,227** (`13.030 s`) | — | — | 967.22 ± 0.81 | — | **+26.9 %** |

- `llama-bench` (`llama.cpp` b11876) OOMs at `pp16384` with `-ncmoe 10` and `-ncmoe 11` on 16 GB VRAM; `-ncmoe 12` is
  the tightest configuration that runs 16K prefill.
- **Plain decode after prefill (`tona-bolt-bench`, width 1, no drafter):** 2K `90.61 tok/s` (86.9 % hits), 8K
  `81.47 tok/s` (84.9 % hits), **16K `77.48 tok/s`** (128 tokens, 88.4 % hits, 37.1 CPU AVX2 misses/tok).

### 3. Embedded MTP speculative decode vs plain decode (`tona-server`, `TONA_DETERMINISTIC=1`, `ctx = 18000`)

Server config: `Ornith-1.5-35B-Q4_K_M.gguf`, `n_ctx = 18000`, `163/256` expert slots/layer in VRAM (`15.75 GiB` VRAM,
`0.57 GiB` F16 KV in VRAM, `19.50 GiB` pinned RAM, `0` yields).

| Workload (`max_tokens = 200`, 5 warm reps) | Plain (`TONA_SPEC_OFF=1`) server `dec_tps` median (range) | Speculative MTP (`TONA_SPEC_OFF=0`) server `dec_tps` median (range) | Client wall median (Plain -> MTP) | `tokens_per_pass` (MTP) | Speedup (server / wall) | Output SHA-256 (`Plain == MTP`) |
|---|---|---|---|---|---|---|
| **Code** (warm, 5 reps) | 93.06 (`92.44-94.23`) | **124.83** (`119.91-125.33`) | 92.64 -> **124.65** tok/s | **2.60** (`2.50-2.60`) | **+34.1 %** / **+34.6 %** | `68031cf46e177645` (**bit-exact**) |
| **Code** (cold, 1 rep) | 85.06 | **110.17** | 74.03 -> **92.29** tok/s | **2.56** | **+29.5 %** / **+24.7 %** | `68031cf46e177645` (**bit-exact**) |
| **Prose** (warm, 5 reps) | 107.64 (`107.11-108.96`) | **117.49** (`114.61-121.02`) | 107.50 -> **117.33** tok/s | **1.72** (`1.69-1.78`) | **+9.2 %** / **+9.1 %** | `f655bc4feaeb3843` (**bit-exact**) |
| **16K long context** (`15,989` prompt, 97 out) | 77.48 (`tona-bolt-bench` plain 16K) | **89.51** cold / **97.17** cached-prompt | 92.42 tok/s cached wall | **1.76** | **+25.4 %** (warm vs plain 16K) | `0a2255cd1ef5b5d9` (exact across cold/cached) |

- Session totals across all 14 `[mtp]` server requests: `2,588` generated tokens in `1,269` trunk passes
  (`2.04 tok/pass`), `2,532` MTP draft passes, `96.3 %` expert cache hit rate (`1,138,631` hits / `43,769` misses),
  **`0` yields**.
- Even with `n_ctx = 18000` + MTP resident (`163` expert slots vs `190` in M2 at `ctx = 2048`), speculative MTP code
  decode (`124.83 tok/s`, peak `125.33 tok/s`) exceeds both M2 plain decode (`115.72 tok/s`) and `llama.cpp -ncmoe 10`
  (`112.36 tok/s`) by `+11.1 %`.

### 4. Rule 3 Quality Gate (`tona-check --prefill 42 --ref 12`, `TONA_CUDA_PREFILL_MIN=1`)

| Metric | `CUBLAS_COMPUTE_32F` (default) | `CUBLAS_COMPUTE_16F` (`TONA_CUDA_PREFILL_FP16_ACC=1`, pre-commit probe) | Gate |
|---|---|---|---|
| Initial decode vs CPU FP32 oracle (12 steps) | **12/12** top-1 equal (`rel 7.05e-02`) | 12/12 top-1 equal | 12/12 |
| **Prefill `mean \|d nll\|` vs CPU FP32 oracle (12 tokens)** | **`2.702e-03` nats** (decode int8: `6.000e-02`) | `7.486e-02` nats | **`< 0.01` nats** |
| Post-prefill decode vs CPU FP32 oracle (31 prefilled + 16 steps) | **16/16** top-1 equal (`rel 6.33e-02`) | 16/16 top-1 equal | 16/16 |
| 2K prefill speed (`chunk = 2048`) | **1,657 tok/s** (warm median) | `+2.3 %` (`1,675` vs `1,637` pre-batched-MTP) | — |

- `CUBLAS_COMPUTE_32F` (FP16 inputs with FP32 Tensor-Core accumulation) achieves `2.702e-03 nats` against the FP32 CPU
  oracle — **3.7x below the `0.01 nats` gate** and **22x closer to FP32 than int8-activation decode (`6.000e-02`)**.
- `CUBLAS_COMPUTE_16F` exceeds the `0.01 nats` gate (`7.486e-02`) for only `+2.3 %` prefill speed because Ornith
  prefill is primarily PCIe expert-streaming bound on PCIe 4.0 x8; `CUBLAS_COMPUTE_32F` therefore remains the default.

## Findings & next steps (M4)

1. **16K prefill attention bottleneck:** Prefill drops from `1,657 tok/s` (2K) to `1,413 tok/s` (8K) and `1,150 tok/s`
   (16K) because `k_gqa_prefill_256<16>` computes `QK^T` and `PV` in FP32 scalar warp loops rather than Tensor-Core
   FlashAttention. Replacing it with a Tensor-Core WMMA/MMA FlashAttention kernel in M4 will recover the quadratic drop
   at 8K-64K.
2. **VRAM slot budget vs `ctx = 18000`:** Hosting MTP + `chunk = 2048` scratch (`448 MiB`) + 18K KV (`566 MiB`) reduces
   expert slots from 190 (`ctx = 2048` M2) to 163 (`ctx = 18000` M3), pulling plain code decode from ~115 to ~93 tok/s
   before MTP lifts it to 124.8 tok/s. Sharing prefill scratch with temporary decode buffers or supporting F16/Q8 KV
   compression and smaller dynamic prefill staging can reclaim ~20-25 expert slots in M4.
3. **Next milestone (M4):** Add `qwen4exp` (Coder IQ1_M + external MTP) and `nemotron_h_moe` (Bolt 74B) support,
   Tensor-Core prefill FlashAttention, and deeper `sm_120` decode/prefill optimizations.
