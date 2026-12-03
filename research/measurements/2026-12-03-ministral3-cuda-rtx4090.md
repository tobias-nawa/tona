# Ministral 3 14B Instruct (Q4_K_M) — CUDA bring-up and RTX 4090 benchmark (2026-12-03)

## Plan

- **Decision served:** Verify that the CUDA `mistral3` backend (`engine/backends/cuda/models/ministral3/`) matches the FP32 CPU reference oracle on `cuda-sm89` (RTX 4090 24 GB), passes width/rollback/cut-invariance and wide Tensor-Core prefill checks, generates fluent French and Spanish chat replies through `tona-server`, and establishes 512-token and 4096-token decode and prefill baselines on RTX 4090.
- **Scope:**
  1. `tona-check` (`TONA_DETERMINISTIC=1`, `--ctx 4096 --ref 6 --widths 42 --prefill 7`) on 9 prompt tokens + 8 generated tokens (~30 s).
  2. Wide Tensor-Core prefill check (`tona-check --prefill 7` on a 31-token prompt crossing `n >= 16` into `ik_gemm_launch<128>` + `launch_gqa_prefill_tc_128`, ~45 s).
  3. `tona-server` (`--backend cuda --ctx 8192`) French and Spanish chat sanity checks + 3 fresh rounds each at 561 prompt tokens and 4462 prompt tokens (`max_tokens = 128`, `temperature = 0.0`, ~30 s).
- **Size:** 3 rounds per prompt length is the minimum needed to report median and min–max spread for a bring-up baseline (total GPU wall time ~2 min).
- **Expectation:**
  - CPU oracle vs CUDA (`--ref 6`): 6/6 top-1 agreement, worst relative logit deviation <= 3e-2, 0 width/rollback diffs, byte-equal cut invariance on narrow path, wide prefill mean `|d nll| < 0.01 nats` against FP32 oracle.
  - Decode rate at 512 context on RTX 4090 (1,008 GB/s memory bandwidth, 7.67 GiB weights): theoretical ceiling ~122 tok/s; expected 85–110 tok/s with CUDA Graph capture.
  - Prefill rate at 512 and 4096 context with on-the-fly Tensor-Core GEMM + FlashAttention-2: expected 2,000–4,000 tok/s.
- **Active tooling:** `TONA_DETERMINISTIC=1`, no profilers or debug dumps enabled.

### Test conditions

- CPU: AMD Ryzen 7 5700X 8-Core Processor, 8 cores / 16 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.03 GiB held by others before the run
- GPU: NVIDIA 10de:2684
- RAM: 62.7 GiB, 54.1 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: nvcc 13.4, NVIDIA driver 615.71.09
- TONA_* variables: none set
- cgroup limits of this shell: MemoryMax=42.6G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 0.46, 0.95, 1.0
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- sandbox: yes (`/.dockerenv` exists)
- Commit: `1a029737` (clean tree)
- Quiet check before (2026-12-03 15:26:28): ok
- Quiet check after (2026-12-03 15:26:48): ok

## Results

### 1. CPU reference vs CUDA cross-check (`tona-check`)

Model: `<repo>/work/models/ministral-3-14b-instruct-2512-q4_k_m.gguf` (SHA-256 `824e0f3373e69b84f2cae46fdcb9bd1ebc6ab3bfc7acc125d818b7b8178cc613`, 363 tensors, 7.67 GiB).

- **CPU oracle vs CUDA (`--ref 6`):** 6/6 top-1 identical, worst relative logit deviation `1.57e-02` (`max |d| = 0.2074`).
- **Widths / rollback / save (`--widths 42`):** 7 passes, 27 rows, **0 not bit-identical**.
- **Cut invariance (`--prefill 7`, 11 tokens):** rounds 0, 1, 2 all **state byte-equal**.
- **Prefill vs decode (11 tokens):** mean `-log p` `5.94222` vs `5.94222`, mean `|d nll| = 1.17e-07`, max `5.73e-07`, followed by 6 decode steps with **6/6 top-1 equal** and **worst relative deviation `0.00e+00`**.
- **Wide Tensor-Core prefill (31-token prompt, `n >= 16`):**
  - 37/37 top-1 identical against FP32 CPU oracle (`worst relative deviation 1.99e-02`).
  - Against FP32 CPU oracle over 23 prefilled tokens: **mean `|d nll| = 6.523e-03 nats`** (more accurate than Q8_1 decode's `1.927e-02 nats`).
  - Post-prefill decode: **13/13 top-1 equal** (`worst relative deviation 2.35e-02`).

### 2. Multilingual chat sanity (`tona-server --backend cuda --ctx 8192`)

- **Load:** 1.1 s, 9.52 GB VRAM (100 % VRAM resident, 0.0 GB pinned RAM).
- **French prompt:** fluent two-sentence French answer explaining Rayleigh scattering, character-for-character identical to HIP, terminated cleanly on `</s>` (91 tokens, **99.9 tok/s** decode).
- **Spanish prompt:** fluent Spanish answer explaining Rayleigh scattering, character-for-character identical to HIP (96 tokens, **101.3 tok/s** decode).

### 3. Decode and prefill speed (RTX 4090 `cuda-sm89`, 3 fresh rounds each)

| Prompt length | Prefill median (tok/s) | Prefill spread (min–max) | Decode median (tok/s) | Decode spread (min–max) |
|---|---|---|---|---|
| 561 tokens | **2,868.2 tok/s** | 2,677.3–2,868.6 tok/s | **100.75 tok/s** | 100.62–102.84 tok/s |
| 4462 tokens | **2,650.8 tok/s** | 2,507.4–3,118.4 tok/s | **67.88 tok/s** | 63.87–68.41 tok/s |

Note: At 4462 tokens, rounds 1 and 2 include ~325 ms of host-RAM conversation stashing (`731 MB` FP16 KV) inside `prompt_ms`; pure prefill on round 0 (no prior conversation to stash) reached **3,118.4 tok/s** (`1.43 s` for 4462 tokens).

## Reading against the plan

- Every correctness check met or exceeded expectations (`6/6` and `37/37` top-1 identical to FP32 CPU oracle, `0/27` width diffs, `6.523e-03 nats` wide prefill NLL deviation).
- 512-context decode (`100.75 tok/s`, ~82.6 % of RTX 4090's 1,008 GB/s theoretical weight-read ceiling) and 512/4K prefill (`2,868 / 2,651–3,118 tok/s`) both land squarely inside the planned targets.
