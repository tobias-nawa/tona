# Ministral 3 14B Instruct (Q4_K_M) — HIP bring-up and verification (2026-12-03)

## Plan

- **Decision served:** Verify that `mistral3` (`Ministral-3-14B-Instruct-2512-Q4_K_M.gguf`, 8.24 GB, Apache-2.0) matches the FP32 CPU reference oracle on `hip-gfx1200`, generates fluent multilingual (French and Spanish) chat replies through `tona-server`, and establish baseline 512-token and 4096-token decode and prefill rates on RX 9060 XT (16 GB VRAM).
- **Scope:**
  1. `tona-check` (`TONA_DETERMINISTIC=1`, `--ctx 4096 --ref 6 --widths 42 --prefill 7`) against `Mistral3Oracle` on 9 prompt tokens + 8 generated tokens (~2 min).
  2. `tona-server` (`--backend hip-gfx1200 --ctx 8192`) French and Spanish chat sanity checks + 3 fresh rounds each at ~512 prompt tokens (`561` tokens) and ~4096 prompt tokens (`4462` tokens), `max_tokens = 128`, `temperature = 0.0` (~2 min).
- **Size:** 3 rounds per prompt length is the minimum needed to report median and min/max spread for a bring-up baseline (total GPU wall time ~4 min).
- **Expectation:**
  - CPU vs HIP cross-check: 6/6 top-1 agreement, relative logit deviation <= 3e-2 (Q8_0 activation quantization over 40 layers of Q4_K weights), 0 width/rollback diffs, byte-equal cut invariance, prefill vs decode mean `|d nll| < 1e-4`.
  - Decode rate at 512 context on RX 9060 XT (320 GB/s memory bandwidth, 7.67 GiB weights): theoretical ceiling ~39 tok/s; expected 25–35 tok/s.
  - Prefill at 512 context: > 500 tok/s via `gemm_q` wide path; 4096 context slower due to untiled causal attention kernel (deferred to a follow-up perf PR).
- **Active tooling:** `TONA_DETERMINISTIC=1`, `TONA_GPU_LOCK_HELD=1` (via `scripts/gpu_queue.py`), no profilers or debug dumps enabled.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.59 GiB held by others before the run, 9 % busy before the run
- RAM: 60.5 GiB, 51.8 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: `TONA_GPU_LOCK_HELD=1`
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 4.46, 5.5, 5.62
- CPU use by other programs over 0.5 s: 0.5 % of all threads, swap in use 6.08 GiB
- sandbox: no
- Commit: `3789e984` (base `main` + `feat/ministral3-hip`)
- Quiet check before (2026-12-03 15:35:20): warning (1.59 GiB of 15.9 GiB VRAM held by others; desktop session on shared workstation, measured with 14.3 GiB free VRAM)
- Quiet check after (2026-12-03 15:37:33): warning (1.38 GiB of 15.9 GiB VRAM held by others)

## Results

### 1. CPU reference vs HIP cross-check (`tona-check`)

Model: `<repo>/work/models/ministral-3-14b-instruct-2512-q4_k_m.gguf` (SHA-256 `824e0f3373e69b84f2cae46fdcb9bd1ebc6ab3bfc7acc125d818b7b8178cc613`, 363 tensors, 7.67 GiB).

- **CPU oracle vs HIP (`--ref 6`):** 6/6 top-1 identical, worst relative logit deviation `1.78e-02` (`max |d| = 0.2083`).
- **Widths / rollback / save (`--widths 42`):** 7 passes, 27 rows, **0 not bit-identical**.
- **Cut invariance (`--prefill 7`):** rounds 0, 1, 2 all **state byte-equal**.
- **Prefill vs decode:** 11 tokens prefilled, mean `-log p` `5.93937` vs `5.93937`, mean `|d nll| = 1.52e-07`, max `|d nll| = 5.64e-07`, 0 tokens over `0.01`, followed by 6 decode steps with **6/6 top-1 equal** and **worst relative deviation `0.00e+00`**.

### 2. Multilingual chat sanity (`tona-server --ctx 8192`)

- **Load:** 1.6 s, 9.28 GB VRAM (100 % VRAM resident, 0.0 GB pinned RAM).
- **French prompt** (explain why the sky is blue in two sentences): fluent two-sentence French answer explaining Rayleigh scattering and short blue wavelengths, terminated cleanly on `</s>` (91 tokens, 31.4 tok/s decode).
- **Spanish prompt** (explain why the sky is blue in two sentences): fluent Spanish answer explaining Rayleigh scattering and short blue wavelengths (96 tokens, 32.1 tok/s decode).

### 3. Baseline decode and prefill speed (RX 9060 XT, 3 fresh rounds each)

| Prompt length | Prefill time (s) | Prefill median (tok/s) | Decode median (tok/s) | Decode spread (min–max) |
|---|---|---|---|---|
| 561 tokens | 0.8, 0.7, 0.7 | ~801 tok/s | **31.23 tok/s** | 30.98–31.33 tok/s |
| 4462 tokens | 29.8, 30.0, 29.9 | ~149 tok/s | **20.75 tok/s** | 20.34–20.80 tok/s |

## Reading against the plan

- All correctness gates met or exceeded expectations on the first run (`6/6` top-1 match vs FP32 CPU oracle, `0/27` width diffs, `0.00e+00` post-prefill decode deviation).
- 512-context decode (`31.23 tok/s`) lands squarely in the expected 25–35 tok/s range (~80 % of RX 9060 XT's 320 GB/s bandwidth ceiling for 7.67 GiB weights).
- 4096-context prefill (`~149 tok/s`) confirms the expected bottleneck in the untiled `k_m3_attn_prefill` kernel; tiling causal prefill attention with FlashAttention is the clear follow-up optimization.
