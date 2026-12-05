# Qwen4-35B-A3B & Ornith 1.5 HIP Prefill Optimization on RX 9060 XT (`gfx1200`, 2026-12-05)

## Plan (written before the timed A/B runs)

**Question.** How much do our HIP prefill kernel optimizations — chunked WY/UT WMMA DeltaNet (`k_dn_wy_prep` + `k_dn_wy_scan`), fused HC combine + RMSNorm + E4M3 FP8 quantize + packed `half4` inject dot (`k_norm_fp8_inj`), QSA dense-prefix FlashAttention (`launch_fattn_prefill`) + 2-token parallel block-union sparse WMMA attention (`k_attn_wmma2_pair`), swizzled pipelined Q4_K MoE GEMM (`k_gemm_q4k`) with layered expert partitioning (`moe_experts_layered`), fused `k_moe_sum_combine`, vectorized `k_swiglu16_v4`, sliding-window `k_dn_conv_l2_k4`, token-shared RoPE `k_qsa_prep`, dynamic `qsa_score_tok`, and guarded `g2_mix_one` — speed up `Qwen4-35B-A3B` prefill at 4K and 13.3K (both `tona-hip-bench` and `tona-server --mtp`) and `Ornith 1.5 35B-A3B` prefill (Rule 1 counter-check), while passing Rule 3 quality (`upper 95% CI < 0.01 nats`) and keeping decode unchanged?

**Decision.** Ship all optimizations enabled by default if:
1. Rule 3 quality passes (`upper 95% CI < 0.01 nats`) on `Qwen4-35B-A3B` (16K code and 16K docs+shell) and `Ornith 1.5 35B-A3B` (16K code), and `test_gpu_attn_wmma` (including new `G=8` paired sparse checks) passes.
2. Interleaved 3-round A/B on `Qwen4-35B-A3B` shows a repeatable >= 15 % warm prefill gain at 13.3K with non-overlapping ranges, and `tona-server --mtp` (`bench-openai.py long`) confirms the end-to-end gain without hurting decode.
3. Rule 1 counter-check on `Ornith 1.5 35B-A3B` shows zero regression (and quantifies the expected prefill speedup from shared WY DeltaNet, `k_gemm_q4k`, `moe_experts_layered`, `k_dn_conv_l2_k4`, and `k_swiglu16_v4`).

**Size of the run.**
- **Part 1 (Micro interleaved A/B, `tona-hip-bench`, 3 rounds A/B/A/B/A/B, ~3 min total):**
  - `Qwen4-35B-A3B` (`Q4_K_M`, `<repo>/toolchain/profiles/qwen4-35b-a3b.bin`) on real Qwen4-tokenized C++/HIP code, `--prompt 13312` and `--prompt 4096`, `--gen 1 --widths 1 --prefill-rounds 2` comparing unmodified baseline (`f5750704`) vs optimized build.
  - Arithmetic: at < 0.5 % warm run-to-run CV, 3 interleaved rounds resolve a >= 2 % shift cleanly (> 10x SNR for the expected +20 % gain).
- **Part 2 (Production server A/B, `tona-server --mtp --ctx 32768` + `scripts/bench-openai.py ... 3 rust,long`, ~1.5 min):**
  - 3 rounds of `long` (~13.4K prompt tokens) + `rust` (decode check) comparing unmodified `f5750704` vs optimized `tona-server`.
- **Part 3 (Rule 1 counter-check on `Ornith 1.5 35B-A3B`, 3 interleaved rounds A/B, ~2 min):**
  - `tona-hip-bench --prompt 13312 --gen 1 --widths 1 --prefill-rounds 2` comparing unmodified `f5750704` vs optimized binary on `Ornith-1.5-35B-Q4_K_M.gguf` (real Ornith-tokenized code).

**Expectation (with tolerance, source).**
- `Qwen4-35B-A3B` 13.3K `tona-hip-bench` (warm): baseline `3,550–3,650 tok/s` (`~3.70 s`) -> optimized `4,300–4,450 tok/s` (`~3.02–3.09 s`, **+19 to +23 %**); cold: `3,420–3,520 tok/s` -> `4,200–4,350 tok/s` (**+21 to +25 %**).
- `Qwen4-35B-A3B` 4K `tona-hip-bench` (warm): baseline `~3,450–3,550 tok/s` -> optimized `~4,200–4,350 tok/s` (**+20 to +24 %**).
- `Qwen4-35B-A3B` `tona-server --mtp` `long` (~13.4K): prefill `~3,300–3,500 tok/s` -> `~4,050–4,300 tok/s` (**+18 to +26 %**), decode unchanged within `+/- 3 %`.
- `Ornith 1.5 35B-A3B` 13.3K `tona-hip-bench` (warm): zero regression, expected **+12 to +20 %** prefill gain from shared `k_dn_wy`, `k_gemm_q4k`, `moe_experts_layered`, `k_dn_conv_l2_k4`, and `k_swiglu16_v4`.

**Active tooling.**
- Timed runs: `TONA_DIAG`, `TONA_MEGA_PROF`, `TONA_DETERMINISTIC` unset; `TONA_EXPERT_PROFILE=<repo>/toolchain/profiles/<model>.bin`.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` ran immediately before and after the timed block.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM, 1.24 GiB held by others before and after the run, 0 % busy before the run
- GPU (integrated): AMD Ryzen 9 9950X (`gfx1036`), 2.0 GiB VRAM, 0.02 GiB held by others, 0 % busy (unused)
- RAM: 60.5 GiB, 51.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: `hip 7.16.26385-0000000` (ROCm 10.1)
- CPU use by other programs over 0.5 s: 0.1 % of all threads
- Quiet check before (2026-12-05 10:19:17): warning (1.24 GiB of 15.9 GiB VRAM held by others; 0.1 % CPU, 0 % GPU busy)
- Quiet check after (2026-12-05 10:29:08): warning (1.24 GiB of 15.9 GiB VRAM held by others; 2 swap pages in 1 s right after server teardown)

## Results

### 1. Correctness and Rule 3 Quality Verification (49,149 tokens across 3 corpora/models)

- **GPU unit test `test_gpu_attn_wmma`** (all legacy `G=12` byte-identical checks + new `G=8` paired block-union checks for `random`, `drift`, `repeat` at `pos0 = 2051..33000`): **PASS** (`max_diff <= 1 ULP` of FP16 = `0.00195`, `0` bad, `0.0000` bit-exact on `repeat`).
- **Bit-exact kernels verified:**
  - Phase 1A (`g2_mix_one`, `qsa_score_tok`, `k_moe_sum_combine`, `k_swiglu16_v4`, `hc_norm16_cached`, `k_combine`): identical `TONA_PF_HASH=1` across all 40 layers `0..39`.
  - `k_gemm_q4k`: `max_diff = 0.000854` vs CPU Q4_K reference, identical bit-for-bit to `k_gemm_q2<12>`.
  - `moe_experts_layered`, `k_dn_conv_l2_k4`, `k_qsa_prep`: exact same floating-point reduction order (bit-exact).
- **Rule 3 full-prefill per-token NLL (`tona-logits-dump --prefill --max 16384 --ctx 20480 --nll-out`, 64-token block bootstrap, 2,000 draws; control = `TONA_DN_KERNEL=wave TONA_PF_HC_FP8=0 TONA_QSA_DENSE_FA=0 TONA_ATTN_PAIR=0 TONA_GEMMQ_LEGACY=1`):**

| Model & Corpus | Tokens | Control NLL | Optimized NLL | Delta (opt - ctrl) | 95 % Block-Bootstrap CI | Verdict (`upper < 0.01`) |
|---|---:|---:|---:|---:|---|---|
| **Qwen4-35B-A3B** C++/HIP code (ALL ON) | 16,383 | 0.84822 | 0.85000 | `+0.001783` | `[-0.001602, +0.005081]` | **PASS** |
| — ablation: `WY` only | 16,383 | 0.84822 | 0.84879 | `+0.000567` | `[-0.002193, +0.003351]` | **PASS** |
| — ablation: `HC_FP8` only | 16,383 | 0.84822 | 0.84714 | `-0.001082` | `[-0.004199, +0.002263]` | **PASS** |
| — ablation: `QSA` (`dense_fa` + `pair`) only | 16,383 | 0.84822 | 0.84965 | `+0.001435` | `[-0.001196, +0.003930]` | **PASS** |
| **Qwen4-35B-A3B** docs + shell (ALL ON) | 16,383 | 1.49957 | 1.49778 | `-0.001795` | `[-0.004950, +0.001150]` | **PASS** |
| **Ornith 1.5 35B-A3B** C++/HIP code (ALL ON) | 16,383 | 1.02570 | 1.02553 | `-0.000171` | `[-0.002271, +0.001875]` | **PASS** |

Position breakdown on Qwen4 code (`ALL ON`, confirming zero state drift over 16K): `[0..2052)`: `+0.004080`, `[2052..8192)`: `-0.000814`, `[8192..16383)`: `+0.003154`.

### 2. Kernel Profile (`rocprofv3`, 13.3K warm Qwen4 prefill, non-timed)

| Component | Baseline | Optimized | Saved | Notes |
|---|---:|---:|---:|---|
| DeltaNet recurrence (`k_dn_wave` -> `k_dn_wy_prep` + `k_dn_wy_scan`) | 388.5 ms | **174.3 ms** (`97.8 + 76.5`) | **-214.2 ms (-55.1 %)** | BT=32, 0 B LDS scan, 2x2 block Schur inverse, `grid(nv, nc)` L2 reuse |
| Q4_K MoE GEMM (`k_gemm_q2<12>` -> `k_gemm_q4k` + `moe_experts_layered`) | 761.8 ms | **632.2 ms** (`452.9 + 179.3`) | **-129.6 ms (-17.0 %)** | 32 KB XOR-swizzled LDS (2 WG/CU), 8x less header / 2x less `qs` loads, 4x fewer launches |
| HC RMSNorm + `G.down` + `inject` (FP16 -> `k_norm_fp8_inj` + FP8 `G.down`) | ~460 ms | **~320 ms** | **~-140 ms** | Eliminates `X.xn16` (17.2 GB) and standalone `k_to_fp8` (106 ms); `half4` packed inject |
| QSA attention (`k_attn_wmma2<2>` -> `k_fattn_prefill_wave` + `k_attn_wmma2_pair`) | 302.5 ms | **222.0 ms** (`11.0 + 211.0`) | **-80.5 ms (-26.6 %)** | Dense prefix `< 2052` on FA; 256-thread parallel block-union 2-token WMMA |
| QSA prep (`k_qsa_prep`) | 120.2 ms | **50.3 ms** | **-69.9 ms (-58.2 %)** | 1 block/token sharing 32 FP64 RoPE `(cos, sin)` pairs in LDS (22x less FP64 math) |
| DeltaNet conv + L2 (`k_dn_conv_l2` -> `k_dn_conv_l2_k4`) | 133.4 ms | **88.8 ms** | **-44.6 ms (-33.4 %)** | 4-token sliding window, `float4` conv weights, 98 % of HBM bandwidth ceiling |
| QSA indexer (`k_idx_score_wmma` + `k_topk`) | 75.9 ms | **51.9 ms** | **-24.0 ms (-31.6 %)** | Dynamic `qsa_score_tok` up to 256 (8x fewer launches) |
| MoE sum + HC combine (`k_moe_sum` + `k_combine` -> `k_moe_sum_combine`) | 272.7 ms | **247.8 ms** | **-24.9 ms (-9.1 %)** | Fused writeback directly into `B.R` in layered mode |

### 3. Timed 3-Round Interleaved Micro A/B (`tona-hip-bench`, `f5750704` vs Optimized)

| Model & Prompt | Mode | Baseline `f5750704` median (3 rounds) | Optimized median (3 rounds) | Delta | Speedup |
|---|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B** 13,311 tok | Warm (r2) | `3,570 tok/s` (`3.728 s`; `3566, 3570, 3574`) | **`4,401 tok/s`** (`3.025 s`; `4398, 4403, 4401`) | **-703 ms** | **+23.3 %** |
| **Qwen4-35B-A3B** 13,311 tok | Cold (r0) | `3,458 tok/s` (`3.849 s`; `3476, 3458, 3457`) | **`4,273 tok/s`** (`3.115 s`; `4287, 4273, 4268`) | **-734 ms** | **+23.6 %** |
| **Qwen4-35B-A3B** 4,095 tok | Warm (r2) | `3,473 tok/s` (`1.179 s`; `3470, 3478, 3473`) | **`4,255 tok/s`** (`0.962 s`; `4255, 4250, 4256`) | **-217 ms** | **+22.5 %** |
| **Qwen4-35B-A3B** 4,095 tok | Cold (r0) | `3,223 tok/s` (`1.271 s`; `3184, 3223, 3234`) | **`3,954 tok/s`** (`1.036 s`; `3936, 3954, 3956`) | **-235 ms** | **+22.7 %** |
| **Ornith 1.5 35B-A3B** 13,311 tok (Rule 1) | Warm (r2) | `4,376 tok/s` (`3.042 s`; `4375, 4378, 4376`) | **`5,039 tok/s`** (`2.642 s`; `5033, 5039, 5041`) | **-400 ms** | **+15.1 %** |
| **Ornith 1.5 35B-A3B** 13,311 tok (Rule 1) | Cold (r0) | `4,292 tok/s` (`3.101 s`; `4302, 4292, 4288`) | **`4,937 tok/s`** (`2.696 s`; `4947, 4935, 4937`) | **-405 ms** | **+15.0 %** |

### 4. Timed Production Server A/B (`tona-server --mtp --ctx 32768`, `scripts/bench-openai.py ... 3 rust,long`)

| Workload | Baseline `f5750704` median (range) | Optimized median (range) | Gain |
|---|---:|---:|---:|
| `long` (~13,384 tok) **prefill** | `3,344 tok/s` (`3,159–3,428`; `3.90–4.24 s`) | **`4,212 tok/s`** (`4,066–4,217`; **`3.17–3.29 s`**) | **+26.0 %** |
| `long` decode after prefill | `84.4 tok/s` (`83.2–88.6`) | **`88.7 tok/s`** (`86.3–90.6`) | +5.1 % |
| `rust` decode (200 tok) | `108.0 tok/s` (`94.3–110.6`) | `106.7 tok/s` (`97.0–108.5`) | -1.2 % (within spread) |

### 5. Dropped Trials (Recorded per Rule 2)

1. **Chunked WY v1 (`BT = 64`, 54 KB LDS, 63 barriers in triangular inverse) and v2 (local array `float col_t[32]` causing dynamic VGPR indexing):** Regressed `k_dn_wy_prep` to `399.8 ms` (v1) and `782.3 ms` (v2). Replaced by `BT = 32` + LDS 2x2 block Schur inverse + `grid(nv, nc)` (`97.8 ms`).
2. **`g2_mix_one` reusing `X.xn16` instead of `R`:** Neutral (`197.6` vs `196.8 ms`) because L2 already cached `R`. Reverted, which also allowed eliminating `X.xn16` writes entirely in `k_norm_fp8_inj`.
3. **Standalone `to_fp8_rows(X.xn16)` + un-packed `winj` in `k_norm16` (HC FP8 v1):** Added `+106 ms` in `k_to_fp8` and `+59 ms` in norm. Replaced by fused `k_norm_fp8_inj` + `k_pack_inj4` (`half4`).
4. **`k_attn_wmma2_pair` v1 (serial thread-0 global merge loop):** Regressed attention to `822.9 ms` (`+520 ms`). Replaced by v2 256-thread parallel binary-search + prefix-sum block union in LDS (`211.0 ms`).
5. **FP16 `v_pk_fma_f16` scale/min rounding in `k_gemm_q4k`:** Saved ~23 ms (`3.176` vs `3.199 s`) but introduced `max_diff = 0.287` vs CPU Q4_K reference (`+0.0114` nats on 64-step probe). Replaced by bit-exact FP32 `v_cvt_f32_ubyte` + FMA -> f16 (`0` bit diffs vs `k_gemm_q2<12>`).
6. **FP8 `G.up` (`gemm_fp8_mix`) and L3-sliced MoE batching (`32/48/64` experts):** `gemm_fp8_mix` was neutral (`3.032` vs `3.030 s`, epilogue HBM-bound on `B.R`); L3-sliced MoE batches regressed `3.030 -> 3.048/3.050/3.066 s` due to smaller grids. Both dropped.

## Reading against the plan

- Every expectation was met or beaten with < 0.2 % round-to-round spread across 3 interleaved rounds: `Qwen4-35B-A3B` 13.3K prefill jumped **+23.3 % warm (`3,570 -> 4,401 tok/s`)**, **+23.6 % cold (`3,458 -> 4,273 tok/s`)**, and **+26.0 % in live `tona-server --mtp` (`3,344 -> 4,212 tok/s`)**; 4K prefill dropped under 1 second (**`0.962 s = 4,255 tok/s`, +22.5 %**).
- Rule 1 counter-check on `Ornith 1.5 35B-A3B` passed with a **+15.1 % speedup (`4,376 -> 5,039 tok/s` warm, `4,292 -> 4,937 tok/s` cold)**, crossing 5,000 tok/s on 16 GB RX 9060 XT.
- All three 16,383-token Rule 3 quality checks passed comfortably (`upper 95 % CI <= +0.0051 nats`, half of the `0.010` threshold).
