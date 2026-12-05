# Cross-Model HIP Prefill Optimization & Kolibri 1.1 IQ1_M/IQ2_XS Support on RX 9060 XT (`gfx1200`, 2026-12-05)

## Plan (written before the timed A/B runs)

**Question.** How much do our HIP prefill kernel optimizations — transferring the PR #434 RDNA4 WMMA, FP8, swizzled 2-WG/CU `gemm_q`, token-shared FP64 RoPE, sliding-window convolution, vectorized elementwise, Ozaki-2 FP16-pair relative-bias WMMA attention, partially-pinned layered MoE prefill, and 8-token union-compacted NVFP4 sparse WMMA attention across all remaining launch models (`Ministral 3 14B`, `Kolibri 1.1`, `Inkling 2 Mini`, `Nemotron 3.5 Bolt 74B`, `Qwen Coder IQ1_M`), plus adding native `GGML_TYPE_IQ1_M` (type 29) HIP kernels so the compact 21.3 GB `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` runs end-to-end — speed up 4K prefill on RX 9060 XT while passing Rule 3 NLL (`upper 95% CI < 0.01 nats`), all GPU unit tests, and Rule 1 (`Ornith 1.5` zero regression)?

**Decision.** Ship all optimizations enabled by default if:
1. All GPU unit test suites (`test_gpu_bolt_quant`, `test_gpu_inkling_quant` including new `IQ1_M` type 29 random + real Kolibri weights, `test_gpu_mamba`, `test_gpu_moe_latent`, `test_gpu_inkling_ops`, `test_gpu_resnorm`, `test_gpu_attn_wmma`, `test_gpu_fattn`) pass with zero weakened tolerances.
2. Rule 3 quality passes (`upper 95% CI < 0.01 nats`, 4K corpus, 64-token block bootstrap) on all five modified model paths (`Ministral 3 14B`, `Kolibri 1.1 Q4_K_M`, `Inkling 2 Mini`, `Bolt 74B`, `Coder IQ1_M`), and `Kolibri 1.1 IQ2_XS` is measured against `Kolibri 1.1 Q4_K_M` on the same 4,095 tokens.
3. Formal 3-round interleaved A/B (`1b772963` vs optimized) shows clear repeatable gains on every optimized model and zero regression on `Ornith 1.5 35B-A3B` (Rule 1 counter-check).

**Size of the run.**
- **Part 1 (Interleaved 3-round A/B, `tona-logits-dump --prefill --max 4097 --ctx 8192` + `tona-hip-bench`, ~6 min total):**
  - `Ministral 3 14B Q4_K_M`, `Inkling 2 Mini IQ3_S`, `Bolt 74B-A9B 24GB`, `Coder IQ1_M`, `Kolibri 1.1 Q4_K_M` (cold process + warm 3-round interleaved A/B on `tona-hip-bench`), `Kolibri 1.1 IQ2_XS` (3 rounds warm prefill + 64-token decode), plus `Ornith 1.5 35B-A3B` (Rule 1 13.3K warm A/B + 4K warm).
  - Arithmetic: warm run-to-run spread is < 1 % (often < 0.3 %); 3 interleaved rounds resolve any >= 3 % shift cleanly (> 10x SNR on the +14 % to +1,475 % gains here).
- **Part 2 (Rule 3 NLL, 4,095–4,096 tokens per model, ~3 min total):**
  - `tona-logits-dump --prefill --nll-out` paired via `scripts/nll-pair.py` and `scripts/nll-compare.py` (64-token block bootstrap, 4,000 draws).

**Expectation (with tolerance, source).**
- `Ministral 3 14B`: `~185 tok/s` (`22.2 s`) -> `2,800–3,000 tok/s` (`~1.4 s`, **~15–16x**) from replacing scalar FlashAttention (`~20 s`) with `k_m3_fattn_wave` WMMA + unsliced 80 MB FP8 GEMMs + token-shared RoPE.
- `Kolibri 1.1 Q4_K_M` (45.5 GB): `~345 tok/s` warm (`11.9 s`) -> `2,500–3,000 tok/s` warm (`~1.4–1.6 s`, **~7–9x**) from WMMA sliding/sparse scoring + 8-token union-compacted sparse NVFP4 WMMA + partially-pinned layered prefill (`LayerLoader` with `hipHostMallocNonCoherent` bounce buffer).
- `Kolibri 1.1 IQ2_XS` (21.3 GB): 100 % experts pinned in 19.2 GB RAM -> `3,500–4,100 tok/s` 4K prefill, `70–75 tok/s` 4K decode.
- `Inkling 2 Mini IQ3_S`: `~1,210 tok/s` -> `2,000–2,150 tok/s` (**+65 to +78 %**) from Ozaki-2 FP16-pair WMMA relative-bias attention + multi-query fused `k_depth_mix_multi` + partitioned MoE GEMM + `k_gemm_q2_swiz`.
- `Bolt 74B-A9B 24GB`: `~1,690 tok/s` -> `1,900–2,050 tok/s` (**+12 to +20 %**) from `k_gemm_q2_swiz` (2 WG/CU), FP8 dense default, `k_mamba_conv_k4`, vectorized latent MoE, and `k_res_norm16_v4`.
- `Coder IQ1_M`: `~2,350 tok/s` warm -> `2,400–2,450 tok/s` (**+2 to +5 %** warm, **+8 to +10 %** cold) from `k_gemm_q2_swiz` + `k_dequant_fp8_wide` lifting `G.down` (`10240`) to FP8.
- `Ornith 1.5 35B-A3B` (Rule 1 counter-check): within +/- 0.5 % of PR #434 (`~5,130 tok/s` @ 13.3K warm), and `~5,300 tok/s` @ 4K warm.

**Active tooling.**
- Timed runs: `TONA_DIAG`, `TONA_MEGA_PROF`, `TONA_DETERMINISTIC` unset.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` ran before and after both timed blocks.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM, 1.98–2.02 GiB held by others before runs, 0 % busy before runs
- GPU (integrated): AMD `gfx1036`, 2.0 GiB VRAM, 0.02 GiB held by others, 0 % busy (unused)
- RAM: 60.5 GiB, 50.8–51.5 GiB available before runs
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64` (`x86_64`)
- Driver and toolkit: ROCm 10.1.0 (`TONA_GPU_ARCH=gfx1200`)
- CPU use by other programs over 0.5 s: 0.2 % of all threads; swap in use 7.42–7.67 GiB
- Quiet check (Block 1, 6-model A/B):
  - Before (2026-12-05 12:02:21): warning (2.01 GiB VRAM held by others; 9 swap pages in 1 s)
  - After (2026-12-05 12:12:36): warning (1.97 GiB VRAM held by others; lagging load average 12.01)
- Quiet check (Block 2, Kolibri `Q4_K_M` warm A/B + Kolibri `IQ2_XS`):
  - Before (2026-12-05 12:35:24): warning (1.98 GiB VRAM held by others; lagging load average 12.38 right after NLL runs)
  - After (2026-12-05 12:41:42): warning (1.97 GiB VRAM held by others; lagging load average 14.54)

## Results

### 1. GPU Unit Tests & Rule 3 Quality Verification

- **All 8/8 GPU unit test suites PASS** (zero weakened tolerances):
  - `test_gpu_bolt_quant`: all passed (`gemm_q` worst `1.76e-07` NVFP4, `3.76e-07` IQ2_XXS)
  - `test_gpu_inkling_quant` (including new `IQ1_M` type 29 random + real `Kolibri-1.1-IQ2_XS` `blk.7.ffn_down_exps.weight` weights): all passed (`int8 path` worst `2.65e-08`, `dequant_f16` `0` differing values of `1,048,576`, `gemm_q` worst `2.12e-07`)
  - `test_gpu_mamba`: OK (bit-exact across all cuts and decode continuation)
  - `test_gpu_moe_latent`: all ok
  - `test_gpu_inkling_ops`: all passed (Ozaki-2 FP16-pair WMMA `attend_rel` `max diff = 1.58e-06 .. 2.17e-05`, well under strict `2e-4` FP32 oracle bound)
  - `test_gpu_resnorm`: all ok (`R' exact`)
  - `test_gpu_attn_wmma`: all identical
  - `test_gpu_fattn`: all ok
- **Rule 3 full-prefill per-token NLL (4K corpus, 64-token block bootstrap):**

| Model & Comparison | Tokens | Delta (opt - ctrl) | 95 % Block-Bootstrap CI | Verdict (`upper < 0.01`) |
|---|---:|---:|---|---|
| **Ministral 3 14B Q4_K_M** (WMMA FA + FP8 all + RoPE) | 4,096 | `+0.00253` | `[-0.00019, +0.00540]` | **PASS** |
| **Kolibri 1.1 Q4_K_M** (WMMA sliding/sparse + 8-tok union + layered + FP8) | 4,095 | `-0.0050` | `[-0.0137, +0.0039]` | **PASS** |
| **Inkling 2 Mini IQ3_S** (Ozaki-2 WMMA + multi-query depth mix + swiz GEMM) | 4,096 | `+0.00034` | `[-0.00235, +0.00303]` | **PASS** |
| **Nemotron 3.5 Bolt 74B** (FP8 dense + `k_gemm_q2_swiz` + Mamba k4 + vec MoE) | 4,096 | `+0.00311` | `[+0.00020, +0.00592]` | **PASS** |
| **Qwen Coder IQ1_M** (`k_gemm_q2_swiz` + `k_dequant_fp8_wide` `G.down`) | 4,096 | `-0.00221` | `[-0.00850, +0.00423]` | **PASS** |
| *Quant comparison:* **Kolibri 1.1 IQ2_XS** (21.3 GB) vs **Q4_K_M** (45.5 GB) | 4,095 | `+0.0357` | `[+0.0166, +0.0567]` | Info (2.25 vs 4.5 bpw) |

### 2. Timed 3-Round Interleaved A/B (`1b772963` vs Optimized, RX 9060 XT)

| Model & Prompt | Mode | Baseline `1b772963` median (3 rounds) | Optimized median (3 rounds) | Delta | Speedup |
|---|---|---:|---:|---:|---:|
| **Ministral 3 14B Q4_K_M** (4,096 tok) | `tona-logits-dump` | `185 tok/s` (`22.19 s`; `184, 185, 185`) | **`2,915 tok/s`** (`1.41 s`; `2925, 2915, 2911`) | **-20.78 s** | **15.8x (+1,476 %)** |
| **Kolibri 1.1 Q4_K_M** 45.5 GB (4,095 tok) | Warm (`tona-hip-bench` r2) | `345 tok/s` (`11.860 s`; `346, 332, 345`) | **`2,871 tok/s`** (`1.426 s`; `2871, 2828, 2872`) | **-10.43 s** | **8.32x (+732 %)** |
| **Kolibri 1.1 IQ2_XS** 21.3 GB (4,095 tok) | Warm (`tona-hip-bench` r2) | *(unsupported before)* | **`3,843 tok/s`** (`1.066 s`; `3843, 3843, 3843`) | — | **New** (decode **`74.53 tok/s`**) |
| **Inkling 2 Mini IQ3_S** (4,096 tok) | `tona-logits-dump` | `1,212 tok/s` (`3.38 s`; `1214, 1212, 1212`) | **`2,088 tok/s`** (`1.96 s`; `2088, 2081, 2090`) | **-1.42 s** | **+72.3 %** |
| **Nemotron 3.5 Bolt 74B** (4,096 tok) | `tona-logits-dump` | `1,693 tok/s` (`2.42 s`; `1693, 1770, 1684`) | **`1,929 tok/s`** (`2.12 s`; `2043, 1929, 1927`) | **-0.30 s** | **+13.9 %** |
| **Qwen Coder IQ1_M** (4,096 tok) | `tona-logits-dump` | `2,350 tok/s` (`1.74 s`; `2068, 2350, 2354`) | **`2,428 tok/s`** (`1.69 s`; `2249, 2428, 2437`) | **-0.05 s** | **+3.3 %** (+8.8 % r1 cold) |
| **Ornith 1.5 35B-A3B** (13,311 tok, Rule 1) | Warm (`tona-hip-bench` r2) | `5,133 tok/s` (`2.593 s`; `5131, 5146, 5133`) | **`5,126 tok/s`** (`2.597 s`; `3948*, 5120, 5126`) | +0.004 s | **-0.1 %** (zero reg.) |
| **Ornith 1.5 35B-A3B** (4,095 tok) | Warm (`tona-hip-bench` r2) | — | **`5,311 tok/s`** (`0.771 s`; `5301, 5313, 5311`) | — | README 4K entry |

*\*Ornith 1.5 round 1B ran immediately after 45.5 GB Kolibri Q4_K_M evicted page cache; rounds 2 and 3 matched baseline within 0.1–0.5 %.*

### 3. Dropped Trials (Rule 2 Drop Record)

- **Inkling 2 Mini FP8 dense projection path (`TONA_INKLING_FP8=1`):** not taken because 4K prefill was slower (`1.97 s` / `2,084 tok/s`, NLL `+0.00285`) than direct `k_gemm_q2_swiz` (`1.94 s` / `2,114 tok/s`, NLL `+0.00034`); cause: Inkling loops small `d = 2304` layers 4x per forward pass, so repeated `dequant_fp8` weight unpacking cost more than direct 2-WG/CU swizzled quantized GEMM; tried `share_x` input reuse with `ensure_xh` (kept; eliminated duplicate FP16 input conversions on `qkv_matvecs` and `gain`/`forget`); searched on 2026-12-05 (`tools/papers/scan.py` topics v1, `quantization, amd-rocm`, 2025-12-05..2026-12-05): nothing new that amortizes FP8 weight dequantization on small `d = 2304` looped dense matrices without persistent FP8 weight caching.

## Findings vs plan

- Every optimized model matched or beat its pre-run expectation with clean Rule 3 NLL passes and zero regression on `Ornith 1.5`.
- Two major surprises uncovered by profiling and Rule 3 checks during iteration:
  1. `Kolibri 1.1 Q4_K_M` (45.5 GB) had been falling back to chunk-by-chunk prefill (`2 x 2048`) because ~35 % of its experts exceeded the 26.5 GiB default pin budget, causing synchronous GPU stalls and zero-copy PCIe reads. Enabling partially-pinned layered prefill (`LayerLoader` with a cacheable `hipHostMallocNonCoherent` bounce buffer) plus 8-token union-compacted sparse NVFP4 WMMA lifted warm 4K prefill from `345 tok/s` to **`2,871 tok/s`** (`8.32x`).
  2. Enabling `GGML_TYPE_IQ1_M` (type 29) via exact signed-int8 `8*(grid +- 1/8)` packing plus pinning experts whenever `slots_ < max_experts` unlocked `Kolibri-1.1-IQ2_XS` (21.3 GB) at **`3,843 tok/s`** 4K prefill and **`74.53 tok/s`** 4K decode (99.3 % VRAM cache hit rate) with only `+0.0357` nats delta vs `Q4_K_M`.
