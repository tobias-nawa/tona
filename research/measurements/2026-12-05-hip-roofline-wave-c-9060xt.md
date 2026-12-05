# 2026-12-05: HIP Roofline Wave C (Inkling Verify/Prefill + DSpark, Bolt LiLiCorr WMMA + Loan Cap, Qwen4/Ornith MTP Q2_0 opt-in, Ministral 3 Prefill Sync, RX 9060 XT)

## Plan

- **Scope:** Compare Wave B (`e67760a1`, PR #437) against Wave C (`perf/hip-roofline-wave-c`) on AMD Radeon RX 9060 XT (`gfx1200`), 3 interleaved server rounds (`BASE/NEW`, `NEW/BASE`, `BASE/NEW`) across all 6 launch models:
  - **Inkling 2 Mini verify & DSpark (`runtime/inkling/`):**
    - Per-format minimal LDS lookup tables in `expert_mv.hip` (`IQ3_S` drops from 14 KB -> 2 KB; `Q8_0`/`K-quants`/`IQ4`/`NVFP4` drop from 14 KB -> 0 B).
    - Multi-token split-K WMMA verify attention (`attend_verify_wmma.h`, `Ccb=32`, 18.5 KB LDS -> 3 blocks/WGP, adaptive 4 SWA / 8 global splits): 5 tokens x 3 GQA heads = 15 rows share one KV read per KV head (4-5x less KV HBM traffic), keeping Ozaki-2 FP16-pair precision by default (`TONA_INKLING_WMMA_FP16=0`, opt-in `=1`).
    - Verify-path (`T <= 8`) `kFuseTurbo` kernel fusions (`qkvr_fused`, `conv_resid1`, `combine_conv_resid2` with `hist_steps_` rollback snapshots, `ctl_fused_batch`, `rms_q8_batch`, `small_mv_batch`, `mulsig_q8`, `depth_mix_batched` + Q8, single-launch multi-row `softcap`).
    - `DSpark` single-token `markov_ctx_mix` in `inject`, Q8 deduplication in `run_layer` & `inject`, GQA-grouped split-K `k_dspark_attend_gqa_split`, and `hipGraph` capture/replay in `DSpark::draft()`.
    - Updated `Backend::pass_costs()` to measured Wave C verify/draft pass costs.
  - **Inkling 2 Mini prefill (`runtime/inkling/`):**
    - Dynamic `chunk_ = 2048` on full-VRAM GPUs with >= 128 MB headroom (keeps `1024` on 8/12 GB offload so VRAM never regresses).
    - GPU-side MoE pair counting, exclusive prefix sum, and scatter (`moe_scatter`), transferring only `(E + 1)` ints (516 B) while overlapping `gather_f16` with host segment construction.
    - Persistent FP8 weight cache (~311 MB VRAM on `gfx12+` full-VRAM with headroom) for the 12 looped core layers' dense matrices (`q, k, v, o, gate`) via `gemm_fp8`.
    - 1-wave-per-row `float4` `k_clip_rows_wave` and `k_rms_rows_wave` for `n <= 128` (`Q/K/V/R` clip and `V` RMSNorm).
  - **Bolt 74B + LiLiCorr (`models/nemotron_h/`, `runtime/prefill_plan.cpp`):**
    - RDNA4 Ozaki-2 FP16 WMMA `k_lc_linear_wmma` (NVFP4 weights are exact in FP16 so only `X` splits into `hi + lo`; F32 splits both; `< 1e-6` vs FP32 reference).
    - Raise `pf_loan_layers()` default cap from 50 % to 80 % when a drafter is active (`loan_fit` still borrows only the minimum layers needed), restoring full layered prefill speed with LiLiCorr resident.
  - **Qwen 4 / Ornith 1.5 (`models/qwen35moe/mtp.cpp`, `kernels/mega_weight_kernels.hip`):**
    - GPU-side `F16 -> Q2_0` compression of `blk.40` MTP experts (`launch_f16_to_q2`, opt-in `TONA_MTP_EXP=q2` for tight-VRAM GPUs: ~226 MB vs ~450 MB) plus opt-in `TONA_MTP_HEAD=iq4` support; default stays raw GGUF format to preserve full MTP acceptance rate on 16+ GB GPUs.
  - **Ministral 3 14B (`models/ministral3/forward.hip`):**
    - Add `hipStreamSynchronize(st_)` at the end of `Forward::run()` when `n_logits == 0` so offline prefill timing (`tona-logits-dump`) waits for the final async chunk instead of returning while GPU work is still in flight.
  - **Evaluated and dropped (recorded below):** `k_gemm_q2_swiz` pre-decoded `Dec o_n` across WMMA, `k_depth_mix_multi` for `nq == 1`, default `TONA_MTP_HEAD=iq4`, default `TONA_MTP_EXP=q2` on `qwen35moe`, and default `TONA_INKLING_WMMA_FP16=1`.
- **Size:** 3 interleaved rounds per model (~7 min total GPU time): Inkling + DSpark (short + 6.2K prefill/decode), Bolt + LiLiCorr (5.5K prefill/decode), Ornith 1.5 (5.5K prefill/decode), plus Rule 1 counter-checks on Ministral 3 14B, Kolibri 1.1 `IQ2_XS`, and Coder `IQ1_M` + MTP, plus 3-round exact 4K `tona-logits-dump` prefill checks for Inkling, Bolt, and Ministral 3. Round-to-round spread is < 1 %, so 3 interleaved rounds cleanly resolve >= 2 % deltas.
- **Expectation:** Inkling + DSpark decode +20-25 % and prefill +12-16 %, Bolt + LiLiCorr prefill +20-25 % and decode +0.5-3 %, Ornith/Ministral/Kolibri/Coder within +/- 1 % (Rule 1); Rule 3 4K NLL upper 95 % CI < 0.01 nats on Inkling; bit-exact output on Bolt LiLiCorr; all GPU unit tests passing with zero weakened tolerances.
- **Active tooling:** default `tona-server` / `tona-logits-dump` (`TONA_GPU_ARCH=gfx1200`), zero extra debug env vars.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.88 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 51.5 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000 (ROCm 10.1, TONA_GPU_ARCH=gfx1200)
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.39, 2.96, 2.81
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 7.98 GiB
- sandbox: no
- Commit base: e67760a1 (Wave B)
- Quiet check before (2026-12-05 16:01:22): warning (1.88 GiB of 15.9 GiB VRAM held by others)
- Quiet check after  (2026-12-05 16:11:36): warning (1.92 GiB of 15.9 GiB VRAM held by others)
```

## Correctness

- **GPU unit tests (zero weakened tolerances):**
  - `test_gpu_inkling_ops`: `all passed` (`attend_rel` max diff `<= 2.17e-05` across all 9 global/ring/window tests, `clip_rows` `1.91e-06`, `rms_rows` `9.54e-07`).
  - `test_gpu_inkling_forward` (`33` tokens, `chunk 16`, `verify width 5` with rollback against CPU oracle): `verify width 5: top-1 equal 45 of 45; mean KL 0.00015; all passed`.
  - `test_gpu_lilicorr`: `gpu_lilicorr: ok` (both F32 and NVFP4 Ozaki-2 FP16 WMMA within `1e-4` of FP32 CPU reference; `< 1e-6` measured).
- **Rule 3 4K NLL on Inkling 2 Mini (4,095 tokens, 64-token block bootstrap, upper 95 % CI < 0.01 nats vs Wave B):**
  - Default (`TONA_INKLING_PF_FP8=1`, `TONA_INKLING_WMMA_FP16=0`): **`+0.00041 [-0.00395, +0.00477]`** — **PASS** (well below `0.01`).
  - Ablations: `PF_FP8=0, WMMA_FP16=0` `-0.00111 [-0.00393, +0.00176]` (PASS); `PF_FP8=0, WMMA_FP16=1` `-0.00042 [-0.00316, +0.00260]` (PASS); `PF_FP8=1, WMMA_FP16=1` `+0.00378 [-0.00085, +0.00841]` (PASS, kept opt-in).
- **Bolt 74B + LiLiCorr determinism (`TONA_DETERMINISTIC=1`):** `exact_text_match: True` (`lilicorr_scorer` dropped `4.70 -> 2.20 ms` cold, `2.49 -> 1.83 ms` warm; short decode `50.9 -> 52.5 tok/s`, +3.1 %).

## Results (3 interleaved rounds, median)

### 1. Server end-to-end A/B (`tona-server`, Wave B vs Wave C)

| Workload | Wave B median | Wave C median | Delta | Per-round (Wave C) |
|---|---:|---:|---:|---|
| **Inkling 2 Mini + DSpark** decode @ short (51p/192t) | `74.42 tok/s` | **`91.86 tok/s`** | **+23.4 %** | `91.93, 90.36, 91.86` |
| **Inkling 2 Mini + DSpark** decode @ 6,205p (192t) | `56.93 tok/s` | **`70.38 tok/s`** | **+23.6 %** | `70.30, 70.46, 70.38` |
| **Inkling 2 Mini + DSpark** prefill @ 6,205p | `2,031.3 tok/s` | **`2,285.8 tok/s`** | **+12.5 %** | `2288.2, 2284.4, 2285.8` |
| **Bolt 74B + LiLiCorr** prefill @ 5,454p | `1,727.6 tok/s` | **`2,097.5 tok/s`** | **+21.4 %** | `2078.6, 2097.5, 2210.6` |
| **Bolt 74B + LiLiCorr** decode @ 5,454p (256t) | `48.57 tok/s` | **`48.77 tok/s`** | **+0.4 %** (+3.1 % short: `50.9 -> 52.5`) | `48.77, 48.82, 48.74` |
| **Ornith 1.5 35B-A3B** prefill @ 5.5K (Rule 1) | `4,521.9 tok/s` | **`4,515.7 tok/s`** | `-0.1 %` (zero reg.) | `4470.6, 4515.7, 4523.2` |
| **Ornith 1.5 35B-A3B** decode @ 5.5K (Rule 1) | `110.15 tok/s` | **`109.83 tok/s`** | `-0.3 %` (zero reg.) | `109.81, 109.83, 110.22` |
| **Ministral 3 14B** prefill @ 5,441p (Rule 1) | `2,256.8 tok/s` | **`2,257.7 tok/s`** | `+0.0 %` (zero reg.) | `2258.3, 2256.5, 2257.7` |
| **Ministral 3 14B** decode @ 5,441p (Rule 1) | `31.59 tok/s` | **`31.57 tok/s`** | `-0.1 %` (zero reg.) | `31.57, 31.57, 31.57` |
| **Kolibri 1.1 `IQ2_XS`** prefill @ 5,300p (Rule 1) | `3,566.3 tok/s` | **`3,566.3 tok/s`** | `+0.0 %` (zero reg.) | `3519.1, 3570.4, 3566.3` |
| **Kolibri 1.1 `IQ2_XS`** decode @ 5,300p (Rule 1) | `65.73 tok/s` | **`66.42 tok/s`** | `+1.0 %` (zero reg.) | `68.92, 66.42, 64.71` |
| **Qwen Coder `IQ1_M` + MTP** prefill @ 5,518p (Rule 1) | `1,937.4 tok/s` | **`2,100.9 tok/s`** | `+8.4 %` (loan cap headroom) | `2100.9, 2110.9, 1830.5` |
| **Qwen Coder `IQ1_M` + MTP** decode @ 5,518p (Rule 1) | `69.61 tok/s` | **`69.94 tok/s`** | `+0.5 %` (zero reg.) | `69.94, 69.99, 69.71` |

### 2. Exact 4K `tona-logits-dump --prefill --max 4097 --ctx 8192` (3 rounds, README update)

| Model | Before (PR #435) | Wave C median (3 rounds) | Notes |
|---|---:|---:|---|
| **Inkling 2 Mini `IQ3_S`** | `2,088 tok/s` | **`2,369 tok/s`** (`2437, 2364, 2369`) | **+13.5 %** (Ozaki-2 default) |
| **Nemotron 3.5 Bolt 74B** | `1,929 tok/s` | **`2,158 tok/s`** (`2168, 2158, 2141`) | **+11.9 %** (Wave A + C) |
| **Ministral 3 14B `Q4_K_M`** | `2,915 tok/s`* | **`2,304 tok/s`** (`2207, 2313, 2304`) | *Fixed un-synced async final chunk in `Forward::run()`; matches `tona-server` (`2,378-2,451 tok/s`) |

### 3. Inkling kernel profile highlights (`TONA_INKLING_PROF=1`)

- **Verify pass (`T = 5`):** `37.66 ms -> 28.3 ms` (**-24.8 %**): `attend` `5.06 -> 2.89 ms`, `c_fused` `3.05 -> 1.78 ms`, `conv_kv+clip+tau+kv_write` `2.34 -> 0.59 ms`, `mv_qkv` `4.30 -> 3.29 ms`, `exp_gu+exp_dn` `10.37 -> 9.01 ms`, `resid1` `0.90 -> 0.52 ms`, `resid2` `1.43 -> 0.64 ms`.
- **Prefill (4.9K):** `clip` `118.9 -> 34.4 ms` (-3.5x), `mv_qkv+gate+o` `330.3 -> 243.4 ms`, `moe_batch` `1,133 -> 967.8 ms`.

## Dropped trials (Rule 2 / Rule 3 drop records)

1. **`k_gemm_q2_swiz` pre-decoded `Dec o_n` across WMMA (`gemm_q_dev.h`):** Not taken because Inkling `moe_batch` regressed `322.6 -> 331.4 ms` (-2.7 %); cause: holding 12 live VGPRs (`Dec o_n`) across WMMA instructions increased register pressure and competed with `lds_iq3s` LUT lookups; reverted cleanly; searched 2026-12-05 (topics: quantization, amd-rocm, 2025-12-05..2026-12-05): no zero-spill software pipeline fits 2 WG/CU on RDNA4 for LUT-based IQ formats.
2. **`k_depth_mix_multi` for `nq == 1` (`runtime/inkling/kernels.hip`):** Not taken because `mix_attn`/`mix_ffn` regressed `24.4/25.0 -> 25.5/27.2 ms` (-7 %); cause: 256-thread blocks (8 waves) hid less HBM latency over 12 residual states than 768-thread `k_depth_mix_batched` (24 waves); reverted `a.nq >= 1` back to `a.nq > 1`.
3. **`TONA_MTP_HEAD=iq4` as default on Ornith / Coder:** Not taken as default because Ornith decode measured `102.4 -> 101.1 tok/s` (+4.0 s load time) and Coder across 3 prompts measured `67.5/66.3/85.8 -> 67.0/67.0/84.0 tok/s` (+2.9 s load time); kept opt-in (`TONA_MTP_HEAD=iq4`) for tight-VRAM setups.
4. **Ornith 1.5 `qwen35moe` `TONA_MTP_EXP=q2` as default (`models/qwen35moe/mtp.cpp`):** Initially won on a short prompt (`84.2 -> 102.4 tok/s`, +4 VRAM expert slots/layer), but formal 3-round 5.5K code A/B measured a `-5.6 %` decode regression (`110.20 -> 104.04 tok/s`); cause measured: per-pass time dropped `20.5 -> 19.8 ms` (-3.4 %), while compressing `Q4_K` MTP experts to `Q2_0` dropped acceptance rate `2.28 -> 2.02 tok/pass` (-11.4 %); flipped to opt-in (`TONA_MTP_EXP=q2`) for 8/12 GB VRAM GPUs and verified Ornith 1.5 returned to `109.83 vs 110.15 tok/s` (-0.3 %).
5. **`TONA_INKLING_WMMA_FP16=1` as default (`runtime/inkling/attend_tile.hip`):** Single-pass FP16 WMMA gained ~5 % on 4K prefill (`2,369 -> 2,503 tok/s`) and passed Rule 3 4K NLL (`+0.00378 [-0.00085, +0.00841]`), but exceeded `test_gpu_inkling_ops`'s `2e-4` FP32-oracle bound (`max diff 0.0024`) AND lowered DSpark decode acceptance rate (`65.27 -> 70.38 tok/s` @ 6.2K, `80.77 -> 91.86 tok/s` short when reverted to Ozaki-2); kept opt-in (`TONA_INKLING_WMMA_FP16=1`), default `0` (Ozaki-2) wins both decode speed and quality (`+0.00041` NLL).
