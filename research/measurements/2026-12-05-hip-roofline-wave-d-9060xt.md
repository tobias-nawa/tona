# 2026-12-05: HIP Roofline Wave D (Compact Q8_0 Routers, Zero-Drain Async MoE Route, L1-Const 2-WG/CU IQ GEMM, Fused Bolt/Ornith Residual+Norm, RX 9060 XT)

## Plan

- **Scope:** Compare Wave C (`a6220047`, PR #438) against Wave D (`perf/hip-roofline-wave-d`) on AMD Radeon RX 9060 XT (`gfx1200`), 3 interleaved server rounds (`C/D`, `D/C`, `C/D`) plus 3 interleaved exact 4K `tona-logits-dump --prefill --last 1 --ctx 8192` rounds across all 6 launch models:
  - **Compact Q8_0 MoE router weight conversion (`runtime/mega_build.{h,cpp}`, `runtime/mega_build_ops.cpp`, `models/{kolibri1,nemotron_h,qwen4exp,qwen35moe}/`):**
    - `ProgramBuilder::upload_router(t, default_q8)` converts F32/F16/BF16 router weights to `Q8_0` (type 8) at load time when enabled (`TONA_ROUTER_QUANT=q8|f16|off` overrides per-arch default), reusing the existing vectorized `units_loop_q8<8>` (`v_dot4_i32_i8`, `L=16`) in `k_mega` with zero changes to `k_mega` register pressure.
    - Enabled by default on **Kolibri 1.1**, **Bolt 74B** (~238 MB VRAM freed -> +4 expert slots/layer, `122 -> 126`), and **Qwen Coder `IQ1_M`** (all pass Rule 3 4K NLL `< 0.01 nats`). Kept raw F32 on **Ornith 1.5** (`qwen35moe`, where `Q8_0` exceeded Rule 3 NLL and `F16` regressed decode; see drop records).
  - **Zero-drain async MoE route prefix-sum & scatter (`kernels/prefill_moe.hip`, `runtime/mega_data.h`, `runtime/mega_init.cpp`, `runtime/prefill_moe_run.cpp`, wired into Ornith, Coder, Bolt, Kolibri; `TONA_PF_ASYNC_ROUTE=1`):**
    - `k_route_prefix_sum` computes exclusive prefix sums `off_d` and zeros `fill_d` in 1 GPU block (512 threads), records `pf_route_ev_` immediately after the D2H count copy (before shared-expert GEMMs), launches `k_scatter` on GPU with zero stream drain, and synchronizes `pf_route_ev_` after shared-expert GEMMs (~0 us wait). 100 % bit-exact.
  - **L1-const 2-WG/CU `k_gemm_q2_swiz<TY, 128, true>` for `IQ3_XXS` (18), `IQ3_S` (21), and `IQ1_M` (29) (`kernels/gemm/gemm_iq_l1_dev.h`, `kernels/gemm/gemm_q_dev.h`, `TONA_GEMMQ_IQ_L1=9`):**
    - Eliminates the 2-4 KB LDS lookup table at `TT=128` so `sa + sb = 32 KB -> 2 WG/CU` (instead of `34-36 KB -> 1 WG/CU`). Bit-identical to LDS `decode_q8`. `IQ2_XXS` (16) and `IQ2_XS` (17) keep LDS tables (see drop records).
  - **Fused Bolt `y2` residual+norm (`kernels/prefill_res.{h,hip}`, `models/nemotron_h/moe_prefill.cpp`, `prefill_layer.cpp`):**
    - Extends `ResNorm16Args` with optional `y2` (`b.sho`) so `launch_res_norm16` fuses `R += B.y + b.sho` and RMSNorm -> F16 in one kernel, eliminating 40x `launch_add_into` and 2.56 GB HBM traffic per 4K Bolt prefill. 100 % bit-exact.
  - **Fused Ornith `k_moe_sum_res_norm16` (`kernels/prefill_moe.hip`, `runtime/prefill_moe_run.cpp`, `models/qwen35moe/prefill_layer.cpp`):**
    - Fuses MoE weighted sum, shared-expert add, residual add, and next-layer RMSNorm -> F16 into one pass on Ornith 1.5. 100 % bit-exact.
  - **Evaluated and dropped (recorded below):** Ornith 1.5 `TONA_PREFILL_FP8=1`, Ornith 1.5 `TONA_ROUTER_QUANT=q8`, vectorized `row_f16` inside `k_mega`, dedicated `k_gemm_q6k`, L1-const `IQ2_XXS` / `IQ2_XS` in `gemm_q_dev.h`, vectorized `prefill_ple.hip`, and 2-token `k_attn_wmma2_pair_g12` (`G=12`).
- **Size:** 3 interleaved rounds per model (`C/D`, `D/C`, `C/D`, ~12 min total GPU time): `tona-server` end-to-end across all 6 launch models (Bolt+LiLiCorr short + 5.5K, Ornith 5.5K, Kolibri `IQ2_XS` 5.3K + clean 256-token decode, Coder+MTP 5.5K, Inkling+DSpark 6.2K, Ministral 3 5.4K) plus 3-round exact 4K `tona-logits-dump` prefill A/B across all 6 models. Round-to-round spread on warm quiet runs is `< 1 %`, so 3 interleaved rounds cleanly resolve `>= 1.5 %` deltas and catch any Rule 1 regression.
- **Expectation:** Bolt+LiLiCorr short decode `+3-8 %` and 4K/5.5K prefill `+1.5-5 %`, Kolibri `IQ2_XS` decode `+2-4 %` and 4K prefill `+2-8 %`, Coder+MTP 5.5K prefill `+2-4 %` and decode `+0.5-1.5 %`, Ornith 5.5K prefill `+1-2 %`, Inkling 4K prefill `+0.5-1.5 %`, Ministral 3 within `+/- 0.5 %` (Rule 1); Rule 3 4K NLL upper 95 % CI `< 0.01 nats` for all Q8_0-router models; bit-exact output for all compute fusions (`y2`, async route, L1 IQ GEMM, Ornith MoE+res+norm).
- **Active tooling:** default `tona-server` / `tona-logits-dump` (`TONA_GPU_ARCH=gfx1200`), zero extra debug env vars.

## Test conditions

From `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD 1002:13c0, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.38 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 53.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0 (TONA_GPU_ARCH=gfx1200)
- TONA_* variables: TONA_GPU_ARCH=gfx1200 (plus toolchain/env.sh compiler paths)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 12.64, 12.27, 9.93 (lagging from preceding build; CPU use 0.1 %)
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 6.04 GiB
- sandbox: no
- Commit base: a6220047 (Wave C)
- Quiet check before main suite (2026-12-05 22:57:20): warning (1.38 GiB of 15.9 GiB VRAM held by others; load avg lag)
- Quiet check after server A/B  (2026-12-05 23:04:01): warning (1.38 GiB VRAM held by others; 3 swap pages/s)
- Quiet check clean Bolt/Kolibri re-run before (2026-12-05 23:11:17): warning (1.40 GiB VRAM held by others)
- Quiet check clean Bolt/Kolibri re-run after  (2026-12-05 23:14:12): warning (1.38 GiB VRAM held by others)
```

## Correctness

- **GPU unit tests (zero weakened tolerances):**
  - `test_gpu_inkling_quant`: `all passed` (`gemm_q` worst `7.33e-07`, bound `1e-4`; GPU vs CPU experts bit-equal; `dequant_f16` 0 diffs).
  - `test_gpu_inkling_ops`: `all passed` (`attend_rel` max diff `<= 2.17e-05`).
  - `test_gpu_inkling_forward` (`33` tokens, `chunk 16`, `verify width 5`): `top-1 equal 45 of 45; mean KL 0.00015; all passed`.
  - `test_gpu_lilicorr`: `gpu_lilicorr: ok`.
- **Bit-exactness of compute fusions (Wave C vs Wave D with `TONA_ROUTER_QUANT=off` where router quantization is tested separately):**
  - **Bolt 74B 4K prefill (`y2` residual+norm fusion + zero-drain async route):** `cmp wd_bolt4k_c.bin wd_bolt4k_d.bin` -> **BIT-EXACT** (0 differing bytes).
  - **Bolt 74B 1K decode (`TONA_ROUTER_QUANT=off`):** `cmp wd_bolt_c.bin wd_bolt_d_off.bin` -> **BIT-EXACT**.
  - **Qwen Coder 4K prefill (async route + L1-const `IQ1_M` `k_gemm_q2_swiz`):** `cmp cod4_clean2.bin cod4_opt2.bin` -> **BIT-EXACT**.
  - **Ornith 1.5 4K prefill (`k_moe_sum_res_norm16` + async route):** `cmp orn_base.bin orn_new.bin` -> **BIT-EXACT**.
- **Rule 3 4K NLL for Q8_0 router conversion (4,095 tokens, 64-token block bootstrap, upper 95 % CI `< 0.01 nats` vs F32 router):**
  - **Kolibri 1.1 `IQ2_XS`:** **`+0.0023 [-0.0038, +0.0082]`** — **PASS** (`< 0.01`).
  - **Bolt 74B:** **`+0.0017 [-0.0013, +0.0049]`** — **PASS** (`< 0.01`).
  - **Qwen Coder `IQ1_M`:** **`+0.0000 [+0.0000, +0.0000]`** — **PASS** (`< 0.01`).
  - **Ornith 1.5 (`qwen35moe`):** `+0.0069 [+0.0013, +0.0124]` — **FAIL** (`> 0.01`), kept raw F32 router by default.

## Results (3 interleaved rounds, median)

### 1. Server end-to-end A/B (`tona-server`, Wave C vs Wave D)

| Workload | Wave C median | Wave D median | Delta | Per-round (Wave D) |
|---|---:|---:|---:|---|
| **Bolt 74B + LiLiCorr** decode @ short (52p/256c) | `58.51 tok/s` | **`62.76 tok/s`** | **+7.3 %** | `63.84, 62.76, 62.71` |
| **Bolt 74B + LiLiCorr** prefill @ short (52p) | `130.8 tok/s` | **`137.4 tok/s`** | **+5.0 %** | `141.0, 137.4, 137.1` |
| **Bolt 74B + LiLiCorr** prefill @ 5,454p | `2,306.6 tok/s` | **`2,341.3 tok/s`** | **+1.5 %** | `2340.9, 2341.3, 2342.5` |
| **Bolt 74B + LiLiCorr** decode @ 5,454p (256c) | `51.51 tok/s` | `50.98 tok/s` | `-1.0 %` | `50.72, 50.98, 50.99` |
| **Kolibri 1.1 `IQ2_XS`** decode @ clean 256c* | `73.11 tok/s` | **`74.58 tok/s`** | **+2.0 %** | `74.60, 72.57, 74.58` |
| **Kolibri 1.1 `IQ2_XS`** decode @ 5,300p | `68.80 tok/s` | **`69.34 tok/s`** | **+0.8 %** | `70.28, 69.34, 65.55` |
| **Kolibri 1.1 `IQ2_XS`** prefill @ 5,300p | `3,567.2 tok/s` | `3,565.9 tok/s` | `-0.0 %` | `3568.7, 3563.8, 3565.9` |
| **Qwen Coder `IQ1_M` + MTP** prefill @ 5,518p | `2,005.8 tok/s` | **`2,080.6 tok/s`** | **+3.7 %** | `2239.5, 1887.6, 2080.6` |
| **Qwen Coder `IQ1_M` + MTP** decode @ 5,518p (192c) | `70.23 tok/s` | **`70.70 tok/s`** | **+0.7 %** | `70.86, 70.70, 70.04` |
| **Ornith 1.5 35B-A3B** prefill @ 5,518p | `4,484.3 tok/s` | **`4,552.9 tok/s`** | **+1.5 %** | `4559.7, 3602.0, 4552.9` |
| **Ornith 1.5 35B-A3B** decode @ 5,518p (256c) | `110.39 tok/s` | `110.29 tok/s` | `-0.1 %` | `110.13, 110.29, 110.40` |
| **Inkling 2 Mini + DSpark** prefill @ 6,197p | `2,168.6 tok/s` | **`2,175.7 tok/s`** | **+0.3 %** | `2173.6, 2175.7, 2180.7` |
| **Inkling 2 Mini + DSpark** decode @ 6,197p (192c) | `71.68 tok/s` | `71.59 tok/s` | `-0.1 %` | `71.63, 71.59, 71.52` |
| **Ministral 3 14B** prefill @ 5,441p (Rule 1) | `2,117.7 tok/s` | **`2,118.8 tok/s`** | `+0.1 %` | `2118.3, 2119.4, 2118.8` |
| **Ministral 3 14B** decode @ 5,441p (Rule 1) | `31.61 tok/s` | **`31.62 tok/s`** | `+0.0 %` | `31.60, 31.66, 31.62` |

*Kolibri 5,300p code prompt hit early EOS on rounds 1–2 (`54c`–`150c`); clean 3-round interleaved 256-token decode confirms `+2.0 %` (`73.11 -> 74.58 tok/s`).

### 2. Exact 4K `tona-logits-dump --prefill --last 1 --ctx 8192` (3 interleaved rounds)

| Model | Wave C median | Wave D median | Delta | Per-round (Wave D) | Notes |
|---|---:|---:|---:|---|---|
| **Bolt 74B** (clean re-run)* | `1,943 tok/s` (`2,158` Wave C peak) | **`2,208 tok/s`** | **+13.6 %** (+2.3 % vs Wave C peak) | `2205, 2210, 2208` | Freed 238 MB router VRAM keeps layered prefill stable (+/- 0.1 %) |
| **Kolibri 1.1 `IQ2_XS`** (clean re-run)* | `3,246 tok/s` | **`3,528 tok/s`** | **+8.7 %** | `3598, 3519, 3528` | Async route + Q8_0 router |
| **Inkling 2 Mini `IQ3_S`** | `2,342 tok/s` | **`2,366 tok/s`** | **+1.0 %** | `2361, 2367, 2366` | L1-const 2-WG/CU `IQ3_S` `k_gemm_q2_swiz` |
| **Ornith 1.5 35B-A3B** | `4,382 tok/s` | **`4,419 tok/s`** | **+0.8 %** | `4994, 4419, 4399` | Fused `k_moe_sum_res_norm16` + async route |
| **Qwen Coder `IQ1_M`** | `2,440 tok/s` | **`2,453 tok/s`** | **+0.5 %** | `2453, 1922, 2459` | Async route + L1-const `IQ1_M` GEMM |
| **Ministral 3 14B** (Rule 1) | `2,303 tok/s` | **`2,311 tok/s`** | `+0.3 %` | `2317, 2300, 2311` | Zero regression |

*Initial back-to-back 4K run right after the 6-model server suite triggered swap activity (`29 pages/s` in `quiet_check.py`); clean non-swapping 3-round re-runs confirmed Bolt `2,208 tok/s` (`2205, 2210, 2208`) and Kolibri `3,528 tok/s` (`3598, 3519, 3528`).

## Dropped trials (Rule 2 / Rule 3 drop records)

1. **Ornith 1.5 `TONA_PREFILL_FP8=1` (`models/qwen35moe/prefill_layer.cpp`):** Gained `+3.7 %` at 13K (`5,046 -> 5,234 tok/s`), but **failed Rule 3 4K NLL**: `+0.0184 [+0.0101, +0.0263]` (upper 95 % CI `+0.0263 > 0.01 nats`). Kept `fp8_default() = false`.
2. **Ornith 1.5 `TONA_ROUTER_QUANT=q8` (`models/qwen35moe/moe.cpp`):** **Failed Rule 3 4K NLL**: `+0.0069 [+0.0013, +0.0124]` (upper 95 % CI `+0.0124 > 0.01 nats`) due to top-k routing rank flips; `F16` regressed decode (`110.4 -> 105.9 tok/s` on unvectorized float matvec). Kept raw F32 router on Ornith (`upload_router(t, false)`).
3. **Vectorized `row_f16` inside `k_mega` (`matvec_rows_float.h`, `matvec_loops.h`, `matvec_phase.h`):** Adding `row_f16` (`G=4` `uint4`+`float4` arrays) into the megakernel regressed Kolibri 1.1 decode by **`-10.7 %`** (`70.30 -> 62.80 tok/s` F16, `72.90 -> 65.70 tok/s` Q8_0); cause: `k_mega` already runs at the 192-VGPR occupancy ceiling (`per WGP 2`, `768 B` scratch on Kolibri), so adding another matvec template increased spill traffic. Reverted completely; converting routers to `Q8_0` reuses the existing `units_loop_q8<8>` with zero `k_mega` code growth.
4. **Dedicated `k_gemm_q6k` (`gemm_q6k_dev.h`):** Regressed Ornith 13K prefill by `-0.5 %` (`5,034 -> 5,009 tok/s`) vs `k_gemm_q2_swiz<14>` (which already achieves 2 WG/CU with lower VGPR pressure). Deleted `gemm_q6k_dev.h` and reverted dispatch.
5. **L1-const `IQ2_XXS` (16) and `IQ2_XS` (17) in `gemm_q_dev.h`:** `IQ2_XXS` L1-const regressed Bolt 4K prefill by **`-5.5 %`** (`2,306 -> 2,180 tok/s`, because 4 LUT lookups per 32 weights thrashed L1 cache); `IQ2_XS` L1-const was neutral on Kolibri 4K (`3,480 vs 3,478 tok/s`). Reverted both to LDS tables; kept L1-const only for `IQ3_XXS` (18), `IQ3_S` (21), and `IQ1_M` (29).
6. **Vectorized `prefill_ple.hip` (`models/qwen4exp/prefill_ple.hip`):** Introduced a logit deviation (`mean |dlogit| = 0.182`, `max = 5.45`) on Coder 4K vs Wave C; reverted cleanly and verified `CODER CLEAN vs BASE BIT-EXACT: YES`.
7. **2-token `k_attn_wmma2_pair_g12` for `8 < G <= 16` (`kernels/attn_wmma2_pair_g12.h`, `prefill_attn.hip`):** Verified at 16K context on Qwen Coder (`G=12`, where `qsa_sel` activates): regressed 16K prefill by **`-1.9 %`** warm (`2,523 / 2,521 tok/s` single-token `PAIR=0` vs `2,476 / 2,473 tok/s` `PAIR=1`) because `G=12` cannot share one 16-row WMMA tile across two tokens (doubling LDS/WMMA passes over a larger union block set), and produced a logit discrepancy (`max_diff = 4.467`, `mean_diff = 0.254`). Deleted `attn_wmma2_pair_g12.h` and reverted `prefill_attn.hip`.
