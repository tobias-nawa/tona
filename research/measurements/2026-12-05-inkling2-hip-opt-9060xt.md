# Inkling 2 Mini + DSpark HIP Optimization on RX 9060 XT

## Plan

- **Decision served:** Determine how much of the RX 9060 XT (`gfx1200`, 320 GB/s) decode and speculative verify gap on Inkling 2 Mini (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`) can be closed by per-op HIP kernel optimization, per-wave Split-K batched-Q attention, DSpark graph capture + fused coalesced Markov head, and calibrated `pass_costs()` — before building a dedicated persistent megakernel.
- **Size and cost:** 3 fresh server rounds each at short (`703` prompt tokens, 200 generated) and long (`5,378` prompt tokens, 200 generated) context for both Plain and DSpark (`--ctx 32768`), plus `gpu_inkling_ops`, `inkling_vram_plan`, `TONA_DETERMINISTIC=1 tona-check --ctx 4096 --ref 12`, and 1-round `TONA_INKLING_PROF=1`. Total runtime ~90 s; 3 rounds per setting give the median and spread needed to separate >3 % kernel gains from sampling variance.
- **Expectation:** Active weight + KV bytes per `verify(4)` pass (~4.80 GB across 48 visits with ~24–28 unique experts/visit out of 128) set a 100 % BW floor of 15.0 ms (~19–21 ms realistic at 80 % BW). Eliminating redundant 14 KB LDS IQ table copies, removing synchronous 3.83 MB `save()` before verify, extending `kFuseTurbo` to `verifying_` (`T = 1..8`), switching to zero-barrier per-wave `half4` Split-K GQA attention (`k_attend_gqa_wave<NT>`), capturing `DSpark::draft` in a HIP Graph with fused coalesced `markov_w2 + single-pass pick_token`, and updating `Backend::pass_costs()` should cut `verify` from ~45.5 ms to ~28–30 ms and lift DSpark decode from ~69 tok/s to ~75–85 tok/s (+10–25 %) and Plain decode from ~50 tok/s to ~66–70 tok/s (+35 %).
- **Active tooling:** `TONA_DETERMINISTIC=1 TONA_SEQS=1` for `tona-check`; `TONA_INKLING_PROF=1` for the separate 1-round profile pass only (off during all timed server rounds); `ROCR_VISIBLE_DEVICES=0`.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.2 GiB held by others before the run, 8 % busy before the run
- RAM: 60.5 GiB, 52.3 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0 / hip 7.16.26385-0000000
- Load average (1, 5, 15 min): 3.59, 3.98, 3.70; CPU use by other programs over 0.5 s: 0.8 %
- Quiet check before (2026-12-04 23:14:29): warning (1.2 GiB of 15.9 GiB VRAM held by desktop session)
- Quiet check after (2026-12-04 23:25:11): warning (1.21 GiB of 15.9 GiB VRAM held by desktop session)

## Changes tested

1. **Per-format LDS IQ table loader + compile-time lane specialization (`expert_mv.hip`):** Replaced monolithic 14 KB `TABS_DECL` with `load_inkling_tabs<T>()` (0 LDS & 0 barriers for Q8_0/K-quants/IQ4/IQ1) and templated `L = lanes_per_row(in)` at compile time across `k_expert_mv`, `k_batch_mv` (`kBatchWaves = 4`, doubling CU block count on 1024-row K/V), and `k_expert_mv_uniq`.
2. **Verify fusion & zero-sync rollback (`backend.hip`, `forward.h`, `visit.hip`, `decode_fused.hip`, `ctl_fused.hip`, `moe_kernels.hip`):** Replaced synchronous 3.83 MB `fwd_->save()` with O(1) `mark_verify_pos()`, enabled `kFuseTurbo` for `verifying_` (`T = 1..8`) with exact per-step `hist_steps` snapshots, vectorized `ctl_fused` (`float4`/`uint2`/`uint32_t`) and `small_mv_batch` with compile-time `<NT>`, and specialized 128-thread `k_small_gemm<NT>` for router matrices.
3. **Zero-barrier per-wave Split-K GQA attention (`attend.hip`):** Replaced `k_attend_gqa_split` with `k_attend_gqa_wave<NT>` (`NT = 1..4`): coalesced `load_f16x4` for both K and V, per-wave in-register online softmax with zero `__syncthreads()` inside the key loop, LDS-staged Q/sink (`12.25 KB` max for `NT = 4`), and single wave-merge per split.
4. **DSpark HIP Graph + Split-K + fused coalesced Markov pick (`dspark.h`, `dspark.hip`, `dspark_kernels.hip`):** Deduplicated `quantize_q8`, added `pos_dev_` + Split-K global attention (`kDsparkSplits = 8`), captured `DSpark::draft` in per-width HIP Graphs (`draft_exec_[nb]`), and fused BF16 `markov_w2` (`256 x 200058`, 102.4 MB, 8 lanes/row coalesced `uint4`) with `base_lg + w2_bias + softcap` and single-pass online `(max, sum_exp)` (eliminating `m_lg_` VRAM traffic and half of all `tanhf()` calls).
5. **Measured `Backend::pass_costs()` (`backend.hip`):** Measured per-width pass costs on `gfx1200` (`width 1..8`: `15.4, 20.6, 25.7, 29.5, 34.5, 38.4, 42.5, 46.3 ms` + `2.5 ms` draft) so the adaptive draft controller accounts for the 128-expert top-8 MoE verify curve.

### Dropped trials (measured regressions)

- `inkling_lanes` forcing `L = 32` on `in = 2304` (`subs = 72`) and `L = 16` on `in = 1152` (`subs = 36`): left 75 % of lanes idle on tail iterations (`+0.55 ms` on `mv_qkv/gate/o`, `+0.47 ms` on `exp_gu`). Reverted to exact divisor `lanes_per_row(in)`.
- `Raw<T>` double-buffered pipelining on `Q4_K`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ1_S`: increased VGPR pressure with `G = 2` (`+0.05 ms` on `exp_gu`, `-0.6 tok/s` plain). Reverted.
- Single-wave (32-thread) `k_ctl_gate` (`+0.24 ms` vs 256 threads) and single-block `k_route_group` (`+0.13 ms` serializing `T` tokens vs `T` parallel blocks). Reverted.

## Results

### Correctness

- `ctest -R "^(gpu_inkling_ops|inkling_vram_plan)$"`: 2/2 passed (including `attend_rel` Split-K `k_attend_gqa_wave<1..4>` with real `scratch` across global and window-ring shapes up to 7 tokens).
- `TONA_DETERMINISTIC=1 TONA_SEQS=1 tona-check <model> "The quick brown fox" --ctx 4096 --ref 12`: **12/12 exact top-1 match** vs FP32 CPU oracle (`worst relative deviation 0.00e+00`).

### Speed (RX 9060 XT, `--ctx 32768`, 3 fresh rounds each, 200 generated tokens)

| Mode | Prompt | Baseline | Optimized (3 rounds) | Median | Prefill |
|---|---|---|---|---|---|
| Plain | 703 tok | ~50 tok/s | 68.1 / 69.5 / 66.3 tok/s | **68.1 tok/s** (+36 %) | ~1,758 tok/s (0.4 s) |
| Plain | 5,378 tok | — | 66.1 / 62.6 / 66.4 tok/s | **66.1 tok/s** | ~1,144 tok/s (4.7 s) |
| DSpark | 703 tok | 69.0 tok/s | 72.2 / 78.6 / 76.4 tok/s | **76.4 tok/s** (+10.7 %, peak 78.6) | ~1,758 tok/s (0.4 s) |
| DSpark | 5,378 tok | ~55–69 tok/s | 80.1 / 72.2 / 85.2 tok/s | **80.1 tok/s** (peak **85.2 tok/s**) | ~1,144 tok/s (4.7 s) |

### Per-op verify profile (`TONA_INKLING_PROF=1`, 138 verify calls)

Total verify pass dropped from **45.5 ms -> 28.44 ms (-37.5 %)**:

- `exp_gu`: `5.74 ms` (20.2 %, ~86 % of 320 GB/s BW)
- `exp_dn`: `4.32 ms` (15.2 %, ~96 % of 320 GB/s BW)
- `mv_qkv`: `3.33 ms` (11.7 %), `mv_o`: `1.50 ms` (5.3 %), `mv_gate`: `1.29 ms` (4.5 %)
- `attend`: `3.15 ms` (11.1 %, down from `7.79 ms` in initial batched attempt)
- `c_fused`: `1.63 ms` (5.7 %, down from `1.89 ms`)
- `h_out`: `1.07 ms` (3.8 %, ~93 % of 320 GB/s BW)
- Remaining 16 small ops (`mix_attn`, `mix_ffn`, `mv_router`, `resid1/2`, `conv_kv`, `route`, `situ`, `exp_grp`, `msg_mix`, `mulsig`, `norm_*`, `h_cap`, `quant1`): `~6.4 ms` (next target for a persistent HIP megakernel).
