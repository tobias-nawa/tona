# Inkling 2 Mini + DSpark HIP Graph Fusions & Persistent Megakernel Study on RX 9060 XT

## Plan

- **Decision served:** Determine whether a persistent cooperative HIP megakernel or surgical multi-op HIP-graph fusions (preserving 1,024-wave per-format occupancy) achieves lower decode and speculative verify latency on Inkling 2 Mini (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`) on RX 9060 XT (`gfx1200`, 320 GB/s), and measure the final speedup over PR #418.
- **Size and cost:** 3 fresh server rounds each across `scripts/bench-openai.py` (`csv`, `rust`, `explain`, `long` 14,926p; 200 generated tokens, greedy, thinking off) for both Plain and DSpark (`--ctx 32768`), comparing PR #418 vs PR #2 in the same quiet session, plus `tona-hip-bench --widths 1..8`, `test_gpu_inkling_ops`, `test_gpu_inkling_forward` (verify width 5 with rollback + 130-token decode graph), `TONA_DETERMINISTIC=1 tona-check --ctx 4096 --ref 12`, and 1-round `TONA_INKLING_PROF=1`. Total timed server runtime ~3.5 min; 3 rounds per setting separate >3 % kernel gains from variance.
- **Expectation:**
  - *Persistent megakernel hypothesis:* Replacing ~960 launches per pass with one persistent grid removes launch overhead (~1–2 ms) but forces all 13 quant formats, Split-K attention, depth-mix, and BF16 controllers into one kernel, risking VGPR/scratch occupancy loss (`192 VGPRs / 512 waves` vs `47–82 VGPRs / 1,024 waves`).
  - *Surgical HIP-graph fusions hypothesis:* Fusing `mulsig_q8` into `k_attend_gqa_reduce`, `softcap` into `matvec_q8_batch`, `route + group_experts` into wave-parallel register `k_route_group`, mixed-type `{K, V, Q, Gate}` into 1-launch `k_batch_mv_multi` (74–82 VGPRs, 0 scratch, 1,024 waves), and precomputing `inv_rms` in `depth_mix_batched` for `ctl_fused` should cut `verify(4)` from `29.5 ms` to `~23–25 ms` (-15 to -20 %), lifting Plain decode from ~66.8 tok/s to ~70–73 tok/s and DSpark decode from ~73–78 tok/s to ~80–100+ tok/s.
- **Active tooling:** `TONA_DETERMINISTIC=1` for `tona-check`; `TONA_INKLING_PROF=1` for separate 1-round profile only (off during all timed server rounds); `ROCR_VISIBLE_DEVICES=0`.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.25 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 52.3 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0 / hip 7.16.26385-0000000
- Load average (1, 5, 15 min) before: 11.21, 7.59, 3.90 (trailing 1-min lag from prior CPU oracle check); CPU use by other programs over 0.5 s: 0.1 %
- Quiet check before (2026-12-05 00:35:23): warning (1.24 GiB of 15.9 GiB VRAM held by desktop session; trailing load avg 10.32, live CPU 0.1 %)
- Quiet check after (2026-12-05 00:41:09): warning (1.24 GiB of 15.9 GiB VRAM held by desktop session; load settled)

## Persistent HIP megakernel study (dropped after 3 iterations — measured hardware limit)

Before committing to HIP-graph fusions, we built and iteratively tuned a full persistent cooperative megakernel (`k_inkling_mega<1, 4, 8>`) on `gfx1200` across three iterations, reaching 12/12 exact oracle top-1 parity on every iteration:

| Iteration | Changes | VGPRs / LDS / Scratch | Active waves | Plain `tona-gen` (64t) | DSpark `verify` (`ms/pass`) |
|---|---|---|---|---:|---:|
| Baseline (PR #418 HIP Graph) | Per-format kernels + HIP Graph | 47–75 VGPRs, **0 B** scratch | **1,024** (16/SIMD) | **62.2 tok/s** | **26.99 ms** |
| Mega v0 | 256t, global IQ tables, 25 inline barriers | 211–256 VGPRs, 1,088–1,360 B | 384 (256 VGPR deadlocked `NB=4` at 48 blks) | 52.0 tok/s | barrier timeout |
| Mega v1 | 512t, `amdgpu_waves_per_eu(8)`, `TABS_DECL` LDS, 32 blks, zero-spill `depth_mix` | 192 VGPRs, 20.8–23.1 KB, 1,312 B | 512 (8/SIMD) | 52.9 tok/s | 35.68 ms |
| Mega v2 | Pruned switches to exact Inkling types (21 loops), wave-stealing, single-read `ctl_gate`, `NT=4` attn | 192 VGPRs, 27.8 KB, 1,264 B | 512 (8/SIMD) | 49.8 tok/s | 35.30 ms |
| Mega v3 | Single-barrier phase state machine (1 `grid_barrier` site, 40.7K insns), device `InkMegaCtx*` | 192 VGPRs, 27.8 KB, 672–736 B | 512 (8/SIMD) | 51.0 tok/s | 34.30 ms |

**Why it lost on Inkling (`+7.3 ms/pass` vs HIP Graph):**
- On `gfx1200`, `kolibri1`'s mature `k_mega` also sits at `192 VGPRs, 768 B scratch, 512 waves` (8 waves/SIMD). On CPU+PCIe streaming models (Qwen, Kolibri, Bolt), `k_mega` wins decisively because CPU/PCIe handshakes cannot be captured in a HIP Graph and require fine-grained `dep_wait` overlap.
- Inkling 2 Mini is **100 % VRAM-resident** (so HIP Graph already replays all 48 visits in 1 host launch) and uses **13 quant formats** (`Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, MXFP4, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S`). In the HIP Graph, every per-format kernel compiles to `47–82 VGPRs` and `0 B` scratch (**1,024 waves = 16/SIMD**, 2× megakernel occupancy). Dropping from 1,024 waves / 0 B scratch to 512 waves / 736 B scratch cost `+3.12 ms` on `exp_gu`, `+1.98 ms` on `attend`, `+1.28 ms` on `attn_in + ffn_in`, and `+2.00 ms` on `qkv_gate + o_proj + exp_dn`, outweighing the `-1.2 ms` saved on small glue ops.
- **Decision:** Drop the persistent megakernel for Inkling and apply surgical multi-op fusions directly inside the HIP Graph while preserving 1,024-wave, 0-scratch per-format occupancy.

## HIP-graph fusion changes kept

1. **1-launch mixed-type `K + V + Q + Gate` (`expert_mv.hip`, `visit.hip`):** Added `matvec_q8_multi` (`k_batch_mv_multi<NB, 8>`, **74–82 VGPRs, 0 B scratch, 1,024 waves**) dispatching all 4 attention projections (`Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS`) in a single full-GPU launch (2,048 waves total) instead of 4 under-subscribed launches (`mv_qkv + mv_gate`: `4.832 ms -> 3.710 ms`, **-1.12 ms/pass**).
2. **Fused `attend_reduce + mul_sigmoid + Q8` (`attend.hip`, `visit.hip`):** Moved `L.gate` ahead of `attend_rel` inside `matvec_q8_multi` and fused `mul_sigmoid` + `quantize_q8_warp` directly into `k_attend_gqa_reduce`, eliminating 48 `mulsig_q8` launches and the `o_` VRAM roundtrip (`attend + mulsig`: `1.911 ms -> 1.457 ms`, **-0.45 ms/pass**).
3. **Fused `softcap` in LM head (`expert_mv.hip`, `forward.hip`):** Fused final `vocab_real` masking and `tanh` softcap directly into `k_batch_mv` (`NB = 1, 4, 8`), eliminating `h_cap` launches and the 804K-float logits roundtrip (`h_out + h_cap`: `1.418 ms -> 1.063 ms`, **-0.36 ms/pass**).
4. **Batched `msg_mix`/`mix_ffn` + precomputed `inv_rms` for `ctl_fused` (`kernels.hip`, `ctl_fused.hip`, `forward.hip`, `visit.hip`):** Switched `msg_mix` and message-enabled `mix_ffn` from legacy 18-reduction `depth_mix` to `depth_mix_batched`, wrote `inv_rms` into a 64-float device buffer at zero extra launch cost, and skipped all 64× redundant RMS norms inside `k_ctl_gate` (`128` threads/block, `c_fused`: `1.547 ms -> 1.232 ms`, **-0.32 ms/pass**).
5. **Wave-parallel register `k_route_group` / `k_route_wave` + `float4` F32 `k_small_gemm` (`moe_kernels.hip`, `moe.hip`):** Vectorized F32 router weights with `float4`, added 1-wave zero-barrier register top-k (`route_wave_128`, 4 experts/lane), and fused `route + group_experts` into one `k_route_group` launch (`route + exp_grp`: `0.906 ms -> 0.557 ms`, **-0.35 ms/pass**).
6. **Updated `Backend::pass_costs()` (`backend.hip`):** Re-measured `width 1..8` on `gfx1200` (`14.6, 18.0, 20.9, 23.4, 26.2, 28.6, 30.8, 33.1 ms` + `2.5 ms` draft), letting DSpark's adaptive width scheduler exploit the flatter verify slope.

### Dropped HIP-graph fusion trial

- **1-wave/row `k_ctl_gate_fast` (`dim3(rank/4, n_ctl)` = 16 blocks on FFN):** Under-subscribed the 32 CUs on `n_ctl = 1` FFN controllers (`c_fused`: `1.232 ms -> 1.549 ms`, `+0.32 ms` regression). Reverted to `dim3(rank, n_ctl)` with 128 threads/block.

## Results

### Correctness

- `test_gpu_inkling_ops`: all passed, including new `route_group (5 tokens)` (`max diff 0`) and `attend_rel fused gate+q8 (4 tok)` (`max diff 0`).
- `TONA_DETERMINISTIC=1 tona-check <model> "The capital of France is" --ctx 4096 --ref 12`: **12/12 exact top-1 match** vs FP32 CPU oracle (`worst relative deviation 0.00e+00`).
- `test_gpu_inkling_forward 60 0 5` (verify width 5 with rollback): `top-1 equal 83 of 84; mean KL 0.00095; all passed`.
- `test_gpu_inkling_forward 130 0 0 1` (decode graph past replay): **`experts differ at 0 of 6240 visits; top-1 equal 128 of 130; mean KL 0.00109; all passed`**.

### Teacher-forced pass latency (`tona-hip-bench --prompt 512 --gen 64 --ctx 4096`)

| Width | PR #418 (ms/pass) | PR #2 (ms/pass) | Delta | Teacher-forced tok/s |
|---:|---:|---:|---:|---:|
| 1 | 15.4 | **14.64** | -4.9 % | 68.3 tok/s |
| 2 | 20.6 | **18.03** | -12.5 % | 110.9 tok/s |
| 3 | 25.7 | **20.94** | -18.5 % | 143.3 tok/s |
| 4 | 29.5 | **23.40** | -20.7 % | 170.9 tok/s |
| 5 | 34.5 | **26.23** | -24.0 % | 190.6 tok/s |
| 6 | 38.4 | **28.61** | -25.5 % | 209.7 tok/s |
| 7 | 42.5 | **30.81** | -27.5 % | 227.2 tok/s |
| 8 | 46.3 | **33.06** | -28.6 % | 242.0 tok/s |

### Server A/B speed (`scripts/bench-openai.py`, `--ctx 32768`, 3 rounds each, 200 tokens, greedy)

| Mode | Prompt | PR #418 median (range) | PR #2 median (range) | Gain over PR #418 |
|---|---|---:|---:|---:|
| Plain | `csv` | 66.7 tok/s (64.5–66.8) | **72.5 tok/s** (70.9–72.6) | **+8.7 %** |
| Plain | `rust` | 66.8 tok/s (66.3–66.8) | **70.0 tok/s** (70.0–70.1) | **+4.8 %** |
| Plain | `explain` | 66.8 tok/s (66.4–66.8) | **70.1 tok/s** (70.1–70.1) | **+4.9 %** |
| Plain | `long` (14,926p) | 59.8 tok/s (59.6–61.1) | **62.3 tok/s** (62.2–62.4) | **+4.2 %** (prefill 897 tok/s) |
| DSpark | `csv` | 73.1 tok/s (68.3–73.3) | **79.2 tok/s** (74.2–79.5) | **+8.3 %** |
| DSpark | `rust` | 78.2 tok/s (78.2–78.2) | **102.7 tok/s** (101.8–102.7) | **+31.3 %** |
| DSpark | `explain` | 74.3 tok/s (74.2–74.3) | **77.5 tok/s** (77.5–77.5) | **+4.3 %** |
| DSpark | `long` (14,926p) | 64.0 tok/s (60.3–65.4) | **66.4 tok/s** (62.6–71.0) | **+3.8 %** (prefill 890 tok/s) |
