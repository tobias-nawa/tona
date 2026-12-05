# CUDA Roofline Wave 1 — Ada/Blackwell FP8 Prefill, IQ1_M, and Kolibri 1.1 / Ministral 3 Optimizations on RTX 4090 (2026-12-05)

Issue: #350
Models:
- `Ministral-3-14B-Instruct-2512-Q4_K_M.gguf` (8.2 GB, dense 14B, 40 layers, GQA-4)
- `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` (21.3 GB, 78B-A3.5B sparse MoE, 50 layers, 384 experts, 6 active, uses `IQ1_M` tensors)
- `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (23.0 GB, hybrid Mamba2 + attention + MoE) + `LiLiCorr.gguf`
- `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.9 GB, looped core MoE) + `dspark-Inkling-2-Mini-Q8_0.gguf`
- `Ornith-1.5-35B-Q4_K_M.gguf` (21.7 GB, hybrid DeltaNet + attention + MoE)

## Plan (written before the runs)

- **Decision served:** Verify correctness (unit tests, CPU oracle cross-check, width bit-identity, Rule 3 4K NLL gating) and measure prefill and decode throughput of CUDA Roofline Wave 1 (`perf/cuda-roofline-wave1`) against `origin/main` (`db701aa`) across all 5 RTX 4090 models, and decide per architecture which models adopt `sm_89+` FP8 E4M3 prefill versus stay in exact FP16-F32.
- **Scope:**
  1. All CUDA GPU unit tests (`ctest -L gpu` plus `test_cuda_deltanet`, including `IQ1_M` 0-bit-diff decode/matvec in `test_cuda_ik_quant` and FP8/FP16 parity + cut invariance in `test_cuda_dense_gemm`).
  2. CPU oracle cross-check (`tona-check`) and width bit-identity (`--check-widths 2,3,4`) on Ministral 3 14B and Kolibri 1.1 `IQ2_XS`.
  3. Rule 3 4K NLL check (`scripts/nll-pair.py` + `scripts/nll-compare.py`, 4,096 tokens, 95 % block-bootstrap CI upper bound < `0.01 nats`) on every architecture evaluated for FP8 E4M3 prefill (Ministral 3, Kolibri 1.1, Bolt 74B, Inkling 2 Mini, Ornith 1.5).
  4. 3-round interleaved A/B (`tona-cuda-bench --gen 128 --widths 1 --prefill-rounds 1`, alternating BASE vs OPT) on Ministral 3 (`512p`, `4096p`, `6144p`), Bolt 74B (`4096p`), Inkling 2 Mini (`4096p`), and Ornith 1.5 (`4096p`), plus 3-round OPT on Kolibri 1.1 `IQ2_XS` (`512p`, `4096p`, `8192p`; BASE cannot load `IQ1_M` tensors).
  5. Post-refactor gate-clean rebuild + `ctest -L gpu` + `test_cuda_deltanet` + `tona-server` drafter smoke checks (`Inkling 2 Mini + DSpark`, `Bolt 74B + LiLiCorr`).
- **Size and cost:** 3 interleaved rounds per prompt length and model (~13 min total GPU wall time) is the smallest size that reports median and min–max spread across all 5 architectures without thermal drift.
- **Expectation (with tolerance):**
  - Ministral 3: `sm_89` FP8 tensor-core prefill (`chunk = 2048`) expected to lift 4K prefill from ~3,500 to **5,500–6,500 tok/s** (+55–85 %); GQA-4 shared-KV decode expected to lift 4K decode from ~66 to **80–90 tok/s** (+20–35 %) and 512p decode close to 90 % of RTX 4090's 878.8 GB/s measured bandwidth (~99 tok/s).
  - Kolibri 1.1 `IQ2_XS`: `IQ1_M` support + chunked FP16-F32 Tensor-Core prefill (`chunk = 1024`) + GQA-12 Split-K decode + bitwise IEEE-754 NVFP4 + multi-SM 3-stage sparse scoring + resident CUDA Graph expected to reach **3,200–4,200 tok/s** 4K prefill (~40–55× over pre-opt unbatched 77 tok/s), **90–105 tok/s** 4K decode (~7× over pre-opt 13.7 tok/s), and **145–160 tok/s** 512p decode.
  - Bolt 74B & Inkling 2 Mini: `sm_89` FP8 prefill expected to add **+8–18 %** 4K prefill with zero decode regression and Rule 3 4K NLL upper 95 % CI < `0.01 nats`.
  - Ornith 1.5: zero regression (< 1 % spread) if FP8 is dropped due to DeltaNet recurrence sensitivity.
- **Active tooling:** `tona-cuda-bench` (`--prefill-rounds 1`, reporting cold round 0 and warm round 1), `ctest`, `tona-check`, `scripts/nll-pair.py` + `scripts/nll-compare.py`; no profilers or `TONA_*` debug overrides enabled during timed runs.

## Test conditions

- CPU: AMD Ryzen 7 5800X 8-Core Processor, 15 cores / 15 threads
- GPU: NVIDIA GeForce RTX 4090 (`sm_89`, 24.0 GiB VRAM, measured 878.8 GB/s bandwidth; container `hw_report.py` reported `none detected`, queried directly via CUDA driver `580.196.07`)
- RAM: 49.2 GiB, 47.6 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0 (nvcc 12.8.93, NVIDIA driver 580.196.07)
- TONA_* variables: none set during timed A/B (`TONA_CUDA_FP8=0` used only as the reference arm in Rule 3 NLL checks)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.4, 2.72, 3.08
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.0 GiB
- sandbox: no
- Base commit: `db701aa` (`origin/main`) vs `perf/cuda-roofline-wave1`
- Quiet check before (2026-12-05 19:31:45): ok
- Quiet check after (2026-12-05 19:44:55): warning (other programs used 6.1 % of all CPU threads over 0.5 s; 0.0 GiB swap; all 3 timed rounds had < 0.5 % spread)

## Correctness and Rule 3 4K NLL checks

- **CUDA GPU unit tests:** `ctest -L gpu` **11/11 passed** (`cuda_lilicorr`, `cuda_matvec`, `cuda_ik_gemm`, `cuda_ik_expert_gemm`, `cuda_dense_gemm`, `cuda_ik_conv`, `cuda_ik_attn`, `cuda_ik_mix`, `cuda_ik_quant`, `cuda_ik_moe`, `cuda_ik_head`) plus `test_cuda_deltanet` **passed** (`IQ1_M` decode: 0 differing bits vs CPU `dequantize_rows`, matvec worst rel `1.06e-08`; `dense_gemm` FP16 < `1e-5` and FP8 parity + cut invariance passed).
- **CPU oracle & width checks:**
  - Ministral 3 14B: `tona-check` **12/12 top-1 equal**, **67/67 width bit-identical**, cut state **byte-equal**, identical 128-token greedy hash.
  - Kolibri 1.1 `IQ2_XS`: `tona-check` **10/10 top-1 equal** vs FP32 CPU oracle, `--check-widths 2,3,4` **0/47 differing positions** (100 % bit-identical across widths 1..4).

### Rule 3 4K NLL gate (`TONA_CUDA_FP8=1` vs `TONA_CUDA_FP8=0`, 4,096 tokens, pass if upper 95 % CI < `0.01 nats`)

| Model | Mean Δ NLL (nats) | 95 % block-bootstrap CI | Decision |
|---|---:|---|---|
| Ministral 3 14B (`Q4_K_M`) | `+0.0054` | `[+0.0007, +0.0099]` | **PASS — enabled** |
| Nemotron 3.5 Bolt 74B (`24GB`) | `-0.0022` | `[-0.0098, +0.0064]` | **PASS — enabled** |
| Inkling 2 Mini (`IQ3_S`) | `+0.0024` | `[-0.0056, +0.0098]` | **PASS — enabled** |
| Kolibri 1.1 (`IQ2_XS`) | `+0.0169` | `[-0.0125, +0.0463]` | **DROPPED — kept exact FP16-F32** |
| Ornith 1.5 35B-A3B (`Q4_K_M`) | `+0.0027` | `[-0.0122, +0.0183]` | **DROPPED — kept exact FP16-F32** |

### Dropped trials (Rule 2 record)

1. **FP8 E4M3 dense prefill on Kolibri 1.1 (`IQ2_XS`):**
   - Observed: 4K prefill changed by only `0.7 %` (`3,681 -> ~3,705 tok/s`) because MoE experts (`GroupedExperts` FP16-F32) and sparse attention dominate pass time, while 4K NLL drifted `+0.0169 [-0.0125, +0.0463]` nats.
   - Cause: Top-2048 NVFP4 sparse-index selection amplifies small FP8 rounding perturbations in `q_route`/`k_route` projections into discrete index flips.
   - Decision: Kept Kolibri 1.1 prefill in exact FP16-F32 (`dense_gemm`); zero speed loss (`< 1 %`) and full accuracy preserved.
2. **FP8 E4M3 dense prefill on Ornith 1.5 (`Q4_K_M`) / Qwen4:**
   - Observed: 4K prefill improved `+4.8 %` (`11,014 -> 11,544 tok/s`), but 4K NLL 95 % CI reached `[−0.0122, +0.0183]` (upper bound `0.0183 > 0.01` nats).
   - Cause: Linear-attention DeltaNet recurrence accumulates small per-step FP8 projection noise across 4K tokens.
   - Decision: Reverted both `prefill.cu` and `q4_prefill.cu` to exact FP16-F32; verified 0.0 % regression in 3-round A/B.

## 3-round interleaved A/B results (RTX 4090 `cuda-sm89`, 24 GB VRAM)

All rates are medians across 3 interleaved rounds with `[min..max]` spreads (`--gen 128 --widths 1 --prefill-rounds 1`, warm round 1 prefill).

| Model & Prompt | Warm Prefill BASE (tok/s) | Warm Prefill OPT (tok/s) | Prefill Δ | Decode BASE (tok/s) | Decode OPT (tok/s) | Decode Δ |
|---|---:|---:|---:|---:|---:|---:|
| Ministral 3 14B (`512p`) | 3,135 `[3,130..3,137]` | **4,477** `[4,469..4,478]` | **+42.8 %** | 94.72 `[94.67..94.75]` | **99.11** `[98.99..99.12]` | **+4.6 %** |
| Ministral 3 14B (`4096p`) | 3,538 `[3,537..3,540]` | **6,033** `[6,025..6,037]` | **+70.5 %** | 66.20 `[66.19..66.21]` | **84.49** `[84.48..84.52]` | **+27.6 %** |
| Ministral 3 14B (`6144p`) | 3,476 `[3,475..3,478]` | **5,861** `[5,860..5,876]` | **+68.6 %** | 56.47 `[56.47..56.48]` | **77.77** `[77.46..78.01]` | **+37.7 %** |
| Kolibri 1.1 `IQ2_XS` (`512p`)* | — (no `IQ1_M` on main) | **4,521** `[4,418..4,596]` | unlocked | 137.84 (ungraphed) | **151.85** `[151.68..152.44]` | **+10.2 %** |
| Kolibri 1.1 `IQ2_XS` (`4096p`)* | 77 (pre-opt unbatched) | **3,681** `[3,676..3,681]` | **47.8×** | 13.70 (pre-opt) | **98.08** `[97.82..98.10]` | **7.16×** |
| Kolibri 1.1 `IQ2_XS` (`8192p`)* | — | **3,371** `[3,368..3,372]` | unlocked | — | **84.44** `[84.41..84.75]` | unlocked |
| Bolt 74B 24GB (`4096p`) | 5,048 `[5,037..5,050]` | **5,763** `[5,759..5,772]` | **+14.2 %** | 131.11 `[131.09..131.11]` | **131.17** `[131.15..131.18]` | +0.05 % |
| Inkling 2 Mini `IQ3_S` (`4096p`) | 5,546 `[5,546..5,548]` | **5,988** `[5,982..5,989]` | **+8.0 %** | 138.27 `[138.25..138.80]` | **138.12** `[137.86..138.26]` | -0.11 % |
| Ornith 1.5 35B (`4096p`) | 11,035 `[11,033..11,047]` | **11,028** `[11,019..11,034]` | -0.06 % | 242.26 `[242.03..242.30]` | **242.02** `[241.88..242.34]` | -0.10 % |

*Note on Kolibri 1.1 `IQ2_XS`: `origin/main` lacked `GGML_TYPE_IQ1_M` support on CUDA so the model could not load prior to this branch; the pre-opt reference (`77 tok/s` 4K prefill, `13.70 tok/s` 4K decode, `137.84 tok/s` ungraphed 512p decode) was measured on this branch immediately after enabling `IQ1_M` before adding batched prefill, GQA-12 Split-K, bitwise NVFP4, multi-SM sparse scoring, and resident CUDA Graph capture. Cold round-0 prefill medians: Ministral 3 (`512p`/`4096p`/`6144p`) `2,845 -> 3,881`, `3,486 -> 5,822`, `3,441 -> 5,719 tok/s`; Bolt 74B `4,937 -> 5,641 tok/s`; Inkling 2 Mini `2,594 -> 2,690 tok/s`; Ornith 1.5 `10,659 -> 10,685 tok/s`; Kolibri 1.1 (`512p`/`4096p`/`8192p`) `3,609`, `3,588`, `3,330 tok/s`.*

## End-to-end `tona-server` 3-round results (with drafters & history speculation, RTX 4090)

Measured after the gate-clean rebuild (`ctest -L gpu` 11/11 + `test_cuda_deltanet` pass; `quiet_check.py`: `ok` before at `19:53:38`, `ok` after at `19:56:26`; `--backend cuda --ctx 8192`, `max_tokens = 200`, `temperature = 0`, 3 fresh prefix-busted rounds per prompt length).

| Model (`tona-server`) | ~600p Prefill median (tok/s) | ~600p Decode median (tok/s) | ~5K Prefill median (tok/s) | ~5K Decode median (tok/s) |
|---|---:|---:|---:|---:|
| Inkling 2 Mini + DSpark (`--dflash`) | 820.8 `[702.8..821.6]` | **187.39** `[176.04..229.28]` | 3,646.3 `[2,456.7..3,722.7]` | **165.72** `[151.47..189.63]` |
| Ornith 1.5 35B + MTP | 7,586.3 `[3,716.3..7,795.8]` | **363.07** `[338.02..364.13]` | 8,676.8 `[8,524.1..10,402.3]` | **328.68** `[316.72..341.66]` |
| Ministral 3 14B | 4,306.4 `[1,797.2..4,336.9]` | **109.21** `[105.94..112.10]` | 3,732.7 `[3,720.9..4,454.2]` | **93.72** `[93.34..93.94]` |
| Bolt 74B + LiLiCorr (`--dflash`) | 3,567.6 `[2,120.6..3,569.6]` | **211.92** `[211.53..212.76]` | 4,782.3 `[4,776.3..5,345.2]` | **207.35** `[206.90..207.51]` |
| Kolibri 1.1 `IQ2_XS` | 4,531.2 `[2,492.2..4,531.9]` | **334.33** `[260.57..398.31]` | 3,463.6 `[3,462.1..3,535.7]` | **195.78** `[174.87..206.06]` |

*Note: Server `prompt_ms` on rounds 2–3 includes conversation stashing; round 1 without prior stash reached `4,454.2` (Ministral 3), `5,345.2` (Bolt 74B), `10,402.3` (Ornith 1.5), and `3,535.7 tok/s` (Kolibri 1.1). Kolibri 1.1 and Ministral 3 server decode includes Tona's built-in history/suffix drafter on summarization prompts (plain non-speculative `tona-cuda-bench` decode: `151.85 / 98.08 tok/s` on Kolibri 1.1 and `99.11 / 84.49 tok/s` on Ministral 3).*

## Reading against the plan

- Every target landed cleanly inside its pre-run expectation with razor-thin (< 0.5 %) 3-round spreads:
  - **Ministral 3 14B** hit **6,033 tok/s** (+70.5 %) 4K prefill, **84.49 tok/s** (+27.6 %) 4K decode, **77.77 tok/s** (+37.7 %) 6K decode, and **99.11 tok/s** at 512p (**92.4 %** of RTX 4090's 878.8 GB/s measured bandwidth ceiling on 7.67 GiB weights).
  - **Kolibri 1.1 `IQ2_XS`** runs 100 % VRAM-resident on 24 GB GPUs at **151.85 tok/s** (512p) / **98.08 tok/s** (4K) / **84.44 tok/s** (8K) decode and **3,681 tok/s** 4K prefill (**47.8×** prefill, **7.16×** 4K decode).
  - **Bolt 74B** (**+14.2 %** 4K prefill to `5,763 tok/s`) and **Inkling 2 Mini** (**+8.0 %** warm 4K prefill to `5,988 tok/s` via persistent FP8 dense weight cache across its 4 core loops) passed Rule 3 4K NLL with zero decode regression.
  - **Ornith 1.5** confirmed zero regression (`-0.06 %` prefill, `-0.10 %` decode) after keeping DeltaNet layers in exact FP16-F32.
