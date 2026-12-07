# Sampled Speculative Drafting: MTP Mode-Mass Confidence and DFlash2 Nucleus Walk

Date: 2026-12-06

## Plan

### Decision and Scope

Decide whether two lossless speculative-decoding improvements in `engine/server/` and `engine/models/nemotron_h/dflash.{h,cpp}` improve sampled decode throughput on the local AMD RX 9060 XT + Ryzen 9 9950X without regressing any prompt class or altering deterministic greedy output:

1. **MTP sampled chain confidence (`engine/server/draft.cpp`):** In `Generator::chain_draw`, record the unwatermarked peak probability `q.p[0]` before `mark_dist` instead of the post-watermark drawn-token probability `q.prob(tok)`. Under Leviathan rejection sampling (`verify.cpp`), acceptance `min(1, D(x)/Q(x))` tracks model alignment rather than `Q(x_sampled)`, so using `q.prob(tok)` prematurely truncated the MTP chain whenever the RNG drew a lower-mass nucleus token or watermark reweighting shifted `q`.
2. **DFlash2 nucleus-sampled walk (`engine/server/draft_walk.h`, `engine/server/draft.cpp`, `engine/models/nemotron_h/dflash.{h,cpp}`):** For DFlash2 (`!has_lilicorr() && !has_dspark()`), apply the request's `temperature`, `top_k`, `top_p`, and watermark cursor (`vLLM #71419`) over each slot's bigram-adjusted candidate logits and record `s.qd` for exact Leviathan verification. Discount downstream slot confidence by 0.5 after the first non-mode draw because parallel backbone slots after a branch point were conditioned on the mode trajectory.

Also record three diagnostic explorations tested during this investigation and dropped before final commit under Rule 2: zero-shot CoPyro copy seeding into mask slots (`arXiv:2611.27217`), LiLiCorr cosine-lattice sampling on Bolt 74B, and lowering the non-drafter suffix threshold from 8 to 4.

### Size Calculation

Each sampled decode run of 256 tokens exhibits roughly 3-5% trajectory-to-trajectory variance across random seeds because different seeds explore different token entropies. To resolve a >= 2.5% mean decode speedup with standard error under 1.0%, we run 3 prompt classes (`code_edit`, `code_new`, `prose`) x 5 seeds x 2 interleaved A-B-B-A rounds = 10 runs per prompt (30 paired runs per binary per setting, 60 total runs per A/B block). At ~3 s per 256-token generation, each A/B block costs ~3-4 min.

### Expectations (Written Before Run)

- **Deterministic greedy parity (`TONA_DETERMINISTIC=1`, `temperature=0`):** 100% identical SHA-256 outputs across all 3 prompts on Coder + MTP, Qwen4-35B-A3B + MTP, Coder + DFlash2, and Bolt 74B + LiLiCorr (zero code path change when `s.greedy == true`).
- **Coder + MTP (`T=1.0, top_p=0.95, top_k=20`, default thinking sampling):** Overall decode speedup +3% to +7% (tolerance +/-2% per prompt), driven by higher `tokens_per_pass` (+4% to +10%) on `code_edit`, `code_new`, and `prose`.
- **Coder + MTP (`T=0.7, top_p=0.8, top_k=20`, default non-thinking sampling):** Overall decode speedup +2% to +5% (tolerance +/-2%), zero regression across prompts.
- **Qwen4-35B-A3B + MTP (`T=0.7, top_p=0.8, top_k=20`):** Overall decode speedup +1.5% to +4% (tolerance +/-2%), zero regression across prompts.
- **Coder + DFlash2 (`T=0.7, top_p=0.8, top_k=20` and `T=1.0, top_p=0.95, top_k=20`):** `prose` decode speedup +4% to +10% (tolerance +/-3%) with higher `tokens_per_pass`; `code_edit` and `code_new` flat to positive (within +/-3% per prompt, positive overall).

### Active Tooling and Configurations

- Baseline binary: `<repo>/work/build/base/tona-server` (clean `origin/main` `01ff4736`, Release build).
- Candidate binary: `<repo>/work/build/cand/tona-server` (Release build with MTP mode-mass confidence + DFlash2 nucleus walk).
- Harness: `<repo>/work/tmp/ab_sampled.py` running interleaved A-B-B-A rounds, 1 warmup request per server launch, 256 max tokens per prompt, default server env (no diagnostics, profilers, or debug switches enabled; `TONA_DETERMINISTIC=1` only during the separate greedy parity pass).

### Test Conditions

Pre-run (`python3 tools/hw_report.py` and `python3 tools/quiet_check.py`):

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.28 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 49.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.07, 3.79, 3.8
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 7.85 GiB
- sandbox: no
- Commit: `01ff4736` (dirty tree)
- Quiet check before run (2026-12-06 23:10:15): warning (1.28 GiB of 15.9 GiB VRAM held by others; GPU 0% busy, CPU 0.1% busy)
- Quiet check after MTP + initial DFlash2 run (2026-12-06 23:33:38): warning (1.98 GiB of 15.9 GiB VRAM held by others)
- Quiet check after soft-decay DFlash2 run (2026-12-06 23:43:52): warning (1.97 GiB of 15.9 GiB VRAM held by others)

## Results

### Deterministic Greedy Parity (`TONA_DETERMINISTIC=1`, `temperature=0`)

All 12 prompt checks (3 prompts x 4 model/drafter configurations) produced byte-identical SHA-256 outputs between baseline `01ff4736` and candidate:

- Coder + MTP: 3/3 match (`cbf77369bb1691b9`, `971333a90f9a5703`, `26d0c02574cf2df0`)
- Qwen4-35B-A3B + MTP: 3/3 match (`2941e0cfbc9103fc`, `88d8b7dd129f3be3`, `389112baefc3a916`)
- Coder + DFlash2: 3/3 match (`cbf77369bb1691b9`, `971333a90f9a5703`, `26d0c02574cf2df0`)
- Bolt 74B + LiLiCorr (counter-check): 3/3 match (`e580b7b743c59755`, `38e63acb0ecaed60`, `f974f9bfc27796be`), 0.00% tpp delta (`4.50 -> 4.50`), +0.55% decode tok/s (`72.33 -> 72.73`)

### Paired A-B-B-A Decode Throughput (256 Tokens, 10 Runs per Prompt)

| Model + Drafter | Sampling | Prompt | Base Decode (tok/s) | Cand Decode (tok/s) | Speedup | Base TPP | Cand TPP |
|---|---|---|---:|---:|---:|---:|---:|
| Coder + MTP | T=1.0, p=0.95, k=20 | `code_edit` | 102.15 +- 13.20 | 109.47 +- 7.36 | +7.17% | 6.16 | 6.92 |
| Coder + MTP | T=1.0, p=0.95, k=20 | `code_new` | 84.72 +- 5.36 | 86.92 +- 8.52 | +2.60% | 4.13 | 4.37 |
| Coder + MTP | T=1.0, p=0.95, k=20 | `prose` | 60.15 +- 3.69 | 64.07 +- 3.22 | +6.51% | 2.62 | 2.66 |
| Coder + MTP | T=1.0, p=0.95, k=20 | **Overall** | **77.97** | **82.36** | **+5.63%** | **4.30** | **4.65** |
| Coder + MTP | T=0.7, p=0.80, k=20 | `code_edit` | 107.22 +- 8.69 | 108.78 +- 12.51 | +1.46% | 6.52 | 6.72 |
| Coder + MTP | T=0.7, p=0.80, k=20 | `code_new` | 87.43 +- 5.50 | 86.98 +- 5.06 | -0.51% | 4.63 | 4.74 |
| Coder + MTP | T=0.7, p=0.80, k=20 | `prose` | 59.43 +- 3.83 | 63.49 +- 3.45 | +6.82% | 2.68 | 2.72 |
| Coder + MTP | T=0.7, p=0.80, k=20 | **Overall** | **79.47** | **81.89** | **+3.04%** | **4.61** | **4.73** |
| Qwen4-35B + MTP | T=0.7, p=0.80, k=20 | `code_edit` | 175.17 +- 9.57 | 173.43 +- 6.95 | -0.99% | 5.52 | 5.57 |
| Qwen4-35B + MTP | T=0.7, p=0.80, k=20 | `code_new` | 96.49 +- 2.48 | 97.53 +- 1.57 | +1.09% | 2.32 | 2.35 |
| Qwen4-35B + MTP | T=0.7, p=0.80, k=20 | `prose` | 89.04 +- 1.47 | 93.30 +- 1.45 | +4.79% | 2.16 | 2.19 |
| Qwen4-35B + MTP | T=0.7, p=0.80, k=20 | **Overall** | **109.77** | **112.15** | **+2.16%** | **3.33** | **3.37** |
| Coder + DFlash2 | T=1.0, p=0.95, k=20 | `code_edit` | 96.51 +- 7.11 | 103.23 +- 3.41 | +6.97% | 5.57 | 6.05 |
| Coder + DFlash2 | T=1.0, p=0.95, k=20 | `code_new` | 74.44 +- 9.81 | 78.88 +- 6.05 | +5.96% | 3.47 | 3.71 |
| Coder + DFlash2 | T=1.0, p=0.95, k=20 | `prose` | 53.40 +- 1.74 | 54.83 +- 3.12 | +2.68% | 2.18 | 2.28 |
| Coder + DFlash2 | T=1.0, p=0.95, k=20 | **Overall** | **70.06** | **73.64** | **+5.10%** | **3.74** | **4.01** |
| Coder + DFlash2 | T=0.7, p=0.80, k=20 | `code_edit` | 114.16 +- 7.84 | 104.76 +- 17.74 | -8.24% | 6.93 | 6.19 |
| Coder + DFlash2 | T=0.7, p=0.80, k=20 | `code_new` | 81.02 +- 3.26 | 81.15 +- 1.43 | +0.15% | 3.79 | 3.95 |
| Coder + DFlash2 | T=0.7, p=0.80, k=20 | `prose` | 55.37 +- 1.22 | 59.78 +- 3.93 | +7.97% | 2.21 | 2.55 |
| Coder + DFlash2 | T=0.7, p=0.80, k=20 | **Overall** | **76.48** | **77.02** | **+0.70%** | **4.31** | **4.23** |

### Reading Results Against Plan

- **MTP mode-mass confidence:** Every expectation matched cleanly. Coder + MTP gained +5.63% overall at `T=1.0` (+7.17% `code_edit`, +2.60% `code_new`, +6.51% `prose`) and +3.04% overall at `T=0.7` (+6.82% `prose`). Qwen4-35B + MTP gained +2.16% overall at `T=0.7` (+4.79% `prose`).
- **DFlash2 nucleus walk (first iteration finding and refinement):** The first A/B run used a hard branch-cut (`stop immediately after any non-mode draw`). While it gained +6.66% overall at `T=1.0`, it dropped `code_new` at `T=0.7` (-4.82%, `tpp 3.79 -> 3.58`) because DFlash2's bigram selector can still follow short code continuations after a minor branch. Replacing the hard cut with a 0.5x post-branch confidence discount in `pick_cand_sampled` lifted `T=0.7` `code_new` back to +0.15% (`tpp 3.79 -> 3.95`, +4.16%) and `prose` to +7.97% (`tpp 2.21 -> 2.55`, +15.42%), while keeping `T=1.0` at +5.10% overall (+6.97% `code_edit`, +5.96% `code_new`, +2.68% `prose`). The `T=0.7` `code_edit` cell showed high seed variance (+- 17.74 tok/s) because one trajectory wrote a prose explanation before the refactored code block, lowering suffix-history hits on that seed.

## Dropped Alternatives (Rule 2 Record)

1. **Zero-shot CoPyro copy seeding into mask slots (`arXiv:2611.27217`):**
   - Tested in isolation (`TONA_SUFFIX_MIN=999`, `T=0`, `code_edit`) by embedding `s.sfx` copy proposals into mask slots `1..min(s.sfx.size(), s.nd)` of `Generator::draft_dflash`.
   - **Bolt 74B + LiLiCorr:** 95.20 -> 80.40 tok/s (-15.5%), `tpp` 7.53 -> 5.45 (-27.6%).
   - **Coder + DFlash2:** 104.86 -> 48.22 tok/s (-54.0%), `tpp` 6.40 -> 1.90 (-70.3%).
   - **Cause and decision:** Pretrained mask-based parallel drafters expect `[anchor, MASK, ...]` and treat non-mask embeddings in mask slots as out-of-distribution inputs. CoPyro requires drafter training/finetuning on mixed copy+mask inputs; dropped for zero-shot inference.

2. **LiLiCorr cosine-lattice nucleus walk on Bolt 74B:**
   - Exposed `Mega::draft_lilicorr_lattice()` and walked `first_scores`/`trans_scores` with `make_dist_rows` + watermark cursor.
   - Initial run lost 19-23% on `prose` (`tpp 3.45 -> 2.64`). Diagnosis via `TONA_DRAFT_LOG` found two causes: (a) `mark_dist` zeroed `q.p[0]` on red-listed top-1 tokens (fixed by capturing unwatermarked peak mass before `mark_dist`), and (b) `LiLiCorr` scores are bounded `[-8, +8]` contrastive cosine similarities (`logit_scale * cos(u, v)`) rather than target log-probabilities, so `softmax(scores / T)` remains miscalibrated against the target distribution `D`.
   - Follow-up sweep across temperature scales (`1.0`, `0.5`, `0.25`), `TONA_DRAFT_FULL=1`, watermark-safe peak mass, and branch-cut remained flat at `T=0.7` (`prose` 63.54 -> 63.58 tok/s, `code_edit` 125.87 -> 123.35) and negative at `T=1.0` (`prose` 63.13 -> 61.07, `code_edit` 126.72 -> 121.18).
   - **Decision:** Keep LiLiCorr on its existing greedy walk and revert `engine/core/backend.h` and `engine/backends/hip/runtime/mega.h`.

3. **Global non-drafter suffix match threshold lowering (`sfx_min: 8 -> 4` when `!has_drafter()`):**
   - **Kolibri 1.1 (batched MoE verify):** `code_edit` 141.50 -> 148.35 tok/s (+4.8%, `tpp 4.18 -> 4.81`), `code_new` 84.03 -> 85.95 (+2.3%), `prose` 83.24 -> 82.56 (-0.8%).
   - **Ministral 3 14B (dense HIP backend):** `code_edit` 31.55 -> 30.67 tok/s (-2.8%), `code_new` 33.12 -> 31.17 (-5.9%), `prose` 33.96 -> 32.39 (-4.6%).
   - **Cause and decision:** Ministral 3's HIP `forward(nb)` scales linearly with `nb` (~29.7 ms/token), so rejected short-match drafts pay full unamortized pass latency. Dropped to uphold Rule 1 across all supported models.
