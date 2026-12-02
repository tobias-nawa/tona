# Routed-expert kernel: launch bounds, unroll and the pass share (RTX 4090, 2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-persistent-4090.md` (shared cloud VM, quiet, load 0.2). Development
build (rsync tree) on `76100caa`; raw data `work/results/rtx4090vm/2026-11-30-persistent/expvar.txt` (ignored folder).
Reopens the drop of `__launch_bounds__(128, 10)` in `2026-11-30-cuda-bolt-ncu-4090.md` (kernel -2.6 %, pass -0.7 % at
width 8) under the four-step rule.

## Plan

**Question.** Why does -2.6 % of the kernel become -0.7 % of the pass, and is there a point (occupancy, unroll) that
gets 2 % of the pass?

**Cause (arithmetic from the profile, not a new measurement).** The routed experts take 3.46 of 13.4 ms of the width 8
pass (26 %); a kernel gain times its share is the pass gain: 2.6 % x 26 % = 0.67 %. The numbers are consistent, nothing
shrinks. For 2 % of the pass the kernel must gain 7.7 %, that is reach 95 % of the copy rate (it is at 88 %, ncu: DRAM
78 % of the 1,008 GB/s peak; the whole room to the copy rate is 13 %).

**Size.** 10 variants x widths 1, 4, 8 x 3 interleaved rounds, `--gen 128`, about 6 minutes; spread of one variant 0.01 to
0.05 ms, so 3 rounds decide 0.5 %. Variants (a dev switch `TONA_CUDA_EXP_VAR`, template parameters): unroll U of the
super-block loop (1, 2, 4) x minimum blocks per SM (none, 8, 9, 10). Bits cannot change: same fmaf order per row.
Expectation: 0.3 to 1 % at width 8 for the best point; decision: keep at 2 % at some width or clearly positive at all
widths.

## Result (ms per pass, mean of 3 rounds, min to max in brackets)

| Variant (U, min blocks) | width 1 | width 4 | width 8 |
|---|---|---|---|
| 1, none (base) | 7.753 (7.74-7.76) | 10.293 (10.27-10.32) | 12.637 (12.60-12.67) |
| 2, none | 7.760 | 10.310 | 12.647 |
| 4, none | 7.753 | 10.307 | 12.620 |
| 1, 10 | 7.760 | 10.297 | 12.613 |
| 2, 10 | 7.920 | 10.560 | 12.863 |
| 4, 10 | 8.047 | 10.583 | 12.987 |
| 1, 9 | 7.757 | 10.277 | 12.617 |
| 2, 9 | 7.770 | 10.287 | 12.620 |
| 1, 8 | 7.740 | 10.317 | 12.643 |
| 2, 8 | 7.750 | 10.277 (10.26-10.29) | 12.580 (12.54-12.60) |

Best point (U 2, 8 blocks): -0.04 % at width 1, -0.2 % at width 4, -0.45 % at width 8; the unroll 2 or 4 with 10 blocks
loses 2 to 2.4 % (spills). Everything else is within the spread.

**Decision: dropped.** No point reaches 2 %, none is clearly positive at all three widths. Cause: the pass share (26 %)
caps any expert-kernel change at a quarter of its own gain, and the kernel has 13 % of room to the copy rate, so 2 % of
the pass needs 95 % of the copy rate. Tile shape (R = 2, 8) was tried earlier in the ncu file and lost. Not tried:
a different weight layout for the experts (a repack for sector-aligned 66-byte super-blocks; the L2 hit rate of 32 to 43 %
suggests sectors shared between neighbouring blocks); that changes the model file format and is a larger step.

**Fresh search (2026-11-30).** llama.cpp [#26079](https://github.com/ggml-org/llama.cpp/commit/2b5621094ef383cdcd8428ef6d22efe5df976532) moves batched decode
from MMVQ to int8 MMQ at B above a threshold (compute bound, dense Q4_K; not the MoE expert matvec of a 2-bit format);
[arXiv 2610.34440](https://arxiv.org/abs/2610.34440) reports kernel bandwidth per expert for OLMoE, gpt-oss and
DeepSeek-V2-Lite; no PR on IQ2_XXS expert kernels with occupancy or unroll found.
