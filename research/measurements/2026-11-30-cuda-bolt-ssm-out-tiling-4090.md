# `ssm_out` with more blocks than SMs by row tiling (RTX 4090, 2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-persistent-4090.md`. Development build on `4101431e`; raw data
`work/results/rtx4090vm/2026-11-30-persistent/mma.txt`. Follows the cause of `2026-11-30-cuda-bolt-mamba-prefetch-4090.md`:
`ssm_out` (NVFP4, 4096 rows, `k_matvec_mma<40, 16, 16, 2, 4>`) launches 64 blocks of 512 threads (4 tiles of 16 rows
each) on 128 SMs, 0.25 waves.

## Plan

**Question.** Does a finer tiling (more blocks) speed up `ssm_out` and the pass at the widths where the Tensor-Core
kernel runs (width 8)?

**Variants** (template parameters of `launch_staged_l<40, 16, W, S, TM>`, dev switch `TONA_CUDA_MMA_VAR`, removed
again; the row tile count TM changes only how many 16-row tiles share the staged activations, the lane order of every
row is the same): 0 base (W 16, S 2, TM 4: 64 blocks), 1 (W 8, S 3, TM 2: 128 blocks), 2 (W 4, S 3, TM 1: 256 blocks of
128 threads), 3 (W 8, S 3, TM 1: 256 blocks of 256 threads), 4 (W 4, S 2, TM 1), 5 (W 16, S 2, TM 2: 128 blocks of 512
threads), 6 (W 8, S 2, TM 2).

**Size.** 7 variants x widths 2, 4, 8 x 3 interleaved rounds (about 8 minutes); bit-identity of every variant with
`--check-widths 2,4,8` first. Expectation: ssm_out 25 -> 15 us if the half-empty GPU were the limit, 0.4 ms of 12.4 ms
(3 %) at width 8. Decision: keep at about 2 %.

## Result (ms per pass, mean of 3 rounds)

All six variants: `--check-widths 2,4,8` 0 positions differ.

| Variant | width 2 | width 4 | width 8 |
|---|---|---|---|
| 0 base (64 blocks) | 8.967 | 10.123 | 12.390 |
| 1 (128 blocks, 256 thr) | 8.970 | 10.123 | 12.403 |
| 2 (256 blocks, 128 thr) | 8.970 | 10.127 | 13.157 (+6.2 %) |
| 3 (256 blocks, 256 thr) | 8.970 | 10.123 | 12.943 (+4.5 %) |
| 4 (256 blocks, 128 thr, 2 stages) | 8.970 | 10.130 | 12.930 (+4.4 %) |
| 5 (128 blocks, 512 thr) | 8.973 | 10.127 | 12.517 (+1.0 %) |
| 6 (128 blocks, 256 thr, 2 stages) | 8.970 | 10.127 | 12.463 (+0.6 %) |

Widths 2 and 4 do not reach this kernel for `ssm_out` (identical to 3 decimals for every variant); at width 8 the
base tiling is the best of the seven.

**Decision: dropped.** More blocks make the pass slower, up to +6 %: every extra tile re-stages the activations (the
`k` = 4096 activation vector for 8 tokens) and loses the sharing that TM = 4 buys; the 64-block launch is not the
limit of `ssm_out`. Open: the kernel is at 760 GB/s on 19 MB, 86 % of the copy rate (`2026-11-30-cuda-bolt-ncu-4090.md`),
so its remaining room is 14 %, 0.14 ms of the pass; below the rule.

**Fresh search (2026-11-30).** The tile choice of the base (TM, warps) comes from the 3090 Ti sweep
(`2026-11-29-cuda-w20c-3090ti.md`); this run is the sweep on 128 SMs and confirms the base. No public engine source
found for an NVFP4 int8-Tensor-Core decode matvec with a finer row tiling on `sm_89`.
