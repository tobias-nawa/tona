# Ordering trick for the Mamba block: L2 prefetch of the out projection (RTX 4090, 2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-persistent-4090.md`. Development build on `61612471`; raw
numbers `work/results/rtx4090vm/2026-11-30-persistent/` and the VM. Applies the DRAM-phase method of
`2026-11-30-cuda-bolt-latent-fork-4090.md` to the Mamba layer.

## Plan

**Question.** In a Mamba layer the data dependencies forbid starting `ssm_in` or `ssm_out` compute early (each reads the
output of the step before). What can start early is the weight read. DRAM is idle in conv, scan and gate norm
(about 20 us per layer): can the 19 MB of `ssm_out` be pulled into L2 there and shorten that kernel (25 us, 760 GB/s)?

**DRAM per phase (Nsight Systems GPU metrics, 100 kHz, width 8, mean over each kernel, percent of peak).** `ssm_in`
68 %, `ssm_out` 72 %, routed experts 62 %, shared expert 72 %; scan 21 %, conv 44 %, norm 47 %. Short kernels have only 0
to 2 samples, so those values are coarse. Idle capacity of the conv, scan and gate window (about 18 us at 30 to 40 %):
12 to 13 MB, against 19 MB to prefetch.

**Size.** 4 variants (off, 19 MB, 19 MB with 8 blocks, 12 MB) x widths 1, 4, 8 x 3 interleaved rounds, about 3 minutes;
spread 0.01 to 0.05 ms. Prefetch kernel on the idle third stream, started after `ssm_in` (event), `prefetch.global.L2::evict_last`
per 128-byte line, joined before the out projection. Expectation: `ssm_out` 25 -> 15 us, 0.4 ms per pass (3 %).

## Result (ms per pass, mean of 3 rounds)

| Variant | width 1 | width 4 | width 8 |
|---|---|---|---|
| off | 7.773 | 10.180 | 12.467 |
| 19 MB, 32 blocks | 7.783 | 10.230 (+0.5 %) | 12.563 (+0.8 %) |
| 19 MB, 8 blocks | 7.747 (-0.3 %) | 10.257 (+0.8 %) | 12.583 (+0.9 %) |
| 12 MB, 32 blocks | 7.790 | 10.250 (+0.7 %) | 12.567 (+0.8 %) |

Bits identical by construction (a prefetch changes no value); `--check-widths 2,4,8`: 0 differ.

**Cause (Nsight Systems, width 8, 160 launches).** The prefetch kernel itself is short (7.3 us, it only issues the
hints) and `ssm_out` gets 8 % faster, 25.2 -> 23.1 us (-2 us x 40 layers = -0.08 ms, 0.6 %), not 40 %. So `ssm_out` is
not limited by the DRAM time of its bytes: with a third of them in L2 the kernel still takes 23 us. The earlier
finding that it launches 64 blocks of 512 threads on 128 SMs fits (per-SM throughput, not DRAM, bounds it). The
prefetch traffic itself costs more (+0.5 to +0.9 % pass) than the 2 us it saves.

**Decision: dropped.** The ordering trick needs a DRAM-bound consumer; `ssm_out` is not one. `ssm_in` (68 % DRAM, 59 us)
cannot start its reads before the previous layer's residual and norm are done, and the earlier attempt to prefetch the
next layer's first weight in the combine tail lost 1 % (`2026-11-30-cuda-bolt-ncu-4090.md`). Lever the cause points
at, not tried: `ssm_out` with more blocks than SMs (split of the output rows into 16-row tiles instead of 32 or
a split-K), which changes the accumulation order of its tiles only if K is split, so row tiling first.

**Fresh search (2026-11-30).** No public engine prefetches the next matvec weight into L2 from a side stream for
decode; [Understanding GPU Megakernels, arXiv 2611.00495](https://arxiv.org/abs/2611.00495) finds that prefetch gains depend on
free resources and are lost to ordering costs, which matches the result here.
