# ssm_in z rows beside conv and scan (RTX 4090, 2026-11-30)

Same VM and conditions as `2026-11-30-cuda-bolt-persistent-4090.md`; Bolt, build on `a68c750b` plus the test patch below.

## Plan

**Question.** `zxbcdt` = [z (inner) | conv input | dt]. Conv and scan need only the last rows; z is read only by the gate norm. Run the
conv/dt rows of `ssm_in` first and the z rows on the side stream beside conv and scan (DRAM 44 % and 21 % there, see
`2026-11-30-cuda-bolt-mamba-prefetch-4090.md`), join before the gate norm. Expectation: conv, scan and gate window (about 20 us per layer
over the Mamba layers) hidden behind the z rows, 0.3 to 0.5 ms per pass (3 to 4 %).

**Size.** Width 1 only (there the y rows of a matvec are contiguous, so a row slice is a pointer offset; for nb > 1 the matvec writes
`y[b * out_rows + r]` and a slice needs a stride in `MatvecArgs`, a change to the shared kernels that is not worth making before a width-1
gain shows). `TONA_CUDA_SSM_SPLIT` 0/1, widths 1/2/4/8, 3 interleaved rounds, about 2 minutes. Bits not checked (the sliced matvec can
pick another kernel variant for 4.5k rows than for 10k); only the time decides here.

## Result (ms per pass, 3 rounds, spread 0.01)

| | width 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| off | 7.81 7.82 7.83 | 8.67 | 10.12 | 12.35 |
| split | 7.83 7.84 7.84 | 8.66 (the split is off at nb > 1, same code path) | 10.13 | 12.39 |

Width 1: +0.2 % (0.02 ms), no gain.

**Cause (Nsight Systems, width 1, 128-token prompt, 16 generated; top-13 kernels by time only, prefill included, so indicative).** With
the split, `k_mamba_conv_silu` averages 21 us (it is not among the top kernels without the split, where it is a few us): the z matvec runs on
all SMs at the same moment and conv queues behind its blocks. The summed time of the type-40 matvec kernels rises from 48.1 ms (1280
launches, 37.6 us) to 50.9 ms (1920 launches, 26.5 us), +5.8 %: two smaller grids use the 128 SMs worse than one. Both effects eat what
the overlap saves. A per-kernel timeline of one layer was not taken.

**Decision: dropped, code reverted.** The same result as the latent fork (`2026-11-30-cuda-bolt-latent-fork-4090.md`): a second
kernel beside a short one does not run concurrently when it fills the GPU; the window of idle DRAM is too short for a kernel that needs the whole GPU.
Not tried: stream priorities for conv/scan (they would run first and delay z by 3 to 4 us) and a z kernel capped to 64 blocks; both
expected to give at most the 2 to 3 us the cause leaves, below the 2 % rule.

**Fresh search (2026-11-30).** [Understanding GPU Megakernels, arXiv 2611.00495](https://arxiv.org/abs/2611.00495): overlap of dependent
short stages gains only when each stage leaves resources free; the in-projection does not.
