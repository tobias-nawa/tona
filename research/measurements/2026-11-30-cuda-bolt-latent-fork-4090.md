# Latent projection on a third stream, re-measured on the RTX 4090 (2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-persistent-4090.md`. Reopens the revert of the latent-projection
fork (`c54da154`: plain decode +1 to +2 % on the 3090 Ti, mean pass +0.07 %) under the four-step rule. Development
build on top of `76100caa` (fork re-implemented in `encode_moe_pre`, not kept); raw data
`work/results/rtx4090vm/2026-11-30-persistent/latfork.txt` and Nsight Systems runs on the VM.

## Plan

**Question.** Why does the fork help plain decode (width 1) and not the verify passes, and can that be attacked?

**Size.** Four configurations x widths 1, 2, 3, 4, 8 x 3 interleaved rounds (about 4 minutes); Nsight Systems runs of 2
to 8 passes at widths 1 and 8 (untraced pass time is the decision, the trace gives the mechanism). Expectation: width 1
-2 to -3 % (the latent matvec, 15 us, hides behind router and top-k, 21 us), widths 4 to 8 about 0 as on the 3090 Ti.

## Result (ms per pass, mean of 3 rounds; F = `TONA_CUDA_ROUTER_FUSED`, L = fork)

| Config | width 1 | width 2 | width 3 | width 4 | width 8 |
|---|---|---|---|---|---|
| F0 L0 (base) | 7.963 | 8.913 | 9.760 | 10.337 | 12.743 |
| F0 L1 (fork) | 7.750 (-2.7 %) | 8.893 (-0.2 %) | 9.820 (+0.6 %) | 10.370 (+0.3 %) | 12.673 (-0.5 %) |
| F1 L1 (fused router, fork) | 7.753 | 8.890 | 9.813 | 10.383 | 12.657 |
| F2 L0 (fused kernel with latent) | 7.770 (-2.4 %) | 8.917 | 9.767 | 10.337 | 12.743 |

At width 1 the fork gives what the fused kernel gives (same 0.2 ms); bits identical (`--check-widths 2..8`: 0 differ).

**Why width 1 gains (Nsight Systems).** Router start to expert-up start: 33.0 us base, 26.3 us with the fork (width 1,
640 layers); the latent matvec (15 us) is hidden behind router and top-k. The pass is chain bound at one token, so the
saved latency is saved time.

**Why widths 3 and up do not.** At width 8 the same trace shows the chain shortened as well (42.2 to 27.6 us, MoE layer
span 143.2 to 128.4 us, 40 layers: -0.59 ms), yet the pass wall is 12.746 against 12.748 ms (8 passes). What moved:
the kernels that run side by side get slower (router 18.7 to 20.8 us, per pass: router matvecs +80 us, quantize +45 us,
ReLU^2 quantize +43 us, shared-expert rows +22 us, kernel sum +0.14 ms) and the time with no kernel running grows from
0.78 to 0.90 ms per pass, so the union of busy time shrinks only 0.12 ms. Reading: from width 3 the layer is limited by
the throughput of the kernels that share the card (router, shared expert, latent matvec on Tensor Cores take the same
DRAM and SMs), not by the latency of the chain, so overlap trades one for the other. Not isolated: which of DRAM
bandwidth or SM occupancy is the shared resource (no counter run with the fork on); the numbers say only that the
concurrent kernels dilate by 10 to 30 %.

**Attack.** The cost to remove is the dilation. The fused kernel (F2) does not remove it either (widths 2 to 8 on base
kernels, 0.0 %); at width 2 a fork gives -0.2 %, within spread. Priority of streams (give the router the high-priority
stream so its blocks start first) was not tried.

**Decision: dropped.** Widths 1 is covered by the fused kernel (same gain, kept); the fork adds a third stream and two
events per layer for -0.2 % to +0.6 % at widths 2 to 4 and no change in the traced wall at width 8. The code is not kept.

**Fresh search (2026-11-30).** Multi-stream overlap of independent small MoE ops (router, shared expert, latent
projection): [MonoMoE, arXiv 2609.04244](https://arxiv.org/abs/2609.04244) schedules them inside one persistent kernel with
readiness flags instead of streams; [Understanding GPU Megakernels, arXiv 2611.00495](https://arxiv.org/abs/2611.00495)
finds the overlap gain depends on the free resources, which fits the dilation seen here. No engine PR found that
measures a third stream for a latent projection.
