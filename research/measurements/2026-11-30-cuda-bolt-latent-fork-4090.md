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

**First decision (dropped; reopened, see the second round).** Width 1 is covered by the fused kernel (same gain, kept); the fork adds a third stream and two
events per layer for -0.2 % to +0.6 % at widths 2 to 4 and no change in the traced wall at width 8. The code was not kept at that point.

**Fresh search (2026-11-30).** Multi-stream overlap of independent small MoE ops (router, shared expert, latent
projection): [MonoMoE, arXiv 2609.04244](https://arxiv.org/abs/2609.04244) schedules them inside one persistent kernel with
readiness flags instead of streams; [Understanding GPU Megakernels, arXiv 2611.00495](https://arxiv.org/abs/2611.00495)
finds the overlap gain depends on the free resources, which fits the dilation seen here. No engine PR found that
measures a third stream for a latent projection.

## Second round: shared resource, ordering, priorities (kept)

**Plan.** Size: variants x widths 2, 4, 8 x 3 interleaved rounds (spread 0.01 to 0.05 ms, so 3 rounds decide 1 %),
each batch under 6 minutes. Expectation: if DRAM is the shared resource, starting the shared-expert matvec after the
router (during the top-k) shortens the chain by the DRAM time of 5.7 MB (6 us); stream priorities change nothing when the
resource is DRAM.

**Shared resource (Nsight Systems GPU metrics, 100 kHz, width 8, 8 passes, window router start to expert-up start in
10 us bins, percent of peak).**

| Bin (us) | 0-10 | 10-20 | 20-30 | 30-40 |
|---|---|---|---|---|
| base: DRAM read | 69 | 43 | 47 | 44 |
| base: SMs active | 90 | 85 | 73 | 45 |
| fork: DRAM read | 79 | 42 | 40 | 65 |
| fork: SMs active | 82 | 60 | 65 | 97 |

DRAM read is the limit only in the first 10 to 20 us, where router, shared-expert up and latent matvec read their 16 MB
together (79 % of the peak with the fork, near the copy rate of 88 %); in the top-k phase it sits at 40 to 47 %. SM
occupancy is 60 to 90 % and not the limit. A capped grid for the forked kernel therefore cannot help (it would leave SMs
that are not the bottleneck) and was not built.

Stream priorities (dev switch, main stream at the highest priority, forks at the lowest, 3 rounds widths 2, 4, 8, removed again): fork 9.120, 10.353, 12.580 ms, with priority 9.123, 10.353, 12.593 ms: no effect (as expected for a DRAM
limit).
norm), so the opposite: the shared expert, which is off the critical chain, starts after the router matvec
(`TONA_CUDA_SH_LATE`), so that it streams while the top-k phase leaves DRAM idle.

**Result (3 rounds interleaved, ms per pass; this batch only has widths 2, 4, 8, the pass time of a width depends on which
widths ran before it in the same process, so only rows of one batch compare).**

| Config | width 2 | width 4 | width 8 |
|---|---|---|---|
| base | 9.140 | 10.330 | 12.663 |
| latent fork | 9.103 | 10.347 | 12.583 |
| latent fork + shared expert late | 8.963 (-1.9 %) | 10.143 (-1.8 %) | 12.433 (-1.8 %) |
| shared expert late only | 8.967 (-1.9 %) | 10.310 | 12.700 |

**Final run (defaults on against `TONA_CUDA_LAT_FORK=0 TONA_CUDA_SH_LATE=0`, both with the fused kernel at width 1,
3 rounds, widths 1, 2, 3, 4, 8, ms per pass).**

| Width | off | on | Change |
|---:|---|---|---:|
| 1 | 7.757 | 7.760 | 0.0 % |
| 2 | 8.910 | 8.730 | -2.0 % |
| 3 | 9.753 | 9.500 | -2.6 % |
| 4 | 10.310 | 10.123 | -1.8 % |
| 8 | 12.697 | 12.470 | -1.8 % |

Server decode (2 rounds x 3 runs, tok/s): plain unchanged (131.1 to 131.3, width 1), dflash code 320.5 to 324.0 -> 327.0
to 330.8 (+2.0 %), dflash prose 178.6 to 179.3 -> 182.3 to 183.2 (+2.0 %). All output SHA equal; under
`TONA_DETERMINISTIC=1` plain and dflash have the same SHA on both prompts; `--check-widths 2..8`: 0 differ; `tona-check
--widths 42 --ref 4`: 0 not bit-identical.

**Decision: kept.** `TONA_CUDA_LAT_FORK` and `TONA_CUDA_SH_LATE` are on by default (0 turns each off); the latent
projection runs on a third stream beside the router and top-k, the shared expert starts after the router matvec. Width 1
keeps the fused kernel. Mechanism: the chain before the experts is DRAM bound for the first 10 to 20 us and idle in
the top-k phase; ordering the shared expert into the idle phase turns the chain saving of the fork into a pass saving.
Open: the same ordering idea for the NVFP4 `ssm_in` against the Mamba conv and scan (not measured).
