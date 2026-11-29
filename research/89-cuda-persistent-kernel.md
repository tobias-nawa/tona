# Persistent kernels for the CUDA Bolt pass (design, 2026-11-30)

Question: can a resident grid with device-side barriers (the idea of the HIP reference megakernel) shorten the Bolt
verify pass on the RTX 4090 (7.96 ms at width 1, 13.4 ms at width 8, about 1,000 kernels per pass in a CUDA graph)?
Measurements: `research/measurements/2026-11-30-cuda-bolt-persistent-4090.md`. Profile that bounds the answer:
`research/measurements/2026-11-30-cuda-bolt-ncu-4090.md`.

## Prior art

- [Mirage Persistent Kernel, arXiv 2512.22219](https://arxiv.org/abs/2512.22219v1), status: read in `research/papers.md`.
  Adopted: monotonic event counters (no reset, threshold n times iteration), acquire load plus nanosleep to wait,
  release add to signal. Not adopted: the task compiler and the in-kernel scheduler; our ops are few and fixed.
- [Cohere megakernels](https://cohere.com/blog/megakernels), status: read. Counters in device memory, host zeroes per
  step; dependency placement 1 to 2 % slower. Gain 1.25 to 1.41x against vLLM, but on a bf16 model at 39 % of
  speed of light; ours is already at 53 to 57 % of the stream rate.
- [Understanding GPU Megakernels, arXiv 2611.00495](https://arxiv.org/abs/2611.00495), status: read. Separate kernels with
  programmatic dependent launch beat the persistent kernel by 5.7 % at batch 1 (Llama 1B, H100); persistent execution
  loses the prefetch gain to completion-signal ordering. Counter-evidence: the gain of a persistent kernel is the
  launch overlap, and that is bounded by the gap time. PDL needs `sm_90`; the 4090 is `sm_89`, so only the persistent
  form is open here.
- [One Megakernel is Not Enough, arXiv 2610.35336](https://arxiv.org/abs/2610.35336), status: abstract. Best cut is 2 to 4
  kernels or a graph, never one monolith: argues for cutting at the chains that cost, not for the whole pass.
- [MonoMoE, arXiv 2609.04244](https://arxiv.org/abs/2609.04244), status: read. Weight-major MoE megakernel; the routed
  matvec here is already weight-major with the token tile on N (`k_matvec_q8_exp_w32_rows`), at 88 % of copy rate.
- [ForgeMegakernel, arXiv 2609.12379](https://arxiv.org/abs/2609.12379), status: read. Even with counters, 218 to 304 us
  of waiting per token from load imbalance on H100 (Qwen3-8B).
- [Ada-MK, arXiv 2605.11581](https://www.emergentmind.com/papers/2605.11581), status: abstract. Launches alone 14.6 % of
  decode time. On this pass the measured gap is 0.8 of 12.7 ms (6 %) inside a graph.
- [Hazy Research, No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), status: read. 250 of 600 us
  per pass go to storing, synchronising and loading activations: a barrier costs about what a graph-node gap costs.
- Not found for `sm_89`: an open persistent decode kernel for an NVFP4/IQ2 MoE with a Mamba hybrid.

Search: tools/papers/scan.py topics v1 (megakernel, speculative); terms: persistent kernel, megakernel, decode
launch overhead; window: 2025-11-30..2026-11-30 (12 months); sources: `research/papers.md`,
`research/papers-screened.tsv`; no new scan run (the book is current to the week).

## What the numbers allow

Pass at width 8: 13.4 ms; weights 6.3 GB, 7.1 ms at 885 GB/s; gaps with no kernel running 0.8 ms; the big kernels
(experts 3.46 ms, `ssm_in` 2.29, `ssm_out` 1.01) are at 79 to 88 % of the copy rate. Width 1: 7.96 ms against a stream
floor of about 7.1 ms (89 %). A persistent kernel cannot beat the stream rate; it can remove gaps (0.8 ms, 6 %) and the
ramp-up and tail of the small kernels, and let independent small ops share a grid. Upper bound for the whole pass:
about 0.8 ms plus the tails of about 600 small launches, 1 to 1.5 ms (8 to 11 %) if every barrier were free; a barrier
is not free (Hazy, Mirage: 1 to 3 us each on 132 SMs), so a realistic target for the whole pass is 3 to 5 %.

## Design

**Unit of fusion: a dependency chain of small ops, not the pass.** The pass has two kinds of kernels. The big weight
streamers (routed experts, NVFP4 `ssm_in`, `ssm_out`) are at the stream rate and fill the GPU; a persistent grid adds
nothing there and would force their register and shared-memory budget onto one common block shape (the experts use 56
registers at 128 threads, the Tensor-Core kernels stage tiles in shared memory). The small ops (router, top-k, latent
projection, quantize, norms, ReLU^2, combine, residual) are latency bound with fewer blocks than SMs. The cut follows
"One Megakernel is Not Enough": fuse the chains of small ops between two big kernels.

**Barrier: counter, not cooperative grid sync.** A cooperative launch (`cudaLaunchCooperativeKernel`) cannot be
captured in the existing per-`(slot, nb)` CUDA graphs on every driver and serialises against the forked shared-expert
stream. A monotonic counter per fused kernel (Mirage form) works inside graphs: each block adds 1 per launch and waits
for the next multiple of the block count; launches on one stream are ordered, so no reset. Residency is guaranteed by
size: the grid is at most one block per SM (host check) and the other stream only runs kernels that finish on their
own.

**Bit-exact arithmetic.** Each op becomes a `__device__` body that the old `__global__` kernel calls, and the fused kernel
calls the same body: `matvec_f32_v4_warp<L, NB>(args, gwarp, lane)` (the per-warp row computation, independent of the
block shape) and `nh_router_topk_token(args, token)` (one token per 256-thread block). Same fmaf order, same butterfly,
same tie-breaks; only the launch boundary moves.

**Weights stream** exactly as today (global loads in the body); no new staging. An op that is launched with a different
block shape (the Q8_0 latent projection runs on Tensor-Core tiles from width 4) cannot join without a new block shape,
so it stays outside in the first version.

**GPU safety.** No host wait in the kernel. The only wait is a device-memory counter written by the same kernel; it is
capped at 50 ms (`kBarrierWaitCycles`, 125 M cycles at 2.5 GHz), then `__trap()`. The fused kernel itself runs about
20 us. A persistent kernel for the whole pass (about 8 to 13 ms) would be under the 100 ms rule but above any
display-watchdog quantum on a desktop card that cannot preempt it; therefore the cut is per chain. `recover()` zeroes the
counters because an aborted pass leaves them off a multiple of the block count.

**Registers and shared memory.** The fused kernel is `__launch_bounds__(256)`; the top-k body needs 8 warps of
shared scratch (80 bytes). The matvec body keeps `NB` accumulators. Resource use is the maximum of the parts, as in any
fused kernel: at most 62 blocks (496 experts) of 256 threads.

## Plan of the build

1. First version: router matvec plus top-k in one kernel (switch `TONA_CUDA_ROUTER_FUSED=1`, default off). Saves one
   kernel boundary on the critical path of every MoE layer (40 per pass).
2. Measure against the base (same binary, switch off), 3 rounds interleaved, widths 1, 4, 8.
3. Extend (latent projection and quantize into the same grid, then the Mamba chain) only if step 2 shows at least
   0.3 % per fused boundary at width 8.

Expected gain of step 1: the top-k kernel (8 to 9 us) is on the critical path behind the router (18.8 us); fusing hides
the launch gap (about 1.5 us in a graph) and the ramp of the top-k kernel, minus the barrier (1 to 3 us): -2 to -5 us
per layer, 0.1 to 0.2 ms of 13.4 ms (0.7 to 1.5 %). That is below the 2 % rule; the build tests whether a barrier is
cheaper than a graph node here.

## Result (2026-11-30)

First version, counter barrier: -1.1 % at width 1, 0.0 % at 4, -0.1 % at 8; dropped too early. Cause measured (nsys): the
fused kernel lasts as long as router plus top-k, the barrier is free, nothing overlaps because the top-k is a serial
chain of 22 block reductions. Second version, no wait ("last block done": the last block of the grid runs the top-k),
with the latent-down matvec as extra blocks of the same grid at one token: **-2.5 % pass time at width 1** (7.96 to
7.76 ms), plain server decode +2.6 %, dflash unchanged, bit-identical. Widths 2 to 8 stay on the base kernels (the
last block runs tokens one after the other: +1.9 % at width 2; one warp per token top-k: 14 us against 6.7 us).
Kept: `TONA_CUDA_ROUTER_FUSED=2` default. The lesson for a persistent kernel here: what pays is removing a dependent
chain of small launches at one token, not a barrier-synchronised grid; the whole-pass persistent kernel stays
untested and is bounded by 0.8 ms of total gap time against 1,000 barriers.
Details: `research/measurements/2026-11-30-cuda-bolt-persistent-4090.md`.
