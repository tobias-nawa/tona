# Where the Bolt verify pass at width 8 spends its time, and a forked shared expert (RTX 3090 Ti, 2026-11-29)

Plan first, results below. Shared cloud VM (RTX 3090 Ti, `sm_86`, 280 W power cap). Build `39ee3aca` (`feat/cuda`).

## Plan

**Question 1.** Which kernels make up the 27.5 ms of a width-8 pass (`tona-bolt-bench --widths 8`), how many GB/s do they
reach against the 1008 GB/s peak of the card, and what is the next lever?

- Nsight Systems kernel trace (`nsys profile -t cuda --cuda-graph-trace=node`; Nsight Compute does not run on this VM,
  no permission for the performance counters), `tona-bolt-bench --prompt 2048 --gen 64 --widths 8` (8 passes of 8
  tokens), per kernel name: time per pass, launches, achieved GB/s from the weight bytes it reads (computed from the
  tensor shapes below, not measured).
- The trace slows the run (33 ms per pass under nsys against 27.5): the kernel durations are read as shares, the GB/s
  as lower bounds.
- Expectation: the routed experts about 7 of 22 ms of kernel time (last round), at 450 to 650 GB/s; several tiny kernels
  (norms, quantize, router) that are latency-bound.

**Question 2 (lever from the profile).** The shared expert of each MoE layer (up, ReLU^2 and quantize, down) is
independent of the router and the routed experts. In the profile its two IQ2_XXS matvecs run at ~230 GB/s (5.7 MB per
matrix in 24 us: launch and ramp bound). Run it on a second stream in the same CUDA graph (fork after the layer's norm,
join before the combine), the same kernels, so the bits cannot change.

- Check: `tona-bolt-bench --check-widths 2..8` and `tona-check --widths 42 --ref 4` (`TONA_DETERMINISTIC=1`), SHA of
  plain and dflash on 5 prompts equal to the build before.
- Pass time: `tona-bolt-bench` widths 1 to 8, `TONA_CUDA_SH_FORK=0` against 1 (development builds, 3 rounds
  interleaved) as the first look; then clean checkouts of `39ee3aca` and the commit, interleaved, 2 rounds.
- Server: code, prose, code 2K, prose 2K, plain and dflash, 3 requests x 2 starts per arm, opposite order.
- Expectation: -1.9 ms of the shared expert at best if fully hidden; the experts fill the SMs, so I expect a part of it:
  pass -1 to -2 % at widths 1 to 3 (where the pass is dominated by small kernels), 0 to -1 % at width 8. Tolerance
  +-1 point; the noise of one `tona-bolt-bench` number is about 2 %.
- Decision: bits differ, or no width better and some worse beyond noise: drop. Better at widths 1 to 3 without a loss at
  others: keep, default on, `TONA_CUDA_SH_FORK=0` turns it off.

**Active tooling.** `TONA_DETERMINISTIC=1` in the check runs only; `TONA_CUDA_SH_FORK`; Nsight Systems in question 1 only.

## Profile (question 1): width 8, 8 passes, `39ee3aca`

Wall 25.2 ms per pass inside the traced region (kernel time 20.0 ms per pass, the rest is gaps between kernels). Per
pass, kernel time and launches; GB/s from the shapes: Bolt has 40 Mamba-2, 8 attention and 40 MoE blocks, the MoE
block has 496 routed experts (9 used per token, 2048 x 1024 up and 1024 x 2048 down at 264 and 528 bytes per row of
IQ2_XXS), and a shared expert 5376 x 4096 up and 4096 x 5376 down (IQ2_XXS).

| Kernel | ms per pass | share | launches per pass | bytes per pass | GB/s |
|---|---:|---:|---:|---:|---:|
| routed experts (`k_matvec_q8_exp_w32_rows<16,4>`, up and down) | 6.97 | 34.8 % | 80 | 3.1 GB (72 work items x 1.08 MB x 40 layers, upper bound) | <= 450 |
| NVFP4 Tensor-Core, `ssm_in` 18560 x 4096 | 2.85 | 14.2 % | 40 | 1.71 GB | 600 |
| NVFP4 Tensor-Core, `ssm_out` 4096 x 8192 | 1.45 | 7.3 % | 40 | 0.76 GB | 520 |
| IQ2_XXS rows, shared expert up and down | 1.94 | 9.7 % | 80 | 0.45 GB | **235** |
| Q8_0 rows (latent, attention, LM head) | 1.02 | 5.1 % | 41 | | |
| Q8_0 Tensor-Core | 0.95 | 4.8 % | 72 | | |
| GQA split and combine | 1.05 | 5.2 % | 16 | KV of 8 tokens, 2K context | |
| F32 router matvec | 0.81 | 4.0 % | 40 | 0.33 GB | 400 |
| RMSNorm + quantize | 0.69 | 3.4 % | 89 | | |
| Mamba-2 scan | 0.60 | 3.0 % | 40 | | |
| router top-k, conv, gate norm, combine, residuals, quantize (11 kernels) | 1.7 | 8 % | | | |

- Gaps: 25.2 ms wall against 20.0 ms of kernel time means 5 ms per pass (20 %) without a kernel running: about
  1,000 kernel launches per pass (8,024 in 8 passes). Nsight Systems adds to these gaps; the share is an upper bound.
- The routed experts are the largest item and read at most 450 GB/s in the pass, against 600 to 680 in the isolated
  bench (`test_cuda_matvec --bench`). The experts of 8 tokens overlap little (about 67 distinct of 72 draws), so DRAM
  traffic is close to the upper bound used here.
- Small kernels dominate the rest: the shared expert reads 0.45 GB in 1.94 ms (235 GB/s, 5.7 MB per matrix, about 24
  us per launch where 6 us would stream it), as do the router, norms, quantize and the Mamba kernels.
