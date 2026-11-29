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

## Result (question 2): shared expert on a second stream (`08864994` against `39ee3aca`, clean checkouts, interleaved)

`quiet_check` before: warning (the build just before the run), after: ok. SM clock mean 1806 MHz over 347 samples,
software power cap in 178 of them. Development builds (3 rounds, `TONA_CUDA_SH_FORK=0` against 1) gave the same picture
as the clean builds below (widths 1 to 3 and 6 better by 2.8 to 4.4 %, widths 5, 7, 8 within +-1 %).

- **Bits:** `tona-check --widths 42 --ref 4` (`TONA_DETERMINISTIC=1`) 0 of 105 rows not bit-identical; `--check-widths 2..8`
  0 positions differ; SHA of plain and dflash equal between old and new on 5 prompts and on all 48 runs of the matrix.
- **Pass time** (`tona-bolt-bench`, ms, mean of 2 rounds, old -> new):

| Width | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| old | 10.16 | 12.97 | 15.28 | 18.10 | 20.64 | 23.21 | 24.86 | 27.87 |
| new | 9.93 | 12.36 | 14.66 | 17.91 | 20.75 | 22.81 | 25.21 | 27.73 |
| change | -2.2 % | **-4.8 %** | **-4.0 %** | -1.0 % | +0.5 % | -1.7 % | +1.4 % | -0.5 % |

- **Server** (6 runs per cell, 3 requests x 2 starts, opposite order), tok/s, old -> new:

| Workload | plain | dflash |
|---|---|---|
| code (47) | 102.2 -> 103.7 (+1.5 %) | 228.9 -> 229.3 (+0.2 %) |
| prose (48) | 101.6 -> 103.5 (+1.9 %) | 161.3 -> 163.3 (+1.2 %) |
| code 2K | 99.8 -> 101.6 (+1.8 %) | 127.4 -> 129.5 (+1.6 %) |
| prose 2K | 99.2 -> 101.0 (+1.8 %) | 143.5 -> 144.7 (+0.8 %) |

- Read against the plan (widths 1 to 3 -1 to -2 %, width 8 0 to -1 %): the narrow widths gain more than expected
  (-2.2 to -4.8 %), the wide ones are inside the noise. Plain decode, which runs at width 1, gains +1.5 to +1.9 % with
  spreads under 0.8 tok/s. Dflash gains +0.2 to +1.6 %, inside its 10 % spread except at code 2K and prose.
- **Decision (plan rule): keep**, default on, `TONA_CUDA_SH_FORK=0` turns it off. Bit-identical, better at widths 1 to 3
  and in plain decode, no width worse beyond noise.

## Next lever (from the profile)

The whole pass at width 8 is 27.7 ms of which, per the trace, 20 ms are kernel time and 5 ms gaps between ~1,000
kernels. Estimates, each from the table above:

1. **Routed experts, 7.0 ms at <= 450 GB/s.** At 700 GB/s they would take 4.4 ms (-2.6 ms, -9 % of the pass). The last
   round's narrow loads did not help (section 10 of the w20c note), so the limit is elsewhere (occupancy of the
   9,216-block grid with 128 threads, activation reads, expert-id indirection); not found without hardware counters.
2. **Fuse the small kernels of a layer.** RMSNorm + quantize (89 launches, 0.69 ms), router top-k, ReLU^2 + quantize
   (about 1,000 launches in total, ~1.7 ms of "small" kernels plus the ~5 ms gaps): fusing the quantize into the
   matvec prologue and the ReLU^2 into the expert up epilogue removes about 200 launches per pass; estimate -1 to
   -1.5 ms (-4 to -5 %), bit-identical if the arithmetic is unchanged.
3. **More forks**: the attention-free Mamba layers have 5 kernels per layer in one chain and the f32 router matvec
   (0.81 ms) could run beside the latent-down projection; estimate -0.3 to -0.5 ms.

Not built in this round: lever 1 has no diagnosis, lever 2 changes 6 kernels across 3 files and needs its own plan.

## Lever 2, fusion of small kernels: residual add into the next RMSNorm (built, measured, dropped)

Plan (written before the run). Question: do the ~1,000 launches per pass cost time in the gaps (5 ms per pass in the
trace), so that removing 200 of them gives -1 to -1.5 ms (about 5 us per launch)? First fusion, the one with the most
launches and no new kernel: the residual add of every block (`k_add_scaled` after Mamba and attention, `k_add2_residual`
after MoE; 88 launches per pass) goes into the next `k_rmsnorm_q8_t` (its `AddRes` path, extended by a scale and a
second delta, the same expressions `res + y * scale` and `res + (y + y2)`). The add of a layer whose input is tapped
for the drafter, and at the end of each of the 4 graph parts, stays a separate launch. Check: `--check-widths 2..8`,
`tona-check --widths 42 --ref 4`. Speed: `tona-bolt-bench` widths 1, 2, 3, 8, 3 rounds interleaved against `08864994`
(development build). Expectation: -0.4 ms (88 launches x ~5 us), -1.5 to -3 % at width 1. Decision: under -1 % at every
width: drop the fusion and with it the plan for the other 100 launches (combine + quantize, gate norm + quantize), because
they would remove fewer launches than this one.

Result: bit-identical (0 positions differ at widths 2 to 8, 0 of 92 rows not bit-identical), but the pass time did not
move: width 1 9.98 -> 9.98 ms (0.0 %), width 2 12.54 -> 12.51 (-0.2 %), width 3 15.14 -> 14.80 (-2.2 %, one round
differs by 0.4 ms, the other two by 0.1), width 8 27.45 -> 27.58 (+0.5 %). Removing 88 launches therefore saves at most
~0.1 ms (roughly 1 us per launch inside a graph), not 5 us. The 5 ms of "gap" in the Nsight trace therefore do not come from the launch count; where they come from is not checked
(untested guess: the wait of each kernel for the end of the one before it). Forks that overlap independent chains did
reduce the pass (the shared expert: -2 to -5 % at widths 1 to 3), fusion did not.
Decision: dropped, the code is not in the tree. The plan for fusing quantize into the matvec prologue and ReLU^2 into the
expert epilogue is not pursued: the ReLU^2 is already fused with its quantize (`k_relu_sq_q8`), and the remaining
fusions would remove fewer launches than the 88 measured here.

## Lever 3: latent projection on a third stream next to the router (plan, then result)

Plan (written before the clean run). In each resident MoE layer the router matvec and top-k and the latent-down
projection with its quantization read the same input (`xn`, `xq`) and feed the routed experts; they run one after
the other now. The latent chain (`k_matvec_q8_rows` 25 us and a quantize, 40 per pass) moves to its own stream and joins
before the expert up projection (the experts overwrite `xq` only after that). Same kernels, so bits cannot change.
`TONA_CUDA_LAT_FORK=0` turns it off.
- Development look (3 rounds, interleaved, fork off against on, `tona-bolt-bench`): widths 1, 2, 3, 4, 6, 8 -2.1, +1.3,
  -1.4, -3.2, -0.5, -1.5 %; `--check-widths 2..8` 0 differ, `tona-check --widths` 0 of 92 not bit-identical.
- Clean run: `08864994` (shared-expert fork) against the new commit, 3 rounds interleaved at widths 1 to 8, SHA of plain and
  dflash on 5 prompts, server code, prose, code 2K, prose 2K (3 requests x 2 starts per arm). Expectation: -1 to -2 % at
  widths 1 to 4, 0 to -1 % at width 8 (hides about half of the 25 us x 40 of the latent projection, as the shared expert did).
  Noise of one number about 2 %. Decision: no width worse beyond noise and the mean over widths 1 to 8 better than -0.5 %:
  keep; else drop.

### Lever 3 result (`c54da154` against `08864994`, clean checkouts, interleaved; `quiet_check` before and after: ok)

- **Bits:** `tona-check --widths 42 --ref 4` 0 of 105 rows not bit-identical; `--check-widths 2..8` 0 positions differ;
  SHA of plain and dflash equal between old and new on 5 prompts and in all 48 matrix runs.
- **Pass time** (`tona-bolt-bench`, ms, mean of 3 rounds, old -> new): width 1 9.91 -> 9.77 (-1.4 %), 2 12.70 -> 12.51
  (-1.5 %), 3 15.19 -> 15.31 (+0.8 %), 4 17.52 -> 17.65 (+0.8 %), 5 20.54 -> 20.06 (-2.3 %), 6 22.23 -> 22.71 (+2.2 %), 7
  25.47 -> 25.38 (-0.4 %), 8 26.96 -> 27.63 (+2.5 %). Mean over the 8 widths **+0.07 %**; single numbers vary by +-2 %
  between rounds. The development run (-1.3 % mean) did not repeat.
- **Server** (6 runs per cell), tok/s, old -> new: plain code 103.9 -> 106.0 (+2.0 %), prose 103.6 -> 105.6 (+1.9 %),
  code 2K 101.3 -> 102.3 (+1.0 %), prose 2K 101.0 -> 102.0 (+1.0 %), spreads 0.5 to 2.6 tok/s; dflash 230.4 -> 230.6,
  163.7 -> 163.5, 130.3 -> 129.7, 144.7 -> 143.3 (-1.0 to +0.1 %).
- **Decision (plan rule: mean over widths 1 to 8 better than -0.5 %):** not met (+0.07 %), the code is reverted. The only
  consistent gain is plain decode (+1.0 to +2.0 %, width 1: -1.4 %), the wide passes of dflash show +2 % worse at widths 6 and 8
  (inside the noise). The commit stays in the history (`c54da154`) if plain decode alone is judged worth a third stream.
