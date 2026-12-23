# Bienenelfe 1.1 (kolibri1) IQ2_XS on HIP and CUDA against the CPU oracle, decode NLL (2026-12-23)

Issue: #1638

Model: `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` (21.3 GB). Backends: `hip-gfx1200` (RX 9060 XT) and `cuda-sm120`
(RTX 5060 Ti), plain decode in passes of 1 token, `TONA_DETERMINISTIC=1`. Reference: the CPU oracle in f32
(`tona-logits-dump --oracle`), same token ids and one oracle file for both backends.

## Plan

- **Question:** is the mean decode -log p of a card worse than the oracle's by more than 0.01 nat, on each backend?
- **Decision:** upper end of the 95% interval (blocks of 64 tokens) below 0.01 means the model computes correctly on that
  backend; above it the cause is looked for first (layer by layer).
- **Size:** the per-token difference has sd 0.23 on the first 320 tokens, so an interval of +-0.01 needs
  (1.96 * 0.23 / 0.01)^2 = 2,000 tokens; 320 tokens (5 blocks) cannot decide. Stages: 320, 1,280 (20 blocks), 2,400
  (the last 215 tokens also pass the sparse selection, which starts above 2,184 keys). Stop when the upper end is below
  0.01.
- **Text:** repository source code (Python and C++ headers), tokenized with the tokenizer of the model file.
- **Active tooling:** none; quality only, so the busy machine does not distort the numbers (load and swap below).

## Test conditions, HIP

- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM; RAM 60.5 GiB
- OS: Fedora Linux 44, kernel 7.3.4; hip 7.16.26385
- Commit: `46c5dab5` kernels (the build used for 320 and 1,280 tokens), `565e7146` for the mini runs; kernels unchanged between them
- Quiet check after the runs: do not measure (64% CPU used by other jobs, load 22.7, 1.65 GiB VRAM held by others, swap in use)

## Test conditions, CUDA

- CPU: AMD EPYC 7B13, 122 virtual cores; GPU: NVIDIA GeForce RTX 5060 Ti, sm_120, 16 GiB; RAM 396 GiB (shared)
- OS: Ubuntu 22.04.5, kernel 6.8; driver 580.196.07, CUDA 13.5
- Build: the release candidate tree of this date (`642f3eb4`) with the `tona-logits-dump` target added for CUDA
- Quiet check: the machine was shared with other jobs (load average 36 after the run); this is a quality measurement, so
  the load does not enter the numbers, and the decode kernels are deterministic

## Results, HIP

| Tokens | Mean dNLL (card minus oracle) | 95% interval, 64-token blocks | Blocks | Top-1 equal | Relative logit difference, median / worst |
|---:|---:|---|---:|---:|---|
| 319 | -0.0266 | [-0.0468, -0.0074] | 5 | 300 / 319 | 0.082 / 0.403 |
| 1,279 | +0.0026 | [-0.0074, +0.0137] | 20 | 1,209 / 1,279 | 0.075 / 0.468 |
| 2,399 | -0.0001 | [-0.0084, +0.0082] | 38 | 2,263 / 2,399 | 0.077 / 0.492 |

Per-token sd of the difference 0.188 at 2,399 tokens. Positions 0 to 2,183: mean +0.0004 (standard error 0.0040);
positions 2,184 to 2,398 (sparse selection active): mean -0.0054 (standard error 0.0141), top-1 197 / 215.
The early negative mean at 319 tokens vanished with length. Result: upper end 0.0082, below 0.01.

## Results, CUDA

Same ids, same oracle file, `tona-logits-dump` on the card, `cmp.py` on the host.

| Tokens | Mean dNLL (card minus oracle) | 95% interval, 64-token blocks | Blocks | Top-1 equal | Relative logit difference, median / worst |
|---:|---:|---|---:|---:|---|
| 1,279 | +0.0011 | [-0.0092, +0.0128] | 20 | 1,214 / 1,279 | 0.074 / 0.586 |
| 2,399 | +0.0003 | [-0.0081, +0.0087] | 38 | 2,272 / 2,399 | 0.076 / 0.586 |

Per-token sd of the difference 0.200 at 2,399 tokens. Upper end 0.0087, below 0.01.

CUDA against HIP on the same tokens (2,399): mean +0.0004, interval [-0.0088, +0.0097], top-1 agree 2,271 / 2,399, relative
difference median 0.077, worst 0.614. The 1,279-token comparison gives mean -0.0015 [-0.0115, +0.0086], 1,216 / 1,279.
The two backends are within the noise of each other; both stay at the rounding floor below.

## Why the relative difference is 0.08

`tona-check --noise 1` on the same file (700 characters of code and 8 steps, 165 steps): the oracle with int8
activation rounding against the exact oracle gives top-1 154 / 165, worst relative deviation 0.478, nll shift +0.011
[-0.017, +0.052]. The card's worst value (0.49) equals this floor: the spread comes from the 8-bit activations of the
decode kernels. The NVFP4 K/V cache is applied by both sides.

## Mini model (smoke test)

`mini-bienenelfe.gguf` (24 experts) faulted on HIP before `565e7146`: the megakernel is compiled for the wide router rows
and the host sized the mailbox wide only above 256 experts. With the fix, 121 steps run: top-1 88 / 121, worst relative
0.461, card minus oracle nll +0.605 [+0.356, +0.761]; the oracle's own int8 rounding gives 84 / 121, 0.453, +0.405
[+0.229, +0.562]. The mini separates crashes and gross errors, not 0.01 nat.
`tools/backend_mini_check.py --backend hip --only kolibri`: widths bit-identical, prefill states equal.
