# Bienenelfe 1.1 (kolibri1) IQ2_XS on HIP against the CPU oracle, decode NLL (2026-12-23)

Issue: #1638

Model: `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` (21.3 GB). Backend: `hip-gfx1200`, RX 9060 XT, plain decode in passes of 1
token, `TONA_DETERMINISTIC=1`. Reference: the CPU oracle in f32 (`tona-logits-dump --oracle`), same token ids.

## Plan

- **Question:** is the mean decode -log p of the card worse than the oracle's by more than 0.01 nat?
- **Decision:** upper end of the 95% interval (blocks of 64 tokens) below 0.01 means the model computes correctly on HIP;
  above it the cause is looked for first (layer by layer).
- **Size:** the per-token difference has sd 0.23 on the first 320 tokens, so an interval of +-0.01 needs
  (1.96 * 0.23 / 0.01)^2 = 2,000 tokens; 320 tokens (5 blocks) cannot decide. Stages: 320, 1,280 (20 blocks), 2,400
  (the last 215 tokens also pass the sparse selection, which starts above 2,184 keys). Stop when the upper end is below
  0.01.
- **Text:** repository source code (Python and C++ headers), tokenized with the tokenizer of the model file.
- **Active tooling:** none; quality only, so the busy machine does not distort the numbers (load and swap below).

## Test conditions

- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM; RAM 60.5 GiB
- OS: Fedora Linux 44, kernel 7.3.4; hip 7.16.26385
- Commit: `46c5dab5` kernels (the build used for 320 and 1,280 tokens), `565e7146` for the mini runs; kernels unchanged between them
- Quiet check after the runs: do not measure (64% CPU used by other jobs, load 22.7, 1.65 GiB VRAM held by others, swap in use)

## Results

| Tokens | Mean dNLL (card minus oracle) | 95% interval, 64-token blocks | Blocks | Top-1 equal | Relative logit difference, median / worst |
|---:|---:|---|---:|---:|---|
| 319 | -0.0266 | [-0.0468, -0.0074] | 5 | 300 / 319 | 0.082 / 0.403 |
| 1,279 | +0.0026 | [-0.0074, +0.0137] | 20 | 1,209 / 1,279 | 0.075 / 0.468 |
| 2,399 | -0.0001 | [-0.0084, +0.0082] | 38 | 2,263 / 2,399 | 0.077 / 0.492 |

Per-token sd of the difference 0.188 at 2,399 tokens. Positions 0 to 2,183: mean +0.0004 (standard error 0.0040);
positions 2,184 to 2,398 (sparse selection active): mean -0.0054 (standard error 0.0141), top-1 197 / 215.
The early negative mean at 319 tokens vanished with length. Result: upper end 0.0082, below 0.01.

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
