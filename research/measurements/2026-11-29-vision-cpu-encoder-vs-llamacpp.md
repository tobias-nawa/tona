# CPU reference encoder against llama.cpp (Ornith tower), 2026-11-29 (#46)

## Plan

- Scope: the CPU reference encoder (`engine/vision/encoder_ref.cpp`) against the encoder of llama.cpp b12828 (CPU backend, `libmtmd`)
  on the same decoded pixels and the same token budget. One image of the yardstick set (`chart-bar-months`, 900 x 550), budget 256 tokens,
  one run each. This is a correctness check of the tower (embedding deltas), not a speed measurement.
- Expectation: row-wise cosine similarity above 0.99 and a mean relative error of about 1 %. Source: llama.cpp multiplies BF16 weights
  with activations rounded to BF16 and evaluates GELU through an F16 table on the CPU, so a few 1e-3 of relative error per layer are expected
  over 27 layers; this reference computes in F32 with the tanh GELU formula.
- Active tooling: none (no profiler, no diagnostics). The plan was written after the first run; the numbers were not tuned against it.

## Setup

Shared cloud host (RTX 5060 Ti VM, GPU unused here), GCC 13, x86-64-v3 build of `tona-vision-ref` at the commit of this file's parent,
llama.cpp b12828 built CPU-only with `libmtmd`. The llama.cpp side is a small program that loads the vocabulary only, runs `mtmd_tokenize`
and `mtmd_encode_chunk` and writes the output rows. `tona-vision-ref` writes the decoded pixels next to its output so both read the same bytes.
`hw_report.py` and `quiet_check.py` were not run for this correctness check.

## Result

| | value |
|---|---|
| plan (both sides) | 900 x 550 -> 640 x 384, 240 tokens x 2048 |
| row cosine similarity, min / mean | 0.9907 / 0.99987 |
| relative error per row, mean / max | 1.0 % / 14.6 % |
| max absolute difference | 0.042 |
| Tona CPU encode time | 21 s (128 cores, F32, naive loops; not a rate to compare) |

The size plan (`smart_resize`, Pillow-compatible bicubic) is identical to llama.cpp for this image. The rows agree within the expectation; the
worst row (cosine 0.991) is a finding for the HIP encoder step: it is the reference to beat for the BF16 kernels, and the per-row error should
be looked at again with a BF16 activation variant of the reference to see how much of it is the rounding of llama.cpp.

## Not checked

Other images and budgets, the Coder and Bolt towers, llama.cpp on CUDA (the yardstick of the earlier file).
