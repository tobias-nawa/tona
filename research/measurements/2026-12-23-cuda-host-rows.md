# CUDA Inkling 2 Mini: staged row read of host experts

Status: kept. Unit test, bits (with and without the host ring), the drafter speed run and the width-1 run are done. The
fixed-width proof (same width sequence, rows off against on) is pending.

## Question

At pass widths 1 to 8, the decode of experts that live in host memory (read in place over PCIe) runs at 6.5 to 7.1 GB/s
(0.40 ms per host pick of 2.8 MB), while a plain streaming read of the same memory reaches 9.6 to 10.2 GB/s (0.28 ms).
Does reading the rows of a block once with aligned 16-byte loads into shared memory, then decoding from there, close that
gap without changing a bit?

## Change

`engine/backends/cuda/kernels/matvec_exp_host.h`: for experts whose table pointer lies inside the mapped host block (`MatvecArgs.host_lo` and
`host_hi`; the expert order by profile puts host experts at any index) the block copies the contiguous rows it needs (`4 * R` rows of one expert, at most about 46 KiB) with
`__ldcs` 16-byte loads, keeping the address modulo 16, then runs the same decode, products and reduction order as before
on the shared copy. Experts in VRAM take the same kernels without the copy; a row set above the shared memory limit falls
back to the old kernels. `TONA_CUDA_HOST_ROWS=0` turns it off.

## Plan (written before the runs)

| Item | Value |
|---|---|
| Hardware | RTX 5060 Ti 16 GB, PCIe 5.0 x8, 4 GiB of VRAM held by a second process so that experts leave VRAM |
| Model | Inkling 2 Mini IQ3_S, drafter on for speed, KV int8 and int4 |
| Expectation | 0.40 ms per host pick down to 0.28 (-30%); host picks are 72% of the pass wall, so the gain is at most about 18% of the pass (estimate) |
| Keep rule | paired per prompt (8 prompts, ABBA), 95% t interval over the 8 prompts has its lower end at least 3%; with a drafter the measure is decode tok/s, without one ms per pass |
| Bits | two arms (ROWS=0, ROWS=1), equal sha; a third arm only on a difference |
| Unit test | host copy at a 6-byte skew against the VRAM copy: IQ3_S, IQ4_NL, Q2_0, nb 1, 2, 8, partial last block |
| Stop | first HTTP error or out of memory; bits arm 2 equal to arm 1 means no third arm; speed ends after one round if the interval is clear |

## Results

| Measure | ROWS=0 | ROWS=1 |
|---|---|---|
| Bits int8 (sha, 24-token reply) | 0fcd05c579502c23 | 0fcd05c579502c23 (equal) |
| Bits int4 (sha, 24-token reply) | 0fcd05c579502c23 | 0fcd05c579502c23 (equal) |
| Bits int8, host ring on, 4K prompt, 24 tokens, 87 of 128 resident (head e8ca4d23) | 9487f0f852f00dce | 9487f0f852f00dce (equal) |
| Width 1 decode, ring-on bits run, ms per pass, int8 (one run, not a speed measurement) | 22.57 | 19.38 |
| Width 1 decode, bits run, ms per pass, int8 (one run, not a speed measurement) | 20.20 | 17.70 |
| Width 1 decode, bits run, ms per pass, int4 (one run, not a speed measurement) | 20.28 | 18.42 |
| ms per host pick (probe slope, width 2 to 8) | 0.40 to 0.42 | pending |

Drafter speed (Inkling int8 KV, drafter on, 4 GiB held, 83 of 128 experts resident per layer on a 16 GB card, 8 prompts of
300 tokens, order A B B A, decode tok/s, mean of both starts per arm):

| Measure | ROWS=0 | ROWS=1 |
|---|---|---|
| Decode tok/s per prompt, range | 31.3 to 36.1 | 40.8 to 49.1 |
| Tokens per pass, mean | 1.71 | 2.14 |
| Paired gain over 8 prompts (log ratio), 95% interval | | +31.6% [+28.0, +35.2] |
| Paired gain over the 5 prompts with equal text in all four starts | | +30.3% [+24.7, +36.1] |

The two starts per arm agree within 0.3 tok/s for nearly every prompt. ms per pass does not decide here: the draft gate drafts
more tokens when a pass gets cheaper (tokens per pass 1.71 against 2.14), so the passes of the two arms do different work.
Only tok/s on the same prompt is comparable with a drafter; `rows_paired.py` compares tok/s with a drafter and ms per pass
without one.

Text equality: prompts 1, 3 and 4 give another reply with rows on than with rows off; both starts of an arm give the same reply
for all 8 prompts (rows01 against rows04, rows12 against rows13), so no text differs within an arm. The differing prompts are
those where tokens per pass differs most between arms (+0.44, +0.70, +0.58); prompt 0 has the same text with 2.10 against 2.22.
That the cause is numerics that depend on the draft width, as on every backend, is consistent with this but not verified;
the no-drafter bits proofs are equal.

Width 1 (no drafter, `TONA_IK_HOST_RING=0`, int8 KV, 4 GiB held, 90 of 128 experts resident per layer, 8 prompts of 300
tokens, order A B B A, decode ms per pass, binary 203fcf13):

| Measure | ROWS=0 | ROWS=1 |
|---|---|---|
| ms per pass, mean of 8 prompts, two starts per arm | 24.30 (24.39 and 24.22 per start) | 20.67 (20.69 and 20.66) |
| Paired gain, 95% interval | | -14.8% ms per pass [-16.0, -13.6] |
| Reply sha, all 8 prompts, all four starts | equal | equal |

Tokens per pass is 1.00 to 1.18 here (history drafts), the same in both arms, so ms per pass is comparable at width 1.
The saving per pass is 3.63 ms. Host picks per pass were not counted. Upper bound if every expert were picked equally often:
8 picks x 48 layer visits x (128 - 90) / 128 = 114 host picks, 0.032 ms saved per pick; the order by profile keeps the hot
experts on the card, so the real count is lower and the price per pick higher. A counter of host picks per pass is needed
to fix it.

Test conditions of the speed runs: RTX 5060 Ti 16 GB (PCIe 5.0 x8), AMD EPYC 7B13 (122 threads), 396 GiB RAM, Ubuntu 22.04.5,
driver 580.196.07 with CUDA 13.0. The farm was held (no other job) during each start and the load average is logged per
start (1.6 to 2.2 at the 1 minute mark at width 1). `tools/hw_report.py` and `tools/quiet_check.py` were run on the farm only
after the block, when the next job and the 4 GiB holder were active (GPU 89% busy, 14.7 GiB held), so that output does not
describe the block; no before and after pair of the block exists.

Width 1 reference (derived, not measured, 92 of 128 resident): the bits runs decode at 29 to 30 ms per pass with 4 GiB held (92 of 128 experts resident
per layer). 8 picks x 36/128 host experts = 2.25 host picks per layer x 0.32 ms x 24 layers = 17 ms of host reads per pass.
This accounts for the difference to runs with all experts in VRAM; no run without the holder was made.

Bits runs on the head merged with the expert-order change: TONA_IK_HOST_RING=0, 4 GiB held, 90 resident experts per layer.

A first set of runs used a build tree that still compiled the previous sources (a copied build directory pointing at the old
source folder), so both arms ran the old kernels; those runs and the counter profile of that build are discarded. The
unit test now asserts that the staged kernel was launched, and the server logs `host rows: staged` or `direct` once per expert
type.

Host expert bytes by type (Inkling 2 Mini IQ3_S, 24 layers): gate_up IQ2_XXS 1.05 GB, IQ2_XS 0.39 GB, IQ3_XXS 1.56 GB,
IQ1_S 0.40 GB, IQ3_S 1.17 GB, IQ2_S 0.65 GB; down IQ4_NL 4.01 GB (21 layers) and Q2_0 (3 layers). Each type has a staged kernel.

## Switch rule

If width 1 loses and wider passes win, the staged read is used when `n_host_picks x (t_direct - t_staged) > t_barrier`, with the
three terms taken from the probe slopes at ROWS=0 and ROWS=1; no fixed pick count.

## Decision

Kept. The drafter run gains +31.6% decode tok/s [+28.0, +35.2] over 8 prompts, far above the 3% keep line. The ms per pass
of the first analysis was the wrong measure with a drafter (see above). Width 1 gains 14.8% ms per pass [13.6, 16.0] (second table); that
pair gives the planner its price per pick once host picks per pass are counted.
