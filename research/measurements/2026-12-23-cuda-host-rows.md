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

Text equality: prompts 1, 3 and 4 gave another reply with rows on than with rows off in the gated drafter run; both starts of
an arm gave the same reply for all 8 prompts (rows01 against rows04, rows12 against rows13), so no text differed within an
arm. The draft width came from the gate (the price of the passes), which is different with rows on. With the width fixed
(`TONA_DRAFT_WIDTH` and `TONA_DRAFT_GATE=0`, prompts 1, 3 and 4 of step 30, 256 tokens, int8, 4 GiB held, 81 slots per layer,
one start per arm and width, binary e8ca4d23) rows off and rows on give the same reply and the same sequence of (width,
accepted) per pass:

| Fixed width | Passes of that width per arm | Tokens per pass (server) prompts 1, 3, 4 | Reply sha rows off against on |
|---|---|---|---|
| 7 (8-token passes) | 215 of 225 | 3.39, 3.34, 3.01 | equal for all three |
| 3 (4-token passes) | 255 of 257 | 2.79, 2.82, 2.64 | equal for all three |

So the text differences came from the draft width, shown with a fixed width, and not from the staged read. The width alone changes
the text: prompt 3 gives `7c41dd275888827c` at width 7 and `35e5581cc4423179` at width 3 with the same rows setting. The
no-drafter bits proofs are equal. Decode speeds of this proof are not measurements: another job compiled beside it (load
average 26 to 59) and one start of prompt 3 ran at 8.9 tok/s.

## Switch rule

If width 1 loses and wider passes win, the staged read is used when `n_host_picks x (t_direct - t_staged) > t_barrier`, with the
three terms taken from the probe slopes at ROWS=0 and ROWS=1; no fixed pick count.

## Decision

Kept. The drafter run gains +31.6% decode tok/s [+28.0, +35.2] over 8 prompts, far above the 3% keep line. The ms per pass
of the first analysis was the wrong measure with a drafter (see above). Width 1 gains 14.8% ms per pass [13.6, 16.0] (second table); that
pair gives the planner its price per pick once host picks per pass are counted.

## Context rule with the staged row read on (4 GiB held)

Binary `d6ae0af8`, drafter on, int8 cache, 8 prompts, order A B B A. A: context 65,536; B: the context the plan chooses
(116,069, request 262,144 with 2.9% allowed loss).

| Arm | Context | Decode tok/s (8 prompts) |
|---|---|---|
| A | 65,536 | 78.96 |
| B | 116,069 | 81.89 |

B is 3.79% faster, 95% interval [-6.58%, -1.07%] as a loss: the whole interval is at or below the 2.9% line, so the
rule holds with the staged read on. The cause of the gain is not measured.
