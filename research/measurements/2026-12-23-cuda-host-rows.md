# CUDA Inkling 2 Mini: staged row read of host experts (plan, numbers pending)

Status: kernel and unit test are written; the unit test passes on the RTX 5060 Ti (`test_cuda_matvec`, new
`check_host_rows`). Bits and speed runs are queued. Replace this block with the results and the `tools/hw_report.py` and
`tools/quiet_check.py` output before and after, then add the row.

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
| Keep rule | paired per prompt (8 prompts, ABBA), 95% t interval over the 8 differences has its lower end above 0 and the mean is at least 3% of the pass |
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
| ms per pass, int8, mean of 8 prompts | pending | pending |
| Paired gain, 95% interval | pending | |
| ms per host pick (probe slope, width 2 to 8) | 0.40 to 0.42 | pending |

Width 1 reference (derived, not measured): the bits runs decode at 29 to 30 ms per pass with 4 GiB held (92 of 128 experts resident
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

Pending. A gain below the keep rule is not dropped on that alone: the next step is the counter profile
(`lts__t_sectors_aperture_sysmem_op_read` against the bytes needed) to see whether rows are read twice.
