# Start calibration of the decode-attention split count (#136): plan

## Plan (written before any run)

**Question and decision.** `kAttnSplits` is 128 (dense decode attention of Bolt, Ornith) and 32 (sparse-cell attention of the Coder), both measured on the RTX 4090 only
(`2026-12-01-cuda-attn-splits-4090.md`). #136 asks for a count found at start for the GPU and model in use. Decision: the start calibration replaces both defaults if (a) the
4090 is at least as fast as with 128 / 32 at W = 1, 4, 8 (Bolt) and W = 1, 4 (Ornith, Coder) at 256 and 20K context, within the spread, (b) the start time grows by less than 0.2 s,
(c) width identity holds (`tona-bolt-bench --check-widths 2,3,4,8`: 0 mismatches). Otherwise the fixed values stay as the default and the calibration stays behind
`TONA_CUDA_ATTN_CAL=1` with a drop record.

**Design.** One count per process, found once before the first pass and the same for every width and every context, so that the attention output of a position never depends on the
width (a count per context bucket is not taken: a position's partial sums would change when the context crosses a bucket during one sequence, which breaks the identity of a sequence
with its own replay). The engine times its own attention launcher: after the scratch is allocated for the largest candidate, `calibrate_splits(launch)` runs the launcher for the
candidates 32, 64, 128 (256 where the GPU has more than 128 SMs) at a synthetic position of 2,048 and of 16,384 on the real KV buffer (contents are irrelevant for the time), 20 timed
launches each after 3 warm-up launches, one `cudaEvent` pair per candidate; the count with the smallest sum of the two medians wins, with a tie going to the larger count (the measured
default) when the difference is under 1 %. The sparse-cell attention of the Coder reads at most about 2,000 cells per token, so its count is calibrated with the same function over the
candidates 16, 32, 64 on a synthetic cell table of 2,000 cells. `TONA_CUDA_ATTN_SPLITS` and `TONA_CUDA_QSA_SPLITS` stay as overrides (no calibration when set). The scratch of the dense
attention is sized by the largest candidate (128 where the GPU has at most 128 SMs: no VRAM added on a 16 GB card).

**Alternative checked first: a formula.** 128 splits * 2 KV heads = 256 blocks = 2 blocks per SM on the 4090 (128 SMs); the issue reports 64 equal to 128 on 36 SMs and 128 better on 170 SMs.
`splits = clamp(pow2(2 * SMs / n_kv), 32, 128)` gives 128 (4090), 32 (5060 Ti, untested; the issue says 64 = 128 there), 128 (5090). One GPU measured here: the data cannot fix the formula, so the
timed calibration is the primary route; the formula is the fall-back if the calibration fails (a launch error: the fixed defaults).

**Recipes.** (1) Start cost: `tona-bolt-bench` start to first token, 5 starts per arm, calibration on against `TONA_CUDA_ATTN_SPLITS=128` (no calibration). (2) Speed: `tona-bolt-bench` widths as
above, prompts 256 (`--ctx 2048`) and 20000 (`--ctx 24000`), 6 rounds, arms rotated: build main, perf/cuda-attn-splits head (fixed defaults), calibrated. (3) Width identity:
`--check-widths 2,3,4,8` on Bolt, Ornith and the Coder with the calibrated count. (4) The count the calibration picks in 10 starts per model (stability of the choice: the same count in
at least 9 of 10). (5) Rule 3 for a count other than the defaults: teacher-forced Delta-NLL as for 32 splits (a pick equal to a default needs none).

**Expectation (with tolerance).** The 4090 picks 128 for Bolt and Ornith and 32 for the Coder in at least 9 of 10 starts (the sweep of the 4090 file); start cost 0.05 to 0.15 s (candidates * 2 contexts * 23 launches
of 10 to 60 us each, plus the event setup); speed equal to the fixed defaults within 1 % (the sd of the pass). Source: `2026-12-01-cuda-attn-splits-4090.md`.

**Active tooling.** None besides the variables named; `TONA_CUDA_ATTN_CAL=0` switches the calibration off for the baseline arm.

**Size.** The decision needs 1 % on a pass whose sd is 0.05 to 0.5 ms (0.5 to 2 %): 6 rounds give +-2 * 0.3 / sqrt(6) = 0.25 ms (1 to 2 %), as in the earlier sweep; start cost has an sd of
about 0.02 s, 5 starts resolve 0.1 s. Cost on the VM: recipe (2) 3 arms * 6 rounds * 2 prompts * 3 models, about 1.5 h of the exclusive VM; recipes (1), (3), (4) about 20 min.

## Status

Not implemented yet. The plan is for the coordinator to confirm (scope change of #136); the code starts after items 1 to 4.
