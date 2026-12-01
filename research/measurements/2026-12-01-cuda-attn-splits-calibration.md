# Split count of the CUDA decode attention: model, fit on the RTX 4090, check on the RTX 5060 Ti (2026-12-01, #136, #185)

Plan: [2026-12-01-cuda-attn-splits-calibration-plan.md](2026-12-01-cuda-attn-splits-calibration-plan.md).

## Question

Which split count does the decode attention need on a GPU it was not tuned on? The rule: a stable formula over hardware
quantities with few coefficients; the start measurement checks it, it does not replace it.

## Data

`tona-attn-sweep` (private buffers, no model): time of one pass (split kernel and combine) for head dim 256 and 128 (group 8),
KV heads 1, 2, 4, 8, context 512 to 32768, pass width 1, 4, 8, splits 8 to 256; 757 rows per GPU, best of 3 runs of 20 launches.

- [RTX 4090 (128 SMs, 1008 GB/s)](2026-12-01-cuda-attn-splits-sweep-rtx4090.csv)
- [RTX 5060 Ti (36 SMs, 448 GB/s)](2026-12-01-cuda-attn-splits-sweep-rtx5060ti.csv)

## Model

Time of a pass in us, `AttnModel` in `engine/backend/cuda/split_pick.h`:

    t(S) = 3.789 + max(waves * ctx / S * 0.7699 * hd/256, ctx * n_kv * hd * 4 * nb / (bandwidth * 0.9359)) + 0.009034 * S * nb * n_head * hd/256
    waves = ceil(S * n_kv * nb / (SMs * 8))

A block walks its `ctx / S` tokens serially; blocks run in waves; the pass cannot read the KV cache faster than the memory
bandwidth; the combine costs per split. Inputs: SM count, bandwidth (memory clock and bus width), heads, head dim.
Coefficients (fixed cost, per token, bandwidth share, combine, blocks per SM) come from `tools/fit_attn_splits.py`
(seeded random search, the same numbers on every run) over the 4090 sweep only. Objective: the mean over all sweep cases of
time(model's count) / time(best count), plus three times the same over the layouts the engine runs (the one count with the
smallest time summed over the three calibration points). Rerun:

    python3 tools/fit_attn_splits.py research/measurements/2026-12-01-cuda-attn-splits-sweep-rtx4090.csv \
        research/measurements/2026-12-01-cuda-attn-splits-sweep-rtx5060ti.csv

## Result

Mean cost over the best count (1.00 = always the best):

| GPU | model, all cases | model, engine layouts | fixed 32 | fixed 64 | fixed 128 |
|---|---|---|---|---|---|
| RTX 4090 (fitted) | 1.050 (worst 1.35) | 1.021 | 1.44 | 1.16 | 1.22 |
| RTX 5060 Ti (not fitted) | 1.077 (worst 1.42) | 1.029 | 1.13 | 1.10 | 1.23 |

On the GPU it never saw the model is 1.08 of the best over all cases, against 1.23 for the fixed 128.

The count one process uses (summed over the three calibration points, 2048/width 4, 16384/width 1, 16384/width 4), cost of the
model's count against the measured best, and of the fixed 128:

| GPU | layout | measured best | model | model cost | fixed 128 cost |
|---|---|---|---|---|---|
| 4090 | HD256, 2 KV heads (Ornith) | 128 | 128 | 1.000 | 1.000 |
| 4090 | HD128, 2 KV heads (Bolt) | 128 | 128 | 1.000 | 1.000 |
| 4090 | HD256, 4 KV heads | 64 | 64 | 1.000 | 1.100 |
| 5060 Ti | HD256, 2 KV heads (Ornith) | 64 | 128 | 1.092 | 1.092 |
| 5060 Ti | HD128, 2 KV heads (Bolt) | 64 | 128 | 1.005 | 1.005 |
| 5060 Ti | HD256, 4 KV heads | 32 | 64 | 1.046 | 1.096 |
| 4090 / 5060 Ti | HD256, 1 KV head | 256 / 64 | 128 / 128 | 1.088 / 1.066 | same |

On the unfitted GPU the model's count for the two real layouts (2 KV heads) is 128, 9 % (Ornith) and 0.5 % (Bolt) off the best
(64). The count is a boundary case there (64 and 128 within 9 %), and an earlier fit with other coefficients (a first
numpy search, objective on all cases only, mean 1.048 and 1.060) named 64: the coefficients are not stable at such a boundary,
so the start timing decides it: it takes another count when that is more than 1 % faster, as the sweep says it is here (the timing itself was not run on the 5060 Ti).

## Not covered

- The sparse-cell attention of the Coder (16/32/64 timed at start, default 32): not modelled; the sweep has rows
  (`qsa256`) for a later fit.
- One KV head: the model undershoots on the 4090 (128 against 256); no shipped model has this layout.

## Start calibration on the 4090 (the first version, measured counts only)

Counts 128 (Bolt), 128 (Ornith), 32 (Coder) in all runs; start cost 24 to 61 ms; 54 of 54 width checks (`--check-widths`) with 0
differing positions, including pinned counts 16, 32, 64.

Decode ms per pass (mean of rounds, arms rotated per round, every miss on the CPU; `calibrated` = this branch, `fixed` =
`perf/cuda-attn-splits`, `main` = served main). Short: prompt 256, 4 rounds; long: prompt 20000, 3 rounds.

| Model | width | prompt | calibrated | fixed | main |
|---|---|---|---|---|---|
| Bolt | 1 / 4 / 8 | 256 | 10.05 / 15.80 / 21.91 | 11.51 (spread 2.2) / 16.52 / 21.96 | 10.12 / 16.20 / 22.18 |
| Ornith | 1 / 4 | 256 | 5.05 / 7.94 | 4.96 / 7.71 | 5.07 / 8.26 (spread 1.2) |
| Coder | 1 / 4 | 256 | 10.53 / 15.73 | 10.53 / 15.72 | 10.68 / 16.10 |
| Bolt | 1 / 4 / 8 | 20000 | 11.01 (1.2) / 16.87 / 25.35 (2.3) | 10.42 / 17.05 / 24.44 | 10.79 / 16.95 / 25.16 |
| Ornith | 1 / 4 | 20000 | 5.58 / 9.57 | 5.58 / 9.53 | 6.37 (1.4) / 9.52 |
| Coder | 1 / 4 | 20000 | 21.23 / 27.92 | 21.22 / 27.90 | 21.38 / 28.48 |

On the 4090 the calibration picks the fixed values (10 starts per model: Bolt 128, Ornith 128, Coder 32, no variation), so
it equals `fixed` within the spread (Bolt W8 long, 25.35 against 24.44, comes from one 28.0 round of three; the bimodal main
lottery of the earlier notes). The start costs 24 to 61 ms per model.
The model (before timing) names the same counts as the timing on the 4090.
