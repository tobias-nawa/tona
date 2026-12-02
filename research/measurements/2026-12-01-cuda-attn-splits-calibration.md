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
| 5060 Ti | HD128, 2 KV heads (Bolt) | 64 | 64 (the engine's model, 32 heads; this table's Python check used 16 and said 128) | 1.000 | 1.005 |
| 5060 Ti | HD256, 4 KV heads | 32 | 64 | 1.046 | 1.096 |
| 4090 / 5060 Ti | HD256, 1 KV head | 256 / 64 | 128 / 128 | 1.088 / 1.066 | same |

On the unfitted GPU the model's count for the two real layouts (2 KV heads) is 128 for Ornith (9 % off the best, 64) and 64 for Bolt (the best), as the engine's `AttnModel` computes it with Bolt's 32 heads. The count is a boundary case there (64 and 128 within 9 %), and an earlier fit with other coefficients (a first
numpy search, objective on all cases only, mean 1.048 and 1.060) named 64: the coefficients are not stable at such a boundary,
so the start timing decides it: it takes another count when that is more than 1 % faster, as the sweep says it is here (the timing run on the 5060 Ti is in the last section).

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

## Rule 3 and the start timing on the RTX 5060 Ti (plan, written before the runs)

Question 1 (rule 3): do the counts the model or the start timing can pick on a shipped model besides 128 (dense) and 32 (Coder
sparse cells) keep the quality? Counts: dense 64 (Ornith and Bolt; 32 only for 4 KV heads, no shipped model), Coder sparse 16 and 64.
Question 2: which count does the start timing pick on the 36-SM GPU for Ornith and Bolt, and what does the start cost, so that the
9 % miss of the model (128 where 64 is best) is shown corrected.

- Machine: 5060 Ti VM, GPU 1 only (`CUDA_VISIBLE_DEVICES=1`), every run under `flock /root/timing.lock`; build of this branch
  (sm_120, cuda 13.2, `TONA_PORTABLE_X86=ON`), own directory.
- Rule 3: `tona-bolt-bench --nll-out`, `TONA_DETERMINISTIC=1`, `TONA_CUDA_CPU_KEEP=-1`; A = the count pinned to the old value
  (`TONA_CUDA_ATTN_SPLITS=128`, `TONA_CUDA_QSA_SPLITS=128` as in main before #183), B = the candidate; 4,000 teacher-forced steps
  one token at a time after a prompt of 16,000 tokens (ids of each model's own tokenizer, `tona-tokenize`, of the engine's source code:
  text the models predict, not noise); paired block bootstrap (`scripts/nll-compare.py`, blocks of 64, 4,000 resamples) of B - A.
  Pass: the upper 95 % bound below 0.01 nats. Runs: Ornith 128 and 64, Bolt 128 and 64, Coder 128, 64 and 16 (the 32 against 128 is
  in the 4090 section of #183).
- Expectation: |delta| below 0.005 nats (a change of the order of fp32 sums; the 4090 gave -0.0015 to +0.0036 for 32 Coder splits).
  Size: 4,000 steps with a per-step sd of 0.1 to 0.3 nats gives an interval of +-0.005; 7 runs of about 10 minutes.
- Start timing: 5 starts per model without a pin (`TONA_VRAM_GB=14` for Ornith and Bolt), the log line names the model's count, the
  picked count and the cost; expectation: 64 for Ornith and Bolt (the sweep says 64 is 9 % and 0.5 % faster than 128 there) at 30 to
  100 ms.
- Active tooling: none besides the variables named.

## Result: rule 3 and the start timing on the RTX 5060 Ti

Machine: 5060 Ti VM, GPU 1, every run under the shared timing lock, sm_120, cuda 13.2, build of `perf/cuda-attn-splits-calib` (own directory).
Text: the engine's source code, tokenized by each model's own tokenizer; prompt 16,000 tokens, 4,000 teacher-forced steps one token at a time;
`TONA_DETERMINISTIC=1`, `TONA_CUDA_CPU_KEEP=-1`; A pins the old count (128; Coder sparse 128 as in main before #183), B the candidate.
Paired block bootstrap (`scripts/nll-compare.py`, blocks of 64, 4,000 draws) of B - A over the same 4,000 steps:

| Model | A | B | Mean NLL A | Mean NLL B | Delta -log p [95 % interval] | Verdict |
|---|---|---|---|---|---|---|
| Ornith | 128 | 64 | 0.5365 | 0.5369 | +0.0004 [-0.0030, +0.0039] | pass |
| Ornith | 128 | 32 | 0.5365 | 0.5379 | +0.0013 [-0.0022, +0.0047] | pass |
| Bolt | 128 | 64 | 0.5505 | 0.5502 | -0.0003 [-0.0014, +0.0008] | pass |
| Bolt | 128 | 32 | 0.5505 | 0.5503 | -0.0002 [-0.0017, +0.0014] | pass |
| Coder sparse | 128 | 64 | 0.4626 | 0.4600 | -0.0026 [-0.0063, +0.0009] | pass |
| Coder sparse | 128 | 16 | 0.4626 | 0.4605 | -0.0022 [-0.0057, +0.0015] | pass |

The upper 95 % bound is below 0.01 nats for every count the model or the start timing can pick on a shipped model (Coder sparse 32 against
128 is in the 4090 section of #183, the dense 128 is the old value). The size matches the plan (interval +-0.003 to +-0.004).

Start timing, 5 unpinned starts per model (`TONA_CUDA_CPU_KEEP=-1`, `TONA_VRAM_GB=14` for Ornith and Bolt), the three timing points summed:

| Model | Model's count | Picked, 5 of 5 starts | Summed pass time per count (us) | Start cost |
|---|---|---|---|---|
| Ornith | 128 | 32 | 32: 446 to 449, 64: 451, 128: 506 to 508 | 92 to 99 ms |
| Bolt | 64 | 64 | 32: 496, 64: 477, 128: 479 to 480 | 95 ms |
| Coder sparse | (32, not modelled) | 32 | 16: 173, 32: 162, 64: 188 | 36 to 39 ms |

The model's 128 is wrong on this GPU for Ornith (12 % slower than the picked 32 on the timing points; the sweep's 9 % at 64); the timing replaces it with a count more than 1 % faster in all 5 starts. For Bolt the model already says 64 and the timing confirms it in all 5 starts (an earlier version of this file and of the report to the coordinator said the model gave 128 for Bolt: wrong, the log line is `Bolt attention splits: 64 (model 64 ...`). It prefers 32 to the
sweep's 64 for Ornith because the two are within 1 % there and the timing points differ from the sweep's (2048 tokens at width 4, 16,384 at widths 1 and 4,
Ornith with 2 KV heads and the full pass including the combine). Both counts pass rule 3.

## Decode speed on the RTX 5060 Ti with the picked counts (plan, written before the run)

Question: does the start calibration speed up the decode on a second GPU, where it picks other counts than 128 (Ornith 32, Bolt 64; the model itself already says 64 for Bolt)?
A: `TONA_CUDA_ATTN_SPLITS=128` pinned (the old constant), B: the calibration (auto). Same build (this branch), GPU 1 under the shared timing lock,
`tona-bolt-bench --widths 1,4`, 64 tokens per width after a prompt of 256 (context 2048) and 16,000 tokens (context 20,000), `TONA_CUDA_CPU_KEEP=-1`
(every miss on the CPU, as in the 4090 runs), `TONA_VRAM_GB=14`; Ornith and Bolt, 4 rounds, arm order alternated per round.
Expectation (B against A): Ornith at 16,000 tokens -1 to -8 % per pass (the timing points say 12 % on the attention kernel, a part of a pass),
at 256 tokens -0 to -2 %; Bolt within +-1.5 % (64 against 128: 0.5 % on the timing points); a result outside it is a finding.
Size: per-pass sd of 0.1 to 0.3 % on the 4090 runs; 4 rounds give +-0.3 % to +-0.5 %, enough for 1.5 %.
Active tooling: none besides the variables named.

## Result: decode speed on the RTX 5060 Ti with the picked counts

Pass time in ms of the decode, mean (sd) of 4 rounds, A = `TONA_CUDA_ATTN_SPLITS=128`, B = auto (Ornith 32, Bolt 64), 64 tokens per width, `TONA_CUDA_CPU_KEEP=-1`:

| Model | Prompt | W | A | B | B vs A |
|---|---|---|---|---|---|
| Ornith | 16,000 | 1 | 18.70 (0.18) | 18.59 (0.07) | -0.6 % |
| Ornith | 16,000 | 4 | 29.99 (0.40) | 29.61 (0.76) | -1.3 % |
| Ornith | 256 | 1 | 15.27 (0.49) | 15.05 (0.58) | -1.4 % |
| Ornith | 256 | 4 | 21.36 (1.81) | 21.36 (1.33) | 0.0 % |
| Bolt | 16,000 | 1 | 56.48 (1.55) | 54.63 (0.52) | -3.3 % |
| Bolt | 16,000 | 4 | 122.87 (2.77) | 119.88 (3.54) | -2.4 % |
| Bolt | 256 | 1 | 41.73 (0.64) | 41.88 (1.32) | +0.4 % |
| Bolt | 256 | 4 | 92.66 (2.57) | 93.38 (2.97) | +0.8 % |

B is not slower than A at 16,000 tokens (-0.6 to -3.3 %), where the attention matters; at 256 tokens all differences are inside the spread (-1.4 to
+0.8 %). The Ornith 16,000-token gain (-0.6 and -1.3 %) is at the low edge of the plan's -1 to -8 % (the attention kernel is 12 % faster on the timing
points, but with every miss on the CPU the pass is dominated by the expert compute, so the attention is a small part of it); the Bolt W1 and W4 gains
are larger than the 0.5 % of the timing points and sit within about one sd of A (A's spread is 1.5 to 3.5 ms: run-to-run noise of the Bolt arms on this VM, so
no more is claimed than "not slower, 0 to 3 %"). With 4 rounds the interval of each cell is about +-1 to +-3 %: the 5060 Ti numbers show no loss and a
small gain, they do not show a precise size.
