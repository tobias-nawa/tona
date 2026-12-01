# Mac: time of the batched verify pass by tokens and slots, and the cost table `PassCosts::multi` (follow-up of #165)

`Generator::allocate` shares the `BMAX = 8` tokens of a batched pass between the conversations by the expected rate
`sum w * E / t(N)`, with `t` taken from `PassCosts::multi[N]`, N the tokens of all slots together. The Metal backend of
Ornith (and of the Coder and Bolt) fills `multi` with the single-slot pass costs (Ornith at 3.5K depth: 26.1, 39.3,
48.8, 57.6, 68.3, 80.0, 90.0, 97.6 ms for N = 1 to 8, `arch/qwen35moe/backend.mm`). With batched decode on, a pass over
N tokens of K slots reads the weights once but runs the recurrent state and attention per slot, so its time differs from
the single-slot one. The measurement of #165 (`2026-12-01-mac-draft-budget.md`) shows tokens per pass 7 % (2 slots) and
14 % (4 slots) below the serial path; this file measures the pass time by N and K and checks the table against it.

## Plan

### 1. Batched pass time by tokens and slots

- **Scope**: `tona-bench` with the new option `--slots K` (K slots prefilled with their own prompts, then passes of one
  `forward_multi` over K slots of WIDTH tokens each, all committed; the time of one pass), Ornith with
  `TONA_METAL_BATCH_MULTI=1` and `TONA_SEQS=4`, prefill 3,500 tokens per slot (4K context), 48 decoded tokens per slot
  and round, 3 rounds after one warmup. Points (K x WIDTH = N): 1 x 1, 1 x 2, 1 x 4, 1 x 8 (control against the table);
  2 x 1, 2 x 2, 2 x 3, 2 x 4 (N = 2, 4, 6, 8); 3 x 1, 3 x 2 (N = 3, 6); 4 x 1, 4 x 2 (N = 4, 8). 12 starts, about 20 min.
  `hw_report` and `quiet_check` before and after; measured only on a quiet machine (the other user of the Mac decides
  when), the load recorded either way.
- **Size arithmetic**: the table has 8 entries and the allocation moves by marginal costs of about 10 ms per token;
  to see a 10 % deviation of a pass (5 to 10 ms) the spread of a point must stay below 2 %: 3 rounds of 48 tokens give
  the median of 3 passes-means with a spread of 0.3 to 1.5 % (earlier `tona-bench` runs of the same method).
- **Expectation** (source: the server run of #165, 4K x 4: 61 to 63 tok/s combined at about 6 tokens per pass is about
  95 ms per pass, against 80.0 ms of the table at N = 6): the single-slot controls (K = 1) within 3 % of the table; the
  batched passes 1.05 to 1.3 times the table value of the same N, the excess growing with K (per-slot state and
  attention). Tolerance: 10 percentage points on the ratio. A ratio below 1 would mean that sharing the weights makes the
  batched pass cheaper than the table, which is the case in which the table makes `allocate` too timid.
- **Active tooling**: `TONA_SEQS`, `TONA_METAL_BATCH_MULTI`, no drafter, no profiler, no other `TONA_*` variable. No build
  or other GPU job during the run.

### 2. A table for the batched pass (only if section 1 finds the table off by more than 10 %)

`PassCosts::multi` of the Metal Ornith table (the data stays in the backend, no change of generator code), then the
server run of #165 again (4K x 2 and 4K x 4, `BATCH_MULTI=1`, tokens per pass and combined decode, text unchanged under
`TONA_DETERMINISTIC=1`); written with its expectation after the result of section 1.

## Results

### 1. Batched pass time by tokens and slots (2026-12-01 06:53 to 07:11, build of PR B plus `--slots`, 12 + 4 starts)

Pass time in ms, median of 3 rounds (min to max), against the table `multi` of the Metal Ornith (single-slot costs, taken
under `TONA_DETERMINISTIC=1`):

| K slots x WIDTH | N | Measured (ms) | Table (ms) | Ratio |
|---|---|---|---|---|
| 1 x 1 | 1 | 25.5 (25.0 to 25.7) | 26.1 | 0.98 |
| 1 x 2 | 2 | 38.1 (37.8 to 38.2) | 39.3 | 0.97 |
| 1 x 3 | 3 | 48.5 (48.3 to 49.3) | 48.8 | 0.99 |
| 1 x 4 | 4 | 51.3 (51.2 to 52.0) | 57.6 | 0.89 |
| 1 x 5 | 5 | 59.9 (59.4 to 65.2) | 68.3 | 0.88 |
| 1 x 6 | 6 | 69.5 (67.9 to 71.7) | 80.0 | 0.87 |
| 1 x 7 | 7 | 79.7 (76.0 to 82.6) | 90.0 | 0.89 |
| 1 x 8 | 8 | 81.1 (80.2 to 81.7) | 97.6 | 0.83 |
| 2 x 1 | 2 | 43.9 (43.4 to 44.1) | 39.3 | 1.12 |
| 2 x 2 | 4 | 58.2 (57.0 to 62.5) | 57.6 | 1.01 |
| 2 x 3 | 6 | 73.3 (72.1 to 74.3) | 80.0 | 0.92 |
| 2 x 4 | 8 | 92.3 (90.1 to 93.1) | 97.6 | 0.95 |
| 3 x 1 | 3 | 58.0 (55.6 to 60.0) | 48.8 | 1.19 |
| 3 x 2 | 6 | 84.2 (83.8 to 87.8) | 80.0 | 1.05 |
| 4 x 1 | 4 | 68.5 (68.1 to 69.2) | 57.6 | 1.19 |
| 4 x 2 | 8 | 108.6 (106.5 to 109.4) | 97.6 | 1.11 |

Read against the plan: the single-slot controls are within 3 % of the table up to N = 3 and 11 to 17 % below it from N = 4
(the half-MMA verify of the production numerics; the table was taken with `TONA_DETERMINISTIC=1`, which switches it
off), a deviation outside the 3 % of the plan. The batched passes are 0.92 to 1.19 times the table: slower than it at
low N and many slots, faster at high N with few slots; the plan expected 1.05 to 1.3. What a batched pass adds to the
single-slot pass of the same N is the same per slot: 5.8, 6.9, 3.8, 11.2 ms (2 slots), 9.5, 14.7 ms (3 slots), 17.2, 27.5 ms
(4 slots), that is 3.8 to 11.2 ms per further slot, median 6.4 ms; `t(N, K) = t1(N) + 6.5 (K - 1)` describes the 8
batched points within 3 to 7 %.

Consequence for `allocate`: it adds a draft token when its expected gain over the added time beats the current rate
`E / t`. The table is too low for the batched pass at K = 3 and 4 (larger `t` lowers the rate to beat, so more drafts pay
off) and too high at N >= 4 in production numerics (smaller added time per token, more drafts pay off), so both
errors make the allocation timid. The marginal time per token at 4 slots, (108.6 - 68.5) / 4 = 10.0 ms, equals the
table's (97.6 - 57.6) / 4 = 10.0 ms.

### Test conditions of section 1

First batch 06:53 to 07:07, second batch (1 x 3, 5, 6, 7) 07:08 to 07:11, build of this branch with the `--slots`
option. `hw_report` and `quiet_check` before and after in `2026-12-01-mac-batched-pass-cost-logs/` (`cond-before.txt`,
`cond-after.txt`, `cond-before2.txt`, `cond-after2.txt`). Before the first batch: do not measure, load 16.3 from the build
that had just finished and other programs at 18.7 %; after: warning (14.5 %, load 2.7); second batch: warning (19 %
other programs). Another user was working on the Mac; the 1 x 1 and 1 x 2 points of the first minutes match the table (0.97
to 0.98), so the early load did not move them. The numbers are medians of 3 rounds with a spread of 1 to 6 %
(`2 x 2`, `1 x 5`); read to about 5 %.

### 2. Table for the batched pass (plan, written before the run)

- **Change**: `PassCosts::multi_slot` (ms added by each slot beyond the first in a batched pass, default 0, so nothing
  changes for another backend) is added to the pass time in `Generator::allocate`; the Metal Ornith fills `multi` with
  the measured single-slot production table above and `multi_slot = 6.5`. `TONA_METAL_COSTS` (0 the old tables, 1 the new
  one for batched passes only, 2 for batched and single-slot passes `pass`) selects the arms in the same build.
- **Scope**: server, Ornith, summarisation prompt of the earlier runs (so tokens per pass are comparable with the
  4K x 4 and 16K x 2 rows of PR B), 4 rounds (round 0 prefill, 3 decode), 128 tokens: 4K x 2, 4K x 4 and 16K x 2 with
  `TONA_METAL_COSTS` 0, 1 and 2, and 16K x 1 for 0 and 2 (the single-slot control: `pass` changes the width choice of one
  agent). 11 starts, about 25 min. Then `TONA_DETERMINISTIC=1` identity: text of arms 0 and 1 equal at 4K x 4.
- **Size arithmetic**: the gain to see is 1 to 3 % of combined decode; the spread of the runs is 0.1 to 0.6 % (3 decode
  rounds, PR B to D), so one start per cell resolves 1 %.
- **Expectation** (hypothesis): at 4K x 4 tokens per pass 1.50 to 1.55 to 1.6 to 1.7 and combined decode +1 to +5 %
  (the added time per slot lowers the rate the next draft has to beat from `E/t` of the old table; the production
  table lowers the cost per token further); 4K x 2 and 16K x 2 within +0 to +3 %; the single-slot control with `=2`
  within -1 to +3 %. Tolerance 1 point. A cell more than 1 % below the old table's is a finding, and the default stays at 0.
- **Decision rule**: the default becomes the best arm if no cell is below 0 % by more than the spread and some cell gains
  more than 1 %.
- **Active tooling**: `TONA_METAL_COSTS`, `TONA_METAL_BATCH_MULTI=1`, production numerics (and `TONA_DETERMINISTIC=1` in
  the identity check only). No build or other GPU job during the run.
