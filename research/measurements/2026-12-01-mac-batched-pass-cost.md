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

### Result of section 2 (2026-12-01 07:14 to 07:27, 11 server starts, production numerics, 4 rounds, 128 tokens)

Combined decode of all agents, tok/s, median over 3 decode rounds (min to max), and tokens per pass per slot of round 1:

| Shape | `TONA_METAL_COSTS=0` (old table) | `=1` (new, batched only) | `=2` (new, batched and single-slot) | Tokens/pass per slot, 0 / 1 |
|---|---|---|---|---|
| Ornith 4K x 4 | 63.80 (63.37 to 63.91) | 64.75 (64.68 to 64.76), +1.5 % | 64.95 (64.83 to 64.98), +1.8 % | 1.59, 1.51, 1.49, 1.42 / 1.53, 1.65, 1.69, 1.62 |
| Ornith 4K x 2 | 52.57 (52.37 to 52.68) | 53.19 (53.17 to 53.26), +1.2 % | 53.10 (53.08 to 53.12), +1.0 % | 1.65, 1.87 / 1.76, 1.84 |
| Ornith 16K x 2 | 39.18 (39.15 to 39.37) | 38.35 (38.33 to 38.48), **-2.1 %** | 38.45 (38.39 to 38.68), -1.9 % | 2.05, 1.91 / 2.23, 1.91 |
| Ornith 16K x 1 | 30.73 (30.72 to 30.80) | not applicable | 30.53 (30.53 to 30.55), -0.7 % | - |

Read against the plan:

- 4K: the new table raises the mean tokens per pass at 4 slots from 1.50 to 1.62 (+8 %) and combined decode by +1.5 %
  (`=1`) and +1.8 % (`=2`); at 2 slots +1.2 and +1.0 %. Inside the expectation of +1 to +5 %, at its low end: a
  token costs nearly what the table said, so winning back a part of the 14 % of tokens per pass buys little time.
- **16K x 2 is 2.1 % slower, outside the plan** (decode rule: no cell below the old table's by more than the spread of
  0.2 to 0.5 %). Tokens per pass of slot 0 rise (2.05 to 2.23), decode falls: at 15K positions an added draft token costs
  more than the table (taken at 3.5K) says, because the attention of every added token reads a 15K cache. The same
  direction for the single-slot control `=2` (-0.7 %: the production `pass` table is lower at width 4 to 8 than the old
  one, so one agent drafts wider and pays the 15K attention). The text of `=1` and `=2` differs from `=0` at 16K x 2
  (2 hashes), as every change of the draft width does under production numerics (half MMA at width 4 and more).
- **The cause of the small gain is the depth**: the cost of a pass has a term per token and position that the static
  tables do not have. A table of one depth is right for one context length only.

Attack of the cause, not run here: a term for the attention time per added token and 1K positions in `PassCosts`
(measured by `tona-bench --slots K -p 15000` at the widths of section 1; two to three hours of runs with the prefill of
15K tokens per slot) and the depth of the conversations in `allocate`. It adds shared code that every backend would have
to fill, for a gain of 1 to 2 % at 4K.

Decision: `TONA_METAL_COSTS` defaults to 0 (the old tables), because the new tables slow 16K x 2 by 2 %. The tables,
the `PassCosts::multi_slot` field (default 0, no effect on another backend) and the `tona-bench --slots K` mode stay as
the record and as the base for a depth term.

Decision: the depth term is not built now, because the measured gain at the contexts where it helps is 1 to 2 % and
the plan for it is hours of runs; the question goes back to #165 with these numbers.

### Test conditions of section 2

07:14 to 07:27 on the build of this branch (commit `519f866d`). `hw_report` and `quiet_check` before and after in
`2026-12-01-mac-batched-pass-cost-logs/server/`. Before: warning (other programs 14.3 % of all CPU threads, load 4.8);
after: warning (6.2 %). Another user was working on the Mac; the arms alternate their order per shape and ran back to
back.

## Depth term and costs derived at start (plan, written before the code and the runs)

Request (#136): no fixed speed tables; the constants of the draft planning are calibrated at start or derived, the
environment only overrides. Section 2 above found that a table of one depth is wrong at the other depth (a drafted token
costs more at 15K than at 3.5K) and that the single-slot table of the old run was taken with other numerics.

- **Model**: the time of a pass over N tokens of K slots is
  `t = t0(N) + s * (K - 1) + a * sum_i n_i * pos_i / 1000`, with `t0(N)` the single-slot pass at depth 0 by width, `s` the
  time each further slot adds (recurrent state, KV scatter) and `a` ms per token and 1000 positions of context (the
  attention). `PassCosts` gets `depth_ms = a` (default 0); `Generator::allocate` and the width choice of one conversation
  add `a * n_i * pos_i / 1000` for the positions of the conversations (the position of each slot at the pass).
- **Derivation at start** (`backend/calibrate_costs.{h,cpp}`, backend-independent: only the `Backend` interface; the Metal
  Ornith calls it, the other backends keep their tables): on the empty backend, production numerics, slot 0: warm-up
  passes (the weights are read in), then `reps = 5` timed passes of width 1 to 8 at depth 0 (`t0`), then a prefill of 2,048
  tokens and `reps` passes of width 2, 4 and 8 at that depth (`a` from the difference to `t0`, divided by `N * 2048`);
  with 2 or more slots, passes of 2 slots x 1 and x 2 tokens at depth 0 (`s` from the difference to `t0`). Then every
  slot is reset. Medians; `t0` forced non-decreasing in N.
- **Cost of the derivation**: measured as the difference of the time from process start to the ready line with and
  without it (3 starts each); expected 5 to 10 s, dominated by the 2,048-token prefill at about 480 tok/s (4 s) and 60
  passes of 25 to 80 ms (3 s). If it costs more than 5 s, the fit is cached per model file (size and modification time) and
  device on disk and read at the next start; the cache is the second step, written only if the measurement asks for it.
- **PC and other backends**: `depth_ms` and `multi_slot` default to 0, and with 0 every term added is `+ 0.0`, so the
  chosen widths and tokens are unchanged: shown by the existing `test_generator_serial` cases passing unchanged plus a
  new case that checks that a positive `depth_ms` shortens the drafts of deep conversations and 0 does not. The
  reference bench-set on the PC before merge is the maintainers'.
- **Checks (Mac)**: `ctest -L unit`; under `TONA_DETERMINISTIC=1` the text with the derived costs equal to the text
  with `TONA_METAL_COSTS=0` (old tables) at 4K x 4 and 16K x 2 (the draft width must not change the tokens there).
- **A/B** (the decision: does `derived` replace the old default): Ornith server, summarisation prompt of the earlier
  runs, 4 rounds (1 prefill, 3 decode), 128 tokens, arms `TONA_METAL_COSTS=0` (old tables, default until now) and `=1`
  (derived at start): 4K x 2, 4K x 4, 16K x 1, 16K x 2, 32K x 1 (the 32K x 1 prefill is about 2 min per start),
  arm order alternating, 2 starts per cell and arm (the run-to-run spread of a start is below 1 %); 20 starts, about
  80 min. Section 3 of the cost file (this) records the derived values per start for the spread of the fit.
- **Expectation** (hypothesis from section 2): derived `a` about 0.4 to 0.6 us per token and position (the 15K passes of the
  attention-group file: 7.0 ms more at width 1, 20.4 ms more at width 4 than at 3.5K), `s` about 6 to 7 ms, `t0(8)` about
  75 ms; decode with `=1` against `=0`: 4K x 4 and 4K x 2 +1 to +2 %, 16K x 2 and 16K x 1 within -0.5 to +2 % (the
  depth term takes the loss of section 2 away), 32K x 1 within -0.5 to +3 %. Tolerance 1 point. A cell below -0.5 %
  is a finding and keeps the old default.
- **Decision rule**: default `derived` if no cell is below -0.5 % (the spread) and the mean over the cells is above 0.
- **Active tooling**: `TONA_METAL_COSTS`, production numerics (and `TONA_DETERMINISTIC=1` in the identity check only),
  `TONA_METAL_BATCH_MULTI=1`; no profiler. No build or other GPU job during the runs.

### Changes of the plan while building (before the A/B)

- Model: the depth term of the further slot was added after the first fits: `t = t0(N) + s (K - 1) + a sum n_i pos_i / 1000
  + b (sum pos_i - max pos_i) / 1000`. The single-slot depth fit (`a`) alone left the batched pass 15 % low at 3.5K (4 slots,
  8 tokens: 95.8 ms predicted, 108.6 ms measured at 3.5K); `b` takes the cache of each further slot.
- Derived values at 16K context (3 to 4 starts each, depth 4096, 7 passes per point): `a` 0.44 to 0.52 ms per token and
  1000 positions (spread 8 %), `b` 0.11 to 0.50 (noisy, 30 %, its share of a pass is 0.5 to 2 ms at 4K), `s` 0.8 to 2.1 ms
  per further slot, `t0(8)` 71.7 to 74.0 ms (spread 3 %), derivation 25 s at the first start, 0.0 s when read from the
  cache (the start without it is 0.5 s). The 3.5K batched points with 3 and 4 slots stay 7 to 12 % above the model: the
  cache scan of more than two slots is not seen by the two-slot depth point. The A/B shows whether that matters.
- Next step, not in this plan (hint of the maintainer): re-fitting while the server is idle (no request, machine quiet,
  abort on any request, values switched only between requests, frozen under `TONA_DETERMINISTIC=1`) or from the
  generator's own pass timings; written only if the start fit drifts (thermals, other load).

## Results of the A/B of the derived costs (2026-12-01)

Ornith, summarisation prompt, 128 tokens, 4 rounds, production numerics, `TONA_METAL_BATCH_MULTI=1`, 2 starts per cell and arm
(arm order alternating), mean of the two start medians of the combined decode in tok/s; arm 0 the old table, arm 1 the
costs derived at the first start of the cell (cache for the second). Raw data: `ab-v1-linear/` and `ab/` of the log
folder `2026-12-01-mac-batched-pass-cost-logs/`.

| Cell | v1 (linear: `t0 + s (K-1) + a n pos`) old -> derived | v2 (`+ c pos` per slot, `+ b` per further slot, depth point 8192) old -> derived | Tokens per pass v2 (old, derived) |
|---|---|---|---|
| 4K x 4 | 62.46 -> 63.55 (+1.8 %) | 62.59 -> 62.98 (+0.6 %) | 1.45 1.36 -> 1.55 1.45 |
| 4K x 2 | 51.23 -> 52.52 (+2.5 %) | 51.20 -> 52.66 (+2.9 %) | 1.87 1.65 -> 2.02 1.91 |
| 16K x 1 | 30.75 -> 31.90 (+3.8 %) | 31.01 -> 31.04 (+0.1 %) | 1.78 -> 1.76 |
| 16K x 2 | 39.31 -> 38.51 (-2.0 %) | 38.52 -> 38.08 (-1.1 %), old arm 37.77 and 39.27 | 2.05 1.91 -> 2.15 1.84 |
| 32K x 1 | 26.10 -> 25.21 (-3.4 %) | 26.21 -> 26.43 (+0.9 %) | 2.37 -> 2.13 |

Read against the plan (decision rule: no cell below -0.5 % and a mean above 0):

- v1 broke the rule at 16K x 2 (-2.0 %) and 32K x 1 (-3.4 %): at 32K the derived cost of a further token (`a` 0.48 ms per
  token and 1000 positions, 15 ms at 32K) was above the real one, tokens per pass fell from 2.37 to 1.88. The tokens of a slot
  share the scan of its cache, so the cost per token is below the linear one in the depth.
- v2 is inside the spread at 32K x 1 (+0.9 %) and 16K x 1 (+0.1 %), small gains at 4K (+0.6, +2.9 %), and 16K x 2 is -1.1 %
  with an old arm whose two starts differ by 4 % (37.77 against 39.27): the cell is not resolved by 2 starts. Mean over the
  cells +0.9 %. Not a clear win and not a loss: the gain is within +1 to +3 % where it exists.
- The derived terms vary from start to start more than the effect they produce: `a` 0.38 to 0.59 ms (spread 20 %), the scan
  term `c` 0.00 to 0.27, the further-slot term `b` 0.00 to 0.93, `t0(8)` 71.7 to 74.2 ms (spread 3.5 %). The free fit of
  four depth coefficients from points at one depth is not stable enough to be the physical model asked for.

Decision: `TONA_METAL_COSTS` stays 0 (the old table), because no cell gains more than 3 % and 16K x 2 does not clear the
rule; the derivation, its cache and the generator terms stay as opt-in, and `PassCosts` fields default to 0, so nothing
changes for another backend.

Decision: the next step is a model whose terms have a physical meaning and fewer free numbers (weight bytes over bandwidth,
per-layer latency, KV bytes times depth over bandwidth), checked on shapes it was not fitted on (maintainer rule #185),
because the free fit above is too noisy.

## Physical model of the pass time (plan, written before the runs; maintainer rule #185)

Rule: a speed constant is a formula with a physical meaning whose coefficients come from the hardware or a short
measurement, and it must predict a shape it was not fitted on. The free fit above (four depth numbers from points at one
depth) failed that: the numbers varied by 20 to 100 % from start to start.

- **Terms** of the pass time of N tokens over K slots at the positions `pos_i` (ms):
  1. `L` fixed per pass: kernel launches and the layers in sequence (latency, independent of N and of the depth);
  2. `beta * N`: per-token work in the dense layers and the shared parts (compute and writes grow with the tokens);
  3. `gamma * E_act(N)`: the expert weights read, `E_act(N) = E (1 - (1 - k/E)^N)` distinct experts of N tokens with `E`
     experts and `k` chosen per token (hyper-parameters of the model file), times the expert bytes per layer over the
     bandwidth: concave in N, as the measured `t0` (25.5, 38.1, 48.5, 51.3, 59.9, 69.5, 79.7, 81.1 ms for N = 1 to 8);
  4. `c * sum_i pos_i / 1000`: the scan of the KV cache of each slot, `c = kv_bytes_per_position / bandwidth`; for Ornith
     (45 KB per position in float32, 10 attention layers and the MTP layer) and the 334 GB/s read of the M1 Max
     (`2026-11-11-mac-bandwidth.md`) that is 0.135 ms per 1000 positions and slot: a prediction, not a fit;
  5. `a * sum_i n_i pos_i / 1000`: what a further token of a slot adds to the scan (the part of the cache read that the
     tokens of one slot do not share, KV in the cache of the compute units);
  6. `s (K - 1)`: the per-slot overhead (state, scatter, one more set of dispatches).
- **Fit**: non-negative least squares over the measured passes, with `c` bound to 0.5 to 2 times its bandwidth value
  (the physical prior); the measured quantity is the median of 3 passes.
- **Data** (`tona-bench --slots K --sweep`, new option, Ornith, `TONA_SEQS = K`, every width with `K * W <= 8`, median of 3
  passes): K = 1 at 512, 4,096, 8,192, 16,384, 24,576 and 32,000 positions; K = 2 at 512, 4,096, 8,192 and 16,384; K = 4
  at 512, 4,096 and 8,192. 13 starts, about 20 min; prefill dominates (about 85 K tokens for K = 1, 57 K for K = 2).
- **Cross-check, fit on a subset**: (a) fit on K = 1 at 512 to 16,384 positions, predict K = 1 at 24,576 and 32,000
  (extrapolation in depth, the case that broke v1); (b) fit on K = 1 and K = 2 at up to 8,192, predict K = 2 at 16,384 and
  K = 4 at 8,192 (more slots); (c) if the time allows, fit on Ornith and predict Bolt with its bytes (bandwidth and the
  structure carried over, the weights and cache bytes of Bolt from its model file).
- **Expectation**: error of the cross-check prediction below 5 % of the pass time for (a) and (b) (tolerance 3
  points; the repeat spread of one point is 1 to 3 %); `c` from the fit within a factor 2 of 0.135 ms per 1000 positions;
  `gamma * E_act(8)` about the 40 ms by which `t0(8)` exceeds `t0(1)`. A prediction error above 10 % means the structure is
  wrong and the model is not used.
- **Active tooling**: `TONA_SEQS`, `TONA_METAL_BATCH_MULTI=1`, production numerics, no drafter; no build or other GPU job
  during the runs.

### Result: the physical model against held-out shapes (sweep 2026-12-01 08:56 to 09:30, 70 passes, Ornith)

Fit script `work/pass-model-fit2.py` (bounded least squares over the passes of `tona-bench --slots K --sweep`, each point the
median of 3 passes, relative error weights not used). Model: `t = L + beta N + gamma E_act(N) + c sum pos/1000 + a sum n pos/1000
+ s (K-1) + w1 [W = 1]` with `E_act(N) = 256 (1 - (1 - 8/256)^N)` (Ornith: 256 experts, 8 used per token, from the model
data), `beta, gamma, c, a, s >= 0`, `c` within 0.5 to 2 times its bandwidth value 0.135 ms per 1000 positions and slot
(45,056 bytes per position over 334 GB/s) and `w1` free (the single-token path of the kernels).

| Fit on | Predicts | Mean / max error of the prediction | Coefficients (ms) |
|---|---|---|---|
| all 70 passes (quality of the fit) | - | 2.7 % / 14.3 % (train) | L 21.8, gamma 0.88, c 0.21, a 0.34, s 1.7, w1 -3.6, beta 0 |
| K = 1 up to 16K positions (32 passes) | K = 1 at 24K and 32K (16 passes) | **2.8 % / 6.0 %** | L 22.4, gamma 0.85, c 0.23, a 0.35, s 0.1, w1 -6.1 |
| K = 1 and 2 up to 8K (36 passes) | K = 2 at 16K and K = 4 at 8K (6 passes) | **5.2 % / 7.6 %** | L 22.0, gamma 0.85, c 0.18, a 0.39, s 3.2, w1 -3.6 |
| K = 1 up to 8K (24 passes) | K = 1 at 16K to 32K (24 passes, 4x the fitted depth) | **4.8 % / 8.3 %** | L 22.9, gamma 0.82, c 0.15, a 0.40, s 0.1, w1 -6.4 |

Read against the plan: the cross-check errors are 2.8 to 5.2 % on average and at most 8.3 % (expectation below 5 %,
failure above 10 %): met on two of three, within the tolerance of 3 points on the third. Without the `w1` term the single-token
passes were 15 % too high at depth (mean 3.6 to 5.5 %), so the structure needs it: a pass of one token per slot runs the
mat-vec kernels, not the grouped ones. The coefficients are stable over the fits: `L` 21.8 to 22.9 ms, `gamma` 0.82 to 0.88
ms per distinct expert-set unit (`gamma * E_act(8)` about 46 ms, the planned 40 ms by which `t0(8)` exceeds `t0(1)`), `c`
0.15 to 0.23 ms per 1000 positions and slot (the bandwidth value 0.135 times 1.1 to 1.7, inside the factor 2 of the plan: the
cache is read at 60 to 90 % of the measured bandwidth), `a` 0.34 to 0.40, `beta` 0 (the per-token work is inside the expert
and scan terms). The free coefficients of the earlier derivation (spread 20 to 100 %) are replaced by this structure.

Not done: fit on Ornith and prediction of Bolt (point (c) of the plan, needs the Bolt bytes and a Bolt sweep).

### Cross-check on another architecture: Bolt (plan, written before the run)

Request: fit on Ornith, transfer the hardware terms, take Bolt's sizes from its model data, predict Bolt's passes, then fit
Bolt itself and compare the coefficients. Bolt (`nemotron_h_moe`: Mamba-2 layers, few attention layers, 512 experts with 9
active, 88 layers, 74 B parameters, NVFP4) is a different layer mix than Ornith (DeltaNet and gated attention, 256 experts,
8 active, 40 layers, 36 B parameters, Q4_K_M).

- **Scope**: `tona-bench --slots K --sweep` on Bolt, the same points as the Ornith sweep (K = 1 at 512, 4,096, 8,192, 16,384,
  24,576, 32,000; K = 2 at 512, 4,096, 8,192, 16,384; K = 4 at 512, 4,096, 8,192), 13 starts, about 30 min (prefill at 156
  tok/s: 85 K tokens for K = 1, 57 K for K = 2, 50 K for K = 4).
- **Transfer without Bolt data** (the prediction): `L_B = L_O * layers_B / layers_O` (the launch latency of the layers in
  sequence: 22 ms * 88 / 40 = 48 ms; the measured Bolt width-1 pass at 3.5K is 48.3 ms); `gamma_B = gamma_O * (params_B /
  experts_B) / (params_O / experts_O) * (4.25 / 4.5)` (expert bytes read per distinct expert over the layers, from the total
  parameters per expert and the bits per weight; ratio 1.03 * 0.94); `c_B = c_O * kv_B / kv_O` with the 60 KB per position
  of the installer's Bolt model against 45 KB of Ornith (the cache scan at the same fraction of the bandwidth);
  `a_B = a_O * kv_B / kv_O`; `s` and `w1` from Ornith; `E_act(N)` from 512 and 9.
- **Expectation** (hypothesis): the prediction is within 15 % of the measured passes (the structure carries over, the
  per-layer latency and the byte ratios are rough); after fitting Bolt itself, `L`/layers within 25 % of Ornith's, `c`
  within a factor 2 of its bandwidth value (0.18 ms per 1000 positions for 60 KB), and the held-out predictions within 8 %
  as for Ornith. A prediction above 30 % off means the byte terms do not transfer between architectures.
- **Active tooling**: `TONA_SEQS`, `TONA_METAL_BATCH_MULTI=1`, production numerics; no build or other GPU job during the run.

#### Result of the Bolt cross-check (sweep 2026-12-01 09:08 to 09:30, 70 passes, build without the NVFP4 half-MMA kernel)

Script `work/pass-model-bolt.py`. The Ornith fit over all 70 passes (relative weights): `L` 21.6, `gamma` 0.87, `c` 0.21,
`a` 0.34, `s` 2.4, `w1` -4.7 ms. Transferred to Bolt by the rules of the plan: `L` 47.5 (x 88/40 layers), `gamma` 0.85 (x
1.03 x 0.94), `c` 0.28 and `a` 0.46 (x 60/45 KB), `s` and `w1` from Ornith.

| | Mean / max error | Mean signed |
|---|---|---|
| Bolt passes predicted with the transferred coefficients (70 passes) | **20.4 % / 41.6 %** | -17.2 % (predicted too low) |
| ... K = 1 / K = 2 / K = 4 | 19.1 / 21.7 / 27.6 % mean, max 41.6, 41.6, 40.6 % | -14.6 / -20.8 / -27.6 % |
| Bolt fitted itself, on the 70 passes | 2.2 % / 8.1 % | -0.1 % |
| Bolt fit on K = 1 up to 16K, predicted K = 1 at 24K and 32K | **2.0 % / 5.1 %** | +0.7 % |
| Bolt fit on K <= 2 up to 8K, predicted K = 2 at 16K and K = 4 at 8K | **1.8 % / 4.0 %** | -1.0 % |

Coefficients of the Bolt fit against the transferred ones: `L` 18.8 (0.40x), `beta` **20.8**, `gamma` **0.0**, `c` 0.133
(0.47x), `a` 0.42 (0.92x), `s` 0.0, `w1` +5.5.

Read against the plan (expectation: transfer within 15 %, failure above 30 %; Bolt's own fit within 8 % held out):

- **The structure carries over**: Bolt's own fit predicts its held-out depth and slot count within 2.0 and 1.8 % (max 5.1 %),
  as good as on Ornith.
- **The transfer of the coefficients does not**: 20 % mean error and up to 42 % (between the two thresholds, above the
  expectation). The reason is in the fit: on this build Bolt's pass time rises almost linearly in the tokens (46.9, 60.9, 81.5,
  99.1, 120.1, 149.1, 168.3, 183.4 ms for N = 1 to 8), so the fit puts it into `beta` (20.8 ms per token) and none into the
  expert term (`gamma` 0): the NVFP4 mat-vec of this build reads the weights once per token, there is no grouped kernel for
  NVFP4 (the half-MMA kernel `mvm_NVFP4` is in the LiLiCorr branch and gives 48.3 to 142.6 ms, concave like Ornith's).
  The expert term of the model describes weights shared by the tokens of a pass; where the kernel does not share them the cost
  is per token. The hardware terms did transfer in one place: `L` + `beta` for one token (39.5 ms) against 46.9 measured
  and 47.5 predicted, and `a` within 8 % (0.42 against 0.46).
- **`c` is a physical quantity and it moved as the bytes say**: Bolt's fitted scan term 0.133 against the bandwidth value 0.135 ms
  for the 60 KB of the installer's model means 22 KB per position at the bandwidth of the M1 Max, 0.37x of the 60 KB: that
  number of the installer was a fit to decode rates, not the bytes of the cache (Bolt has few attention layers); the cache
  scan of Ornith is at 1.6x its bandwidth value.

Consequence: the form holds for both architectures, the weight terms (`L`, `beta`, `gamma`) are properties of the kernel
path, not of the hardware alone, so they are measured at the start and not carried between models; `c` follows the cache bytes
of the model over the bandwidth and `a` is similar between the two. A second Bolt sweep on the build with the NVFP4 half-MMA
kernel (PR C) would show whether the transfer of `gamma` works there; it is not run here (this branch is based on PR B).

## Result: the start fit on the physical model, and its A/B (2026-12-01 09:03 to 10:05, build `d3435f14`)

The derivation at the start (`calibrate_pass_costs`) now fits the model of the header (`L`, `beta`, `gamma` with the distinct
experts, `s`, `c`, `a`, `w1`) to a sweep: widths 1 to 8 at depth 0 for 1 slot, widths 1 to 4 for 2 slots, 1 to 2 for 4
slots, 1 slot at a quarter of the depth and at the depth (8192, or half the context), 2 slots at the depth; non-negative
least squares with relative weights; the table `pass` is the model for one slot at depth 0, `multi_slot`, `scan_ms` and
`depth_ms` are `s`, `c` and `a`. The disk cache keeps the result per model, device, slots, context, `TONA_METAL_*` and build.

Stability and cost (3 uncached starts, context 16K, 4 slots): `a` 0.316, 0.319, 0.326 ms (spread 2 %), `c` 0.450, 0.409,
0.440 (spread 5 %), `s` 0.6, 0.9, 0.6 ms, `t0` at widths 1, 2, 4, 8: 23.5 to 23.6, 36.6 to 36.7, 49.5 to 49.7, 74.1 to 74.4 ms
(spread 0.5 %); the derivation takes 45 to 52 s at the first start (the prefill of 8192 tokens in two slots dominates), 0 s from the
cache; a start without it takes 0.5 s. The earlier free fit varied by 20 to 100 %; this one by 2 to 5 % in the depth terms.
The scan term `c` (0.41 to 0.45) is 3x the bandwidth value of the plan (0.135), more than the 1.1 to 1.7x of the sweep fit:
`a` and `c` are partly collinear in a fit at one depth pair.

A/B (the same 5 cells, 2 starts per cell and arm, arm order alternating; mean combined decode in tok/s, old table -> derived):

| Cell | Old -> derived | Tokens per pass (old, derived) |
|---|---|---|
| 4K x 4 | 62.62 -> 61.29 (**-2.1 %**) | 1.45 1.36 -> 1.63 1.49 |
| 4K x 2 | 51.64 -> 52.38 (+1.4 %) | 1.87 1.65 -> 2.00 1.91 |
| 16K x 1 | 31.01 -> 31.22 (+0.7 %) | 1.78 -> 1.74 |
| 16K x 2 | 39.42 -> 38.09 (**-3.4 %**) | 2.05 1.91 -> 2.19 1.95 |
| 32K x 1 | 26.18 -> 26.46 (+1.0 %) | 2.37 -> 2.37 |

Mean over the cells -0.5 %. Read against the decision rule (no cell below -0.5 %, mean above 0): not met, the two cells with
several slots lose 2 to 3 %.

Finding: with a more accurate pass time the planner drafts more at several slots (tokens per pass up at 4K x 4 from 1.40 to
1.56 and at 16K x 2 from 1.98 to 2.07) and decode goes down. The pass-time model is therefore not what limits the planning:
`allocate` weighs the expected tokens against the time of the verify pass only. What it leaves out costs per rejected draft
(the replay of the recurrent state when fewer tokens are accepted than were verified, `commit(m < n)`), the MTP head steps
and the fill after every pass; the old table, 10 to 15 % higher than the measured pass at the widths of 4 or more, covered that
by accident. That is a hypothesis; the replay cost per rejected token has not been measured.

Decision: `TONA_METAL_COSTS` stays 0 (the old table is the default), because the derived costs lose 2 to 3 % at 4K x 4 and
16K x 2. The derivation, its cache, the physical model with its cross-check (2.8 to 5.2 % on shapes not fitted, Bolt
structure confirmed) and the generator terms stay as the opt-in; every `PassCosts` field defaults to 0, so nothing changes for
another backend.

Decision: the next step on the planning is to measure the cost of a rejected draft (replay and head) and put it into the
objective of `allocate`; the pass-time model is ready for that.

## Cost of a rejected draft (plan, written before the runs)

The A/B above found that the planner drafts more with an accurate pass time and loses 2 to 3 %. `Generator::allocate` and the
chain length rule weigh the expected tokens only against the time of the verify pass; a pass with a rejected draft ends in
`commit(m)` with `m` below the width, which on Metal restores the recurrent state from its backup and replays the recurrence for
`m` tokens in a command buffer of its own (`Runner::commit`).

- **Model**: `R(m) = r0 + r1 m` for a commit with `m` accepted tokens of a pass of `W > m`: `r0` the fixed part (the state
  blit, bytes of the recurrent state over the bandwidth, and the submission and wait of one command buffer), `r1` the replay per
  accepted token (the recurrence of every DeltaNet layer for one token). A full commit (`m = W`) costs about nothing. In the
  objective of the planning the expected rejection time of a stream with `k` drafts is `(1 - prod p_j) (r0 + r1 E)`: the
  probability that not all drafts are accepted, times `R` at the expected number of accepted tokens `E`.
- **Measurement**: `tona-bench --commit` (new option): after one prefill, a pass of width `W` (2 to 8) and the time of
  `commit(m)` for `m` in {1, W/2, W-1, W}, median of 3, at 512, 4,096 and 16,384 positions (the replay should not depend on
  the depth). 3 starts, about 5 min.
- **Expectation** (hypothesis): `r0` 1 to 5 ms (the recurrent state of Ornith is tens of MB, 30 layers; the blit at 300 GB/s
  and a wait), `r1` 0.1 to 0.5 ms per accepted token, no dependence on the depth, full commit below 0.05 ms. A rejection then
  costs 2 to 8 ms, 5 to 15 % of a pass of 25 to 75 ms: the size of the gap the A/B showed. Tolerance 50 %.
- **Then**: the fields `PassCosts::reject_ms` (`r0`) and `reject_token_ms` (`r1`), default 0; the objective of `allocate` and
  of `chain_push` gets the expected rejection time; the start derivation fits `r0` and `r1` from commits of a few widths;
  `TONA_METAL_COSTS=1` takes them; then the same A/B of the 5 cells. The derived costs become the Metal default only if no
  cell is below -0.5 % (the spread) and the mean is above 0.
- **Active tooling**: `TONA_SEQS=1`, production numerics, no drafter; no build or other GPU job during the runs.

### Result: rollback cost measured, in the planning, and the A/B (2026-12-01 09:57 to 10:42)

Measurement (`tona-bench --commit`, Ornith, one slot, passes of width 2 to 7 and the commit of `m` of them, median of 3, at 512,
4,096 and 16,384 positions, 45 points): `R(m) = 1.41 + 0.171 m` ms, mean error of the fit 2.6 %; per depth 1.49 + 0.148 m
(512), 1.35 + 0.182 m (4,096), 1.38 + 0.182 m (16,384): no dependence on the depth within 10 %; a full commit costs 0.001 ms.
Against the plan (`r0` 1 to 5 ms, `r1` 0.1 to 0.5, depth-independent, full commit under 0.05): met. A rejection costs 1.6 to
2.6 ms, 3 to 10 % of a pass of 25 to 75 ms, which is the size of the loss the earlier A/B showed. Width 8 is not in the
data (the context of the bench was too small for it); the fit has widths up to 7.

Planning: `PassCosts::reject_ms` and `reject_token_ms` (default 0), `Generator::reject_cost(k, run, e) = (1 - run) (r0 + r1 e)`
for `k > 0` drafts, in the objective of `allocate` (the rollback of the stream that gets the draft is part of the time the
draft costs) and of the chain length rule; the start derivation fits `r0`, `r1` from commits of widths 2, 4 and 6 with 1 and
`w - 1` kept (6 points, 0.1 s); derived values over the five cells: `r0` 1.33 to 1.41 ms, `r1` 0.168 to 0.190 ms per token
(spread 6 and 12 %). Unit tests: the derivation recovers `r0` and `r1` of a toy backend within 5 %; a positive `reject_ms`
shortens the drafts and leaves the tokens equal; with 0 the planning is the one of before (the cases of
`test_generator_serial` pass unchanged). 94 of 94 unit tests.

A/B, the same five cells, 2 starts per cell and arm, arm order alternating, mean combined decode in tok/s:

| Cell | Old table -> derived with the rollback | Tokens per pass (old, derived) | Earlier without the rollback |
|---|---|---|---|
| 4K x 4 | 62.65 -> 62.49 (-0.3 %) | 1.49 1.42 -> 1.49 1.49 | -2.1 % |
| 4K x 2 | 51.13 -> 52.23 (+2.2 %) | 1.87 1.65 -> 2.02 1.90 | +1.4 % |
| 16K x 1 | 30.77 -> 30.80 (+0.1 %) | 1.78 -> 1.78 | +0.7 % |
| 16K x 2 | 39.17 -> 39.33 (+0.4 %) | 2.05 1.91 -> 2.19 1.97 | -3.4 % |
| 32K x 1 | 26.27 -> 26.65 (+1.4 %) | 2.37 -> 2.21 | +1.0 % |

Mean over the cells +0.8 % (earlier -0.5 %). Read against the decision rule of the plan (no cell below -0.5 % and the mean above 0):
met; the maintainer's wording "better in every cell" is not: 4K x 4 is -0.3 % with two starts of 62.67 and 62.63 against
61.70 and 63.29, inside the spread of that cell. The cells with several slots, which lost 2 to 3 % without the rollback, are at
-0.3 % and +0.4 %: the objective was the missing part, as the finding of the last A/B said.

The 4K cells derive their depth terms from a context of 4,096 (depth point 2,048): the scan term comes out 0.66 to 0.99 ms
there against 0.11 to 0.33 at 16K and 32K, so a context under 8K gives a noisy `c`; the gain at 4K (+2.2 %, -0.3 %) is within that
noise.

Decision: `TONA_METAL_COSTS` stays 0 as the default for now, because the derivation costs 15 to 52 s at the first start of
a model and a context (0 s afterwards, from the cache) and buys +0.8 % on average, +2.2 % at most, with one cell at -0.3 %.
The rule for the default was "no cell below -0.5 % and mean above 0": it is met, but a cost of 45 s at the first start
for a gain inside the spread of the cells is not worth it for a user; the idle-time fit (the maintainer's hint) removes the cost
of the start and makes the derived costs the default.

Decision: the Bolt sweep on the build with the NVFP4 half-MMA kernel (PR C) is the next measurement (the transfer of
`gamma`).

## Idle-time fit of the pass costs (plan, written before the runs)

Change (build `10ecc47c`): the first start keeps the old table (0 s). The server runs the derivation in small steps in its
idle time: after 2 s without a request, only while all slots are empty, one step per idle tick (250 ms; the longest step is a
prefill chunk of 128 tokens), abandoned for good when a request touches the backend, frozen under `TONA_DETERMINISTIC=1`. The
result goes to the disk cache (model, device, slots, context, `TONA_METAL_*`, build) and the generator takes it between
requests (`PassCosts::revision`). The scan term below 16K depth is the physical prior (KV bytes per position over the measured
copy bandwidth); it is fitted only from 16K depth on. `TONA_METAL_COSTS`: 0 old table, 1 cache or idle fit (new default), 2
derived at the start.

Scope: Ornith, production numerics, 128 tokens, 4 rounds (1 prefill, 3 reuse), the same 5 cells as before (4K x 4, 4K x 2, 16K x 1,
16K x 2, 32K x 1), 2 starts per cell and arm, order alternating. Arms: `0` old table; `I` default after the idle fit (empty
cache at the start, the script waits for the log line "pass costs from idle time" before the first request, its time is
recorded); `F` default at the first start (empty cache, requests at once, so the table stands): one start of 4K x 4 and one of
16K x 2 only, as a check that the first start equals arm `0`. 22 server starts, about 80 min plus 3 to 5 min of idle fit per start
of arm `I`.

Expectation (from the A/B of the derived costs with rollback, same cells): `I` against `0` mean +0.8 % (+2.2 % at most, 4K x 4
-0.3 %); `F` equals `0` within the spread (2 %). The idle fit takes 15 to 50 s (the 8192-token prefill in two slots dominates)
and ends before the first request. Rule for the default (unchanged): no cell below -0.5 %, mean above 0 %; then
`TONA_METAL_COSTS=1` stays the default (it is already set in the code; the table remains for the first start in any case).
The cost sums are checked against the earlier fit: the width-1 pass within 3 % of 25.5 ms.

Active tooling: `TONA_METAL_COSTS` per arm, `XDG_CACHE_HOME` one empty directory per start, `ab_load` load log; no profiler.
Test conditions: `hw_report.py` and `quiet_check.py` before and after; the machine is shared with the user's own programs,
so the load is recorded per start (own and system) and a warning does not stop the run.

### Result: idle-time fit, first start against after the fit (2026-12-01 15:26 to 16:09, build `10ecc47c`, 22 server starts)

The fit runs in the idle time as planned: it starts after the 2 s rest, ends before the first request and writes the line
"pass costs from idle time". Time from ready to the adopted costs (all starts of an arm `I` of a cell equal within 2 s):
4K x 4 and 4K x 2 46 s, 16K x 1 and 32K x 1 74 s, 16K x 2 136 s (the fit prefills two slots to half the context). Fitted
terms in all 10 starts: width 1 22.5 to 22.8 ms (the pass measured 25.5 ms in section 1 includes the head and sampling, the
fit is the layers), width 8 71.8 to 72.4 ms, rollback 1.32 to 1.40 + 0.159 to 0.181 ms per token, scan 0.178 to 0.185 ms (the
prior). Arm `F` (first start, requests at once) logged no fit: the table stood.

Mean combined decode in tok/s, 2 starts x 3 reuse rounds per cell and arm (min to max), tokens per pass in the last column:

| Cell | Old table (`0`) | After idle fit (`I`) | Difference | Tokens per pass 0 -> I |
|---|---|---|---|---|
| 4K x 4 | 63.29 (62.93 to 63.64) | 64.33 (63.85 to 64.75) | +1.6 % | 1.49 -> 1.57 |
| 4K x 2 | 52.39 (52.18 to 52.58) | 53.99 (53.93 to 54.10) | +3.1 % | 1.76 -> 1.91 |
| 16K x 1 | 31.45 (31.39 to 31.54) | 31.38 (31.31 to 31.48) | -0.2 % | 1.78 -> 1.78 |
| 16K x 2 | 39.04 (38.24 to 39.82) | 38.08 (37.47 to 38.53) | **-2.5 %** | 1.99 -> 1.97 |
| 32K x 1 | 26.40 (26.33 to 26.49) | 26.96 (26.90 to 27.00) | +2.1 % | 2.37 -> 2.21 |

Mean over the cells +0.82 %. First start (`F`, table, 1 start): 4K x 4 63.05 (-0.4 % against `0`), 16K x 2 38.08 (-2.5 %).

Read against the plan: the mean matches the expectation (+0.8 %); the cell 16K x 2 is outside it. Finding: at 16K x 2 the first
start `F`, which has no derived costs, is as slow as `I` (38.08 both); the old-table arm has rounds of 38.2 to 38.3 and of 39.7
to 39.8 (3 of 6 rounds), so its mean is the high one of two modes. The difference of that cell is not caused by the derived
costs, but the run cannot show it as a gain either. The machine was shared with the user's own programs (quiet check "do not
measure": 21 to 27 % of all CPU threads used by others, load 3.6 to 4.9, GPU 6 % busy before and after); the arms alternate
in order, but the rounds of one start are not independent of that load.

Decision: `TONA_METAL_COSTS=1` (cache or idle fit, the table at the first start) stays the Metal default: mean +0.8 %, the first
start equals the old table, no start waits. The rule "no cell below -0.5 %" is not met at 16K x 2 in this run; next step is a
repeat of that cell with 4 starts per arm on a quieter machine before the claim goes into a pull request text.

## Bolt sweep on the build with the half-precision NVFP4 matrix path (plan, written before the run)

Question: do the structure and the coefficients of the physical model (section "Physical model of the pass time") transfer from
the Bolt build used for the first cross-check to the build of the pull request with the zero-blit and expert-grouping path (C),
whose NVFP4 kernel reads the weights through a half-precision matrix multiply? The earlier cross-check found the structure
(`L`, `beta`, `gamma`, `s`, `c`, `a`) on Bolt but the weight-term coefficients did not transfer between kernel paths.

Scope: `tona-bench --sweep`, Bolt NVFP4 file, production numerics, 1 token of drafts per width 1 to 8, depth 512 to 32000 for
1 slot (6 depths), 512 to 16384 for 2 slots (4), 512 to 8192 for 4 slots (3); the build is the scratch merge of the depth branch
with C (not pushed), `TONA_METAL_BATCH_MULTI=1`. 13 runs, about 35 min including the model load per run.

Expectation: the fit of `pass-model-bolt.py` on this sweep reproduces the structure (relative error below 8 % on the shapes held
out) with a `gamma` that differs from the first cross-check by the change of the kernel path; the width-1 pass of Bolt at 512
depth is near 40 ms (earlier sweep) and falls by the half-precision path at widths of 4 or more.

Active tooling: none besides the sweep option; `TONA_METAL_*` unset except `TONA_METAL_BATCH_MULTI=1`. Test conditions before
and after in the log directory (hw_report, quiet_check); the machine is shared with the user's programs, the load is recorded.

### Finding: the two modes of the 16K x 2 cell are two different texts of slot 0

Read from the per-round records of the idle-fit A/B (`ab-idle/runs.jsonl`, same prompts, temperature 0, 128 tokens): the rounds
at 39.7 to 39.8 tok/s are the rounds in which slot 0 produced the text with the hash ending `161741` (old table, 3 of 6
rounds); the rounds at 38.2 to 38.3 produced `9a6185` (old table and first start `F`), the arm `I` produced `2264d0`,
`325f25` and `e2a23a` (37.5 to 38.5). Slot 1 gave the same text in all 15 rounds (`2dcc60`). The text of a slot differs between
rounds and starts although the prompt is the same: production numerics round the verify pass by its width (half-precision matrix
multiply from width 4), and the width a pass gets depends on the share the planner gives the slot, which follows the other slot's
acceptance. A different text is a different acceptance rate (tokens per pass of slot 0 2.05 against 2.23 within the same cell),
so the combined decode of a round is not a clean measure of the pass costs: it carries the text. It is not clock or heat (the
two modes alternate within one server start, `0-s1`: rounds 1, 3 slow, round 2 fast). Not yet checked: that the log of a slow
and a fast round differs in the widths of the passes.

Consequence for the repeat (asked for by the coordinator): per round the record keeps the hash of each slot's text and the
tokens per pass, and the arms are compared round by round on equal text (same hash in both arms), besides the mean over all
rounds; 4 starts per arm in both orders, on a quiet machine, not while the user works.

### Check of the hypothesis: 16K x 2 under `TONA_DETERMINISTIC=1` (plan, written before the run)

Hypothesis: the text of slot 0 changes between rounds because the verify width the planner chooses changes the rounding of the
pass. Check: Ornith 16K x 2, `TONA_DETERMINISTIC=1` (every width bit-identical, the costs are the fixed table), 2 server starts,
1 prefill and 3 reuse rounds each, 128 tokens. Expectation: the hash of each slot is the same in all 6 rounds. The hypothesis is
confirmed if so; if the hashes still differ, the cause is elsewhere (the timing of the other slot, the history draft) and the
claim above is withdrawn. Runs after the Bolt sweep; the same script as the A/B, the old-table arm, no idle fit. 4 min.
Besides, the repeat of the five cells reads the pass costs per width from the log of each arm (ms per verify pass), which do not
depend on the text.

### Result: Bolt sweep on the half-precision NVFP4 build (2026-12-01 16:11 to 16:33, 13 runs, scratch merge of the depth branch with C)

Width 1 at 512 depth: 45.2 ms (earlier build 46.9); width 4: 78.7 ms (99.1); width 8: 123.1 ms (183.4). The half-precision path
makes the verify pass 21 % cheaper at width 4 and 33 % at width 8; width 1 and 2 are unchanged within 4 %. The step from width 2
to 3 (57.1 to 77.7 ms) is the kernel switch of the MMA path, the following widths add 12 ms each.

Fit of the physical model (`pass-model-bolt.py`; Ornith sweep fitted first, its hardware terms transferred by model sizes):

| | Earlier Bolt build | C build |
|---|---|---|
| All Bolt passes predicted with the transferred Ornith coefficients: mean / max error | 20.4 % / 41.6 % (mean signed -17.2 %) | **7.2 % / 20.3 %** (-0.9 %) |
| ... K=1 / K=2 / K=4 | 19.1 / 21.7 / 27.6 % | 7.3 / 6.6 / 7.4 % |
| Own fit of Bolt, train: mean / max | 2.2 % / 8.1 % | 1.8 % / 9.3 % |
| Held out: depth (fit K=1 to 16K, predict 24K and 32K) | 2.0 % / 5.1 % | 2.4 % / 5.9 % |
| Held out: slots (fit K<=2 to 8K, predict K=2 16K and K=4 8K) | 1.8 % / 4.0 % | 1.2 % / 2.5 % |
| Own fit: `gamma` (ms per distinct expert), `beta` | 0.000, 20.75 | 1.266, 0.000 |
| Own fit against transferred: `L`, `gamma`, `c`, `a`, `s` | 0.40, 0.00, 0.47, 0.92, 0.00 | 0.78, 1.50, 0.32, 0.94, 1.22 |

Read against the plan: the structure holds (held-out 1.2 to 2.4 %, inside the 8 % of the plan). The finding the plan asked for:
on the earlier build the weight term was a per-token term (`beta` 20.8, `gamma` 0), the fit could not use the distinct-expert
count, and the Ornith coefficients did not transfer (20 %). On the half-precision path the fit puts the weight cost into
`gamma` (1.27 ms per distinct expert, `beta` 0) as for Ornith, and the transfer gets to 7.2 % mean (20.3 % worst, at width 3
where the MMA path starts). The rule of the physical model, one distinct-expert term from hardware and sizes, now holds for both
models on the builds of this series. Remaining difference: `gamma` is 1.5 times the transferred one (Bolt reads 4.25-bit NVFP4
with a scale per 16 values instead of the 4.5 bits assumed, and the kernel's reads per expert are not at the peak), `c` is 0.3
times (the Mamba layers keep no KV: the transferred scan assumed 60 kB per position of all layers).

Test conditions: quiet check "do not measure" at the start (23 % of all CPU threads used by others, load 5.8) and "warning" at the
end (19.5 %, load 3.6); the user's programs were running, the sweep reads the median of 3 to 5 passes per point (spread of a point
in the log). Logs: `2026-12-01-mac-batched-pass-cost-logs/sweep-bolt-c/`.

Decision: for Bolt the derivation at idle time would use `gamma` as fitted; a Bolt runner needs its own `setup_costs` (the Ornith
one is for the qwen35moe runner only). Not done: the A/B of the derived costs on Bolt, the run of a Bolt server with the idle fit.

### Result of the check: 16K x 2 under `TONA_DETERMINISTIC=1` (2026-12-01 16:33 to 16:46, 2 starts, build `10ecc47c`)

All 8 rounds (2 starts x 1 prefill and 3 reuse rounds) give the same text: slot 0 `...9df35b`, slot 1 `...6c0f14`, in both
starts. Combined decode of the reuse rounds 36.0 to 38.3 tok/s (the numbers move with the load of the shared machine, the text
does not). The hypothesis holds: with every width bit-identical the text of a slot does not change with the planner's
choices, so the modes of the production-numerics A/B are different texts, not the machine. The production-numerics result at
16K x 2 therefore cannot be judged round by round on the combined rate; the repeat compares rounds with equal text and reads the
pass time per width from the log, which does not depend on the text.

Test conditions: quiet check "do not measure" before and after, other programs 24 to 30 % of all CPU threads, load 3.6 to 5.1.

### Bolt runner: derived pass costs in idle time (functional check, 2026-12-01 16:39 to 16:43, build of this branch, 1 start)

The Bolt runner (`arch/nemotron_h/backend.mm`) has its own `setup_costs` with the same formula as Ornith's: experts from the
largest MoE layer (`n_expert_max`) and the largest `expert_used`, the scan prior from the K and V bytes of the attention layers
over the measured copy bandwidth, no MTP step or fill (Bolt has none), `serial_multi` from the batched-pass switch. Differences
to Ornith: no table of its own (without derived costs `pass_costs()` is null and the server keeps the reference's table), and
the default of `TONA_METAL_COSTS` is 0 for Bolt (opt-in) until its A/B is measured; 1 is the cache or the idle fit, 2 derives at
the start. Check: server with 2 slots, context 4K, `TONA_METAL_COSTS=1`, empty cache directory: the fit ended 91 s after the
start ("pass costs from idle time: width 1 45.2, 2 63.0, 4 106.9, 8 194.7 ms, per further slot 0.0 ms, per token and 1000
positions 0.435 ms, per slot scan 0.069 ms, rollback 2.26 + 0.781 per token ms"), the cache file was written, one request
afterwards answered normally. Widths 1, 2, 4 and 8 are within 5 % of the sweep of this build (46.9, 60.9, 99.1, 183.4 ms at
512 depth; the fit covers depth 8192 in two slots). Not measured: speed of Bolt with the derived costs; the A/B for Bolt is the
next run. `ctest -L unit`: 94 of 94 passed.

## Repeat of the idle-fit A/B on a quiet machine (plan, written before the run)

Why: the first A/B ran at "do not measure" (21 to 30 % of all CPU threads used by others, load 3.6 to 5.8), and the 16K x 2 cell
has modes that are different texts (section "Finding: the two modes ..."). Decision it serves: whether the pull request text may
claim a gain of the idle fit (the rule: no cell below -0.5 %, mean above 0 %), and a smaller size is not enough: the cell
difference to resolve is 1 to 3 % against a start-to-start spread of 0.5 to 2 %, so 4 starts per arm and cell (the 2 of the first
run give a spread of the difference of about 1 %; 4 starts halve it to about 0.5 %). 40 server starts, about 3 h.

Scope: the same 5 cells of Ornith, arms `0` (old table) and `I` (default after the idle fit), 4 starts per arm and cell, the order
of the arms alternating by start and cell, production numerics, 128 tokens, 4 rounds (1 prefill, 3 reuse). Evaluation: (1)
rounds with equal text hash of both slots in both arms, compared pair by pair (the main number); (2) the mean over all rounds
with the spread (beside it); (3) milliseconds per verify pass (1000 / (tok/s of a request / tokens per pass of that request)),
which does not depend on the text. Expectation: (3) lower in `I` at the cells with several slots by 3 to 8 % (the table is 10 to
15 % too high at width 4 or more); (1) +0.8 % mean as in the first run, within +-1.5 % per cell. Not run while the user works on
the machine: it starts when the quiet check says "quiet" or the user has left it alone; the load is recorded either way.

Active tooling: `TONA_METAL_COSTS` per arm, `XDG_CACHE_HOME` one empty directory per start, `ab_load` load log; `hw_report` and
`quiet_check` before and after.

After it, on the same night: end-to-end decode of the build with the half-precision NVFP4 path (C) against the old build for
Ornith and Bolt (the speed numbers of the pull request), and the A/B of Bolt, old table against derived costs
(`TONA_METAL_COSTS=1`, 3 cells: 4K x 2, 4K x 4, 16K x 1; 3 starts per arm).

## Result: repeat of the idle-fit A/B on a quiet Mac (2026-12-01 22:04 to 23:24, build `99e47bb3`)

Plan as written above (5 cells, 4 starts per arm, both orders, 3 reuse rounds per start after 1 prefill round, quiet gate
of the driver, `TONA_METAL_COSTS=0` arm `0` against `=1` arm `I` with the idle fit done before the first request).
Conditions: quiet check before 22:04 warning (other programs 6.4 % of the CPU; load average 16 from my own build just
before), after 23:24 ok (other programs 5.9 %, load average 1.2); the gate never paused (no "do not measure").
Logs: `2026-12-01-mac-batched-pass-cost-logs/ab-night/`.

Combined decode of all agents, tok/s, mean over all reuse rounds of 4 starts x 3 rounds per arm; "equal text" = rounds
with the same text hash in both arms, compared group by group (the main number where it exists); ms per verify pass =
1000 / (decode per agent / tokens per pass), per start, mean (text dependent, because the tokens per pass follow the text):

| Cell | Arm 0 (old table) | Arm I (idle fit) | I against 0, all rounds | I against 0, equal text (rounds 0/I) | ms per pass 0 / I |
|---|---|---|---|---|---|
| Ornith 4K x 2 | 51.17 | 53.07 | +3.7 % | none (1 text in 0, 3 in I) | 66.2 / 70.9 |
| Ornith 4K x 4 | 62.35 | 63.11 | +1.2 % | +1.5 % (12/10) | 92.0 / 97.5 |
| Ornith 16K x 1 | 30.77 | 30.90 | +0.4 % | none (1 text in 0, 2 in I) | 57.9 / 58.1 |
| Ornith 16K x 2 | 38.75 | 38.57 | -0.5 % | -2.2 % (7/4) | 96.9 / 99.1 |
| Ornith 32K x 1 | 26.11 | 26.32 | +0.8 % | +0.8 % (12/12) | 90.8 / 83.6 |

Reading against the plan (expectation: +-2 % everywhere, the idle fit pays where the old table was wrong):
- The mean over the five cells is +1.1 %; no cell is clearly faster than noise except 4K x 2 (+3.7 %), where the two arms
  produce different texts, so the gain is not separable from the text.
- 16K x 2 is -2.2 % at equal text (7 against 4 rounds) and -2.5 % in the first run: the loss at this shape repeats, about
  2 %, with the verify pass 2 % slower (96.9 against 99.1 ms). A finding, not noise; the cause is not established (the
  derived costs choose a slightly different draft width at two slots at 16K; the old table was tuned on this very shape).
- The texts differ between the arms in four of five cells (production numerics: the planner widths change the text of a
  slot), so the equal-text comparison has few rounds; the earlier determinism check (`TONA_DETERMINISTIC=1`, identical
  texts in 8 of 8 rounds) stays the proof that the fit changes only the widths.
- Decision: keep `TONA_METAL_COSTS=1` as the default for Ornith (mean +1.1 %, the one loss is 2 % at one shape and is
  stated in the pull request); Bolt stays at 0 until its A/B (stage (c)) is run.

## Plan: Bolt A/B, old table against derived costs (stage (c), 2026-12-01 23:30)

- Scope: `tona-server` on Bolt, build `99e47bb3` (no LiLiCorr drafter in this build, no MTP), production numerics, 128 tokens,
  1 prefill round and 3 reuse rounds per start; cells 4K x 2, 4K x 4, 16K x 1; arm `0` (`TONA_METAL_COSTS=0`, the table of
  the runner) against arm `I` (`TONA_METAL_COSTS=1`, idle fit before the first request); 3 starts per arm and cell, order
  alternating by start; 18 starts, about 1 h 15 min (a Bolt start takes about 2 min, the fit about 1.5 min).
- Expectation: Bolt has no MTP, so the planner uses its costs only for the width of the verify pass of several slots; the
  derived costs should match the old table within +-2 % (the old Bolt table is the Ornith table, the derived costs are
  Bolt's own); a gain is possible at 4K x 4. Source: the Bolt sweep of this file (mean model error 7.2 %).
- Tooling: quiet gate of the driver, `TONA_*` only as listed, no profiler. quiet_check before and after.

### The -2 % at 16K x 2: what the logs say and the check (plan, written before the run, 2026-12-01 23:45)

From the 24 reuse requests per arm of the quiet repeat (`ab-night`, 16K x 2): tokens per pass 1.990 (arm 0) against
2.018 (arm I), time per pass 96.9 against 99.1 ms, so the tokens per second per request 20.54 against 20.37. Arm I
accepts slightly more tokens per pass and pays more for the pass; the derived costs of that cell are width 1 24.5, 2 37.8,
4 50.6, 8 74.8 ms, per further slot 3.3 ms, per token and 1000 positions 0.362 ms, rollback 1.81 + 0.129 per token ms; the
table of the generator (arm 0, `t_xpass_`) is 24.2, 33.0, 37.1, 41.7, 48.9, 54.0, 58.4, 63.0 ms for widths 1 to 8 at no
depth. Two causes are possible and the logs cannot separate them: (1) the planner chooses other widths with the derived
costs; (2) the texts differ (2 texts in arm 0, 4 in arm I at this cell: production numerics make a slot's text depend on
the planner widths), and a text with more acceptance has more tokens per pass and a longer pass.
- The check planned here (`TONA_DETERMINISTIC=1`, both arms) cannot separate the causes: the idle fit is frozen under that
  switch, so arm I would run the fixed table too. It is dropped; the logs of the quiet repeat answer the question instead
  (result below).

### Result: the -2 % at 16K x 2 is the text, not the planner (2026-12-01, from the logs of `ab-night`)

Per round the text hash of the two slots is in `runs.jsonl`, the tokens per second and tokens per pass of each request in the
server log. Slot 1 has the same text in all 8 starts of both arms; slot 0 has two texts in arm 0 (`f4ff32` in 7 rounds,
`fbddf1` in 5) and four in arm I (`f4ff32` 4, `b562c6` 5, `8a16dc` 2, `d7cbd5` 1). Per request, tok/s (tokens per pass),
mean over the rounds of a group:

| Slot 0 text | Arm | Rounds | Slot 0 | Slot 1 | Sum of both |
|---|---|---|---|---|---|
| `f4ff32` | 0 | 7 | 21.11 (2.05) | 19.83 (1.91) | 40.94 |
| `f4ff32` | I | 4 | 21.58 (2.15) | 19.40 (1.88) | 40.98 |
| `fbddf1` | 0 | 5 | 22.32 (2.23) | 18.94 (1.78) | 41.26 |
| `b562c6` | I | 5 | 20.96 (2.15) | 19.74 (1.95) | 40.70 |

At equal text (`f4ff32`) the two arms give the same speed: 40.94 against 40.98 tok/s (+0.1 %), tokens per pass 2.05 and
2.15 for slot 0, 1.91 and 1.88 for slot 1. The texts of slot 0 move the sum by 40.70 to 41.26 (+-0.7 %), and arm I drew the
slower text more often (`b562c6` 5 of 12 rounds), arm 0 the faster one (`fbddf1`). The earlier "-2.2 % at equal text" used
the combined decode of the round (tokens divided by the wall time of the round), which adds the wait of the slower slot and
is noisier for 7 against 4 rounds; the sum of the per-request rates, which does not, shows no loss. Conclusion: no
planner effect is shown at 16K x 2; the -2.5 % of the first run and the -0.5 % mean of the repeat are within what the
text lottery of slot 0 produces (+-0.7 % in the sum, more in the combined rate). Not proven: with 4 and 7 rounds a true
loss below 1.5 % stays possible; a check without the text lottery would need a fixed text under the derived costs, which
the idle fit does not offer (it is frozen under the deterministic switch). No fix is made: no clamp is indicated.

## Result: Bolt A/B, old table against derived costs (stage (c), 2026-12-01 23:27 to 2026-12-02 00:17, build `99e47bb3`)

18 starts as planned (3 per arm and cell, 3 reuse rounds each). Conditions: quiet check before warning (load average 1.4),
after warning (load average 1.8); no pause of the gate. Logs: `2026-12-01-mac-batched-pass-cost-logs/ab-bolt/`.

Combined decode, tok/s, mean over 9 rounds per arm (min to max):

| Cell | Arm 0 (old table) | Arm I (idle fit) | I against 0 | Tokens per pass 0 / I | Texts 0 / I |
|---|---|---|---|---|---|
| Bolt 4K x 2 | 29.01 (28.87 to 29.14) | 29.03 (28.93 to 29.20) | +0.1 % | 1.00 / 1.00 | 1 / 1 |
| Bolt 4K x 4 | 33.30 (32.99 to 33.42) | 33.34 (33.13 to 33.50) | +0.1 % | 1.01 / 1.01 | 1 / 1 |
| Bolt 16K x 1 | 17.96 (17.91 to 18.03) | 18.00 (17.91 to 18.03) | +0.2 % | 1.00 / 1.00 | 1 / 1 |

Idle fit of Bolt (4K x 4, 16K x 1): width 1, 2, 4, 8 = 45.6 / 65.2 / 108.2 / 194.3 ms and 48.0 / 64.2 / 108.4 / 196.8 ms,
per token and 1000 positions 0.51 and 0.47 ms, rollback 2.4 + 0.73 to 0.82 per token ms; fit done 80 to 133 s after the
server was ready.

Reading against the plan (+-2 %): met, all three cells within +0.2 %, the same text in every round of both arms. Bolt
without a drafter runs 1.0 tokens per pass, so the planner has no draft width to choose and the costs change nothing, as
the plan expected. The derived costs pay only with the LiLiCorr drafter (stage (b): `cd` arm), whose A/B needs the build
with C and is not part of this branch.

Decision: the Bolt runner keeps `TONA_METAL_COSTS=0` as the default (opt-in); the fit works (functional check above, 18
starts without a failed request) but buys nothing without a drafter. Raising the default is a decision for the pull request
that brings the drafter.
