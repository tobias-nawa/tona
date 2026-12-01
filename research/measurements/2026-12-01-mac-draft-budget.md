# Mac: sharing the verify budget of the batched pass between conversations (#165)

In a batched pass (`TONA_METAL_BATCH_MULTI=1`) all slots share `BMAX = 8` tokens. `Generator::advance` plans it in two
steps: the MTP chains are shared by `Generator::allocate` (greedy on the expected rate `sum w * E / t(N)`, with the
cost table `PassCosts::multi`), and fixed blocks (suffix-index history drafts, the thinking close, the probe) are cut to
an equal share `cap = BMAX / slots` before `allocate` counts them in full. The question of #165 is whether the equal
share of the fixed blocks, or the cost table of the Mac, leaves tokens per pass or combined decode on the table.

Reading of the code before the plan: for MTP drafts the budget is already shared by expected acceptance; the equal
share applies to fixed blocks only. The summarisation workload of the earlier runs (research/measurements/
2026-11-30-mac-batch-multi-port.md) has almost no history passes (0 to 4 of 59 to 90), so it cannot show an effect of
the equal share; a workload that copies text does.

## Plan

### 1. Where is the headroom (no code change)

- **Scope**: build of PR B (same generator code), `ornith-1.5-35b-a3b` with its embedded MTP, 4K context, 2 and 4
  agents, `TONA_METAL_BATCH_MULTI` 0 (each slot plans its own width up to 8) against 1 (shared pass). The prompt asks
  to repeat the code of the prompt verbatim (a different corpus slice per agent), 192 tokens per answer, 4 rounds (round
  0 prefill, 3 decode at depth). Server log per request: tokens per pass and passes from the history. 4 server starts,
  about 10 min. `hw_report` and `quiet_check` before and after.
- **Size arithmetic**: the question is whether a slot that copies text loses tokens per pass to the equal share; a
  copying slot can take up to 8 tokens per pass alone, 2 at 4 slots and 4 at 2 slots under the cap. If tokens per pass
  of `BATCH_MULTI=1` stay within 10 % of `=0` there is no headroom and no change is justified; if they fall by more
  than 25 % there is headroom of at most that size. One start per cell and 3 decode rounds resolve those thresholds
  (the spread of the earlier runs is below 1 %).
- **Expectation** (hypothesis, no earlier number for this workload): history passes on at least half of the passes;
  `=0` 4 to 6 tokens per pass per slot, `=1` at 4 slots about 2 (the cap), at 2 slots about 3 to 4; combined decode
  of `=1` above `=0` at 4 slots despite the lower tokens per pass (as on the summarisation workload, +50 %), with a
  smaller gain than there. Tolerance: 25 % on tokens per pass.
- **Active tooling**: `TONA_METAL_BATCH_MULTI` only, production numerics, no profiler. No build or other GPU job during
  the run.

### 2. Change and its measurement (only if section 1 shows headroom)

Not planned yet; written after the result of section 1, with the change kept small and behind the existing
`PassCosts` path.

## Results

### 1. Where is the headroom (2026-12-01 06:46 to 06:51, build of PR B, 4 server starts)

Combined decode of all agents (median over 3 decode rounds, min to max) and tokens per pass per slot (round 1, the
server's own value per request):

| Shape | `BATCH_MULTI=0` decode (tok/s) | `=1` decode (tok/s) | Delta | Tokens/pass per slot, `=0` | Tokens/pass per slot, `=1` | Passes from the history, `=0` / `=1` |
|---|---|---|---|---|---|---|
| Ornith 4K x 2, copy prompt | 40.33 (39.81 to 40.37) | 46.20 (46.19 to 46.55) | +14.6 % | 1.69, 1.69 | 1.56, 1.59 | 0 of 59 and 0 of 113 / 0 of 66 and 0 of 120 |
| Ornith 4K x 4, copy prompt | 40.84 (40.51 to 41.06) | 61.22 (60.16 to 61.27) | +49.9 % | 1.71, 1.97, 1.66, 1.69 | 1.61, 1.67, 1.36, 1.34 | 0 to 3 of about 100 / 0 to 7 of about 110 to 143 |

Read against the plan:

- **The expectation of history passes on at least half of the passes is wrong**: 0 to 7 percent. Ornith does not repeat
  the prompt text in a form the suffix index finds, even when asked to; the fixed blocks that the equal share trims
  almost never occur. The equal share (`cap = BMAX / slots`) therefore costs nothing measurable on this workload, and on
  the summarisation workload of the earlier runs it cost nothing either (0 to 4 history passes of 59 to 90).
- Tokens per pass of `=1` against `=0`: -7 % at 2 slots (1.58 against 1.69), -14 % at 4 slots (1.50 against 1.76).
  Both are inside the size thresholds of the plan (below 25 %), so the headroom of any smarter sharing is bounded by
  these 7 and 14 %, and it would cost verify time for the extra tokens; the combined decode already gains +14.6 and
  +49.9 %.
- The loss at 4 slots sits in the MTP chains, which `allocate` already shares by expected acceptance and the cost
  table `PassCosts::multi`. The Metal table is the single-slot pass cost (Ornith 26.1 ms at width 1 to 97.6 at width
  8); a pass over N tokens of several slots costs per-slot state operations in addition, so the table is an
  approximation. A better table could move the allocation; it is data of the Metal backend, not generator code, and it
  needs the batched pass costs by N first (not measured).

Decision: no change to the generator in this issue, because the equal share of fixed blocks does not occur on the
measured workloads and the remaining loss (7 to 14 % of tokens per pass) is bounded and sits in the cost table, not in
the share.

Decision: the cost table of the batched pass (Metal, `PassCosts::multi`) is the next candidate; it needs a measurement
of the batched pass time by number of tokens and slots first, and it stays out of this issue until that exists.

### Test conditions

2026-12-01 06:46 to 06:51, build of PR B, worktree of this branch; `hw_report` and `quiet_check` before and after in
`2026-12-01-mac-draft-budget-logs/cond-before.txt` and `cond-after.txt`. Quiet check before: warning (other programs
16.3 % of all CPU threads, load 4.6); after: warning (15.9 %, load 6.9). Another user of the Mac was active; measured as
found, the two arms ran back to back in the order `=0`, `=1` per shape.
