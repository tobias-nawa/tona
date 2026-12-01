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
