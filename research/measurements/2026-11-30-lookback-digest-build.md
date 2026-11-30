# Lookback, rebuilt design: incremental structured digest, plan (#74, #111)

Status: plan, written before any run. Results are added below it, stage by stage.

## What is built

One consistent design replaces the arms of the earlier rounds:

1. Ledger first in the budget: the evergreen list with scope paths and status (#111, in the tools PR).
2. Contextual headers: every section summary starts with `Scope:` and `Continues:`; the context shows the scope in the section header.
3. Anchored structured digest, built incrementally in idle time: after each section summary one short model call merges the new summary into a four-part overview (Intent, Files, Decisions, Next); newer values replace older ones. It sits in the context after the ledger and before the ranked sections, with its own share of the summary budget (`TONA_LOOKBACK_DIGEST`, default 0.25).
4. Ranked sections fill the rest of the budget, as before.

The ablation switches `--extractive` and `--dynamic` are gone. `--digest F` of the replay tool is the share of the digest, the same parameter as the server setting; there is no on/off arm.

## Why this design

At small budgets the harness summary led because it covers the whole history in a few lines, while selected sections cover only part of it (2026-11-30-lookback-model-round.md). The digest gives the same whole-history coverage; ranked sections add detail where the next turn needs it; the ledger keeps rules and decisions with their scope.

## Stages (10 to 30 min each, read after each)

| Stage | Question | Run | Stop or adjust |
|---|---|---|---|
| B1 | Does the code do what it says, with no model? | unit tests: fold order, share cap, off at 0, scope in the header | a failing test: fix first |
| B2 | Does the server fold the digest in idle time without a stall? | synthetic session through the server, idle jobs counted, foreground latency with and without the digest call (A/A first) | latency beyond the A/A spread: make the call cancellable like the summary job |
| B3 | Is the digest design as good as the harness at 8K, 16K, 32K on the synthetic seeds? | curve points, two blind judges | engine below harness beyond spread on keep or superseded: find which class loses before changing anything |
| B4 | The same on corpus C (private, local only, aggregates leave) | local Coder judge and my reading, only agreed cases | as B3 |
| B5 | Behaviour benchmark stage 1 (10 points) against the harness | plan in 2026-11-30-lookback-behaviour-benchmark.md | mean paired difference above 2 SE: stop and read |

Expectation (from the digest round): the digest recovers most of the small-budget gap: keep recall within 0.05 of the harness at 16K, superseded-value use no worse than the harness. A result outside this is a finding.

Cost stated with every result: idle GPU seconds per section for the digest call, tokens of the digest, lines of code.

Nothing of recorded sessions enters a tracked file; only aggregates.
