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

## Stage B3, first point: s1 at 4000 tokens (13 keep facts, 6 superseded values)

Run: `curveB3`, engine (ledger + contextual summaries + digest 0.25) against the harness arm, blind review file with 19 cases, one judge (sonnet, arms behind letters). The curve was stopped after s1/4000 and s1/8000 by the stop rule below; 8000 is not read.

| Arm | keep present (needle, judge) | superseded present (needle, judge) |
|---|---|---|
| engine | 0.31, 0.31 (4 of 13) | 0.00, 0.00 (0 of 6) |
| harness | 0.54, 0.54 (7 of 13) | 0.50, 1.00 (needle, judge) |

Agreement needle versus judge: keep kappa 1.0 (n 26), superseded kappa 0.5 (n 12). One session, one budget: a finding, not a verdict. The engine arm loses on both classes beyond what 13 and 6 cases can hide (0 of 6 against 6 of 6 by the judge), so the curve was stopped and the cause read.

Cause, read from the compacted context of that point (counts only, no session text):

1. The standing list holds section work notes as "decisions" (rename done, tests failed, ...), not decisions in force; it fills its 4000 characters (about a quarter of a 4000-token budget) and the cap drops the oldest decisions first, which are the facts asked for.
2. The overview starts with a long Intent that lists the user's requests; the share cut (`clip`) keeps the head, so Decisions and Files are cut off.
3. The scope is printed twice per entry (the model copies the listing prefix).

Changes, one per cause: the summary prompt defines a decision as a value or choice in force and not the work done; the digest prompt limits Intent to 40 words and gives Decisions the most room; the scope prefix in the entry text is stripped. Then s1/4000 again (same stage, about 13 min, cache misses for the new prompts), same judge.

Stop rule for the next read: the engine arm at or above the harness on keep and superseded at s1/4000 beyond the spread of one judge's disagreement (about 0.1): continue the curve to 8K and 16K; below: read the next cause before any change.

## Next arms (plan, written before the build): graph ledger and compact-time overview

Question: can the structure carry what is outdated (superseded 0/6 at s1/4000 in the first read), and does an overview written at compact time with the full context in view close the keep gap to the harness (7/13)?

Arms on s1/4000, each its own arm, same blind review file, two blind judges (sonnet, shuffled letters):

| Arm | What |
|---|---|
| engine | the rebuilt design as it stands (flat ledger with status and link, incremental digest) |
| engine+graph | the engine ledger moved onto the `lookback-ledger-graph/1` format: scope tree, `superseded_by`, `moved_to` and conflict edges, history; the context prints only the current entries per scope, with "replaces E3" where it matters |
| engine+graph+overview | plus an overview of about 600 tokens (task, state, next step, open problems) written when the compact request comes, with the full context in view, placed before the ledger |
| harness | the simulated harness compaction |

Stage rules: B5a engine+graph on s1/4000 (build, unit tests against the committed demo documents, one run of about 13 min); read with two judges; B5b the overview arm; B5c 8K and 16K only for the arm that is at least level with the harness on keep and superseded (within one judge disagreement, about 0.1). A graph that does not move superseded by more than the spread is dropped with a drop record (cause measured, one improved variant, a fresh search for a cheaper route). Cost with every arm: idle model seconds, tokens of the context, lines of code.
