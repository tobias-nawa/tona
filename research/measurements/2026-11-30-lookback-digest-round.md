# Lookback, digest-only round: plan (#74)

Status: plan, written before any run. Results are added below it.

## Question and decision

Do the variants that need no model (`digest`, `mask`, `none`) show that the rig works, and what do they cost and
recall on their own? Decision: the `digest` result is the floor every model variant must beat (research/79 section 4,
question 3); `none` gives the recall ceiling of an uncompacted history; a rig result outside the expectation below is
fixed before any GPU run.

## Scope (size block)

| Item | Value |
|---|---|
| Corpus A | synthetic set: `tools/compaction/synth_session.py`, seeds 1 to 5, 60 turns each, result size 4,000 characters (about 0.4M tokens per session), labels sidecar per session |
| Corpus B | five windows of the recorded session on this PC, each about 500K tokens of history (the whole session is about 7.8M tokens), start offsets spread evenly, never committed |
| Variants | `digest`, `mask`, `none` |
| Window | `n_ctx` 131,072, overhead 15K tokens, 4 characters per token estimate |
| Events | one per request boundary (`--stride 20` messages) plus label checkpoints: about 30 per window for B, about 20 per session for A |
| Total | 5 + 5 windows x 3 variants = 30 replays; no model, no GPU |
| Rounds | 1 (no model, the replay is deterministic; a second round only if a result lies outside the expectation) |
| Duration | host only, expected under 2 minutes per replay, under 1 hour in total |
| Cost | CPU, one thread per replay, no GPU, no server; runs through `scripts/gpu_queue.py --kind cpu` |

## Expectation (source) and tolerance

| Quantity | Expected | Source |
|---|---|---|
| `none` recall, all categories | 1.0 | nothing is dropped; this checks the probes |
| `none` stale-fact rate | at the planted superseded rate of the set, 0 to 0.1 | stale values stay beside their replacements |
| `digest` recall, edited paths | 0.6 to 0.9 | the digest holds the artifact trail of every section that fits; ranked-out sections lose it |
| `digest` recall, goal and rules | below 0.5 | no evergreen list without the model |
| `digest` labels: keep, fade, superseded, returns | keep 0.3 to 0.7, returns below 0.3 | digest carries the start of each text, not later facts |
| `mask` recall, tool-result facts | below `none` by the share of masked results | stubs replace old results |
| compaction count at 128K | 3 to 4 per 500K window | 0.75 trigger, 0.25 tail |
| prompt after rewrite | 0.45 to 0.50 of `n_ctx` | head 0.20 plus tail 0.25 |
| frozen-head stability | 100 % of later requests carry the identical head | design; any miss is a bug |

A result outside the tolerance is a finding, not noise.

## Active tooling

None beyond the rig: `tona-compact-replay --dump-features` only for the ranking dump, `tools/compaction/probes.py
--labels`, `tools/hw_report.py` and `tools/quiet_check.py` before and after. No profiler, no test switch, no
environment variable of the engine (the rig calls the library, no server). `TONA_LOOKBACK*` is not set.

## Test conditions

`tools/hw_report.py` and `tools/quiet_check.py` output goes here before and after the run.
