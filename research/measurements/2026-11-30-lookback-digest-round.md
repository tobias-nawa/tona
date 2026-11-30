# Lookback, digest-only round: plan (#74)

Status: plan, written before any run. Results are added below it.

## Question and decision

Do the variants that need no model (`digest`, `mask`, `none`) show that the rig works, and what do they cost and
recall on their own? Decision: the `digest` result is the floor every model variant must beat (research/79 section 4,
question 3); `none` gives the recall ceiling of an uncompacted history; a rig result outside the expectation below is
fixed before any GPU run.

## What the 30 replays serve

They decide which model-free fallback ships as the default compaction when no summary exists yet, and set the floor for
the model rounds:

1. Between `digest` and `mask`, and between any variant and its neighbour, the variant with the higher labelled recall
   (keep class and all classes) is kept when the difference lies beyond the spread, however small (about 2 % is enough);
   inside the spread the cheaper one (time, code, idle GPU work) is kept. Spread: the 10 corpora (5 synthetic seeds,
   5 recorded windows) are the samples; per variant and metric the standard deviation of the per-corpus recall over the
   10 corpora, and for a pair the standard error of the per-corpus difference (paired, same corpus). Expected: 0.02 to
   0.06 on the synthetic seeds (the same plan, different salts), 0.05 to 0.10 across the recorded windows (different
   content). A difference counts when its mean exceeds twice the standard error of the paired differences. The result
   line states the mean, the spread, the cost of the winner (tokens kept, time of the rewrite, lines of code) and the
   cost of the loser.
2. A variant is dropped only with a drop record: the cause measured (which class or probe loses and why), one improved
   variant tried, a fresh search for a cheaper route. The model variants of the next round are compared the same way
   against `digest`; their cost (idle GPU seconds per hour, code) is stated next to the gain and weighed against it,
   there is no fixed bar.
3. A frozen-head miss, a probe that does not give 1.0 on `none`, or a compaction count outside 3 to 4 per window stops
   the model rounds until fixed.

Corpus B and corpus C contribute aggregate numbers only (token counts, recall hits, scores). Nothing of the recorded session (text,
file names, paths, prompts, tool output) enters a tracked file, a commit or a report; checked with `git diff --cached`
before each commit.

## Scope (size block)

| Item | Value |
|---|---|
| Corpus A | synthetic set: `tools/compaction/synth_session.py`, seeds 1 to 5, 60 turns each, result size 4,000 characters (about 0.4M tokens per session), labels sidecar per session |
| Corpus B | five windows of the recorded session on this PC, each about 500K tokens of history (the whole session is about 7.8M tokens), start offsets spread evenly, never committed |
| Corpus C | three captured sessions of an agent harness (reference corpus, local only): 72 to 107 requests each, 10 to 11 turns, exactly one harness compaction at a prompt of 119K to 136K tokens, with ground-truth labels in the rig's format (keep, fade, superseded, returns) and the harness's own summary of 3.7K to 5.6K characters. Replayed through the same compactor at the same `n_ctx` as the harness used, so the labels see the same history. The harness summary scored on the same labels is the baseline (`harness-capture`) every Lookback variant is compared against |
| Variants | `digest`, `mask`, `none`; on corpus C also `harness-capture` (the recorded summary replaces the history at its compaction point) |
| Window | `n_ctx` 131,072, overhead 15K tokens, 4 characters per token estimate |
| Events | one per request boundary (`--stride 20` messages) plus label checkpoints: about 30 per window for B, about 20 per session for A |
| Total | 5 + 5 windows x 3 variants = 30 replays, plus 3 sessions x 4 variants = 12 on corpus C; no model, no GPU |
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
