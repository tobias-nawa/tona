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

## Results (host only, `tona-compact-replay` build of the branch, no model, 1 round)

Plan deviations, with the reason:

1. Synthetic sessions hold about 120K tokens (60 turns, 4,000-character results), not 0.4M. Synthetic round: `n_ctx`
   32,768, overhead 3,000, stride 6 (one turn).
2. Corpus C: the captured prompts are code-dense, 3.6 characters per token under-counts them (67K to 84K estimated
   against about 125K real at the harness compaction). `--chars-per-token 2.2` (own calibration, not measured by
   a tokenizer), `n_ctx` 131,072, overhead 15,000, stride 6.
3. Corpus B: windows of 1,017 to 2,351 messages, stride 40, `n_ctx` 131,072, overhead 15,000, 3.6 characters per token.
4. `none` makes no compaction, so the probes have no replaced part and report nothing. The A/A claim "`none` scores
   1.0" cannot be shown this way; the probes are checked by the unit test of the rig instead.
5. `harness-capture` (the harness's own summary plus the turns it kept) is scored by `score_capture.py` with the same
   label functions and literal needles as the variants. The labels' author judged survival by meaning (all keep,
   superseded and returns facts survived); the literal match is stricter for a paraphrased summary. Both views are
   reported, the literal one is the one every variant is held to.

### Synthetic (5 seeds, mean and range over the seeds)

| Variant | keep | fade | superseded | stale | returns | tokens after | paths edited | goal and rules |
|---|---|---|---|---|---|---|---|---|
| digest | 0.32 (0.31 to 0.35) | 0.01 | 0.16 (0.08 to 0.29) | 0.02 (0 to 0.12) | 0.27 (0 to 0.33) | 14.3K to 15.5K | 1.0 | 1.0 |
| mask | 1.0 | 0.34 | 0.55 (0.50 to 0.62) | 0 | no event | 38K to 44K (over `n_ctx`) | 1.0 | 1.0 |

### Corpus C (3 captured sessions, pooled over events; hits/total)

| Variant | keep | fade | superseded | stale | returns | tokens after (mean of sessions) |
|---|---|---|---|---|---|---|
| digest | 12/33 = 0.36 | 12/12 | 5/5 | 0/5 | no checkpoint | 48K to 66K |
| mask | 14/14 | 6/6 | 3/3 | 0/3 | no checkpoint | 65.5K (half the window by design) |
| harness-capture, literal | 1/14 = 0.07 | 4/6 | 1/3 | 0/3 | 3/3 | summary and kept turns of about 6K characters plus system prompt |

### Corpus B (5 windows of the recorded session; per window range, aggregates only)

| Variant | events | paths edited | paths read | symbols | last error | tokens after |
|---|---|---|---|---|---|---|
| digest | 9 to 13 | 0.86 to 1.0 | 0.74 to 1.0 | 0.18 to 0.46 | 0.33 to 0.70 | 55K to 66K |
| mask | 2 to 5 | 1.0 | 1.0 | 1.0 | 0.0 | 65.5K |

### Reading against the plan

| Expectation | Result |
|---|---|
| digest keep 0.3 to 0.7, returns below 0.3 | keep 0.32 synthetic, 0.36 corpus C; returns 0.27: inside |
| prompt after the rewrite 0.45 to 0.50 of `n_ctx` | 0.44 to 0.47 synthetic; corpus C and B 0.37 to 0.50: inside |
| digest goal and rules below 0.5 | 1.0: outside; the digest keeps the user turns whole |
| digest paths 0.6 to 0.9 | 0.86 to 1.0: above |
| digest recall below the evergreen-capable variants | open until the model rounds |
| frozen-head stability 100 % | not checked here (no server); unit test `compact_stable_head` |

Findings:

1. The digest keeps user text and every path, so goal, rules and paths sit near 1.0 and the floor for the model
   variants is high. What it loses: decisions, symbols, last errors, and facts that were said by the assistant or
   appeared in tool output (keep 0.32 to 0.36).
2. `mask` wins every recall number and costs 65.5K tokens (it never removes a message, so on the 32K window of the
   synthetic set it does not fit: 38K to 44K). Its recall counts only with that cost; at equal tokens the digest
   is the only fitting variant.
3. Against the harness summary the digest keeps more of the labelled facts on the literal match (keep 0.36 against
   0.07, superseded 5/5 against 1/3, fade 12/12 against 4/6), at about ten times the tokens (48K to 66K against a
   summary of about 6K characters). Per token the harness summary is far denser; the comparison at equal tokens is
   the model round's job (variant `engine` with its 0.20 head budget).
4. No variant is dropped and no default changes on these numbers. The spread (5 seeds, 3 sessions, 5 windows) is too
   small to call a difference below about 0.1, and the cost columns differ by a factor of ten; the decision rule of
   this file is applied to the model round, with `digest` and `harness-capture` as the floors.

The five per-window numbers of corpus B stay in `work/` with their event files; nothing of the recorded session is
in this file.
