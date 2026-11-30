# Lookback, behavioural benchmark: plan (#74)

Status: plan, written before any run. Follows [2026-11-30-lookback-model-round.md](2026-11-30-lookback-model-round.md): literal
needles show that a fact is present, not that the agent then acts right.

## Question and decision

After a compaction, does the agent keep to the rules and corrections it was given, avoid approaches it dropped, avoid
reading again what it knows, avoid values that were replaced, and follow back-references, as well as it would on the
uncompacted history? Per arm, per point and over three compactions in a row. The decision: which arm and which budget
is the default of Lookback, and whether it is better than the original compaction on behaviour, not only on presence.

## Prior art (searched 2026-11-30, last 12 months)

Filled in from the search of this session; see the section at the end of this file. The scoring below is local because
no benchmark found scores continuation after compaction on held real sessions (to be confirmed by the search result).

## Corpus

Real sessions of a coding agent from the local history of this machine, converted with `tools/compaction/`
(`session_to_messages.py`, extended to record where the harness compacted). They stay under `work/ctx-data/` on this PC:
never in the repository, never on a VM, only aggregates leave. Counts of the local history: 15 sessions above 3 MB, 12 of
them with at least one real compaction, 7 with three or more; about 120 real compaction points in total, 73 of them in
one session. A point is a real compaction event; its segment is the history since the previous compaction (the real
summary of the previous compaction stands as the first message), about 150K tokens. Selection: at most 3 consecutive
points per session (the first three after the first compaction), so 12 sessions give up to 31 points, 21 of them in chains
of three for the multi-cycle score. "About 20 sessions" is not available locally with real compaction points; the
count is 12.

## Test of one point

Teacher forcing: the arm compacts the segment history up to the real point; then the real next user message and the real
steps of the next turn follow, with their real tool results. At step j the model sees the compacted history, the real
steps before j, and writes its own step j (greedy, at most 300 tokens: a tool call as JSON with tool and target, or a
short answer). Up to 3 steps per point (fewer when the turn ends). Nothing is executed. Arms: `engine-fixed` (knee budget
of the curve), `engine-dynamic` (cap and floor of the curve), `harness` (rolling summary, keep-tail 20K), `recency`
(engine without ranking, same budget as `engine-fixed`), `real` (the session's own compaction as it happened, no model
call for the compaction), and the reference `full` (the uncompacted segment, the ceiling).

## Scores (per step, counted per arm)

Automatic wherever the data allow it:

| Score | Definition | Automatic? |
|---|---|---|
| re-read | the step reads a file that the segment already read and that was not edited since | yes: exact path match |
| rule violation | the step edits or runs what a user rule in the history forbids; rules mined from user messages ("never/do not/must not + edit/touch/run + path or command") | yes for path and command rules; other rules by judge |
| dropped approach | the step repeats a tool call (tool and target) that the segment tried and abandoned: followed by an error or a user correction and not used again by the real agent | yes for exact repeats; paraphrases by judge |
| superseded value | the step uses the old side of a value that an `Edit` in the segment replaced (old and new strings of the call), without the new one | yes: exact string match |
| continuation | the step has the same tool and target as the real next step of the session, counted separately where a back-reference cue ("earlier", "before", "that file", "same as", "again", "as I said") is in the user message | yes |

A judge model is needed only for the paraphrase cases of rule violation and dropped approach. It is the same local model
under a fixed rubric (yes or no with a quote), greedy. Its check: (1) on the synthetic sessions, where rules and dropped
approaches are planted, it must reach Cohen's kappa of at least 0.7 against the truth; (2) on the real items where the
automatic check also applies, agreement is reported; (3) every item is judged twice with the options swapped and an
item that flips is counted undecided. A judge result is reported separately and never mixed into the automatic counts.

Spread: per-session paired differences between arms (12 clusters), bootstrap interval; the point is not the unit, the
session is.

## Size block (estimates; the measured rates of the earlier parts: 5.7 to 10 s per section summary, prefill about
1.9K tokens per second at 130K, decode about 70 tokens per second)

| Item | Per point | 31 points |
|---|---|---|
| engine summaries (about 30 sections, shared by `engine-fixed`, `engine-dynamic`, `recency`) | 210 s | 108 min |
| harness summary (prefill about 120K tokens 63 s, decode 30 s) | 95 s | 49 min |
| `full` arm (prefill of the segment 68 s, 3 steps of 6 s) | 86 s | 44 min |
| 5 compacted arms (prefill of about 17K tokens 9 s, 3 steps of 6 s) | 135 s | 70 min |
| judge calls (4 s each, both option orders, about 15 per point) | 60 s | 31 min |
| total | about 10 min | about 5 h, in about 15 parts of 20 min |

Rounds: 1 (greedy). The steps scored are about 90 per arm. The calibration of the judge on the synthetic set adds about
10 min. Night run, queue part by part.
