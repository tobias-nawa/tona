# Lookback: waiting one request with a batch that fresh tool outputs trigger (#1637), drop record

Status: dropped. No code of it is in the engine.

## Question and decision

When the trigger is passed only by tool results that arrived with this request, the model has not answered about them
yet and a batch cannot mask them; one request later it can. Does a batch that waits one request (while the prompt
still fits the window with one growth step to spare) lower the computed tokens of the long coding-agent sessions?
Decision rule: at least 5% fewer computed tokens over the long Claude Code recordings, otherwise not taken.

## Test conditions

Replay of recorded sessions through `SessionStore` and `compact()` (deterministic token arithmetic, no GPU, no timing:
the load of the machine does not change a count). Machine and tree: `tools/hw_report.py` of the day (Ryzen 9 9950X,
60.5 GiB RAM, commit `b1c73a28` plus the switch under test); `tools/quiet_check.py` warned (other programs 19% of the
threads, GPU busy), which does not matter for a count. Recordings: three long Claude Code sessions (9 turns each, Inkling
2 Mini, window 92,373 to 92,901), three long pi sessions, four short sessions with a user /compact. Metric: computed
tokens with a checkpoint at the head and at the first change of the next batch (the engine's reuse), per recording.

## Result

| Recording | Base | Defer | Client limit 90% | Limit 90% + defer | Limit 80% + defer |
|---|---|---|---|---|---|
| Claude Code n1 | 288,540 | 296,554 | 293,781 | 293,781 | 325,489 |
| Claude Code n2 | 270,450 | 278,256 | 283,356 | 283,356 | 287,531 |
| Claude Code n3 | 258,051 | 267,405 | 277,763 | 277,763 | 282,547 |
| pi n1 | 216,518 | 216,518 | 216,518 | 216,518 | 240,160 |
| pi n2 | 205,856 | 222,259 | 226,670 | 226,670 | 224,833 |
| pi n3 | 220,566 | 224,403 | 232,435 | 232,435 | 233,207 |

The short sessions are equal in every column. Defer alone is 3% to 4% worse for Claude Code and up to 8% worse for pi
(n2); with the client's limit at 90% of the window nothing changes against that limit alone: in the recordings no
request passes the trigger then, so no batch is left to move.

## Cause

The deferred request grows the prompt by the outputs and then the batch recomputes from a larger prompt: the same
batch comes one request later and costs more. The pay check (`candidate_pays`: the batch costs less per turn than the
client's own compaction) already postpones a batch that does not pay while the prompt is below the hard limit, so the
cases left for the switch are the batches that pay and are due; waiting does not change their number.

## What would change the verdict

The replay plays the recorded client history, in which the client replaced its history at 56,000 tokens; with a later
limit it would not have, and the histories would be longer. Card runs of arm B (the client is told 130% of the window,
`CLIENT_WINDOW_PCT=130` in the probe scripts) show that: if there the own compactions per turn exceed one while the
reads of the newest section are the cause, the rule can be tried again on those recordings. The tests that came out of
it stay: a single huge read, two in a row and a tool loop without an end never exceed the window
(`test_huge_reads_keep_the_hard_limit`).

## Drop record

Not taken because the long Claude Code recordings are 3% to 4% worse (replay, three sessions); cause: the batch
computes from a larger prompt one request later and the pay check already postpones batches that do not pay; tried: the
client's limit at 80% and 90% of the window with the switch, no gain; fresh search for this pattern (papers, PRs,
issues, `tools/papers/scan.py`): not run for this record, to be done before the rule is tried again.
