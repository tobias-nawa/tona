# Lookback: skip a batch when the client is about to compact (#1637), drop record

Status: dropped by the replay (no code of it in the engine); the card question stays open.

## Question and decision

Two pi batches of the C1 run cut the prompt from about 70,000 to 23,000 tokens and cost 11,700 and 11,500 tokens again,
then pi compacted anyway. Does skipping a batch that only the client's limit asks for, when the client is expected to
compact within the next 2, 3 or 5 requests of growth, lower the computed tokens of the long recordings? Decision rule:
at least 5% fewer computed tokens over the long recordings, otherwise not taken.

## Does the learned limit work for pi

Pi compacts at the context window minus its reserve (16,384 tokens) of its own count, which is our reported prompt plus
its estimate of the newest tool results. The prompt sent before pi's first compaction in the recorded runs (window in
parentheses): 78,149 (92,901), 75,885 (92,901), 75,744 (92,901), 70,264 (92,133), 62,763 (92,389); the second
compaction of the run without Lookback came at 74,154. The learned limit (`client_base`, the largest prompt before the
replacement) is trusted from the first event when it is at least half the window, so it is trusted for every pi run
from the first compaction on. It misses by up to 15,000 tokens (the estimate of fresh outputs), about three requests of
growth. Of the 8 batches of the four pi runs with Lookback on, 6 came after the first compaction (limit known, 2,600 to
13,300 tokens below it); the other 2 (runs n1 and C1, prompt 70,200 and 70,300) came before any event and cannot be
skipped by a learned limit.

## Test conditions

Replay of the recorded sessions through `compact()` (token arithmetic, no GPU, no timing; machine load does not change a
count). Engine-like computed tokens, the metric of the earlier replay tables. `tools/hw_report.py` of the day: Ryzen 9
9950X, 60.5 GiB RAM, tree `530ab508` plus the switch under test.

## Result (computed tokens, skip within 2, 3 and 5 requests of growth gave the same numbers)

| Recording | Base | Skip |
|---|---|---|
| Claude Code n1 | 288,540 | 307,614 (+6.6%) |
| Claude Code n2 | 270,450 | 298,551 (+10.4%) |
| Claude Code n3 | 258,051 | 277,763 (+7.6%) |
| pi n1 | 216,518 | 216,518 |
| pi n2 | 205,856 | 204,657 (-0.6%) |
| pi n3 | 220,566 | 232,435 (+5.4%) |

The short sessions are equal. The criterion is not met.

## Cause

The replay plays the recorded client history, in which the client compacted at the moments it did with our batches
in place. A skipped batch leaves the prompt large, and the recorded history then has no compaction of the client at the
point where the prompt would pass its limit, so the next due step is our own deeper compaction, which costs more than
the batch. The replay cannot show the other side: a pi that compacts at once after a skip (cost per compaction in C1:
21,800 tokens computed plus 15,600 of summary requests, against 11,500 for the batch).

## What would change the verdict

Card runs of pi with the rule on against the rule off (n of at least 3 each, steps-independent measure of
`scripts/lookback_excess.py`): the saving is the excess of the skipped batch minus the excess of the compaction pi then
does earlier. If pi's compaction also lands within three requests, the rule trades 11,500 for 21,800 plus summary
requests and loses; it wins only when the session ends before pi compacts. Not run; the replay is not a judge here.

## Drop record

Not taken because the replay is 5% to 10% worse on five of six long recordings (the one pi recording at 0, one at -0.6%);
cause: the recorded client history does not compact where the skipped batch would have left the prompt, and the counter
cost of the client's own compaction is larger than the batch; tried: 2, 3 and 5 requests of growth, same numbers; fresh
search for this pattern (`tools/papers/scan.py`): not run, to be done before the rule is tried again.
