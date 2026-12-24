# Inkling answer room as the default (TONA_THINK_RESERVE)

Question: is the answer room safe as the default for Inkling? With thinking off in the request, Inkling still opens a
thinking block at its lowest effort level, and some replies end at `max_tokens` without an answer. The room keeps
`min(2048, max_tokens / 4)` tokens for the answer, counted from the model's own opening token, and applies only when the
client gave `max_tokens`.

## Plan (written before the run)

- Items: 80 items of the Italian knowledge and math set, greedy and seed 11, two replies per item (160 per arm),
  `max_tokens` 1536, thinking off in the request, Lookback off, one server start per arm.
- Arms: `off` (TONA_THINK_RESERVE=0), `reserve` (TONA_THINK_RESERVE=1).
- Size: about 9 s per reply, 25 min per arm, 50 min together; stage limit 35 min.
- Expectation: an earlier run had 18 or 19 limit hits in 240 replies, so about 12 in 160; the reserve turns most of them
  into answers, about 5 more items pass; replies that finish stay the same within 2 items.
- Pass: no reply without an answer, passed(reserve) at least passed(off), at most 2 items passed only with `off`. Then
  it becomes the default. Drop: passed(reserve) below passed(off).
- An earlier run (64 against 54 of 79 passed) used 19 items chosen because they had hit the limit; this run takes the
  items without a choice.

## Result

122 of the planned 160 pairs ran before the stage time limit.

| Arm | Replies cut at the limit without an answer | Passed (of 122) | Mean tokens | Wall time |
|---|---|---|---|---|
| off | 8 | 100 | 517 | 921 s |
| reserve | 0 | 104 | 508 | 910 s |

Passed only with the reserve: 4. Passed only with `off`: 0 (McNemar b=4, c=0). Identical text in both arms: 30 of 122
pairs.

Pass criteria: no reply without an answer (met), passed(reserve) at least passed(off) (met), at most 2 items passed only
with `off` (met, 0). Decision: the reserve is the default for models whose chat format opens thinking itself (Inkling);
every other model is unchanged; `TONA_THINK_RESERVE=0` switches it off.

## Limits

- The stage stopped at its time limit with 122 of 160 pairs.
- One server start per arm.
- The texts are not deterministic: 30 of 122 pairs are identical between the arms, and two runs of the same arm `off`
  gave identical text for 16 of 41 replies. A difference of a few items is inside this noise; the cut replies are not.
- Speed was not the question; the wall times show no cost.
