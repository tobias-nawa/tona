# Answer room when thinking is off but the model thinks (offline counts)

Question: why do replies end at `max_tokens` without an answer on Inkling, and how many would a reserved answer room
rescue? Data: the G1 run of the 80 Italian knowledge and math items, 3 arms (greedy, two seeds), `max_tokens` 1536,
thinking off in the request, Inkling IQ3_S and Kolibri IQ2_XS (240 replies each). Token counts with each model's own
vocabulary. These are exact counts on recorded replies, not speed numbers.

## Findings

- Thinking was off in every request (the server default), yet 19 of 240 Inkling replies reached the limit and 16 of
  them have no answer text: Inkling writes `<|content_thinking|>` on its own at the lowest effort level (model card).
  The engine's existing reserve (thinking ends at `max_tokens - min(2048, max_tokens / 4)`) applies only when the
  request asks for thinking, so these replies were never capped. Kolibri: 2 of 240 limit hits, both long answers
  without thinking.
- The 19 limit hits think 1,360 to 1,534 tokens (3 of them had started an answer of 22 to 171 tokens). All exceed the
  1,152-token cap of the existing formula, so all 19 would be closed at 1,152 and keep 384 tokens for the answer.
- Answer length after the thinking block, 221 finished Inkling replies: median 57, p90 97, p95 120, p99 193, max 231
  tokens. Kolibri (238 finished, no thinking blocks): median 69, p90 161, p95 254, p99 424, max 536.
- Replies that would be cut early: 6 of 221 finished Inkling replies think more than 1,152 tokens (5 of them wrong,
  1 right); at a cap of 1,336 (answer room 200, the p99) it would be 2 of 221.
- Room of `min(2048, max_tokens / 4)` against the answers of the 221 finished replies: `max_tokens` 256: room 64, 146
  fit; 512: room 128, 212 fit; 1,024 and more: room 256 or more, all 221 fit.

## What the counts cannot show

Whether the model answers correctly after the forced close, and whether the 1 right reply of 6 survives a cut: needs
the GPU run `work/tmp/engine-ideas/stages/g22.sh` (plan and pass or drop criteria are in its header).

## Prior art

- Budget forcing: s1 (arXiv 2501.19393) appends the end-of-thinking delimiter when the budget is spent; Qwen3 technical
  report (arXiv 2505.09388) and llama.cpp `--reasoning-budget` do the same with a closing sentence.
- Forced cutoffs can cost accuracy against stopping at a good point: DEER, arXiv 2504.15895 (early exit at confident
  points, +1.7% to +5.7% accuracy); EAT, arXiv 2509.26522 (entropy after the stop-thinking token). The comparison here is not against early
  exit but against no answer at all, where a cut answer cannot be worse than an empty one.
