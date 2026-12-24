# Computed prompt tokens per answer token in agent sessions (2026-12-24)

Question: what is the real ratio of computed prompt tokens to answer tokens in an agent session, which the choice between
the prefill pass widths 512 and 1,024 (`models/inkling/pass_choice.h`) prices its seconds with? The code had 17,000
prompt and 1,000 answer tokens, the length of a measurement prompt, not a measured use.

## Plan

- Proof: the median over sessions of (sum of computed prompt tokens) / (sum of answer tokens) in the server logs of the
  agent and Lookback harness runs, with the quartiles, the number of sessions and requests, for Inkling and for all models.
- Not bigger: CPU only, the logs that exist; no new run. Runs with artificial prompts (speed scripts, needle tests, fixed
  short answers, one answer token) are left out.
- Stop: when the number is computed; the question is only whether the median changes the choice at any card.

## Data

The line `Request [...]: N prompt tokens (R reused, C computed in ... s[, new conversation ...]), M tokens in ...` of the
server logs under `/var/tmp/claude/lookback` (Claude Code and pi agent sessions against Inkling 2 Mini, Lookback on and
off, `c1`, `s1`, `n1` to `n4`, the chunked `p60` runs), the project-memory and agent runs of `engine-ideas` (`pm1`, `oc1`),
and `work/tmp/night`, `journey` and `rc8-gpu/e2e`. A session is the run of requests from one "new conversation" to the
next; only sessions with at least 3 requests and 50 answer tokens count, and sessions with identical request, computed
and answer sums (copies of the same log) count once. Left out: `engine-ideas/g17` (replay with fixed 32-token answers),
the Kolibri speed run, an Ornith run that computed nothing, the pytest and CMake logs, the needle and speed logs.
M counts all generated tokens, thinking included.

## Result

| Set | Sessions | Requests | Median C/M per session | Quartiles | Pooled sum C / sum M |
|---|---|---|---|---|---|
| Inkling | 68 | 967 | 21.2 | 9.4 and 32.6 | 20.7 |
| All models | 70 | 1,066 | 20.6 | 8.6 and 32.4 | 17.8 |
| Other models than Inkling | 2 | 99 | 0.7 | 0.71 and 0.72 | 0.7 |

The two sessions of the other models (Ornith, project-memory runs) reuse almost all of the prompt and do not change the
total; there is no stock of agent logs of the other models besides evaluations with fixed prompts.

## Effect on the pass choice

The constant is now `kComputedPerAnswerToken = 21.2` (the Inkling median); the 17,000 and 1,000 tokens follow from it.
The setup's grid (`kv_engine_ctx` with the engine's choice, Inkling on CUDA, cards of 8 to 24 GiB with 0 to 10 GiB held,
one agent) with the median 21.2 gives the same pass as the old 17.0 in every cell where the two passes differ in
context. Smaller ratios choose the narrow pass in more cells:

| Ratio | Cells that choose the narrow pass (card GiB: GiB held) |
|---|---|
| 21.2 and above | 8: 3 only |
| 16 | 8: 3; 10: 0; 12: 2; 16: 6 |
| 9.4 (lower quartile) | 8: 3; 10: 0; 12: 2; 16: 1, 6 |
| 2 to 6 | 8: 3; 10: 0, 1; 12: 0 to 3; 16: 1 to 6; 24: 10 |

So the lower quartile of the sessions (ratio below about 17) would be served better with the narrow pass on the 10, 12 and
16 GiB cells named, and the upper half with the wide pass; the choice stays with the median, one fixed value, because the
engine cannot know the session in advance.
