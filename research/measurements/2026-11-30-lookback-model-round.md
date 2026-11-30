# Lookback, model round: plan (#74)

Status: plan, written before any run; parts are added below as they run. Follows
[2026-11-30-lookback-digest-round.md](2026-11-30-lookback-digest-round.md) (floors: `digest`, `harness-capture`).

## Question and decision

Does `engine` (model summaries, ranking, evergreen list) beat `digest` and `harness-capture` at the same token budget on
the labelled recall classes, and what does it cost in idle GPU time? Decision rules as in the digest round: higher
beyond the spread (twice the standard error of the paired per-corpus differences) is kept with its cost stated; a
variant is dropped only with a drop record. Further questions in later parts: ranking against `recency`, stall with and
without prewarm, foreground slowdown (A/A).

## Method

The replay rig calls a server of its own (`tools/compaction/run_model_part.sh`, free port, never 8662). Section
summaries are greedy, so an identical request has an identical answer: they are cached once per request hash
(`--summary-cache`) and reused by every variant and weight setting; a cached answer costs no GPU time.

## Part 1: summaries of corpus C (3 captured sessions)

| Item | Value |
|---|---|
| Question | seconds per section summary and the load time of the server, to size the rest of the round |
| What runs | variant `engine`, `n_ctx` 131,072, overhead 15,000, 2.2 characters per token, stride 6, server `--ctx` 32,768 (a summary prompt is at most 12,000 characters), model Coder IQ1_M with drafter, `TONA_DETERMINISTIC=1` |
| Sections | about 35 per session (step size 6,000 tokens), about 105 model calls (estimate) |
| Rounds | 1 (greedy, the answers do not vary) |
| Duration | 105 x 10 s + load = about 20 min; the part is cut at 25 min and resumes from the cache |
| Expectation | load 60 to 180 s (estimate, never measured for this build); 8 to 14 s per summary (2.3 s prefill of 3.5K tokens at 1.5K tok/s and about 400 tokens decode; research/79 section 3); summaries 150 to 300 words |
| Decision | the measured seconds per summary replace the estimate in the size block of the whole round; if the total more than doubles, corpus B goes from 2 windows to 1 |
| Active tooling | none beyond `TONA_DETERMINISTIC=1`; the rig prints model calls, model seconds and cache hits |

Test conditions (`tools/hw_report.py`, `tools/quiet_check.py` before and after) are recorded per part.
