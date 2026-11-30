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

## Part 1: results (2026-11-30, 05:11 to 05:17)

Test conditions: `tools/hw_report.py` output in `work/round/model1/hw.md` (16 GB RDNA4 GPU, Zen 5 CPU, 60 GB RAM). Quiet
check before: warning, 1.92 GiB of 15.9 GiB VRAM held by others, CPU 0.3 % busy, load 1.8, no swap. After: 9.4 % CPU
threads used by others, 14.35 GiB of VRAM held by others (the part's own server had just stopped), swapping 3 pages in
1 s. A quality run, not a speed run, so the numbers below are read as such.

| Quantity | Estimate | Measured |
|---|---|---|
| server load to ready | 60 to 180 s | 11 s |
| model calls (section summaries) | about 105 | 54 (18, 20, 16): sections close every about 6.5K tokens |
| seconds per summary | 8 to 14 s | 5.7 s (307 s of model time over 54 calls; 0 cache hits) |
| summary length | 150 to 300 words | 296 to 1,938 characters, median 1,041 |
| wall time of the part | about 20 min | 5 min 7 s (105 s, 105 s, 97 s per session) |

Labelled recall of `engine` on corpus C with model summaries (hits over the events of each session, same literal
needles as the digest round), first look, one run:

| Session | keep | fade | superseded | stale |
|---|---|---|---|---|
| s1 | 0.50 (n=8) | 1.0 | 0.0 (n=1) | 0 |
| s2 | 0.20 (n=15) | 1.0 | 1.0 | 0 |
| s3 | 0.60 (n=10) | 1.0 | 1.0 | 0 |

Pooled keep 13 of 33 = 0.39 against 0.36 for `digest` (12 of 33) and 0.07 for `harness-capture`: the difference between
`engine` and `digest` is far inside the spread of three sessions; no claim yet. The ranking, head budget and the summary
prompt are untuned in this run.

Size block of the rest of the round, recomputed with the measured 5.7 s per summary (estimate was 10 s) and the same
section density (one per 6.5K tokens; synthetic sessions close one per turn):

| Part | Calls | Time |
|---|---|---|
| summaries synthetic seeds 1 to 3 (60 turns each) | 180 | 17 min |
| summaries corpus B windows 0 and 3 (about 77 each) | 154 | 15 min |
| harness variant: synthetic 9 compactions, C 7, B 8 (prefill at the measured rates, decode of about 3,000 tokens at about 100 tokens per second) | 24 | 22 min |
| stall with and without prewarm (2 C sessions x 2 settings, quiet machine) | | 32 min |
| A/A foreground slowdown (quiet machine) | | 12 min |
| total | | about 98 min in 7 parts (estimate was 155 min in 10) |

The measured numbers did not more than double the estimate, they halved it: corpus B stays at 2 windows.

## Parts 2 to 5: plan (written before the runs)

Quality runs, no speed claim; the quiet check is logged per part but does not gate it. Same method and conditions as part
1 (own server on a free port, `TONA_DETERMINISTIC=1`, greedy, summary cache shared). Each part is cut at 25 min and
resumes from the cache or the event files.

| Part | What runs | Scope | Expected |
|---|---|---|---|
| 2 | `engine`, synthetic seeds 1 to 3, `n_ctx` 32,768, overhead 3,000, 3.6 characters per token, stride 6 | about 60 section summaries per seed (one per turn), 180 calls | 5.7 s each (part 1): 17 min; summaries 150 to 300 words |
| 3 | `engine`, corpus B windows 0 and 3, `n_ctx` 131,072, overhead 15,000, 3.6 characters per token, stride 40 | about 77 sections per window, 154 calls | 15 min |
| 4 | `harness`, synthetic seeds 1 to 3 (keep-tail 8,000 tokens, 25 % of the window like the engine tail) and corpus C (keep-tail 20,000, `n_ctx` 131,072, 2.2 characters per token), server `--ctx` 140,000 | 9 plus 7 compactions | prefill 25 to 40 s per 100K tokens, summary of about 3,000 tokens at about 100 tokens per second: about 65 s per compaction on C, 36 s on synthetic: 13 min |
| 5 | `harness`, corpus B windows 0 and 3 (keep-tail 20,000) | about 8 compactions | 65 s each: 9 min |

Expectation of the results (source: digest round and part 1): `engine` keep on the synthetic set between the digest (0.32)
and 1.0, probably 0.5 to 0.8 because a 250-word summary holds a planted fact only when the model names it; stale rate
0 to 0.05; `harness` keep below `engine` (one summary of everything) and no returns (no recall). A result outside this
is a finding. Decisions: as in the plan above (higher beyond the spread is kept, with its cost). Active tooling: none.
