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

## Parts 2 to 5 and the ablation: results (2026-11-30, quality runs, 1 round, greedy)

Test conditions per part: `work/round/model*/hw.md` and the quiet-check files next to it (the machine was shared with
other measurements; no speed claim). Model calls: part 2 (synthetic) 182 summaries in 686 s, 3.8 s each; part 3 (corpus
B) 73 + 90 new summaries, 10.1 s and 9.1 s each (window 0 hit the 25 min cut after one window, window 3 resumed from the
cache); parts 4 and 5 (harness) about 1 min per compaction on synthetic and corpus C, 6 to 7 min per window on B. With the
measured numbers the whole round came to about 80 min of model time, not 155.

### Synthetic seeds 1 to 3 (pooled hits, literal needles; `returns` from checkpoints of the labels, n = 9)

| Variant | keep | fade | superseded | stale | returns | tokens after |
|---|---|---|---|---|---|---|
| digest | 0.33 | 0.01 | 0.12 | 0.04 | 0.22 | 14.3K to 15.5K |
| harness (keep-tail 8K) | 0.60 | 0.47 | 0.64 | 0.19 | 0.78 | 9.4K to 11.6K |
| engine, hand weights | 0.71 | 0.64 | 0.46 | 0.21 | 0.56 | 14.7K to 16.3K |
| recency (model summaries, newest first) | 0.36 | 0.46 | 0.76 | 0.03 | 0.33 | 16.3K |

Standard errors below are of the paired per-seed differences against `engine` (3 seeds: rough).

| Change against `engine` | keep | stale | superseded | note |
|---|---|---|---|---|
| recency | -0.34 (0.08) | -0.18 (0.06) | +0.30 | ranking wins keep, fade and returns far beyond the spread; recency wins stale and superseded beyond it |
| no knapsack | +0.02 (0.004) | +0.08 (0.10) | 0 | keep beyond the spread, tiny |
| no MMR | -0.03 (0.02) | -0.05 (0.05) | -0.01 | inside the spread |
| no age | +0.05 (0.02) | +0.09 (0.06) | -0.06 | age is the signal that holds stale down |
| no importance | -0.06 (0.03) | +0.08 (0.15) | 0 | helps keep |
| no refetch | -0.03 (0.01) | -0.01 (0.01) | -0.06 | helps keep |
| no relevance | +0.03 (0.09) | +0.10 (0.07) | +0.03 | inside the spread |
| no trending | 0.00 (0.03) | +0.14 (0.15) | +0.02 | fade -0.10 |
| no stale | -0.02 (0.04) | -0.03 (0.05) | +0.06 | the stale feature does not lower the stale rate |
| no open | -0.01 (0.01) | 0 | 0 | a feature that changes nothing leaves the code (rule of this file) |
| stale weight 0.9 | -0.33 (0.10) | -0.09 (0.07) | -0.18 | drops sections that hold keep facts: tokens 12.4K |
| rating weight 0.2 | +0.03 (0.03) | +0.08 (0.10) | +0.01 | inside the spread |

### Corpus C (3 captured sessions, pooled over events)

| Variant | keep | fade | superseded | stale | tokens after |
|---|---|---|---|---|---|
| engine | 13/33 = 0.39 | 12/12 | 4/5 | 0/5 | 51K to 66K |
| harness simulation (rolling summary, keep-tail 20K) | 1/14 = 0.07 | 2/6 | 0/2 | 0/2 | 16K to 32K |
| digest | 12/33 = 0.36 | 12/12 | 5/5 | 0/5 | 48K to 66K |
| harness-capture (recorded) | 1/14 = 0.07 | 4/6 | 1/3 | 0/3 | summary of about 6K characters |

### Corpus B (2 windows, recall probes without labels)

| Variant | paths edited | paths read | symbols | last error | tokens after |
|---|---|---|---|---|---|
| engine | 0.97 to 0.98 | 0.93 to 1.0 | 0.44 to 0.50 | 0.14 to 0.30 | 65K to 67K |
| harness simulation | 0.13 to 0.45 | 0.10 to 0.12 | 0.04 to 0.06 | 0.0 | 47K to 69K |

### Weight fit (`fit_weights.py`, every third set held out)

Labelled sets (3 synthetic, 3 corpus C): fitted weights 0.169, 0.182, 0.177, 0.180, 0.053, 0.234, 0.003, 0.002 (order of
`--weights`); held-out AUC 0.725, precision of the top third 0.389; leaving out relevance raises it to 0.782, leaving
out refetch lowers it to 0.626, importance to 0.651, age to 0.691. The sign of age comes out negative: the planted
`keep` facts sit early in the synthetic sessions, so the fit prefers old sections. That is a property of the labels, not
a finding about sessions; the fitted weights are not adopted. Proxy fit on corpus B (a section is needed when a later
assistant message names one of its anchors): held-out AUC 0.915, precision 0.98, trending weight 0.37; the proxy label
is nearly the trending feature itself, so the number says the proxy is consistent, not that the weights are right.

### Reading

1. The ranker keeps far more labelled facts than recency or the digest at the same tokens (keep 0.71 against 0.36 and
   0.33), and far more paths on corpus B than the harness simulation (0.97 against 0.13 to 0.45).
2. Its stale rate (0.21 on the synthetic set, the old value present with the new one missing) is above recency (0.03)
   and the digest (0.04). Stale is an error, worse than missing: this is the open defect of the ranker. The stale feature
   as built does not cure it (removing it changes nothing beyond the spread), and a high weight costs keep.
3. Weights from the fit are not adopted: the labelled fit encodes the planting schedule, the proxy fit is circular.
4. Open: one improved variant for the stale rate (an older section that overlaps a newer chosen one is dropped, not only
   penalised), measured with the same ablation. Only if it fails, the ranker is dropped with a drop record, not before.
5. Stall with and without prewarm and the A/A foreground check are still to run on the quiet machine.

## Drop record: supersede selection (term overlap)

What it did: a newly chosen section replaces every older chosen or candidate section whose summary term overlap
(Jaccard) with it reaches a threshold, so the newer value of a fact would win over the old one. Switch
`TONA_LOOKBACK_SUPERSEDE`, replay flag `--supersede`; both removed with this record.

Measured on the synthetic seeds 1 to 3 (paired per-seed differences against the same engine at hand weights, standard
error in brackets, model summaries from the cache):

| Threshold | keep | stale | superseded | tokens after |
|---|---|---|---|---|
| 0.3 | -0.095 (0.054) | +0.088 (0.071) | -0.077 (0.069) | 13.6K |
| 0.5 | +0.015 (0.016) | +0.013 (0.013) | -0.007 (0.007) | 16.1K |
| 0.7 | 0 | 0 | 0 | 16.3K (never triggers) |
| 0.9 | 0 | 0 | 0 | 16.3K (never triggers) |
| 0.5, age weight 0 | +0.071 (0.032) | +0.101 (0.070) | -0.032 (0.050) | 16.3K |

Cause (measured on the feature dump of seed 1, all six superseded facts): the term overlap of the section that holds the
old value with the section that holds the new one is below 0.7, and at 0.3 to 0.5 the rule removes unrelated sections
that share common words. The real defect sits one step earlier: the staleness feature gives the old section 0.6 to 0.83
and the new section (the reversal statement itself) 0.83, so the ranking cannot tell old from new, and in three of the
six facts the old section is chosen while the new one is not.

Improved variant tried (one): the staleness feature itself, with the reversal signal first and its anchors taken from the
statement that names them. Results follow below. Searched for a cheaper route on 2026-11-30 (topics: supersession and
staleness in agent memory, temporal validity of retrieved context; window: this session, local notes in
research/papers.md): nothing that works at section level without a model call per pair.

## Stale signal fixed: ablation of the improved variant (synthetic seeds 1 to 3, same summaries)

The sabotage check of the new test: `test_stale_reversal` run against the old `features.cpp` (a copy compiled outside the
tree) fails at `idx.features(1).stale == 0.5`; with the fix it passes.

Change: reversal anchors come only from the statement that names them; that precise signal is evaluated first; the file
signal counts a later-edited read in full and a later-edited edit at half. Weights as before (stale 0.30).

| Config | keep | fade | superseded | stale | returns | tokens | keep vs old | stale vs old | superseded vs old |
|---|---|---|---|---|---|---|---|---|---|
| engine, old stale signal | 0.705 | 0.637 | 0.462 | 0.209 | 0.556 | 16.3K | | | |
| engine, fixed signal | 0.687 | 0.571 | 0.572 | 0.132 | 0.778 | 16.1K | -0.018 (0.010) | -0.070 (0.036) | +0.109 (0.036) |
| fixed signal, stale weight 0 | 0.684 | 0.580 | 0.519 | 0.184 | 0.778 | 16.3K | -0.020 (0.037) | -0.026 (0.052) | +0.059 (0.015) |
| fixed signal, stale weight 0.6 | 0.725 | 0.610 | 0.576 | 0.222 | 0.889 | 16.2K | +0.025 (0.012) | +0.018 (0.094) | +0.109 (0.080) |
| fixed signal, stale weight 0.9 | 0.538 | 0.336 | 0.283 | 0.242 | 0.889 | 13.9K | -0.159 (0.090) | +0.028 (0.078) | -0.183 (0.115) |
| recency | 0.360 | 0.456 | 0.759 | 0.025 | 0.333 | 16.3K | -0.338 (0.081) | -0.183 (0.057) | +0.293 (0.038) |

(Standard errors of the paired per-seed differences, three seeds; `returns` has 9 checkpoints.) The fixed signal at the
hand-set weight lowers the stale rate by 0.07 (about two standard errors) and raises superseded by 0.11 (three standard
errors) for 0.018 of keep (1.8 standard errors). It is kept. Raising the stale weight does not help (no monotone effect on
stale, keep falls at 0.9); the weight stays 0.30. The stale rate is still above recency (0.13 against 0.03): what remains
is not covered by this signal and is the next thing to find.

## Equal-budget comparison: plan (written before the runs)

Question: is `engine` better than the original compaction when both keep the same number of tokens? The comparison above
was unfair: on corpus C `engine` kept 51K to 66K tokens, the harness compaction 16K to 32K (simulation) and about 3K
(recorded). Decision: the answer to "better than the original compaction or not", per class with spread.

| Arm | Config | Corpus |
|---|---|---|
| A: engine at the harness budget | `--budget N` (rewritten history without overhead, 44 % summaries, 56 % tail), N = the size of the harness compaction | C: N = size of the recorded compaction (2,707, 3,356, 2,521 tokens at 2.2 characters per token), one event at the recorded cut (trigger 0.5, events from the cut only); synthetic: N = mean harness-simulation size per seed (8,600, 6,400, 7,800), trigger 0.9 like the harness, stride 6 |
| harness reference | recorded compaction scored by `score_capture.py` (C); harness simulation with keep-tail 8K (synthetic, model summaries already measured) | |
| B: harness at the engine budget | harness simulation with keep-tail raised to the engine's token count (C: 35,000; synthetic: 10,000 tokens), summary at most 3,000 tokens, one model call per compaction | C 3 sessions, synthetic 3 seeds |

Scope: arm A runs on the CPU from the summary cache (no model call; a cache miss stops the run). Arm B needs the
model: 3 compactions of about 1 min on C, about 12 on the synthetic seeds of about 20 s, about 5 min plus load, one
GPU part, quality only. Rounds: 1 (greedy). Spread: per-session and per-seed differences, standard error of the paired
differences, as before; with 3 sessions and 3 seeds it is rough. Expectation: the engine at a few thousand tokens keeps
fewer facts than at 16K, and about what the recorded compaction keeps (keep 0.07 on C) or more, because it chooses by
value per token and writes the artifact trail itself; the harness at the engine's budget keeps more of the tail
verbatim and so more `keep` facts that lie there. A result outside is a finding. Tooling: none.

## Budget curve: plan (written before the runs)

Question and decision: at which budget (tokens of the rewritten history, without the overhead) is Lookback better than the
harness compaction, is it better at every size, where is the knee (doubling the budget adds less than 5 points of keep),
and which default budget follows. Both arms at 2K, 4K, 8K, 16K, 32K and 64K tokens, on corpus C (3 sessions, cut at the
recorded cut) and the synthetic seeds 1 to 3 (cut at the end of the session), plus the recorded real compaction as its
own point at its size (about 2.5K to 3.4K tokens, scored by `score_capture.py`, no model call).

| Item | Value |
|---|---|
| Engine arm | `--budget N` (44 % summaries, 56 % tail), one compaction at the cut, summaries from the cache (the engine's misses near the cut are filled in the first run of each session: about 1 to 5 calls of 4 to 10 s) |
| Harness arm | harness simulation, summary at most min(3,000, 0.4 N) tokens, verbatim tail N minus that (the model decides how long the summary really is; the measured size is reported next to N), one model call per point |
| Points | 6 budgets x 6 sessions x 2 arms = 72 compactions; 36 model calls for the harness, plus about 10 summary fills |
| Model call | harness: prefill of about 120K tokens at about 4K tokens per second (30 s, research/79 section 2 estimate) plus decode of 0.5K to 3K tokens at about 100 tokens per second (5 to 30 s, part 1 measured about 100 tokens per second): about 45 s; engine fills 4 to 10 s |
| GPU parts | 2 model loads (11 s each, part 1): part A corpus C (18 harness points, about 14 min), part B synthetic seeds (18 points, about 14 min); total about 30 min of GPU |
| Rounds | 1 (greedy); spread: per-session values and the standard error of the paired differences between arms; with 3 and 3 sessions it is rough |
| Active tooling | none; `TONA_DETERMINISTIC=1` |

Expectation: keep rises with the budget for both arms; the engine is above the harness at small budgets (value per token,
artifact trail by the engine) and the arms meet when the budget holds most of the history (at 64K the tail alone holds
half of the 120K tokens); the knee of the engine lies at 8K to 16K (an estimate from the 16K synthetic result, keep
0.69, and the 3K corpus C result); stale rises with the engine's budget (more old sections kept). A result outside is a
finding.


## Budget curve with the clipped sessions, dynamic budget arm, prefill cost (result)

Setup as planned above, with two corrections found on the way: the tool results of corpus C are clipped to 2,000
characters like the harness compaction does (the unclipped sessions held 77K tokens after any budget), and the engine
size is the rewritten history without the system prompt. One cut per session, greedy, so the spread is over the three
sessions (mean ± population standard deviation). The prefill cost is size divided by 1,936 tokens per second, the
**prefill** rate of the Coder at 130K on this machine (`2026-11-26-scale-run.md`), not measured again here. Corpus C has
14 keep, 3 superseded and 3 stale facts in total: its numbers are indications, not decisions. The synthetic seeds have 39
keep, 18 superseded and 18 stale facts per arm.

Corpus C (recorded sessions, window 131,072):

| Budget | Engine keep | Engine superseded | Engine size, prefill | Harness keep | Harness superseded | Harness size, prefill |
|---|---|---|---|---|---|---|
| 2K | 0.57 ± 0.33 | 0.00 | 4.7K, 2 s | - | - | - |
| 4K | 0.57 | 0.00 | 5.5K, 3 s | - | - | - |
| 8K | 0.57 | 0.00 | 7.4K, 4 s | 0.13 ± 0.09 | 0.33 | 7.8K, 4 s |
| 16K | 0.57 | 0.00 (stale 0.33) | 13.9K, 7 s | 0.13 | 1.00 | 21.8K, 11 s |
| 32K | 0.57 | 1.00 | 22.5K, 12 s | 0.10 | 1.00 | 49.0K, 25 s |
| 64K | 0.57 | 1.00 | 38.1K, 20 s | - | - | - |

Synthetic seeds 1 to 3 (window 131,072):

| Budget | Engine keep | Engine superseded | Engine stale | Engine size, prefill | Harness keep | Harness superseded | Harness size, prefill |
|---|---|---|---|---|---|---|---|
| 2K | 0.31 ± 0.00 | 0.06 | 0 | 1.9K, 1 s | 0.51 ± 0.24 | 0.50 | 1.6K, 1 s |
| 4K | 0.28 ± 0.04 | 0.06 | 0 | 3.5K, 2 s | 0.44 ± 0.07 | 0.67 | 3.0K, 2 s |
| 8K | 0.41 ± 0.10 | 0.28 | 0 | 5.2K, 3 s | 0.49 ± 0.07 | 0.50 | 4.7K, 2 s |
| 16K | 0.46 ± 0.11 | 0.56 | 0 | 12.2K, 6 s | 0.59 ± 0.04 | 0.50 | 11.9K, 6 s |
| 32K | 0.77 ± 0.00 | 0.78 | 0.17 | 30.5K, 16 s | 0.69 ± 0.06 | 0.67 | 31.1K, 16 s |
| 64K | 0.85 ± 0.11 | 0.89 | 0.11 | 45.7K, 24 s | 0.74 ± 0.10 | 1.00 | 63.8K, 33 s |

Dynamic budget (cap at a share of the window; stop adding sections whose value score is below the mean score of all
candidates, one rule for every session, not tuned):

| Cap | Corpus C keep / superseded / size | Synthetic keep / superseded / stale / size |
|---|---|---|
| 10 % | 0.57 / 0.00 / 6.5K to 9.4K (3 to 5 s) | 0.38 / 0.44 / 0 / 7.3K to 12.8K (4 to 7 s) |
| 15 % | 0.57 / 0.33 / 10.8K to 14.3K (6 to 7 s) | 0.54 / 0.67 / 0 / 14.0K to 18.7K (7 to 10 s) |
| 25 % | 0.57 / 1.00 / 19.0K to 19.7K (10 s) | 0.54 / 0.67 / 0.06 / 22.5K to 24.4K (12 to 13 s) |

Per-session knee of the fixed curve (smallest budget from which every doubling adds less than 5 points keep): engine on
C 2K in all three sessions (keep does not move with the budget); engine on the synthetic seeds 32K, 32K and none (the
second session still gains 23 points from 32K to 64K); harness on the synthetic seeds 32K, 16K and none. The knees differ
by a factor of 16 between corpus C and the synthetic seeds, so no single fixed budget fits both.

Reading, against the plan:
- On corpus C the engine keeps 0.57 at every budget and the harness 0.10 to 0.13: the engine holds these facts in the
  evergreen list, which does not depend on the budget. What the budget buys on C is the superseded fact: the new value
  is present from 32K (engine) or 16K (harness).
- On the synthetic seeds the engine is **not** better at every size: below 32K the harness simulation keeps more
  (0.51 against 0.31 at 2K, 0.59 against 0.46 at 16K); from 32K the engine keeps more (0.77 against 0.69, 0.85
  against 0.74). The engine shows stale values at 32K and 64K (0.17, 0.11), the harness none.
- The dynamic arm does not beat the fixed curve: at 25 % of the window it stops at about 23K tokens with keep 0.54, where
  the fixed curve between 12K (0.46) and 30K (0.77) passes 0.6 at 23K. The mean-score floor stops too early on the
  synthetic seeds and costs nothing on corpus C. The argument for a dynamic budget is the knee spread; the stopping
  rule tried here does not realize it. A rule that follows the marginal value per token (stop when the next section
  adds less than the share of its tokens) is the next candidate, with the same ablation record.
- Default budget: no number from this curve is a recommendation yet. The synthetic knee (32K tokens, about 16 s of
  **prefill**) and the corpus C knee (below 2K for keep, 32K for the superseded value) argue for 32K as the cap and the
  behaviour benchmark decides below it.

## Why the engine loses at small budgets: cause analysis and variants (plan)

Written before the runs below. Question: at 4K and 16K the harness simulation keeps more of the synthetic keep facts
than the engine (0.44 against 0.28, 0.59 against 0.46). Decision it serves: which change makes the engine at least as
good at every size, or what limits it.

Cause analysis on the existing curve (CPU, cached, the three synthetic seeds, 39 keep facts): the keep facts that the
harness simulation holds and the engine loses, and where they stood. At 4K the engine loses 14 of them (goal,
decisions, open items), 11 in sections that were not chosen and 3 in chosen sections whose summary dropped them; at 16K
15 (10 not chosen, 5 dropped by the summary). All 14 and 15 are goals, decisions and open items, the kinds that the
evergreen list is for, and the evergreen list of these runs was empty. Cause: the model writes 343 of its 721 add lines
of the evergreen edits in the listing form ("+ E4 [decision] text") and the parser accepted only "+ decision: text".
The hypothesis that section summaries lose their subject (context) is not what the data show: of the keep facts of
kind decision, open item and file state that the engine does hold, every one stands with the words of its subject within
150 characters; the loss is absence, not missing context. The fix is in `evergreen.cpp` with a unit test.

Runs, all on the same synthetic seeds and cuts as the curve (engine only at 4K, 16K, 32K; the harness numbers stay):
S2 the fix alone (the new baseline); X contextual section summaries (the summary starts with `Scope: ... > topic` and
`Continues: ...`, scope from the files and the previous section's opening until the graph of #111 gives it); D the
structured overview in the style of anchored iterative summarization (parts Intent, Files, Decisions, Next, merged
incrementally in idle time, 40 % of the summary budget) plus ranked sections; E verbatim excerpts, i.e. the extractive
digest of each section instead of the model summary (CPU only). Each variant is an ablation switch of the replay tool
(`--contextual`, `--digest`, `--extractive`); after the decision the winner becomes the code path and the others go.
Expectation: S2 raises engine keep at 4K and 16K by at least 0.15 (the 14 and 15 lost facts are mostly evergreen
kinds; 0.15 is about 6 of the 39 facts); X, D and E are read against S2, a gain counts beyond the spread of three
sessions. Corpus C is rerun with the fix (C3). GPU: S2 about 8 min, C3 about 4 min, X about 8 min, D about 10 min (one
overview call per section, 60 sections, about 6 s each), E none.

### Stages of the variant runs (standing rule: stages of 10 to 30 minutes, read after each)

Each stage has its question; what it shows is fixed before the next stage starts. Judges: the blind judge review
(`review_build.py`, two judges on the synthetic set, the local Coder and a second reader on corpus C), not the needles.

| Stage | Runs | Question | Adjust or stop rule |
|---|---|---|---|
| S2 | engine with the evergreen fix, synthetic seeds, 4K, 16K, 32K (about 8 min GPU) | does the fix close the keep gap at 4K and 16K (engine at least 0.15 above the old engine, judge-read)? | below +0.05: the evergreen list is not the cause, stop the variants and look at the 14 lost facts again before X, D or E; +0.05 to +0.15: go on and name the rest of the cause |
| C3 | the same on corpus C (about 4 min) | does the parser fix change corpus C (judge-read, two judges)? | no change: corpus C stays out of the variant decisions |
| X | contextual section summaries, engine only (about 8 min) | does a scope line at the start of each summary raise the judged keep above S2 by more than the spread of three sessions? | no: drop it with its drop record (numbers, cause, what was tried) |
| D | structured overview plus ranked sections (about 10 min) | same question against S2 | same |
| E | verbatim excerpts, CPU only (about 2 min) | same question against S2, at 4K and 16K only | same |
| pick | read S2, X, D, E together with the two judges | which single variant is `engine-fixed` for the behaviour run | the variant with the highest judged keep and no judged stale at equal size; a tie goes to the smaller code |
