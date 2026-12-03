# Text mark: detection, false positives, quality, speed (plan first)

Plan written 2026-11-29 before any run. Design: [research/88-text-watermark.md](../88-text-watermark.md). Results go below
the line "Results" when the runs are done; each result is read against this plan, and a result outside the expectation is a
finding.

Test conditions (`tools/hw_report.py`, `tools/quiet_check.py` before and after each run): to be pasted per run.

## Questions and decisions

| # | Question | Decision per answer |
|---|---|---|
| a | How well is the mark found at 100/200/500 tokens, after edits, and how often is unmarked text flagged? | threshold (p 1e-6) and the minimum of 30 tokens stay, or are changed with the new numbers |
| b | Does the mark change the quality of sampled prose? | pass: the 95 % interval of the difference in mean -log p (nats) has its upper end below 0.01; mean below 0.01 but upper end above: more prompts; mean at or above: fail, the mark does not ship |
| c | Does the mark slow decode? | within +-0.5 %: ship; a loss beyond the margin: find the cost (hash, reweight, lost draft acceptance) and fix it before the merge |

## Plan

Model: the reference model of the repository (`work/models/coder-iq1_m`), reference backend, `--ctx 32768`, thinking off,
server defaults for sampling (no temperature in the request: T 0.7, top-p 0.8, top-k 20), seeds 1000 + prompt index.
Arms: A = build of origin/main (14c49d81, copied to `work/build/wm-base/` so no other job can rebuild it), B = this branch.
Own port, never 8662. Every server start under the queue.

### Size of the runs (arithmetic, written before the runs)

Staged: every stage below is one queue job of 5 to 30 min and is read before the next starts.

| Stage | Run | Tokens | Time at about 90 decode tok/s | Why this size |
|---|---|---|---|---|
| 0 | tiny model, unit tests (`test_watermark`, `test_watermark_gen`, `test_client_detect`) | none on the GPU | seconds | logic, gates, distribution proof; no speed or quality claim |
| 1 | greedy and `TONA_DETERMINISTIC=1` on base and branch, 10 prompts x 200 tokens each | 2 x 2,000 | 2 x 1 min plus 2 server starts | bit-identical text is a yes or no: one differing token fails, 10 prompts cover the greedy path of the generator |
| 2 | marked arm (B) 50 prompts x 500 tokens, `TONA_WM_STATS=1` | 25,000 | about 5 min | 50 texts: 50 of 50 found bound the miss rate below 6 % (3/50) at 95 %; a rate near 90 % is told from 99 % |
| 3 | unmarked arm (A) 50 prompts x 500 tokens | 25,000 | about 5 min | 50 unmarked sampled texts plus 900 public-domain windows (150 each of 150 and 400 words, 3 books): 0 flagged in 950 bounds the false-positive rate below 0.32 % (3/950) at 95 %; the design value 1e-6 is exact by construction (binomial), this run checks the implementation |
| 4 | detection at 100/200/500 tokens and after edits | none (CPU, `tona detect`) | about 1 min | reuses stage 2 and 3 texts |

The big model decides stages 1 to 3: the tiny model has random weights, its entropy says nothing about real prose.
Quality (question b) uses within-arm statistics, so no second marked run is needed. Speed (stage 5, `scripts/ab.py`) is
announced to the coordinator before it starts.

### a. Detection and false positives (kind `gpu`)

- Scope: 50 prose prompts (`scripts/wm_eval.py gen`), 500 tokens each, arm B; the same prompts on arm A as the unmarked
  control. `wm_eval.py detect`: first 100, 200, 500 tokens and all tokens; edits of 10 % and 30 % of the words (replace,
  delete, insert in equal parts); 150 windows each of 150 and 400 words from three public-domain books (Austen, Melville,
  Darwin; texts of `scripts/wm_eval.py --human`) as human text. Unit-level on a synthetic model: `test_watermark`.
- Duration: about 8 min per arm for generation, a minute for detection.
- Expectation (tolerance): vLLM #70164 reports 99.5 to 100 % found at 200 tokens at p <= 0.01 (Qwen3-8B, T 1.0 and 0.7). Our
  threshold is p <= 1e-6: 200 tokens are 6,000 coin flips (sd 38.7), p 1e-6 needs z 4.75, so a mean bit of 0.5306. Own
  estimate for top-k 20 prose at T 0.7 (mean bit 0.54 to 0.57): found at 100 tokens 40 to 85 %, at 200 tokens 80 to 98 %, at
  500 tokens at least 97 %; after 10 % edits at 500 tokens at least 85 %, after 30 % 30 to 75 %; unmarked arm A and human
  text: 0 flagged in at least 1,000 texts, the share below p 0.01 between 0.3 and 2 %.
- Active tooling: `TONA_WM_STATS` off for this run; no profilers; `tona detect` of the same build.

### b. Quality (kind `gpu`)

- Scope: the 50 prompts of (a) on arm B with `TONA_WM_STATS=1`. The base build has no statistics line and the server has
  no switch to turn the mark off, so the check is within B: for a sampler that draws from the model's distribution, the
  mean of -log p(drawn token) equals the mean entropy of that distribution in expectation, per position and so per response.
  `wm_eval.py stats LOG` prints mean(-log p - entropy) over responses with a bootstrap interval. A tilt of the draw
  towards likely tokens (a distorting mark) would make it negative. Also the text statistics of arm A against arm B
  (length, distinct words) from (a).
- Metric: mean over responses of (-log p - entropy), nats, bootstrap interval over responses.
- Expectation: 0.000, interval about +-0.04 nats (per-response sd about 0.15 nats over 50 responses). Decision: this run
  catches an implementation fault (a distorting mark shifts the mean by clearly more than 0.05 nats); the per-step
  distribution itself is proven equal (research/88, section 3) and checked exactly by `test_one_layer_is_unbiased_exactly`.
  50 instead of 200 prompts: 200 would still not resolve 0.01 nats (interval about +-0.02) and cost four times the GPU
  time. Interval includes 0 and |mean| < 0.05: keep; otherwise a finding, find the fault.
- Duration: about 15 min (inside the run of (a)).

### c. Speed (kind `exclusive`, `scripts/ab.py`)

- Scope: `--a wm-base --b <branch build> --workload short,set`, `AB_TEMPERATURE=0` (greedy: the reference path, expected
  unchanged) and `AB_TEMPERATURE=0.7` (sampled: the path with the mark), 2 to 6 rounds each, `--primary decode`.
  Both decode (tokens per second of generation) and prefill are printed; the claim is for decode.
- Expectation: greedy decode -0.5..+0.5 % (no code on that path; source: A/A noise of `bench/noise.toml`). Sampled decode
  -0.5..+0.5 %: the cost is 30 passes over about 20 candidates (microseconds against a 20 to 30 ms pass), and the drafts
  come from the marked distribution, so acceptance should hold (own estimate). vLLM's 2.4 to 5.0 % TPOT is a GPU
  kernel at high batch and not comparable.
- Active tooling: `AB_TEMPERATURE` (ab_server.py), none else; `TONA_DIAG` as the default of ab.py.
- Duration: about 1.5 h.

## Results

Runs of 2026-11-30 on the branch at `74232b01` plus the lint fixes (arm B) and `origin/main` `2e0c69b1` (arm A), reference
model, `--ctx 32768`, MTP drafter, own port, every server start under the queue (`kind gpu`). Test conditions
(`tools/hw_report.py` at the time of the run): Ryzen 9 9950X (32 threads), RX 9060 XT gfx1200 15.9 GiB, 60.5 GiB RAM, Fedora 44,
HIP 7.16. `tools/quiet_check.py` said "do not measure" (14.9 of 15.9 GiB VRAM held by other queue jobs and the desktop; swap
6.3 GiB in use). The runs below claim quality, bit-exactness and detection, no speed: tok/s of these runs (47 to 59) are not a
result. TONA_WM_STATS=1 on arm B only; no other diagnostics.

One round was lost and repeated from the start: the first marked run produced 3 of 50 answers, then the client received
HTTP 404 on the 4th request (traceback of `wm_eval.py gen`); the server log of that start ends with the 3rd request and shows
no error and no shutdown line. Cause not established: the desktop guard is off on this machine, so a stop with exit 75 is
ruled out, and the queue job's exit status was not recorded. Lead, unverified: another worker reported a foreign server on port 8673 at about that time, and the run script of this
measurement used the fixed port 8673 (`wm_eval.py` itself takes the URL as argument), so the 4th request may have reached
that server. Later runs choose a free port at the start. The repeat (fresh server, all 50 prompts) ran through.

### Greedy and TONA_DETERMINISTIC=1 (stage 1)

10 prompts x 200 tokens, temperature 0, `TONA_DETERMINISTIC=1`, both arms: **10 of 10 answers identical, 2,000 of 2,000
tokens** (arm A against arm B). The mark is off for greedy requests by construction (`s.wm = smp.mark && !s.greedy`), the
test `test_watermark_gen` confirms 0 flagged for unmarked streams.

### Detection and false positives (stages 2 to 4)

50 prompts, 500 tokens, T 0.7, top-p 0.8, top-k 20 (server defaults), seeds 1000 + i. Mean 488 tokens (arm B) and 493 (arm A).
Texts found at p <= 1e-6, `tona detect`:

| Text | first 100 | first 200 | first 500 / all | 10 % words edited | 30 % words edited |
|---|---|---|---|---|---|
| arm B (marked) | 0 / 50 | 0 / 50 | **12 / 50 (24 %)** | 0 / 50 | 0 / 50 |
| arm A (unmarked control) | 0 / 50 | 0 / 50 | 0 / 50 | 0 / 50 | 0 / 50 |

Mean bit (0.5 = no mark): arm B 0.518 / 0.518 / 0.516, arm A 0.502 / 0.500 / 0.501. Median p of arm B at 500 tokens 5.2e-5.
Human text (public-domain encyclopedia articles of `work/corpus/prose.txt` instead of the three books of the plan: the three
books hold only 9,375 words, 150 windows of 400 words would overlap heavily): windows of 150 words 0 of 150 flagged, of 400
words 0 of 150 flagged, mean bit 0.501 and 0.500. Zero flagged in 350 unmarked texts: the false-positive rate is below 0.9 %
(3/350) at 95 % from this run, and 1e-6 per test by construction.

**Outside the expectation (plan: 40 to 85 % at 100 tokens, 80 to 98 % at 200, at least 97 % at 500).** The mark is found far less
often. Cause, measured: the model's own entropy on these prose answers is 0.31 nats per token (statistics below), so the
tournament has little to bias. The simulation of the exact 30-layer scheme (a Python re-implementation of the tournament on a 20-candidate geometric distribution tuned to the entropy, 300 texts per entropy, p <= 1e-6; not kept in the repository) reproduces the measured mean bit:

| Entropy (nats) | mean bit | found after 100 / 200 / 300 / 500 / 800 / 1000 / 1500 tokens |
|---|---|---|
| 0.30 (this model, T 0.7, top-p 0.8) | 0.515 | 0 / 1 / 2 / 17 / 50 / 69 / 96 % |
| 0.60 | 0.531 | 8 / 55 / 90 / 100 / 100 / 100 / 100 % |
| 1.00 | 0.553 | 87 / 100 / 100 / 100 ... % |

Measured 24 % at 500 tokens against 17 % simulated, mean bit 0.516 against 0.515. The implementation does what the scheme
predicts; the expectation of 0.54 to 0.57 assumed an entropy of about 0.8. A distortion-free mark has a signal bounded by the
entropy of the model; Kirchenbauer et al. (arXiv 2301.10226) report the same limit for their distorting green list: low-entropy
generations are the main failures (98.4 % found at z = 4 and 128 tokens for a mean spike entropy of 0.807), and a larger delta
costs perplexity where entropy exists. Decision pending (maintainer): see the pull request.

### Long answers (20 prompts, up to 1500 tokens, stage added after the finding)

The first 20 prompts of the same list, `--max-tokens 1500`, T 0.7 defaults, arm B. The model ends most answers early: lengths
366 to 686 tokens (15 of 20), 893, 896, 1172, 1500, 1500. Found at p <= 1e-6, first 500 tokens 3 of 20, all tokens 8 of 20 (40 %).
By length: **4 of 5 texts of 893 tokens or more found** (p 1.4e-7, 2.3e-7, 1.2e-14, 9.6e-8; one at 1172 tokens not, p 3.0e-5),
against 50 to 96 % expected from the simulation at 800 to 1500 tokens. After 10 % of the words edited 1 of 20. Quality on these
responses: mean(-log p - entropy) = +0.0009 nats, interval -0.0030 .. +0.0042. Too few long answers for a rate; the data fit the
simulation.

### Quality (stage 2, within arm B)

50 responses, `TONA_WM_STATS=1`: mean over responses of (-log p of the drawn token - entropy of the model's distribution) =
**+0.0023 nats, 95 % bootstrap interval -0.0015 .. +0.0061**, inside the plan's pass band (|mean| < 0.05, interval includes
0 or is below 0.01). 495 of 499 positions per response carried the mark.

### Speed

Pending (queued exclusive after the scale run of the same night).

