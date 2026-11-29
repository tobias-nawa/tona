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

Pending.
