# Coder on RTX 4090 VM: calibration of the miss split under steal, 2026-11-30

Host: the 4090 VM of the other 2026-11-30 files (26 vCPUs, PCIe 4.0 x16, 49 GB RAM; test conditions as in
`2026-11-30-cuda-coder-offload-4090.md`). Not repeated here: no `quiet_check` was taken for this run (shared VM, steal
is part of the question).

## Plan

- Question: does a steal-robust CPU timing change what the auto split picks and the decode speed?
- Change: the CPU calls of `measure_share` (1 and 4 experts) take the minimum of 9 samples after one dropped, instead of
  the median of 5 (`robust_min`, `share_model.h`). The copy timing keeps the median. `TONA_CUDA_CAL=median` restores the
  old rule for A/B runs.
- Run: Coder with MTP, server, code workload, 3 requests per start, 3 rounds, rules interleaved (min, median).
- Expectation: SHA `ee8b0efdbb740a89` in every request; `cpu0` below the old 0.25 to 0.44 ms; decode within +-2 %
  (the choice at 4 and 8 misses was already CPU in most starts, so no gain is expected beyond the starts where the
  median picked 0 at 4).
- Also: the shared split-hits helper must give the Coder SHA above and 0 rows not bit-identical in `tona-check --widths 42 --ref 4`.

## Results (decode tok/s of requests 2 and 3, warm; request 1 holds the start)

| Round | Rule | cpu0 + per expert (ms) | Keep at n = 1 / 4 / 8 | Decode run 1 / run 2 |
|---|---|---|---|---|
| 1 | min | 0.185 + 0.027 | 0 / 4 / 8 | 194.0 / 193.0 |
| 1 | median | 0.263 + 0.012 | 0 / 4 / 8 | 192.9 / 190.9 |
| 2 | min | 0.202 + 0.023 | 0 / 4 / 8 | 177.8 / 180.8 |
| 2 | median | 0.265 + 0.015 | 0 / 4 / 8 | 194.5 / 189.5 |
| 3 | min | 0.273 + 0.026 | 0 / 4 / 8 | 193.9 / 192.4 |
| 3 | median | 0.376 + 0.023 | 0 / 0 / 8 | 190.5 / 191.6 |

- All 18 requests: SHA `ee8b0efdbb740a89`. `tona-check --widths 42 --ref 4`: 20 rows, 0 not bit-identical (helper, Coder).
- `cpu0` is 0.19 to 0.27 ms with min against 0.26 to 0.38 ms with median: lower, but not the 0.02 ms of a clean call.
  The remaining offset is a floor of the call itself on this host, not a single stall, because the minimum of nine
  samples does not reach lower.
- Only median round 3 chose to promote at 4 misses; its decode (190.5, 191.6) shows no loss against the other starts.
- Round 2 min is the slow one (177.8, 180.8) with the same keep choices as the fast starts: host variation, not the rule.
- The first request of each start (pn=34 prompt tokens, includes warm-up) is 83 to 96 tok/s in both rules.

## Decision

The decode speed does not move (min 188.2 mean of six warm runs against median 191.7; spread larger than the
difference, round 2 min the outlier). The minimum is kept because it is cheap, never worse in the choice
(it picked CPU at 4 misses in all three starts) and removes the one start where the median promoted. It is not a
speed lever on this host. Open: why a CPU call has a floor of about 0.2 ms here (26 threads waking, versus 0.02 ms
measured at the reduced thread count); measuring with the guard's thread count is the next test.
