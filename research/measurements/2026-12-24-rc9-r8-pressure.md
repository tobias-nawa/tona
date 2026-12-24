# R8 pressure series of the release batch, Coder on the RX 9060 XT

## Question and decision

Question: does a decode stall, abort or run slow when the page cache is busy, on the release batch head
(`scripts/r8_pressure.py`, `docs/contribute/measurement.md`)?

| Outcome | Decision |
|---|---|
| No failed request, at most 3 of 10 pressured requests below 55 tok/s decode, evicted time mean below 2.5 s and maximum below 5 s per pressured request, no episode of 3 s or more | pass |
| Any number outside | finding; cause first |

## Plan

10 pairs of a 30K and a 130K prompt (29,526 and 129,944 tokens), 200 tokens, greedy, one server for the series (Coder
with its drafter, context 140,000, KV int8 1.94 GB in RAM, 81 expert slots per layer, 25.1 GB pinned). The odd pairs run
while a reader pulls the unused Q4_K_M model files through the page cache, inside a capped scope; no VRAM pressure.
Expected: pass, with the numbers of `2026-11-15-pc-146-r7-r8.md` as the band. Tolerance: the limits above.

## Test conditions

- Build: engine of the release batch, commit f95a945f. Later commits of the batch (Lookback, tidy, Mac, the Radeon
  RDNA 3 attention change) are not in this build; the final round of the freeze head runs the goldens on it.
- Card and machine: AMD Radeon RX 9060 XT (gfx1200, 15.9 GiB VRAM), Ryzen 9 9950X, 60.5 GiB RAM (hardware as
  `tools/hw_report.py` lists it after the run).
- Machine state during the run: not quiet. A build (CPU only, nice 15) ran beside the series for part of it; the
  quiet check was not taken before or after the run. This may have slowed the requests; it was not measured separately.
- Wall time of the 20 requests: 13.7 min. One run, 10 pairs, no repetition.

## Results

| Prompt | Pressure | Requests | Decode tok/s mean [min, max] | Prefill tok/s mean | Evicted time per request mean / max |
|---|---|---:|---|---:|---|
| 30K | none | 5 | 68.9 [63.5, 72.2] | 2,256 | 0.28 / 0.47 s |
| 30K | page cache | 5 | 59.7 [56.7, 60.9] | 2,234 | 0.03 / 0.10 s |
| 130K | none | 5 | 62.8 [61.3, 63.9] | 2,119 | 1.08 / 1.75 s |
| 130K | page cache | 5 | 53.3 [48.5, 57.7] | 2,057 | 1.34 / 1.96 s |

Checks against the limits (10 pressured requests):

- Failed requests: 0 of 20.
- Pressured requests below 55 tok/s decode: 3 of 10 (51.9, 48.5 and 52.6 tok/s, all at 130K). This is exactly the
  limit. The unpressured 130K requests ran at 61.3 to 63.9 tok/s.
- Evicted time per pressured request: mean 0.69 s (limit 2.5 s), maximum 1.96 s (limit 5 s).
- Longest eviction episode: 0.6 s (limit 3 s).
- Expert cache in the pressured requests: 76,045 misses and 688,735 hits (9.9% misses).
- Evicted time of the server itself 3.6 s in total, of the other GPU processes 3.3 s.

Against the series of 2026-11-15 (`2026-11-15-pc-146-r7-r8.md`, base arm), **decode** at 130K without and with pressure:
65.7 and 60.6 tok/s then, 62.8 and 53.3 tok/s now (-4.4% and -12.0%); at 30K 66.8 and 59.3 then, 68.9 and 59.7 now. Then
no request was below 55 tok/s (lowest 56.0), now 3 of 10 pressured requests were. The two series differ in more than the
batch: context 262,144 with 77 expert slots then, 140,000 with 81 slots now, another processor, and a build beside the
series now, so the table shows a slower pressured 130K decode but not its cause (not measured).

### Comparison with rc.8 on the quiet machine

rc.8 (42479e27) against the batch (6d8fc609): 130K only, one server start per block, order old, new, new, old, old, new,
new, old, context 140,000 and the same settings, no build beside it. rc.8 loads with 78 to 79 expert slots per layer, the
batch with 81. The first request of a block has 129,943 prompt tokens and 200 output tokens in both.

| First request, **decode** tok/s | rc.8 | Batch | Paired difference | Mean [95% interval] |
|---|---|---|---|---|
| no pressure | 62.9, 70.2, 66.1, 64.4 | 69.8, 70.9, 63.7, 67.4 | +11.0%, +1.0%, -3.6%, +4.7% | +3.3% [-6.6, +13.1] |
| page cache | 61.0, 61.7, 59.6, 62.1 | 59.2, 61.9, 57.6, 63.2 | -3.0%, +0.3%, -3.4%, +1.8% | -1.1% [-5.0, +2.9] |

No first request was below 55 tok/s, and neither program repeats the 53.3 tok/s of the series above. The build beside that
series is the likely cause; it was not measured separately. Four follow-up questions per block under pressure ran at
55.6 tok/s (rc.8) and 54.1 tok/s (batch), but not at the same depth: rc.8 had condensed the chat to 2,198 to 4,239 prompt
tokens, the batch kept all 130,184 to 131,495.

Quiet check before the run: 1.1 GiB of 15.9 GiB VRAM held by others, 1 page swapped in 1 s. The check after it is missing.

Decision: pass. The 12% gap to 2026-11-15 is outside the interval and does not come from the batch. The interval still
allows a loss of up to 5% under pressure; a bound of 2% needs about 12 pairs at this spread.
