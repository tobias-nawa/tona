# HIP: Inkling 2 Mini and Ornith 1.5 filled to their full context on a 16 GB card (2026-12-24)

Question: does a full context load, fill, answer 40 needle questions and leave memory free on the RX 9060 XT 16 GB, with
the context the setup shows and the context the engine gives? No full context had been filled on this build before.

## Plan (written before the run)

- Per model one server start as the setup writes it (one conversation, `TONA_CTX_AUTO=1`, Ornith with its expert profile,
  Inkling with the DSpark drafter), a document of the longest size that fits (the context the engine gives less 1,300
  positions for the answers, divided by the 3% the text builder overshoots), `bench/needle/run.py` with 20 single and 20
  multi needles (`--require-cache`, so the second turn must read the prefix from the cache), 1,024 tokens for a single
  answer. Free graphics memory is read once a second.
- Expectation: shown context at 95 to 97% of the given one and never above it; the largest request at 95% or more of the
  needle prompt; 40 of 40 needles (NVIDIA: 40 of 40); lowest free memory above 300 MiB.
- Stop: the first error, free memory under 300 MiB (the card drives the desktop), or when the 40 needles are in.
  No speed series; prefill and decode are side numbers.
- Ornith only: the recorded looping-summary requests (`loop_check.sh`) on the same server after the needles.

## First attempt, Lookback on: 0 of 40 for both models

With the default `TONA_LOOKBACK` the server compacted the document before it ran: Inkling "prompt 239749 -> 4610 tokens",
Ornith "253211 -> 4823 tokens". Every request had 4,561 to 4,633 tokens (Inkling) and about 4,800 (Ornith), and all 40
needles of both models were wrong ("Not in the provided file."). The runs were not a test of the full context. Lookback
compacting a request that is a test document is the finding; the fix is part of this release candidate (see the
changelog). The script now sets `TONA_LOOKBACK=off` and fails when the largest request is under 95% of the needle prompt
or the correct needles are under 90% of the NVIDIA result.

## Result, Lookback off (build `69f6e51b`)

| Model | Context shown | Context given | Shown / given | Filled (largest request) | Needles | Lowest free (MiB) | Prefill of the fill (tok/s) | Decode, last needle (tok/s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Inkling 2 Mini IQ3_S, DSpark, KV int4 | 237,568 | 248,240 | 0.957 | 239,758 of 239,747 asked | 40 of 40 | 925 | 959 | 49.0 |
| Ornith 1.5 35B A3B Q4_K_M, KV int8 in RAM | 262,144 | 262,144 | 1.000 | 253,219 of 253,246 asked | 40 of 40 | 930 | 1,605 | 26.8 |

- The fill is one request on a cold prompt cache: Inkling 239,686 tokens in 249.9 s, Ornith 253,154 tokens in 157.7 s.
  Every later question reused the prefix (Inkling 239,667 and Ornith 253,127 tokens from the cache, 20 to 92 computed).
- Free after the load: Inkling 987 MiB, Ornith 2,608 MiB. Inkling's engine keeps 1,024 MiB reserve and plans 254,767
  positions of KV that the card cannot hold at 248,240. The lowest free of Inkling falls to 919 MiB in the last second
  while the server stops.
- Inkling: 109 expert slots per layer, 1.2 GB pinned. Ornith: 129 expert slots per layer, 19.5 GB pinned.
- No error line, no eviction in either server log.
- Decode is the rate of the last single question at the full context (tokens per pass 4.46 for Inkling, 2.25 for Ornith);
  it is not a speed measurement.

### Loop guard on the same Ornith server

`loop-0-9.json` ended with `tona_stop` "loop" after 4,155 tokens (finish reason "length"); `loop-0-27.json` did not
loop (134 tokens, stop); the healthy request answered "ready" with finish reason "stop". The check passes.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 15,180 MiB free before each start
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- Build `69f6e51b`, `TONA_LOOKBACK=off`, `TONA_CTX_AUTO=1`, `TONA_SEQS=1`
- `tools/hw_report.py` and `tools/quiet_check.py` at 2026-12-24 06:23 (after the runs): load average 7.98 / 5.93 / 5.32, 21.9 % of the
  CPU threads in use by other programs, 5.84 GiB swap in use, 1.1 GiB of the VRAM held by others; quiet_check warned
  "do not measure". A CPU build of the same queue (nice 15, 3 jobs) started at 06:19:38 and overlapped the last minute of
  the Ornith run, so the prefill and decode figures are side numbers and carry no claim.
