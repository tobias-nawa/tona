date: 2026-11-12
question: Mac (M1 Max, #108 M3): what does the server reach with the cut MTP head as drafter?
setup: `tona-server` DM + MTP-164, ctx 16384, chunk 2048, `scripts/bench-set.py` (11 code, 3 text, greedy), 2 rounds; baseline trunk decode 20.4 tok/s (tona-check); AC power, quiet before, run's own GPU tail after
result: code **23.3 tok/s decode** (both rounds, below the expected 24 to 35), text **17.3 to 17.4** (below the trunk alone); 3.33 tokens per pass; ~150 ms per cycle against 49 ms per single pass; page-ins 136K per warm round
file: research/measurements/2026-11-12-mac-mtp-server.md
