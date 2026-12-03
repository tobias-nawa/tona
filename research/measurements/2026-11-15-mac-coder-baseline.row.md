date: 2026-11-15
question: Mac (M1 Max, #108): the Coder (ISTA IQ1_M, 256 experts, 29.6 GB) + MTP-256 against DM-T + MTP-164, baseline on the OS page cache; probes `TONA_METAL_WINDOW_MB=1024`, `TONA_METAL_SPLIT_EVERY=8` (without them a pass fails out of memory)
setup: `tona-check` 64 steps against the CPU; server requests of the scratch harness and `scripts/ab.py` (B's discarded start timed out, no round completed), n = 1 to 2 for the Coder; quiet check warnings
result: correct (71/71 top-1, worst 7.78e-07); **decode 0.24 to 0.6 tok/s against 25 to 53 (about -99 %), prefill@7722 35 against 142 tok/s (-76 %)**: 23 to 43 GB page-ins per pass, the page cache keeps nothing between passes
file: research/measurements/2026-11-15-mac-coder-baseline.md
