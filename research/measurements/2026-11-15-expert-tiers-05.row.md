date: 2026-11-16
question: Does anything get slower at the 58 GB class when `TONA_TIERS` is on by default (#148)?
setup: `scripts/ab.py` A `TONA_TIERS=0` against B default, `TONA_RAM_GB=58`, profile, workloads short and set, 3 rounds alternating, production mode, same binary
result: pins, hits and misses identical; **decode** code +0.7 %, text +0.6 %, 2K -0.8 %, 2K write -5.3 % (one outlier round, -1.1 % without it); **prefill** -0.4 % / -0.1 %; tokens identical
file: research/measurements/2026-11-15-expert-tiers.md
