date: 2026-11-15
question: Page-cache floor 3.0 / 1.5 / 0.5 GB with pins at the 26 GB class, long context included (#148)
setup: `scripts/ab.py` both arms `TONA_TIERS=1`, `TONA_RAM_GB=26`, workloads short, mid, set and long (130K), 2 rounds alternating
result: **decode** floor 1.5 against 3.0 +5 to +7.5 %, 0.5 against 1.5 +1.8 to +7 %, 130K +2.0 % (**prefill** +3.6 %); no yield, no abort in any start; tokens identical
file: research/measurements/2026-11-15-expert-tiers.md
