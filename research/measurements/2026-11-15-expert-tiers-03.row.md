date: 2026-11-15
question: Do partial pins by the profile help at the 10 GB class (`TONA_TIERS_MIN_FRACTION=0.05`, #148)?
setup: `scripts/ab.py` A default against B `TONA_TIERS=1` any share, `TONA_RAM_GB=10`, `MemoryMax` 10 GB, workloads short and set, 3 rounds alternating
result: **decode** 2K +5.5 %, 2K write -3.6 %, code **-10.4 %**, text -0.1 %; prefill +4 % / -1 %; tokens identical; 70 % rule stays
file: research/measurements/2026-11-15-expert-tiers.md
