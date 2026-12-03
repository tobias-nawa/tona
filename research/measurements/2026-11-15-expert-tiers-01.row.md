date: 2026-11-15
question: Does pinning the most used experts by one ranking when 70 % of them fit (`TONA_TIERS`) lift decode and prefill at the 26 GB class, and what does a safe page-cache floor cost (#148)?
setup: `scripts/ab.py` A default against B `TONA_TIERS=1`, `TONA_RAM_GB=26`, `MemoryMax` 26 GB, workloads short, mid, set, 3 rounds alternating, production mode, two runs (budget without and with the pinned buffers filled later)
result: **decode** +63 to +100 % (code 62 -> 92.5 tok/s, text 36 -> 66.5) and **prefill** +80 % (30K: 714 -> 1255 tok/s) with 84 % pinned, tokens identical; with the safe accounting 80 % pinned at ctx 32768: decode code +39 %, text +81 %, and nothing pinned (equal) at ctx 140000
file: research/measurements/2026-11-15-expert-tiers.md
