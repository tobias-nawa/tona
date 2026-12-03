date: 2026-11-15
question: What does a desktop VRAM reserve of 1024 or 1536 MiB (default was 640) cost at the 58 GB class (#148)?
setup: `scripts/ab.py` A `TONA_VRAM_RESERVE_MB=640` against B 1536 and against B 1024, `TONA_RAM_GB=58`, workloads short and set, 3 rounds each, alternating, production mode
result: **decode** 1024: code -0.7 %, text -0.6 %, 2K -0.4 % to +0.4 % (about 4 of 86 slots); 1536: -1.0 to -2.5 %; **prefill** within noise; tokens identical; default now 1024
file: research/measurements/2026-11-15-expert-tiers.md
