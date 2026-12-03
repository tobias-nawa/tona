date: 2026-11-18
question: Do chunked slot buffers (`TONA_SLOTS_CHUNKED=1`, 262 chunks of 34 MB) change tokens, decode or prefill (#166)?
setup: `scripts/ab.py` same build both arms, short, mid, set, 4 rounds alternating; goldens gpu and cpu plan; `TONA_DETERMINISTIC=1` SHA check
result: tokens identical (goldens, SHAs, 30K SHA equals main's reference); **prefill** +0.0 to +0.4 % (equal); **decode** -0.25 to -0.62 %, every CI spans zero, round 1 -1.5 % outlier, rounds 3 and 4 within -0.2 %; stays a flag until a longer A/B
file: research/measurements/2026-11-18-vram-chunks-gtt.md
