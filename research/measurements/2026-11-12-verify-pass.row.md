date: 2026-11-12
question: Does a verify pass with fewer register spills in k_mega<8>, a raw-load pipeline for IQ4_NL moe.down (W <= 4) and a re-measured width cost table speed up decode bit-exactly (#126)?
setup: branch 126-verify-pass, merged as abc55e1; batch bench W = 1..8 (3 rounds, logits hash), `ab.py` decode@2000, write, set in production mode (no TONA_DETERMINISTIC), port 8091
result: Verify pass ms W1/4/5/8: 23.75/36.12/43.55/55.24 -> 23.74/35.89/41.70/52.61 (spread +-0.05); decode tok/s @2000 74.1 -> 75.7 (+2.2 % [+1.9, +2.5]), write 121.2 -> 125.8 (+3.7 % [+3.0, +4.4]), bench-set code 90.8 -> 92.2 (+1.5 %), text 68.3 -> 69.8 (+2.1 %); output SHAs equal, logits hash equal W1..8, all goldens equal except reuse-long-2 (same text, cache_read 2139 -> 2190 tokens: the new cost table moves pass boundaries; equal with the old table)
file: research/measurements/2026-11-12-verify-pass.md
