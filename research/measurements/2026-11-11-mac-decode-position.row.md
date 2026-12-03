date: 2026-11-11
question: Mac (M1 Max, #108): why does decode slow down with the position?
setup: `tona-bench` on the real Coder (variant A, 256 experts), decode 32 tokens after prompts of 256, 2048, 8192; profile per part (`TONA_METAL_PROFILE=1`, difference of 8 and 1 decoded tokens); quiet check warning (11 % other CPU use), no A/B
result: **decode 21.6 / 13.8 / 12.8 tok/s**; per pass the attention grows from 3.2 to 26.0 ms (256 → 2048), the indexer stays at 2.3 ms
file: research/measurements/2026-11-11-mac-decode-position.md
