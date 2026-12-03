date: 2026-11-14
question: Mac (M1 Max, #108): an expert's slots over several threadgroup rows (`TONA_METAL_MVG_SPLIT`)
setup: `TONA_METAL_PROFILE` DM-T W4/W5/W8, S = 0, 4, 2, 1; `tona-bench -b 4..8 -p 512 -d 64 -r 3`, S = 0 and 4, 0440; server `scripts/ab.py --workload set`, DM-T + MTP-164, A defaults / B S = 4, 6 rounds; quiet or warning (5 to 12 % other CPU)
result: S = 1 (llama.cpp `mul_mv_id` form) +9 to +20 ms experts per pass, S = 2 +0.3 to +1.2: not kept; S = 4 pass **W4 −0.9, W5 −1.2, W6/W7 −1.0, W8 −1.65 ms**, bit-identical; server decode code 37.9 -> 36.9 (−1.4 % [−4.8, +2.1]), text −2.5 % [−7.7, +2.7], both open; order effect ±3 % per round (second arm faster); switch off by default
file: [2026-11-14-mac-mvg-split.md](2026-11-14-mac-mvg-split.md), [server](2026-11-14-mac-mvg-split-server-ab.md)
