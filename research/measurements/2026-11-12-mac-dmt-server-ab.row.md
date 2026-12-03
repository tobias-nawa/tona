date: 2026-11-12
question: Mac (M1 Max, #108): does DM-T (Q6_K matrices in the tile layout TONA_Q6_K_T, bit-identical) speed up the server with its own pass costs?
setup: `scripts/ab.py --workload set`, same build `4d38665`, A DM / B DM-T, defaults (half MMA on), MTP-164 drafter, 6 rounds AB BA; quiet before, run's own GPU tail after, ok 20 s later
result: decode code **33.9 -> 35.1 tok/s (+4.3 % [+1.5, +7.0])**, text 25.5 -> 26.2 (+2.0 % [−2.9, +6.8], open); tokens per pass 2.79 / 2.82 (unchanged); BA rounds lower than AB in both metrics
file: [2026-11-12-mac-dmt-server-ab.md](2026-11-12-mac-dmt-server-ab.md), [pass costs](2026-11-12-mac-dmt-pass-costs.md)
