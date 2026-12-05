date: 2026-12-04
question: How much do coalesced dot8_nvfp4, 8-lane rows_dot_iq2xxs, route_sig 256t, moe_wsum_v4, and dflash fast::exp2 lift Bolt 74B Metal decode?
setup: Apple M1 Max (32 GB, Metal), nemotron-bolt-74b-a9b-24gb (21 GB, NVFP4 + IQ2_XXS), --ctx 8192, 3 rounds
result: decode 23.17 -> 25.86 tok/s (+11.6%) @ 512p, 22.12 -> 24.54 tok/s (+10.9%) @ 4096p
file: 2026-12-04-metal-bolt-nvfp4-iq2xxs.md
