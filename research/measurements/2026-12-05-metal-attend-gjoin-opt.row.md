date: 2026-12-05
question: How much do parallel attend_gjoin weight reduction and ATTN_GPARTS=64 lift long-context Metal decode?
setup: Apple M1 Max (32 GB, Metal), ministral-3-14b-instruct-2512 + ornith-1.5-35b-a3b (Q4_K_M), --ctx 10240, 3 rounds
result: Ministral 3 +17.3% @ 4096p (12.54 -> 14.71 tok/s) & +24.2% @ 8192p (11.32 -> 14.06 tok/s); Ornith 1.5 +8.8% @ 4096p (38.25 -> 41.62 tok/s) & +10.5% @ 8192p (36.63 -> 40.48 tok/s)
file: 2026-12-05-metal-attend-gjoin-opt.md
