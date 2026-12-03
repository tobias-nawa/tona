date: 2026-12-01
question: Mac (M1 Max 32 GB, #7, PR D): do zero-blit rollback (`TONA_METAL_FAST_ROLLBACK`) and parallel expert grouping (`TONA_METAL_MOE_GROUP_FAST`) speed up speculative decode on Ornith and Bolt, bit-exact?
setup: `TONA_DETERMINISTIC=1` widths, prefill, MTP dump and 4-agent server against PR B and C; server with both switches off against on, Ornith 16K x1, 4K x4 (MTP, b1), Bolt 4K x1 (LiLiCorr), 4 rounds of 128 tokens
result: all checks bit-identical; decode +2.3 %, +2.9 % and +3.2 %, text and tokens per pass equal, prefill within 1 %
file: research/measurements/2026-12-01-mac-zeroblit-group-port.md
