date: 2026-11-12
question: How many tokens use each expert in verify passes (`TONA_TOKHIST`), and does a hybrid (experts with at least k tokens on the int8 WMMA path, the rest on row_q8) shorten the pass (#128 part 3)?
setup: production server, `bench-set.py` (counter); batch bench W = 1..8 with hash against the base of the same session
result: mean 1.28 (W2) to 1.97 (W8) tokens per expert, 56 to 62 % one token; hybrid k = 3 bit-exact but verify pass **+0.5..+2.3 ms** (the machinery alone, k = 9, +0.9..+2.7 ms); the matrix path itself recovers 0 to 0.5 ms; not kept
file: research/measurements/2026-11-12-expert-kernels.md
