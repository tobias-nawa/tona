date: 2026-11-12
question: Does an int8 WMMA path (bit-exact, decode kept) for the expert matvec shorten the verify pass, probe first (#128 part 2)?
setup: `tona-hip-wide-probe --mma` (row_q8 against WMMA, bit compare, 10 and 40 experts), engine batch bench W = 1..8 with hash and `TONA_BAR_PROF` against the base of the same session
result: probe: IQ4_NL **-23 % (3 to 4 tokens), -47 % (8)** per phase, grid types slower below 8 tokens; engine (moe.down on the matrix path): verify pass **+0.3..1.3 ms**, hashes equal; per-expert token counts are 1 to 2, so the matrix cost (constant) loses; not kept
file: research/measurements/2026-11-12-expert-kernels.md
