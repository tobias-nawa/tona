date: 2026-11-14
question: Does tiling the Q6_K layer matrices into TONA_Q6_K_T while uploading them (`TONA_Q6_K_TILE`, from the plain GGUF) give the tile file's pass gain, and what does it cost at load (#130)?
setup: load time cold and warm, 3 runs per arm; batch bench W = 1..8 with hash, 3 runs x 2 rounds per arm, plus the tile file; `scripts/ab.py` set, 6 rounds, `--load-log on`; goldens with the switch on
result: pass W6-8 **-0.43 to -0.50 ms** (as the tile file), W1-5 within +-0.10 ms; logits hashes identical for off, on and the tile file; production **decode** code +0.38 % [-0.11, +0.88] (91.6 -> 91.9 tok/s, open), text equal; load **+1.8 s** cold (8.8 -> 10.6 s, above the expected +0.5 s); goldens identical; default on
file: research/measurements/2026-11-13-pc-q6k-tile-upload.md
