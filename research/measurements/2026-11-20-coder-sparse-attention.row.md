date: 2026-11-20
question: Faster QSA prefill attention of the Coder, byte-equal (fma dequantization, V in pairs, S^T in registers, DPP softmax; ahead gather in VRAM, V late in RAM) (#175, #78)
setup: `scripts/ab.py` AB/BA, same build `b6b807a` in both arms (A = `TONA_ATTN_WMMA_OLD=1`), Coder `server` 16K and 64K at ctx 70000 (4 rounds, KV in VRAM), 128K at ctx 140000 (3 rounds, KV in pinned RAM); queue exclusive
result: **prefill** +1.75 % at 16K (1960 to 1994 tok/s), +1.89 % at 64K (1929 to 1966), +1.83 % at 128K (1897 to 1931), rounds agree to 0.2 %; **decode** -0.09 / -0.12 / +0.47 % (inside noise); output SHAs equal; kernel microbench VRAM -28 %, RAM -5 %
file: research/measurements/2026-11-20-coder-sparse-attention.md
