date: 2026-11-11
question: Mac (M1 Max, #108): what do the decode attention split over the cells (D1) and the radix top-k of the indexer (D2) bring?
setup: `bench/mac/prefill_ab.py` on the real Coder (variant D, 164 experts), decode 64 tokens after 2K / 8K / 32K: 3ff1ffb, D1, D1 + D2, alternating, 2 / 2 / 1 processes per arm; quiet check ok
result: **decode 20.4 / 20.5 / 20.0 tok/s** with D1 + D2 against 13.8 / 12.9 / 7.3 before; D2 alone −3 % at 2K, +8 % at 8K, ×2.25 at 32K; prefill unchanged
file: research/measurements/2026-11-11-mac-decode-attn.md
