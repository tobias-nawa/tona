date: 2026-11-11
question: Mac (M1 Max, #108): how much faster is the prefill with the dense matrices as GEMMs (step 1 of 5)?
setup: `bench/mac/prefill_ab.py` on the synthetic model of variant A with 256 experts: prefill 1024 tokens, arms `TONA_PREFILL_CHUNK=0` (decode passes of 8) and `512` (GEMM chunks) alternating, 3 processes × 2 rounds per arm; background load ~10 % CPU, GPU 6 % (quiet check: warning)
result: **prefill 47.2 tok/s** (47.20 to 47.29) against 32.7 (32.62 to 32.92): **×1.44**; decode after the prompt unchanged (16.8 to 17.1 in both arms); routed experts still 59 % of the prefill GPU time
file: research/measurements/2026-11-11-mac-prefill-gemm.md
