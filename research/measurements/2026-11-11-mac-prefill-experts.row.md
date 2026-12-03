date: 2026-11-11
question: Mac (M1 Max, #108): how much faster is the prefill with the routed experts grouped by expert as GEMMs (step 2 of 5)?
setup: `bench/mac/prefill_ab.py` on the synthetic model of variant A with 256 experts: prefill 1024 tokens in chunks of 512, builds of step 1 and step 2 alternating, 3 processes × 2 rounds per arm; background load ~9 to 11 % CPU (quiet check: warning before, ok after)
result: **prefill 67.8 tok/s** (67.60 to 68.09) against 47.1 (47.03 to 47.23): **×1.44** (×2.07 over the decode passes); decode unchanged; expert GEMMs 1.4 TFLOPS, dense 2.7; attention now 27 to 66 % of the prefill GPU time
file: research/measurements/2026-11-11-mac-prefill-experts.md
