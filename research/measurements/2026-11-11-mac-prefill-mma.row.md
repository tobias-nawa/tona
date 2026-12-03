date: 2026-11-11
question: Mac (M1 Max, #108): what do the GEMM tile layout, the DeltaNet scan over 8 rows together and a kernel for narrow matrices bring?
setup: `bench/mac/prefill_ab.py` on the synthetic model of variant A with 256 experts, prefill 2048 tokens, chunk 2048: 19f57ce against a711625, alternating, 3 processes × 1 round per arm; quiet check ok
result: **prefill 219.5 tok/s** (219.29 to 219.59) against 190.5: **+15.2 %**; decode unchanged (13.8)
file: research/measurements/2026-11-11-mac-prefill-mma.md
