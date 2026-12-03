date: 2026-11-11
question: Mac (M1 Max, #108): what do GEMM tiles of 64 tokens and larger prefill chunks bring (step 1b)?
setup: `bench/mac/prefill_ab.py` on the synthetic model of variant A with 256 experts, prefill 2048 tokens: step 3 (chunk 512), step 1b (chunk 512), step 1b (chunk 2048), alternating, 2 processes × 1 round per arm; quiet check ok
result: **prefill 190.4 tok/s with chunks of 2048** (190.26, 190.56) and 135.4 with 512, against 115.2 for step 3: **×1.65**; decode unchanged; +0.88 GB peak memory for chunks of 2048; default chunk now 2048
file: research/measurements/2026-11-11-mac-prefill-gemm64.md
