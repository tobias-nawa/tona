date: 2026-11-11
question: Mac (M1 Max, #108): how much faster is the prefill with attention in tiles and the indexer select in O(n) (step 3 of 5)?
setup: `bench/mac/prefill_ab.py` on the synthetic model of variant A with 256 experts, chunks of 512: builds of step 2 and step 3 alternating, prefill 1024 tokens (3 processes × 2 rounds per arm) and 2048 tokens (2 × 1); background load ~7 to 8 % CPU (quiet check: warning)
result: **prefill 122.7 tok/s at 1024 tokens** (122.01 to 123.18) against 68.05: **×1.80**; **116.0 at 2048** against 45.5: **×2.55**; decode unchanged; from the decode passes ×3.75 over three steps
file: research/measurements/2026-11-11-mac-prefill-attn.md
