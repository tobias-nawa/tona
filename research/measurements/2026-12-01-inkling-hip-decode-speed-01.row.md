date: 2026-12-01
question: How much faster are decode and prefill of the Inkling-2-Mini forward pass after the speed work (graph decode, fused small ops, int8 inputs, tiled attention; #49)? (A `c483dd03`, B `781cf183`, IQ3_S file, no drafter, `--ctx 8192`, 2 rounds)
setup: `scripts/ab.py` workload `server`, targets 512:200 and 4096:200
result: decode 26.7 to 48.2 tok/s at 512 prompt tokens (+80 %) and 21.9 to 40.1 at 4096 (+83 %); prefill 288 to 381 tok/s at 512 (+32 %, below the plan) and 161 to 479 at 4096 (+198 %); Delta(-log p) of every step inside the pass bound
file: research/measurements/2026-12-01-inkling-hip-decode-speed.md
