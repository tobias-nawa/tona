date: 2026-12-01
question: How much faster are decode and prefill of Inkling-2-Mini with the prefill levers (tiled small GEMM, split-K) on top (#49)? (A `c483dd03`, B `18fdd40e`, IQ3_S file, no drafter, `--ctx 8192`, 2 rounds)
setup: `scripts/ab.py` workload `server`, targets 512:200 and 4096:200
result: decode 26.9 to 48.4 tok/s at 512 prompt tokens (+80 %) and 22.0 to 40.2 at 4096 (+83 %); prefill 327 to 619 tok/s at 512 (+89 %) and 159 to 632 at 4096 (+299 %)
file: research/measurements/2026-12-01-inkling-hip-decode-speed.md
