date: 2026-12-02
question: Tiled FP32 scoring of the QSA indexer (was double precision) in the CUDA Coder prefill, RTX 4090 VM (#208)
setup: `tona-cuda-bench` 4,096 and 16,384 token code prompt, `--prefill-rounds 2`, round 2, 3 runs per arm; NLL 16K prompt, 8,000 steps prose and code, `TONA_DETERMINISTIC=1`
result: **Prefill** Coder 4K 2,945 to 3,063 tok/s (+4.0 %), 16K 2,412 to 2,838 (+17.7 %); numbers change in the last bits: block sets differ for 0.012 to 0.015 % of tokens, NLL delta -0.00007 (prose) and +0.00012 (code)
file: research/measurements/2026-12-02-cuda-prefill-qsa-score.md
