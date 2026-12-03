date: 2026-12-02
question: Pipelined layer-major sweep (attention half of a chunk overlaps the experts of the one before) in the CUDA Coder prefill, RTX 4090 VM (#256)
setup: `tona-cuda-bench` 4,096 and 16,384 token code prompt, `--prefill-rounds 2`, round 2, 3 runs per arm; 16K NLL 1,000 steps, `TONA_DETERMINISTIC=1`
result: **Prefill** Coder 4K 2,443 to 2,576 tok/s (+5 %), 16K 2,069 to 2,162 (+4 %); NLL files byte-identical (sequential, pipelined, 16 GB cap), ids hash equal; nsys: host stalls 148 to 35 ms, 237 ms of compute still wait for late copies
file: research/measurements/2026-12-02-cuda-prefill-pipeline.md
