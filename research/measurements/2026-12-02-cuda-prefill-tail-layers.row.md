date: 2026-12-02
question: Expert staging of the borrowed tail layers once per sweep (batch-major over the chunks) in the CUDA Coder prefill, RTX 4090 VM (#208)
setup: `tona-cuda-bench` 4,096 and 16,384 token code prompt, `--prefill-rounds 2`, round 2, 3 runs per arm; 16K NLL 1,000 steps, `TONA_DETERMINISTIC=1`
result: **Prefill** Coder 4K 2,591 to 2,944 tok/s (+13.6 %), 16K 2,158 to 2,411 (+11.7 %); NLL files byte-identical (also 16 GB cap), ids hash equal; the three tail layers took 299 of 786 ms of the MoE phase
file: research/measurements/2026-12-02-cuda-prefill-tail-layers.md
