date: 2026-12-02
question: Prefetch ring, mapped small lists and layer-major sweeps in the CUDA Coder prefill, RTX 4090 VM (#208)
setup: `tona-cuda-bench` 4,096 and 16,384 token code prompt, `--prefill-rounds 2`, round 2, 3 runs per arm; 16K NLL 1,000 steps, `TONA_DETERMINISTIC=1`
result: **Prefill** Coder 4K 2,092 to 2,442 tok/s (+17 %), 16K 1,795 to 2,070 (+15 %); NLL files byte-identical (old, new, 16 GB cap), ids hash equal
file: research/measurements/2026-12-01-cuda-prefill-copies.md
