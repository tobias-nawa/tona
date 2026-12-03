date: 2026-12-01
question: Own tensor-core GEMMs (dense matrices and grouped experts) against cuBLASLt in the CUDA prefill, RTX 4090 VM (#208)
setup: `tona-cuda-bench` 4,096 and 16,384 token code prompt, `--prefill-rounds 2`, round 2, 3 runs; paired NLL 8,000 steps; Bolt 4,095 tokens
result: **Prefill** Coder 4K 1,444 to 1,453 -> 2,094 to 2,113 tok/s (+45 %), 16K 1,295 to 1,298 -> 1,793 to 1,798 (+38 %), Bolt 3,930 -> 5,149; rule 3 upper bounds -0.0004 to +0.0047 nat; DET hash equal over 3 repeats
file: research/measurements/2026-12-01-cuda-own-gemm-branch.md
