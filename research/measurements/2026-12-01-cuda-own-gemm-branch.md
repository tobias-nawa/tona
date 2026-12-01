# Own GEMMs on the clean branch against main (RTX 4090, Coder)

## Plan

Question: does `perf/cuda-own-gemm` (one commit on main) hold the speed and the quality that the research branch showed,
with F32 accumulation in the dense GEMM (F16 accumulate is off: its chunk sums overflow on Nemotron-H)?

Scope, all on the RTX 4090 VM, Coder IQ1_M, `tona-cuda-bench`:

1. Speed: prompts of 4,096 and 16,384 tokens, `--prefill-rounds 2`, the last (warm) round, 3 repeats per arm.
   Arms: main (binary built from `origin/main`), branch (defaults), branch with `TONA_CUDA_OWN_MOE=0 TONA_CUDA_OWN_GEMM=0`.
2. Quality (rule 3): paired teacher-forced NLL, branch against main, 4,096 and 16,384 prompt, code and prose, 8,000
   steps each. Pass: upper 95 % bound of the mean difference below 0.01 nat.
3. Correctness of the engines whose hooks are on by default: Ornith (qwen35moe) and Bolt (Nemotron-H), main against
   branch, 1,000 steps (small rule 3), plus a check that no logit is NaN.
4. `TONA_DETERMINISTIC=1`: two runs of the branch give the same generated-ids hash.

Expectation: 4K 2,050 to 2,100 tok/s prefill (main 1,450), 16K about 1,780 (main about 1,300), from
2026-12-01-cuda-moe-grouped.md; with F32 accumulate in the dense GEMM the tall dense matrices are at most a few percent
slower than with F16 accumulate. NLL difference within +-0.005, upper bound below 0.01.

Tooling active: none beyond the defaults (no profiler, no `TONA_DIAG`). Size: 8,000 steps gave upper bounds of +0.0022
to +0.0066 for the same kernels, so the smallest size that decides is the same; about 10 min per cell.

## Results

(filled in below)
