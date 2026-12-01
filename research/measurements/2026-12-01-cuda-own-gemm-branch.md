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

Test conditions (RTX 4090 VM, Coder IQ1_M, 2026-12-01): i7-14700KF 26 threads, RTX 4090 24 GiB, 49.1 GiB RAM, Ubuntu 22.04,
kernel 6.8, CUDA 13.0, driver 580.95.05, no `TONA_*` variable set outside the arms, no cgroup limits. Quiet check before the
first run: warning, load average 6.61 (the build of the arms had just ended; it lags a minute); after the runs: ok.

### Speed (prefill tok/s, code prompt, `--prefill-rounds 2`, round 2, 3 runs per cell)

| Prompt | main (cuBLASLt) | branch | branch, `OWN_MOE=0 OWN_GEMM=0` |
|---|---|---|---|
| 4,096 | 1,453 / 1,444 / 1,444 | 2,098 / 2,113 / 2,094 (+45 %) | 1,550 / 1,557 / 1,554 |
| 16,384 | 1,297 / 1,295 / 1,298 | 1,798 / 1,794 / 1,793 (+38 %) | 1,379 / 1,383 / 1,377 |

Within-cell spread under 1 %. A first run with one warm round (`--prefill-rounds 1`) gave the 4K cells above within 1 % but
a 16K spread of 1,199 to 1,789 for the branch: the first warm round after the cold round reads experts from disk
(page cache, 55 GB model on 49 GB RAM), so the last of two rounds is the measured one
(2026-12-01-cuda-moe-grouped.md, "16K spread").

The branch with both switches off is 7 % above main at 4K and 6 % at 16K: the staged expert batch is 16 instead of 8.

### Rule 3 (paired teacher-forced NLL, branch against main, 8,000 steps per cell)

| Prompt | Text | mean dNLL (branch - main) | upper 95 % |
|---|---|---|---|
| 4,096 | prose | +0.00073 | +0.00466 |
| 4,096 | code | -0.00278 | +0.00130 |
| 16,384 | prose | +0.00002 | +0.00474 |
| 16,384 | code | -0.00452 | -0.00036 |

All upper bounds are below 0.01 nat.

### Determinism

`TONA_DETERMINISTIC=1`, Coder, 4,096-token prompt, 64 generated tokens, three repeats with a changing expert cache state
(hits 27,949 then 30,119 then 30,202): the generated-ids hash is a432b7e1e2ec7d08 in all three.

### Nemotron-H (Bolt 74B), prefill with F32 accumulation, 4,095-token prompt, 1,000 teacher-forced steps

| | main | branch |
|---|---|---|
| prefill (round 1, tok/s) | 3,930 | 5,149 (+31 %) |
| mean NLL | 1.916774 | 1.916129 |
| NaN in the NLL file | 0 | 0 |

Paired difference (branch - main): mean -0.00065, upper 95 % bound +0.00355 (n = 1,000). One run per arm. The quiet check was
ok before and after.

### Not run here

Ornith (qwen35moe, grouped experts hook on by default): the 21.7 GB model does not fit next to the others on this VM (9 GB
free). Its paired rule 3 ran on the RTX 5060 Ti with the same kernels and is cited in the pull request text.
