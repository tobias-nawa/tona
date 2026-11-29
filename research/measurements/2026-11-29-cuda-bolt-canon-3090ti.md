# Bolt prefill default `TONA_CUDA_LT_CANON=2` on the RTX 3090 Ti: quality (Rule 3) and the split of the dflash gain (2026-11-29)

Plan first, results below. Shared cloud VM (RTX 3090 Ti, `sm_86`), build `fb0b597f` (`feat/cuda`), model Bolt 74B-A9B.

## Plan

**Question 1 (Rule 3).** The merge of the unified branch made `TONA_CUDA_LT_CANON=2` the prefill default for Bolt (level
1 for the other models; see [2026-11-29-cuda-spark-unified](2026-11-29-cuda-spark-unified.md)). On Bolt prompts of 2K
tokens and more it changes the output tokens against level 1 (found in
[2026-11-29-cuda-w20c-3090ti](2026-11-29-cuda-w20c-3090ti.md), section 8). Does level 2 cost quality on `sm_86`?

- Method as in the unified note: teacher-forced paired -log p of every prompt token, `tona-check --prefill --nll-out`,
  level 1 (A) against level 2 (B), `TONA_DETERMINISTIC=1`. One-sided 95 % upper bound = mean + 1.645 SE of the paired
  difference, gate 0.01 nats.
- Inputs: code (the 36,000-character C++ file of the benchmarks plus its first 4000 characters) and prose (the
  repository docs, first 64,000 characters). `--prefill` scores the first two thirds of the trace, so each prompt gives
  about 9,000 scored tokens; the pooled bound uses both, at least 8,000 tokens each.
- Control: level 1 twice (A/A). The run is deterministic, so the difference must be exactly 0; if not, the paired
  method is not usable and nothing is concluded.
- About 15 min (one prefill of ~13k tokens per cell, 6 cells).

**Decision.** Upper bound (pooled, and each prompt alone) below 0.01: level 2 stays the Bolt default. Bound at or above
0.01 on either prompt: stop, report to the coordinator before any other step.

**Expectation.** Delta within +-0.003 per prompt, bound below 0.005. Source: the same level change on Ornith and Coder
decode steps gave +0.00023 (bound +0.002) and 0; level 2 only changes which cuBLASLt algorithm the experts' GEMMs use,
so the sums differ in rounding order, not in value.

**Active tooling.** `TONA_DETERMINISTIC=1`, `TONA_CUDA_LT_CANON` (1 or 2), `TONA_BACKEND=cuda`,
`CUDA_VISIBLE_DEVICES=0`; no profiler.

**Question 2 (added after step 1, plan below).** How much of the +30 % dflash gain over plain at code 2K is kernels and
gate, and how much comes from the changed token stream of level 2?

- Same `fb0b597f`, `TONA_CUDA_LT_CANON=1` against the default (2), arms plain and dflash, the six workloads of the
  earlier rounds, 3 requests per cell and server start, 2 starts per arm in opposite order: 6 runs per cell, 256 decode
  tokens, B=1, `--ctx 20000`. About 50 min.
- Expectation: plain equal between the levels (+-1 %). Dflash gain over plain at level 1 at code 2K about +19 %
  (`2391bcaa`, same token stream as the base), at level 2 +30 %; tokens per pass 2.4 against 2.8. Short prompts (47, 48
  tokens) equal in both levels.
- Decision: none to take; the numbers replace the +30 % claim of the previous note by two numbers.

## 1. Rule 3: `TONA_CUDA_LT_CANON` 1 against 2 (`fb0b597f`, Bolt, `tona-check --prefill 7 --ref 0 --nll-out`)

Paired difference B - A of -log p per scored prompt token (A = level 1, B = level 2), one-sided 95 % upper bound = mean +
1.645 SE, gate 0.01 nats. The first prose prompt of the run (3,711 scored tokens, too short for the plan) is not
used; the prose prompt below is the repository docs, first 52,000 characters.

| Comparison | Scored tokens | -log p A | -log p B | Delta (B - A) | SE | Upper 95 % |
|---|---:|---:|---:|---:|---:|---:|
| code, level 1 against level 1 (control) | 9649 | 0.91000 | 0.91000 | 0 (9649 of 9649 equal) | 0 | 0 |
| prose, level 1 against level 1 (control) | 10919 | 2.23163 | 2.23163 | 0 (10919 of 10919 equal) | 0 | 0 |
| code, level 1 against level 2 | 9649 | 0.91000 | 0.90995 | -0.00005 | 0.00041 | **+0.00063** |
| prose, level 1 against level 2 | 10919 | 2.23163 | 2.23215 | +0.00052 | 0.00061 | **+0.00152** |
| both pooled | 20568 | 1.61162 | 1.61187 | +0.00025 | 0.00038 | **+0.00087** |

- The controls are exactly equal, so the paired method works and the runs are deterministic.
- Level 2 changes every token's -log p slightly (0 of 9649 and 0 of 10919 identical), but the mean change is below its
  noise. All bounds are 6 to 16 times below the gate: **Rule 3 passes**, within the expectation (|delta| < 0.003, bound
  < 0.005). Level 2 stays the Bolt default.
- Side finding, outside the Rule 3 question: every one of these `tona-check` runs exits 1 because the cut-invariance
  round of `--prefill` (same call, 3 rounds with 10 to 11 random cuts) reports "state DIFFERS" in all 3 rounds, at
  level 1 and at level 2, on both prompts (12 of 12 rounds). So on `sm_86` and this prompt length level 2 does not make
  the Bolt prefill cut-invariant; the unified note's check was done on the Spark (`sm_121`). The scored -log p above
  come from the first prefill of the call; the exit code is not used. Not investigated further here.

## Test conditions

Shared cloud VM, RTX 3090 Ti 24 GB (`sm_86`), 280 W power limit (default 450 W), CUDA 13.2, driver 595.112.07, Ubuntu
24.04, 12 cores / 24 threads Threadripper 1920X, 125.7 GiB RAM. Build: cmake Release, `-DTONA_CUDA_ARCHS=86`,
`-DTONA_PORTABLE_X86=ON`, g++-14, clean checkout of `fb0b597f`.
