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
- Side finding, withdrawn: every one of these `tona-check` runs exits 1 because the cut-invariance round of the same
  call reported "state DIFFERS" (12 of 12 rounds). That was a setup error (no `TONA_CUDA_PREFILL_MIN=1`), see section 3.
  The scored -log p above come from the first prefill of the call and are not affected.

## 2. The dflash gain at level 1 and level 2 (`fb0b597f`, 6 runs per cell, 3 requests x 2 starts, opposite order)

Decode tok/s, B=1, 256 tokens, mean (min-max); tokens per pass of dflash in brackets. dflash has the gate off (default of
the resident Bolt). `quiet_check` before and after: ok. SM clock mean 1696 MHz over 453 samples, software power cap in
397 of them.

| Workload | plain L1 | dflash L1 | gain L1 | plain L2 | dflash L2 | gain L2 |
|---|---|---|---|---|---|---|
| code (47) | 102.6 (102.1-103.5) | 229.3 (225.5-234.4) [5.73] | +124 % | 102.4 (102.2-102.7) | 228.8 (224.9-234.7) [5.73] | +123 % |
| prose (48) | 102.1 (101.9-102.4) | 162.3 (156.7-168.1) [3.57] | +59 % | 102.0 (101.7-102.4) | 162.1 (156.4-167.7) [3.57] | +59 % |
| code 2K | 100.1 (99.8-100.5) | 128.4 (120.5-137.3) [2.77] | **+28 %** | 100.4 (100.2-100.6) | 130.0 (129.4-130.8) [2.83] | **+29 %** |
| prose 2K | 99.9 (99.5-100.1) | 140.0 (135.1-143.4) [3.27] | +40 % | 99.7 (99.2-100.1) | 145.6 (140.5-148.5) [3.38] | +46 % |
| code 16K | 93.5 (93.3-93.7) | 117.0 (115.7-118.6) [3.01] | +25 % | 93.4 (93.2-93.5) | 114.4 (110.8-120.3) [2.90] | +22 % |
| prose 16K | 93.4 (93.2-93.5) | 117.5 (103.1-128.9) [3.02] | +26 % | 93.3 (93.1-93.5) | 120.4 (116.5-123.1) [3.19] | +29 % |

- Plain is equal between the levels (+-0.3 %). plain = dflash SHA in every cell and run, at both levels. Level 1 and
  level 2 give equal SHAs on the two short prompts and different ones on the four longer prompts (the prefill state
  differs; section 1 has the quality bound).
- The earlier statement "of the +30 % at code 2K only +19 % come from the kernels, the rest from the token stream" is
  **not supported**: in the same token stream (level 1) dflash at code 2K is **+28 %** over plain, level 2 +29 %. The
  +19 % came from a different build and day (`2391bcaa`, 118.9 tok/s with spread 105.7 to 129.5), a spread this wide
  covers a difference of that size. Dflash at code 2K is 120 to 137 tok/s at level 1 in this run alone.
- The tokens per pass differ by 2 % at code 2K (2.77 against 2.83): the level changes the token stream, but not enough
  to explain the gain. The differences between levels in the other dflash cells (-2.2 % to +4 %, prose 2K +4.0 %,
  code 16K -2.2 %) are inside the 10 to 15 % spread of those cells, except prose 2K where 140.0 (135.1-143.4) and 145.6
  (140.5-148.5) barely overlap.

## 3. Cut invariance on `sm_86`: the "state DIFFERS" of section 1 was a test-setup error (`39ee3aca`)

Section 1 reported "state DIFFERS" in 12 of 12 rounds at level 1 and 2. The cause is in the call, not in the engine:
`tona-check --prefill` needs `TONA_CUDA_PREFILL_MIN=1` (the unified note says so), and section 1 ran without it. The
first piece of a cut run is 1 to 40 tokens; below 64 tokens (`TONA_CUDA_PREFILL_MIN`) it takes the decode path, whose
numbers differ from the prefill's. The diff of that run shows it: `kv` differs "first at 0", i.e. from the first
position. The scored -log p of section 1 (first prefill of the call, one piece) are not affected.

Runs with `TONA_CUDA_PREFILL_MIN=1`, `TONA_DETERMINISTIC=1`, `--prefill 7 --ref 0`, 3 rounds, code prompt of 2,816
(Bolt) and 2,847 (Ornith) tokens, 2 or 3 random cuts per round:

| Model | `TONA_CUDA_LT_CANON` | Result |
|---|---|---|
| Bolt | default (2) | **byte-equal** (3 of 3 rounds) |
| Bolt | 1 | DIFFERS (3 of 3): state differs from byte 4,317,184, kv from byte 4 |
| Bolt | 2 | **byte-equal** |
| Bolt | 0 | DIFFERS (3 of 3), state from byte 224 |
| Ornith | default, 1, 2 | **byte-equal** (3 of 3 each) |

The long prompt of the benchmarks (13,160 tokens for Bolt, 9 to 10 cuts per round, via `scripts/cut-invariance.sh`):
Bolt with the default and Ornith (13,328 tokens, same cuts) **byte-equal in 3 of 3 rounds each**. So the prompt cache is exact on `sm_86` for Bolt (level 2) and
Ornith; level 2 does what the unified note found on `sm_121`, and level 1 and 0 differ for Bolt as expected there. Nothing
to fix. The Coder model is not on this VM (it needs more than 24 GB), so it is not checked here.

The case is now a script, `scripts/cut-invariance.sh` (sets `TONA_CUDA_PREFILL_MIN=1` itself, exits 1 on any DIFFERS,
described in `docs/contribute/testing.md`); the GPU test of this repository for it is that script.

## Test conditions

Shared cloud VM, RTX 3090 Ti 24 GB (`sm_86`), 280 W power limit (default 450 W), CUDA 13.2, driver 595.112.07, Ubuntu
24.04, 12 cores / 24 threads Threadripper 1920X, 125.7 GiB RAM. Build: cmake Release, `-DTONA_CUDA_ARCHS=86`,
`-DTONA_PORTABLE_X86=ON`, g++-14, clean checkout of `fb0b597f`.
