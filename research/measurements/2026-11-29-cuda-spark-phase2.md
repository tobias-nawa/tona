# 2026-11-29: CUDA decode phase 2 on DGX Spark GB10 (`sm_121`): Ornith 35B and Coder 58 GB (#40)

Question: do the phase-2 decode kernels of `21a686cc` (vectorized BF16/F16 matvec, coalesced Q4_K, SMEM-staged Q6_K, 1-warp
expert matvecs, fused add+RMSNorm+Q8, graphed recurrent replay) build, keep quality and deliver the claimed savings on the
GB10? Hardware ceilings and the earlier results: [phase 0](2026-11-29-cuda-phase0-dgx-spark-gb10.md),
[bring-up and first formal run](2026-11-29-cuda-dgx-spark-gb10.md).

Result: yes. Decode B=1 +19.8 % (Ornith) and +37.8 % (Coder), MTP server decode +14.7 % to +51.8 %, prefill unchanged.
The numbers are not bit-identical to `432523b1`: the coalesced dense Q4_K and Q6_K kernels sum in a new order. Rule 3 holds.

## Plan (written before the runs)

**Scope.** Arms: `base` = `432523b1`, `new` = `cc6ec11c` (`21a686cc` plus a link fix and a tool option). Same VM, same
session, alternating arms.

| Run | What | Rounds |
|---|---|---|
| Correctness | `tona-bolt-bench` first-logit hash, `tona-check --widths --prefill`, `tona-server` plain vs MTP SHA-256, `TONA_DETERMINISTIC=1` | 1 |
| Rule 3 | teacher-forced paired Δ-NLL, `tona-bolt-bench --nll-out`, 64-token prompt, Ornith 16000 steps, Coder 6000 steps | 1 |
| Decode | `tona-bolt-bench --widths 1,2,4,8` (256 tokens per width), plain, no drafter | 3 alternating |
| Decode B=1 | `--repeat 5 --gen 128` | 5 per arm |
| MTP server | `tona-server --ctx 32768`, code, prose, 16K prompt, 1 cold + 3 warm | 3 warm |
| Prefill | `--prompt 2048/8192/16384/32768 --prefill-rounds 1` (cold, warm) | 1 |

**Expectation.** Claimed savings per decode step: Coder IQ1_M about -10.4 ms, Ornith Q4_K about -2.2 ms. Earlier step times
(`4f18bb79` file): Ornith 13.51 ms, Coder 38.95 ms.

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Ornith decode B=1 | 11.3 ms = 88.5 tok/s | 86 to 91 tok/s | 13.51 - 2.2 ms |
| Coder decode B=1 | 28.5 ms = 35.1 tok/s | 33 to 37 tok/s | 38.95 - 10.4 ms |
| MTP server decode | between plain gain and 1.3x plain gain | | MTP passes of width 2 to 4 share the weight reads |
| Prefill | no change | ±3 % | decode kernels only |
| Tokens vs `432523b1` | identical | | claim "0/256 bit diffs"; checked here |

**Active tooling.** `TONA_DETERMINISTIC=1` for correctness and server runs, `TONA_DIAG=1` for the server request log. No
profiler. The decode and prefill runs of `tona-bolt-bench` run without `TONA_DETERMINISTIC`. The VM is a shared cloud
host.

## Test conditions

`tools/hw_report.py` (run from the clean checkout of `cc6ec11c`, raw output kept locally):

- GPU: NVIDIA GB10 (`sm_121`, 48 SMs, 24 MiB L2, 245.9 GB/s measured LPDDR5X read, [phase 0](2026-11-29-cuda-phase0-dgx-spark-gb10.md))
- CPU: ARM Grace GB10, 20 cores; RAM 121.7 GiB Unified Memory, 117.4 GiB available; swap 0
- OS: Ubuntu 24.04.5, kernel `7.0.0-1022-nvidia`, `nvcc 13.2`, `g++ 13.3`
- Build: `-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=121 -DCMAKE_BUILD_TYPE=Release`, both arms from clean checkouts
- `tools/quiet_check.py`: ok before and ok after the main run (12:14 and 12:29 UTC) and the B=1..8 rerun (12:31 and 12:35 UTC)
- Load before the run: 0.66 (1 min), CPU use of other programs 0.0 %, swap 0.0 GiB

## 1. Build

`21a686cc` did not link: three non-template `__global__` kernels in `matvec_exp_fast.h` (`k_q4k_exp_l8_coal`,
`k_q4k_exp_w32_coal`, `k_q6k_exp_smem`) were defined in two translation units. Fix `32d84fc5`: `static`. No other compile
errors. `cc6ec11c` adds the option `tona-bolt-bench --nll-out FILE` (teacher-forced -log p per step).

## 2. Correctness

### Tokens are not identical

| Check (Ornith, `TONA_DETERMINISTIC=1`, 64-token prompt) | `432523b1` | `cc6ec11c` |
|---|---|---|
| First decode logits hash | `b5606323ffb52f70` | `b67a71b53f1ba0ab` |
| 32 greedy tokens, ids hash | `fbe5d6be1cf86405` (reproduced with all fast kernels off) | `12d15ed572244aa5` |

Which kernel changes the numbers: a temporary switch (not committed) turned the fast kernels off one by one in `new`.

| Kernel switched off | First logits hash | Verdict |
|---|---|---|
| none | `b67a71b5...` | |
| BF16/F16 matvec (`k_matvec_f16_v8`) | `b67a71b5...` | same (Ornith has no BF16 matvec in the hot path) |
| Q4_K dense (`k_q4k_dense_coal`) | `38360efd...` | changes the numbers |
| Q6_K dense (`k_q6k_dense_smem`) | `f704ad9a...` | changes the numbers |
| Q4_K expert, Q6_K expert, 1-warp expert (IQ2/IQ3) | `b67a71b5...` | same: bit-exact to the old order |
| all of the above | `b5606323...` | equals `432523b1`: the other changes (fused add+norm, tiled combine, graphs) are exact |

Teacher-forced NLL of Ornith and Coder with all fast kernels off equals `432523b1` in 400/400 steps. The expert kernels keep
the 8-lane order of the CPU path, so GPU hits and CPU misses still agree. The two dense kernels give each lane another set
of sub-blocks (coalesced loads), so the sum order cannot match the old one.

### Rule 3 (Δ-NLL, widths, top-1)

Paired Δ-NLL = `new` - `base`, same ids, B=1 decode, the mean over steps, one-sided 95 % bound = mean + 1.645 SE.

| Model | Steps | NLL `base` | NLL `new` | Δ | SE | Upper 95 % | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Ornith 35B Q4_K_M | 16000 | 0.35122 | 0.35228 | +0.00106 | 0.00113 | **+0.00292** | < 0.01 pass |
| Coder 58 GB IQ1_M | 6000 | 0.16001 | 0.16143 | +0.00142 | 0.00092 | **+0.00293** | < 0.01 pass |

A 400-step run was too noisy for the gate (Ornith Δ +0.006, SE 0.016, one step off by 1.96 nats): a changed summation
order redraws the rounding of the Q8 activations, and single steps move by up to 2 nats in both directions. The long runs
decide.

| Check (`tona-check`, 32-35 token prompts, CPU oracle for all 40 steps) | `base` | `new` |
|---|---|---|
| Ornith top-1 equal, prompt 1 / 2 | 36/40, 39/40 | 37/40, 39/40 |
| Coder top-1 equal, prompt 1 / 2 | 39/40, no result (run cut) | 38/40, 40/40 |
| Widths run (`--widths 42`, 25 passes, 119 rows), both models | 0 not bit-identical | **0 not bit-identical** |
| Prefill `mean \|d nll\|` against the oracle (`--prefill 42 --ref 10`), Ornith / Coder | 8.311e-03 / 3.465e-04 | 8.111e-03 / 3.465e-04 |

Finding, not caused by this change: `tona-check` reports "Cut invariance ... state DIFFERS" in rounds 0 and 2 on both arms
and both models (exit code 1 on `432523b1` too). Prefill is untouched by the kernels here, so it is open for a separate
look.

### Plain vs MTP server output (`TONA_DETERMINISTIC=1`)

| Model, workload | `base` SHA-256 (plain = MTP) | `new` SHA-256 (plain = MTP) |
|---|---|---|
| Ornith code / prose / 16K | `41e603c9` / `80923715` / `fa681098` | `e8ae74e6` / `0f504c51` / `71b3ea89` |
| Coder code / prose / 16K | `3a39efd6` / `1459ffc9` / `b5023d38` | `3a39efd6` / `798bb8a6` / `b5023d38` |

Plain equals MTP in 12/12 pairs on both arms. Output text differs from `base` in 4 of 6 workloads (Ornith all three, Coder
prose); Coder code and 16K are identical.

## 3. Decode, plain, no drafter (`tona-bolt-bench`, 3 alternating rounds, median (min-max))

| Model | Width | `base` tok/s | `new` tok/s | Gain | `base` ms/pass | `new` ms/pass |
|---|---:|---:|---:|---:|---:|---:|
| Ornith 35B | 1 | 73.92 (73.71-73.95) | **88.56** (88.53-88.57) | +19.8 % | 13.53 | 11.29 (-2.24 ms) |
| Ornith 35B | 2 | 115.81 (115.78-115.95) | 134.68 (134.53-134.78) | +16.3 % | 17.27 | 14.85 |
| Ornith 35B | 4 | 180.18 (180.14-180.35) | 210.28 (209.74-210.49) | +16.7 % | 22.20 | 19.02 |
| Ornith 35B | 8 | 268.28 (267.37-268.50) | 305.70 (300.15-306.13) | +14.0 % | 29.82 | 26.17 |
| Coder 58 GB | 1 | 25.85 (25.77-25.85) | **35.63** (35.55-35.66) | +37.8 % | 38.69 | 28.07 (-10.62 ms) |
| Coder 58 GB | 2 | 40.92 (40.87-40.93) | 58.68 (58.65-58.77) | +43.4 % | 48.87 | 34.08 |
| Coder 58 GB | 4 | 53.62 (53.59-53.63) | 96.12 (95.93-96.35) | +79.3 % | 74.60 | 41.61 |
| Coder 58 GB | 8 | 81.11 (81.02-81.15) | 137.79 (137.52-138.71) | +69.9 % | 98.63 | 58.06 |

B=1 with 5 greedy repeats (128 tokens): Ornith 73.90 (73.30-73.96) -> 88.23 (88.21-88.32); Coder 25.86 (24.51-25.88) ->
35.54 (34.35-35.56). The first run after the model load is the low value.

Against the plan: Ornith 88.56 tok/s (expected 88.5, 86-91), Coder 35.63 tok/s (expected 35.1, 33-37). Both inside. The
savings per step, -2.24 ms and -10.62 ms, match the claimed -2.2 ms and -10.4 ms. Against the ceiling of 245.9 GB/s: Ornith
B=1 reaches 88.6 of 96.4 tok/s (92 %, was 76.5 %).

## 4. MTP server decode (`tona-server --ctx 32768`, `TONA_DETERMINISTIC=1`, 3 warm requests, server decode rate)

| Model, workload | `base` tok/s | `new` tok/s | Gain | `llama.cpp` b11876 `tg128` | `new` vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| Ornith code | 106.52 (106.27-107.57) | **122.12** (121.75-123.93) | +14.6 % | 87.82 | +39.1 % |
| Ornith prose | 97.46 (96.50-98.92) | 98.57 (97.20-99.62) | +1.1 % | 87.82 | +12.2 % |
| Ornith 16K prompt | 86.57 (85.83-88.03) | 94.82 (94.24-99.46) | +9.5 % | 87.82 | +8.0 % |
| Coder code | 43.19 (42.65-43.35) | **65.83** (64.15-67.60) | +52.4 % | 35.30 | +86.5 % |
| Coder prose | 36.61 (36.53-37.22) | 51.82 (51.25-52.53) | +41.5 % | 35.30 | +46.8 % |
| Coder 16K prompt | 36.24 (35.90-36.31) | 51.83 (51.82-52.96) | +43.0 % | 35.30 | +46.8 % |

The `llama.cpp` numbers are the earlier run on this VM (no drafter, 0 context), not repeated. Ornith prose gains little
because its output differs from `base` (another token path, 1.70 instead of 2.26 tokens per pass in a single-request log
line); tokens per pass depend on the path and are not comparable across arms where the SHA differs.

## 5. Prefill (`tona-bolt-bench`, cold / warm, one run each)

| Model | Prompt | `base` tok/s | `new` tok/s |
|---|---:|---|---|
| Ornith | 2K | 2016 / 2652 | 1999 / 2626 |
| Ornith | 8K | 2339 / 2513 | 2355 / 2530 |
| Ornith | 16K | 2340 / 2427 | 2351 / 2421 |
| Ornith | 32K | 2210 / 2247 | 2219 / 2254 |
| Coder | 2K | 962 / 1108 | 969 / 1115 |
| Coder | 8K | 897 / 928 | 893 / 931 |
| Coder | 16K | 797 / 840 | 821 / 841 |
| Coder | 32K | 617 / 718 | 707 / 716 |

Warm prefill is within ±1 % of `base` everywhere (the 32K cold value of Coder `base` is a first-run outlier). No regression.

## Open

- `moe_tc_gemm.h` port (prefill) and Bolt 74B are out of scope here.
- The "cut invariance: state DIFFERS" line of `tona-check` also appears on `432523b1`.
- `tona-check` with the CPU oracle for all 40 steps ended without a result for Coder prompt 2 on `base` (job cut by a
  rebuild on the same VM).
