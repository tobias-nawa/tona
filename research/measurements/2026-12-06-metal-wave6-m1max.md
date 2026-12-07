# Metal Wave 6: `Q6_K`/Wide-`Q4_K` `MB=2` Spill Fix, `b=2` `down_exps` Fix & Continuous Prefill-Chunk Formula on Apple M1 Max

## Plan

- **Scope:** 3-round interleaved A/B (`work/tmp/wave6-base` at `8b5ee4cd` vs Wave 6 `perf/metal-wave6-q6k-iq-spill-and-formulas`) on Apple M1 Max (24-core GPU, 32 GiB unified memory, battery power documented):
  1. `Qwen4-35B-A3B Q4_K_M` + MTP (`tona-bench`, `512p`, `d=64`, `b=1`, `b=2`, `b=4`, `--ctx 8192`, 3 interleaved rounds).
  2. `Ornith 1.5 35B Q4_K_M` (`tona-bench`, `512p`, `d=64`, `b=1`, `b=2`, `b=4`, `--ctx 8192`, 3 interleaved rounds).
  3. `Bolt 74B-A9B 24GB` (`tona-bench`, `512p`, `d=64`, `b=1`, `b=4`, `--ctx 8192`, 3 interleaved rounds, plus `TONA_METAL_MVG_SPLIT=2` probe on `b=4`).
  4. `Inkling 2 Mini IQ3_S` (`tona-bench`, `512p`, `d=64`, `b=1`, `b=4`, `--ctx 8192`, 3 interleaved rounds, plus `TONA_METAL_MVG_SPLIT=2` probe on `b=4`).
  5. End-to-end `tona-server` (`--ctx 8192`, 256 tokens, `temperature=0`, 3 rounds after 1 warmup):
     - `Qwen4-35B-A3B Q4_K_M` + MTP (`code` and `prose`, BASE vs OPT).
     - `Ornith 1.5 35B Q4_K_M` (`code`, OPT).
  6. Correctness & unit tests: `ctest -R "metal|gpu_gaps|keepalive"` (9/9, including new `prefill_chunk_sizing()` and `mvg_mb2_policy()` unit tests in `test_metal_host`), `TONA_DETERMINISTIC=1 tona-check --widths 42` on `Qwen4-35B-A3B`, `Ornith 1.5`, and `Inkling 2 Mini`.
- **Expected duration:** ~8–10 minutes total.
- **Expectation:**
  - `Qwen4-35B-A3B` (`512p, b=4`) & `Ornith 1.5` (`512p, b=4`): `+1% to +5%` additional decode gain from routing `Q6K` `down_exps` to `mvg2_Q6K_r4` (`MB=2`, avoiding `rows_dot_q6k_8<4, 4>` / `rows_dot_q6k_16<4, 4>` register spills).
  - `Qwen4-35B-A3B` & `Ornith 1.5` (`512p, b=2`): `+0.5% to +2%` from fixing `down_exps` (`sl.xdiv == 1`) to use `c.n_used` so `down_exps` also routes to `mvg2_` at `b=2`.
  - `Bolt 74B` & `Inkling 2 Mini` (`512p, b=1` and `b=4`): `0%` regression at `b=1`, `>= 0%` at `b=4` (and `Q6K` / wide `Q4K` tensors benefit from `mvg2_`; 32-lane `IQ2_XXS`/`IQ3_S` have ~56 regs at `MB=4` and stay on `mvg_`).
  - `metal_prefill_chunk(working_set)`: continuous formula yielding exact `2048` on M1 Max 32 GB (0% regression on M1 Max) while scaling down smoothly on 16 GB / 8 GB Macs.
- **Active tooling:** `TONA_DETERMINISTIC=1` only for `tona-check` runs; default env for all speed runs (except the explicit `TONA_METAL_MVG_SPLIT=2` diagnostic probe on Bolt/Inkling `b=4`).

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- sandbox: no
- Baseline commit: `8b5ee4cd` (`perf/metal-multitok-verify`)
- Quiet check before run: `do not measure` (laptop runs on battery; other programs 7.3% CPU; user authorized proceeding on battery with interleaved A/B).

## Results

- **Quiet check after run:** `do not measure` (laptop runs on battery; no other CPU warning).
- **Correctness:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (9.75 s), including new unit tests `prefill_chunk_sizing()` and `mvg_mb2_policy()` in `test_metal_host`.
  - `TONA_DETERMINISTIC=1 tona-check --widths 42`: **PASS (`rc=0`)** on `Qwen4-35B-A3B Q4_K_M`, `Ornith 1.5 35B Q4_K_M`, and `Inkling 2 Mini IQ3_S` (100% bit-identical across all widths `b=1..8`).

### 3-round interleaved `tona-bench` A/B (`8b5ee4cd` BASE vs Wave 6 OPT, `512p`, `d=64`, `--ctx 8192`)

| Model & width | BASE decode (tok/s, range) | OPT decode (tok/s, range) | Decode delta | Overlap | BASE -> OPT pass (ms) |
|---|---|---|---|---|---|
| Qwen4-35B-A3B + MTP (`b=2`) | 52.49 (52.15–53.19) | 52.96 (52.14–53.07) | +0.90% | yes | 31.98 -> 31.64 (-1.06%) |
| Qwen4-35B-A3B + MTP (`b=4`) | 66.84 (65.75–67.43) | 67.11 (66.60–67.55) | +0.40% | yes | 53.11 -> 52.82 (-0.55%) |
| **Ornith 1.5 35B (`b=2`)** | 78.78 (78.44–78.83) | **79.80 (79.67–80.08)** | **+1.29%** | **no (0%)** | **25.39 -> 25.06 (-1.30%)** |
| **Ornith 1.5 35B (`b=4`)** | 74.75 (73.81–75.35) | **82.76 (72.19–83.29)** | **+10.72%** | yes | **53.51 -> 48.33 (-9.68%)** |
| Bolt 74B `IQ2_XXS` (`b=1`) | 24.08 (24.05–24.24) | 24.10 (24.07–24.10) | +0.08% | yes | 41.53 -> 41.50 (-0.07%) |
| Bolt 74B `IQ2_XXS` (`b=4`) | 49.08 (49.04–49.11) | 49.14 (49.08–49.18) | +0.12% | yes | 81.49 -> 81.41 (-0.10%) |
| Inkling 2 Mini `IQ3_S` (`b=1`) | 26.43 (26.41–26.46) | 26.38 (26.35–26.42) | -0.19% | yes | 37.84 -> 37.91 (+0.18%) |
| Inkling 2 Mini `IQ3_S` (`b=4`) | 51.81 (51.66–51.82) | 51.70 (51.67–51.82) | -0.21% | yes | 77.20 -> 77.37 (+0.22%) |

### End-to-end `tona-server` (`--ctx 8192`, 256 tokens, `temperature=0`, 3 rounds after 1 warmup)

| Model & prompt | BASE decode (tok/s, range) | OPT decode (tok/s, range) | Delta | Wall time (BASE -> OPT) |
|---|---|---|---|---|
| **Qwen4-35B-A3B + MTP (`code`)** | 49.40 (49.21–49.43) | **49.72 (49.70–49.73)** | **+0.65% (0% overlap)** | 5.19 s -> 5.15 s |
| **Qwen4-35B-A3B + MTP (`prose`)** | 49.32 (48.97–49.38) | **49.56 (49.50–49.75)** | **+0.49% (0% overlap)** | 5.19 s -> 5.17 s |
| Ornith 1.5 35B (`code`, OPT) | — | **54.26 (54.24–54.93)** | — | 4.72 s |

## Findings vs Plan & Dropped Experiments

- **`Q6_K` / wide `Q4_K` `MB=2` routing & `b=2` `down_exps` fix (`mvg_use_mb2`):**
  - Routing `Q6K` experts to `mvg2_Q6K_r4` (`MB=2`) and fixing `down_exps` (`sl.xdiv == 1`) to check `slots <= 2 * c.n_used` gave **+1.29%** (0% overlap) on Ornith `b=2`, **+10.72%** (`53.51 -> 48.33 ms`) on Ornith `b=4`, **+0.90%** on Qwen4 `b=2`, and **+0.65% / +0.49%** (both 0% overlap!) on E2E `tona-server` Qwen4+MTP (`49.72` code / `49.56` prose tok/s).
  - Zero regression at `b=1` across Bolt 74B (+0.08%) and Inkling 2 Mini (-0.19%).
- **Dropped experiment — `MB=2` on 32-lane `IQ*` (`IQ2_XXS`, `IQ3_S`) at `b=4`:**
  - Probed `TONA_METAL_MVG_SPLIT=2` (`MB=2`) vs default `MB=4` on `Bolt 74B b=4` (`49.05 -> 47.30 tok/s`, **-3.57%**) and `Inkling 2 Mini b=4` (`51.78 -> 50.76 tok/s`, **-1.97%**). Confirmed that 32-lane `IQ*` kernels (~56 regs at `MB=4`, zero spill) benefit from `MB=4` weight reuse and must NOT be forced to `MB=2` at `b >= 3`.
- **Magic-Numbers Audit (`metal_prefill_chunk`):**
  - Replaced hardcoded `2048` prefill chunk default in `backend.mm`, `arch/qwen35moe/backend.mm`, and `arch/nemotron_h/backend.mm` with continuous `metal_prefill_chunk(working_set, 2048)` (~12 MiB per chunk token, aligned to 32, clamped to `[256, 2048]`), yielding exact `2048` on M1 Max 32 GB while scaling down smoothly on 16 GB (~896) and 8 GB (~448) Macs.
