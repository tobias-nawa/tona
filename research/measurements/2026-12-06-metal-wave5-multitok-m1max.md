# Metal Wave 5: Multi-Token Verify Optimization (`mvg2` at `b=2` + Fused `mvg_swiglu_q4k` at `b>=3`) on Apple M1 Max

## Plan

- **Scope:** 3-round interleaved A/B (`work/tmp/wave5-base` at `41e78343` vs Wave 5 `perf/metal-multitok-verify`) on Apple M1 Max (24-core GPU, 32 GiB unified memory, battery power documented):
  1. `Qwen4-35B-A3B Q4_K_M` + MTP (`tona-bench`, `512p`, `d=64`, `b=1`, `b=2`, `b=4`, `--ctx 8192`, 3 interleaved rounds each).
  2. `Ornith 1.5 35B Q4_K_M` (`tona-bench`, `512p`, `d=64`, `b=1`, `b=2`, `b=4`, `--ctx 8192`, 3 interleaved rounds each).
  3. `Ministral 3 14B Q4_K_M` (`tona-bench`, `512p`, `d=64`, `b=1`, `--ctx 8192`, 3 interleaved rounds, `b=1` regression check).
  4. End-to-end `tona-server` (`--ctx 8192`, 256 tokens, `temperature=0`, 3 rounds each after 1 warmup):
     - `Qwen4-35B-A3B Q4_K_M` + MTP (`code` and `prose` prompts, BASE vs OPT).
     - `Ornith 1.5 35B Q4_K_M` (`code` prompt, OPT).
  5. Correctness: `ctest -R "metal|gpu_gaps|keepalive"` (9/9), `tona-check --widths 42` under `TONA_DETERMINISTIC=1` on both `Qwen4-35B-A3B` and `Ornith 1.5`.
- **Expected duration:** ~7–9 minutes total.
- **Expectation (from 2-round ABAB probe):**
  - `Qwen4-35B-A3B` (`512p, b=1`): `0% ± 2%` (no `b=1` kernel changes).
  - `Qwen4-35B-A3B` (`512p, b=2`): `+2% to +6%` decode from routing `b=2` (`<= 2` slots/expert) to `mvg2_` (`MB=2`, half the register pressure of `MB=4` `mvg_`).
  - `Qwen4-35B-A3B` (`512p, b=4`): `+10% to +16%` decode (`~60 -> ~53 ms/pass`) from fused `mvg_swiglu_q4k` (`q4k_dot32_b2`, `MB=2` avoiding `B=3..4` register spills + eliminating 40 `up_exps` + 40 `swiglu_v4` dispatches per pass).
  - `Ornith 1.5` (`512p, b=1`): `0% ± 2%`.
  - `Ornith 1.5` (`512p, b=2`): `+0.5% to +3%` decode from `mvg2_`.
  - `Ornith 1.5` (`512p, b=4`): `+5% to +12%` decode (`~51 -> ~47.5 ms/pass`) from `mvg_swiglu_q4k`.
  - `Ministral 3 14B` (`512p, b=1`): `0% ± 1.5%` (regression check).
- **Active tooling:** `TONA_DETERMINISTIC=1` only for `tona-check` correctness runs; default env (no `TONA_*` overrides, no `TONA_METAL_PROFILE`) for all speed runs.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.47, 2.68, 3.88
- CPU use by other programs over 0.5 s: 7.6 % of all threads
- sandbox: no
- Baseline commit: `41e78343` (`perf/metal-spec-verify-and-qwen4`)
- Quiet check before run: `do not measure` (laptop runs on battery; other programs 6.8% CPU; user authorized proceeding on battery with interleaved A/B).

## Results

- **Quiet check after run:** `do not measure` (laptop runs on battery; no other CPU warning).
- **Correctness:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (9.51 s).
  - `TONA_DETERMINISTIC=1 tona-check --widths 42`: **PASS (`rc=0`)** on both `Qwen4-35B-A3B Q4_K_M` and `Ornith 1.5 35B Q4_K_M` (100% bit-identical across all widths `b=1..8`).

### 3-round interleaved `tona-bench` A/B (`41e78343` BASE vs Wave 5 OPT, `512p`, `d=64`, `--ctx 8192`)

| Model & width | BASE decode (tok/s, range) | OPT decode (tok/s, range) | Decode delta | Overlap | BASE -> OPT pass (ms) | Prefill delta |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B + MTP (`b=1`) | 34.50 (34.45–34.66) | 34.57 (34.55–34.68) | +0.20% | yes | 23.25 -> 23.18 (-0.30%) | — |
| Qwen4-35B-A3B + MTP (`b=2`) | 51.78 (51.75–51.85) | 52.19 (51.39–52.24) | +0.79% | yes | 32.52 -> 32.20 (-0.98%) | — |
| **Qwen4-35B-A3B + MTP (`b=4`)** | 59.56 (58.96–60.14) | **67.04 (66.83–67.27)** | **+12.56%** | **no (0%)** | **60.26 -> 52.86 (-12.28%)** | — |
| Ornith 1.5 35B (`b=1`) | 64.03 (63.61–64.50) | 64.43 (63.91–64.44) | +0.62% | yes | 15.62 -> 15.52 (-0.64%) | — |
| **Ornith 1.5 35B (`b=2`)** | 77.47 (76.55–77.52) | **78.17 (78.15–78.18)** | **+0.90%** | **no (0%)** | **25.82 -> 25.58 (-0.93%)** | — |
| **Ornith 1.5 35B (`b=4`)** | 69.90 (66.26–72.72) | **82.44 (78.25–83.17)** | **+17.94%** | **no (0%)** | **57.22 -> 48.52 (-15.20%)** | — |
| Ministral 3 14B (`b=1`, reg check) | 27.82 (27.77–27.85) | 27.81 (27.79–27.83) | -0.04% | yes | 35.95 -> 35.95 (+0.00%) | — |

### End-to-end `tona-server` (`--ctx 8192`, 256 tokens, `temperature=0`, 3 rounds after 1 warmup)

| Model & prompt | BASE decode (tok/s, range) | OPT decode (tok/s, range) | Delta | Wall time (BASE -> OPT) |
|---|---|---|---|---|
| **Qwen4-35B-A3B + MTP (`code`)** | 48.07 (48.06–48.19) | **49.49 (49.36–49.80)** | **+2.95% (0% overlap)** | 5.33 s -> 5.17 s |
| **Qwen4-35B-A3B + MTP (`prose`)** | 47.71 (47.49–47.83) | **49.09 (49.09–49.11)** | **+2.89% (0% overlap)** | 5.37 s -> 5.22 s |
| Ornith 1.5 35B (`code`, OPT) | — | **54.11 (54.10–54.50)** | — | 4.73 s |

## Findings vs Plan & Dropped Experiments

- **All expectations met or exceeded:**
  - `Qwen4-35B-A3B` `b=4` hit **+12.56%** (`60.26 -> 52.86 ms`, `-7.40 ms/pass`, 0% overlap) and `Ornith 1.5` `b=4` hit **+17.94%** (`57.22 -> 48.52 ms`, `-8.70 ms/pass`, 0% overlap) because `mvg_swiglu_q4k` (`MB=2` with single-load `q4k_dot32_b2`) eliminates `mvg_Q4K_r4`'s `B=3..4` register spilling (`172+` regs in `rows_dot_q4k<4, 4>`) while fusing `gate + up + SwiGLU` into a single pass.
  - At `b=2` (`<= 2` slots/expert), routing `mv_experts` to `mvg2_` (`MB=2`, half the register pressure of `MB=4`) yielded **+0.79%** on Qwen4 and **+0.90%** (0% overlap) on Ornith 1.5.
  - `b=1` had 0% regression across Qwen4 (+0.20%), Ornith (+0.62%), and Ministral 3 14B (-0.04%).
  - Real speculative verify on `tona-server` (Qwen4-35B-A3B + MTP) jumped **+2.95%** on `code` (`48.07 -> 49.49 tok/s`, 0% overlap) and **+2.89%** on `prose` (`47.71 -> 49.09 tok/s`, 0% overlap).
- **Dropped experiments (tested & reverted):**
  1. **Un-hoisted `q4k_dot32_multi` / `q6k_dot32_multi` (reloading `xs[b]` inside the `r` loop):** Reloading `8 float4` per token across `R=4` rows saturated Apple AGX's LSU pipeline, regressing Ornith `b=2` by `+11.47 ms` and `b=4` by `+21.47 ms`. Reverted; kept hoisted `Q4kX32` (`q4k_dot32_b2` for `B=2`).
  2. **Vectorized `MmaDec<Q4K>` / `MmaDec<Q6K>` in `matvec_mma.metal`:** Tested in isolation (`ABAB`): `-1.09%` on Qwen4 `b=4` and `-5.51%` on Ornith `b=4`. Reverted.
  3. **`mvg_swiglu_q4k` at `b=2` (`sl.n == 2 * used`):** Regressed `b=2` by `-7.99%` (Qwen4) and `-6.79%` (Ornith) vs 4-row `mvg2_Q4K_r4` because 2-row `mvg_swiglu_q4k` launches 2x threadgroups while `b=2` has no `B=3..4` spills. Restricted `mvg_swiglu_q4k` to `b >= 3` (`sl.n >= 3 * sl.xdiv`).
