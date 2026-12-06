# Metal `IQ*` vectorized matvec, FP16-staged expert GEMM (`gemmxg`), and concurrent Kolibri dispatch (Apple M1 Max)

## Plan

- **Scope:** 3-round interleaved A/B comparison on `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` (21.3 GB) on Apple M1 Max (24-core GPU, 32 GiB unified memory, 400 GB/s):
  - **Arm A (baseline):** PR #440 (`feat/metal-kolibri-iq1m`, commit `bdb54a61`)
  - **Arm B (candidate):** `perf/metal-iq-matvec-gemm` (vectorized `put8_signed`/`put8_iq1` decoders, 32-lane factored-scale `RowsDotIq` matvec, `gemm_body16_h`/`gemm_body_h` FP16-staged `IQ*` expert GEMM, compacted `glist` `gemmxg`, and `MTLDispatchTypeConcurrent` Kolibri encoder)
  - Workloads (alternating A/B/A/B/A/B, 1 warmup + 1 measured round per alternation = 3 interleaved pairs each):
    1. `p=512, d=16, --ctx 4096`
    2. `p=4096, d=16, --ctx 8192`
  - Expected duration: ~180 s total.
- **Expectation:** Based on preliminary 1-round measurements and profiling:
  - `512p` decode: `+10 ± 2%` (`~32.4 -> ~36.0 tok/s`), `512p` prefill: `+6 ± 2%` (`~314 -> ~334 tok/s`)
  - `4096p` decode: `+9 ± 2%` (`~31.5 -> ~34.5 tok/s`), `4096p` prefill: `+4.5 ± 1.5%` (`~261 -> ~273 tok/s`)
- **Active tooling:** None (`TONA_METAL_PROFILE`, `TONA_DETERMINISTIC`, `TONA_GPU_GAPS` all unset). Default `-fno-fast-math`.
- **Test conditions (before run):**
  - CPU: Apple M1 Max, 10 cores / 10 threads
  - GPU: Apple M1 Max (24-core), 32.0 GiB unified memory (0% busy)
  - RAM: 32.0 GiB
  - OS: macOS 27.0.1, kernel 27.0.0 (arm64)
  - TONA_* variables: none set
  - Load average (1, 5, 15 min): 3.94, 3.49, 4.00
  - CPU use by other programs over 0.5 s: 6.7 % of all threads
  - sandbox: no
  - `quiet_check.py` (before, 2026-12-05 20:38:29): `warning` — other programs use 7.7 % of all CPU threads, load average 3.94 (lagging from ctest; GPU 0 % busy).

## Results

- **`quiet_check.py` (after, 2026-12-05 20:42:42):** `warning` — other programs use 8.7 % of all CPU threads (GPU 0 % busy; non-overlapping A vs B ranges across all 4 metrics).

### 3-round interleaved A/B (`Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf`, M1 Max 24-core)

| Prompt | Metric | Arm A (PR #440) median [range] | Arm B (this PR) median [range] | Gain vs #440 | Cumulative vs `IQ1_M` baseline |
|---|---|---:|---:|---:|---:|
| `512p` (`--ctx 4096`) | Decode | 32.48 [31.91..32.65] tok/s | **35.67** [35.23..35.80] tok/s | **+9.82%** | **+112.6%** (from 16.78) |
| `512p` (`--ctx 4096`) | Prefill | 315.26 [314.65..315.40] tok/s | **328.02** [327.55..332.86] tok/s | **+4.05%** | **+26.0%** (from 260.25) |
| `4096p` (`--ctx 8192`) | Decode | 31.53 [31.31..32.60] tok/s | **34.69** [34.24..34.90] tok/s | **+10.02%** | **+472.4% / 5.72x** (from 6.06) |
| `4096p` (`--ctx 8192`) | Prefill | 261.29 [261.28..261.32] tok/s | **272.61** [272.50..272.64] tok/s | **+4.33%** | **+100.7% / 2.01x** (from 135.83) |

All four metrics matched the pre-run expectation with zero overlap between Arm A and Arm B ranges.

### Key profiling findings & dropped experiments

- **32-lane factored-scale `RowsDotIq` (`decode_dot_iq.metal`):** Cut `experts` decode GPU time from `287.7 -> 268.7 ms` (-6.6% over 34 passes) while keeping 100% lane utilization on both `k=512` (`down_exps`) and `k=2560` (`gate_exps`/`up_exps`).
- **`MTLDispatchTypeConcurrent` (`arch/kolibri1/runner.mm`, `pass.mm`):** Overlapping independent `q+k+v`, `gate_exps+up_exps+shexp_gate+shexp_up`, `swiglu`, and `down_exps+shexp_down` dispatches with explicit `MTLBarrierScopeBuffers` delivered ~+10% end-to-end decode speedup with 0 bit-diffs.
- **FP16-staged `gemm_body16_h`/`gemm_body_h` + `gemmxg` (`gemm.metal`):** Cut `experts` 4K prefill GPU time from `12,372.6 -> 10,654.1 ms` (-13.9%) while keeping `Q8_0`/K-quants in FP32 so `test_kolibri1_metal` `[sparse]` stays at `0.00e+00` post-prefill relative deviation.
- **Zero-LUT diagnostic probe:** Replacing `constant` grid gathers (`iq1s_grid` 16 KB, `iq2s_grid` 8 KB, `iq2xs_grid` 4 KB) with constants cut `experts` decode `268.7 -> 206.4 ms` (-23%) and lifted `512p` prefill `334.8 -> 365.4 tok/s` (+9.1%), quantifying the Apple Silicon constant-cache gather ceiling for future work.
- **Dropped:**
  1. 8-lane-per-superblock `rows_dot_iq*`: regressed `512p` decode `32.44 -> 31.09 tok/s` (`experts` `287.7 -> 306.4 ms`) because `down_exps` (`k=512`, 2 superblocks) idled 50% of lanes and reloaded `x` per row.
  2. `simd_shuffle` superblock header broadcast in 32-lane `rows_dot_iq*`: regressed `512p` decode `32.52 -> 29.92 tok/s` (Apple M1 Max L1 broadcasts uniform loads faster without divergent shuffles).
  3. `GK=128` (`23 KB` TG arena) in `gemm_body16_h`: regressed `512p` prefill `335.4 -> 303.2 tok/s` due to TG occupancy drop (1 TG/core vs 3 TGs/core at `GK=32`).
  4. `mvg` for 384-expert prefill (`split=8`): regressed `512p` prefill `335.4 -> 233.0 tok/s` vs `gemmxg` FP16 MMA.

### Verification

- `ctest -R "metal_host|gpu_gaps|keepalive|kolibri1_metal"`: **4/4 PASSED** (0 width bit-diffs across widths 1..8 + rollback + stash, byte-equal prefill cuts, 0 bit-diffs on 2-slot `forward_multi`).
- `TONA_DETERMINISTIC=1 tona-check Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf "The capital of France is" -n 12 --ctx 512`: **17/17 top-1 equal** (`step 0: max |d| 0.0006, relative 6.57e-05`, worst relative deviation `6.63e-02`).
