# Shared Metal Q4_K / Q5_K / Q6_K IEEE-754 FP16-magic dequant on Apple M1 Max

## Plan

- **Scope:** Interleaved 3-round A/B comparison of `perf/metal-matvec-superblock` (PR #414, `c797724c`,
  `work/build/metal-opt/tona-bench`) vs `perf/metal-kquant-fp16magic` (`work/build/mtl-kquant-magic/tona-bench`) on
  Apple M1 Max (32 GiB):
  1. Ministral 3 14B Q4_K_M (`p=64, d=16, --ctx 4096`, 3 rounds interleaved — dense Q4_K/Q6_K decode)
  2. Ornith 1.5 35B-A3B Q4_K_M (`p=512, d=16, --ctx 4096`, 3 rounds interleaved — MoE Q4_K/Q6_K decode)
- **Expected duration:** ~1 minute total.
- **Expectation:** Eliminating `u8 -> f32` `i2f` conversions in `dot8_q4k`, `dot8_q5k`, `dot8_q6k`, `rows_dot_q4k`,
  and `rows_dot_q6k` via `as_type<half4>((q & mask) | 0x6400u)` + `fma(float4)` + register-cached `x` should yield
  `+5% to +12%` on dense Q4_K/Q6_K decode (Ministral 3 14B) and `0% to +3%` on dispatch-limited MoE decode
  (Ornith 1.5).
- **Active tooling:** No profiler, no `TONA_*` overrides during speed runs (`TONA_DETERMINISTIC=1` used only in
  correctness checks).

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: Apple Metal (Xcode CLI)
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average before run (1, 5, 15 min): 2.69, 3.21, 2.50 (lagging from preceding `tona-check`)
- CPU use by other programs over 0.5 s before run: 5.4 % of all threads
- Quiet check before run (`2026-12-05 06:14:30`): warning (load average 2.69 lagging; other CPU 8.7 %)
- Quiet check after run (`2026-12-05 06:15:14`): ok
- Base commit: `c797724c` (PR #414 `perf/metal-matvec-superblock`)

## Results

All rates are **decode tok/s** (median of 3 interleaved AB/BA/AB rounds, with min..max range):

| Model | Prompt | Base PR #414 (tok/s) | New `0x6400h` (tok/s) | Delta |
|---|---:|---:|---:|---:|
| Ministral 3 14B Q4_K_M | 64 | 24.78 (24.75..25.07) | **26.85** (26.80..27.01) | **+8.35%** |
| Ornith 1.5 35B-A3B Q4_K_M | 512 | 53.10 (52.63..53.46) | **53.51** (53.29..53.67) | **+0.77%** |

## Correctness (`TONA_DETERMINISTIC=1`)

- `ctest -R "^(metal_host|gpu_gaps|keepalive|ministral3_metal)$"`: 4/4 passed (`test_ministral3_metal`: 24/24 oracle
  top-1, worst rel dev `4.527e-04`, `0` width/stash bit-diffs, `0` multi-slot bit-diffs, `0 >1e-4` prefill vs decode,
  `cut bit-exact=1`).
- `tona-check Ornith-1.5-35B "The capital of France is" -n 12 --ctx 512`: 17/17 steps top-1 equal, worst relative
  deviation `8.24e-05`.
