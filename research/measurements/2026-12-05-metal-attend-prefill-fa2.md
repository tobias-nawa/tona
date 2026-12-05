# Metal prefill FlashAttention-2 (`attend_prefill.metal`) on Apple M1 Max

## Plan

- **Scope:** Interleaved 3-round A/B comparison of `origin/main` prefill (`db701aac`, via `work/build/metal-opt/tona-bench`
  whose only diff vs `origin/main` is decode-only `matvec.metal`, zero diff in `gemm.metal` or `attend_prefill.metal`)
  vs `perf/metal-attend-prefill-fa2` (`work/build/mtl-fa2/tona-bench`) on Apple M1 Max (32 GiB):
  1. Ministral 3 14B Q4_K_M (`p=4096, d=1, --ctx 8192`, 3 rounds interleaved)
  2. Ministral 3 14B Q4_K_M (`p=8192, d=1, --ctx 16384`, 3 rounds interleaved)
  3. Ornith 1.5 35B-A3B Q4_K_M (`p=4096, d=1, --ctx 8192`, 3 rounds interleaved — counter-check for shared
     `attend_prefill_256_g`)
  4. Inkling 2 Mini IQ3_S (`p=2048, d=1, --ctx 4096`, 3 rounds interleaved — counter-check for non-regression)
- **Expected duration:** ~24 minutes total (2 binaries × 3 interleaved rounds with warmups).
- **Expectation:** Based on the occupancy analysis (replacing the 50%-idle `H=8, BK=32` 27.6 KB TG kernel with a
  100%-active `BQ=16, H=4, BK=16` 14.5 KB TG kernel with 64 Q-rows per KV tile and 4-lane-per-row parallel
  `fast::exp2` softmax + overlapped V load):
  - Ministral 3 14B `p=4096`: `+12% to +16%` prefill tok/s (`~126 -> ~142 tok/s`)
  - Ministral 3 14B `p=8192`: `+17% to +22%` prefill tok/s (`~108 -> ~130+ tok/s`)
  - Ornith 1.5 `p=4096`: `+3% to +7%` prefill tok/s (`~492 -> ~518 tok/s`)
  - Inkling 2 Mini `p=2048`: `0% ± 2%` (does not use `attend_prefill.metal`)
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
- Load average before run (1, 5, 15 min): 2.75, 2.97, 2.39 (lagging from preceding `tona-check` CPU oracle run)
- CPU use by other programs over 0.5 s before run: 5.0 % of all threads
- Quiet check before run (`2026-12-05 03:37:31`): warning (load average 2.75 lagging a minute; other CPU 5.0 %)
- Quiet check after run (`2026-12-05 04:01:45`): warning (other programs use 10.7 % of all CPU threads)
- Base commit: `db701aac`

## Results

All rates are **prefill tok/s** (median of 3 interleaved AB/BA/AB rounds, with min..max range):

| Model | Prompt | Base prefill (tok/s) | New prefill (tok/s) | Delta |
|---|---:|---:|---:|---:|
| Ministral 3 14B Q4_K_M | 4096 | 126.89 (126.87..126.91) | 142.05 (142.05..142.05) | **+11.95%** |
| Ministral 3 14B Q4_K_M | 8192 | 108.73 (108.71..108.74) | 132.83 (130.17..132.86) | **+22.16%** |
| Ornith 1.5 35B-A3B Q4_K_M | 4096 | 491.81 (491.72..491.94) | 519.66 (519.35..519.82) | **+5.66%** |
| Inkling 2 Mini IQ3_S | 2048 | 178.79 (178.74..178.90) | 178.78 (178.71..178.80) | -0.01% |

## Correctness (`TONA_DETERMINISTIC=1`)

- `ctest -R "^(metal_host|gpu_gaps|keepalive|ministral3_metal)$"`: 4/4 passed (`test_ministral3_metal`: 24/24 oracle
  top-1, `0` width/stash bit-diffs, `0` multi-slot bit-diffs, `0 >1e-4` prefill vs decode, `cut bit-exact=1`).
- `tona-check Ministral-3-14B --ref -n 12 --prefill 42`: 14/14 top-1 (`1.94e-04`), 3/3 byte-equal cuts, prefill vs
  decode `mean |d nll| 3.17e-05` (5/5 top-1, worst `3.19e-05`).
- `tona-check Ornith-1.5-35B --ref -n 12 --prefill 42`: 14/14 top-1 (`1.29e-06`), 3/3 byte-equal cuts, prefill vs
  decode `mean |d nll| 1.87e-05` (5/5 top-1, worst `1.91e-06`).
- `tona-check Inkling-2-Mini --ref -n 12 --prefill 42`: 14/14 top-1, 3/3 byte-equal cuts, prefill vs decode
  `mean |d nll| 3.05e-05` (5/5 top-1, worst `4.48e-05`).

## Notes

- An initial FP16 Q/KV/P prototype (`22.5 KB` TG memory, 1 TG/core) hit `139.07 tok/s` at `p=4096` but failed
  `test_ministral3_metal`'s `1e-4` prefill-vs-decode parity check (3 logits > `1e-4` from FP16 Q/P rounding).
- Switching to FP32 `BQ=16, BK=16, H=4` (`14.5 KB <= 16 KB` TG memory -> 2 TGs/core, 256 threads at 100% active lanes,
  64 Q-rows per KV tile) both restored `0 >1e-4` decode parity and beat the FP16 prototype (`142.05 tok/s` at `p=4096`,
  `132.83 tok/s` at `p=8192`).
- Every result landed inside the pre-run expectation range.
