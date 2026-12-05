# Metal DeltaNet prefill and recurrence optimization (`deltanet.metal`) on Apple M1 Max

## Plan

- **Scope:** Interleaved 3-round A/B comparison of `origin/main` prefill (`db701aac`, via `work/build/metal-opt/tona-bench`
  whose only diff vs `origin/main` is decode-only `matvec.metal`, zero diff in `deltanet.metal`, `dense.metal`, or
  `gemm.metal`) vs `perf/metal-deltanet-prefill` (`work/build/mtl-dn/tona-bench`) on Apple M1 Max (32 GiB):
  1. Ornith 1.5 35B-A3B Q4_K_M (`p=2048, d=1, --ctx 8192`, 3 rounds interleaved)
  2. Ornith 1.5 35B-A3B Q4_K_M (`p=4096, d=1, --ctx 8192`, 3 rounds interleaved)
  3. Ministral 3 14B Q4_K_M (`p=2048, d=1, --ctx 4096`, 3 rounds interleaved — counter-check, no DeltaNet layers)
- **Expected duration:** ~5.5 minutes total.
- **Expectation:** Based on `TONA_METAL_PROFILE=1` GPU breakdown (`dn_conv + dn_l2`: `358.3 -> 128.3 ms` `-64.2%`;
  `dn_step`: `930.2 -> 734.3 ms` `-21.1%`; `dn_out`: `1374.8 -> 1342.9 ms` `-2.3%`; total GPU time `-472.3 ms` / `-2.85%`):
  - Ornith 1.5 `p=2048`: `+2.5% to +4.5%` prefill tok/s (`~522 -> ~538+ tok/s`)
  - Ornith 1.5 `p=4096`: `+2.5% to +4.0%` prefill tok/s (`~492 -> ~506 tok/s`)
  - Ministral 3 14B `p=2048`: `0% ± 1%` (counter-check, no DeltaNet layers)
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
- Load average before run (1, 5, 15 min): 3.5, 3.38, 2.82
- CPU use by other programs over 0.5 s before run: 6.5 % of all threads
- Quiet check before run (`2026-12-05 04:19:35`): warning (other programs use 5.9 % of all CPU threads; load average 3.5 lagging a minute)
- Quiet check after run (`2026-12-05 04:25:13`): warning (other programs use 17.8 % of all CPU threads; load average 2.73 lagging a minute)
- Base commit: `db701aac`

## Results

All rates are **prefill tok/s** (median of 3 interleaved AB/BA/AB rounds, with min..max range):

| Model | Prompt | Base prefill (tok/s) | New prefill (tok/s) | Delta |
|---|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B Q4_K_M | 2048 | 522.59 (522.07..522.75) | **538.11** (537.82..538.19) | **+2.97%** |
| Ornith 1.5 35B-A3B Q4_K_M | 4096 | 491.92 (491.76..492.03) | **505.99** (505.76..506.23) | **+2.86%** |
| Ministral 3 14B Q4_K_M | 2048 | 138.53 (138.51..138.54) | 138.53 (136.42..138.55) | +0.00% |

### Per-part GPU time (`TONA_METAL_PROFILE=1`, Ornith 1.5 `p=4096`, warmup + 1 round = 8192 tokens)

| Part | Base (ms) | New (ms) | Delta |
|---|---:|---:|---:|
| `dn_conv` + `dn_l2` | 358.3 | **128.3** | **-64.2%** (2.79x) |
| `dn_step` | 930.2 | **734.3** | **-21.1%** |
| `dn_out` (`dn_out_silu` + `ssm_out`) | 1374.8 | **1342.9** | **-2.3%** |
| Total GPU time | 16563.2 | **16090.9** | **-2.85%** |

## Correctness (`TONA_DETERMINISTIC=1`)

- `ctest -R "^(metal_host|gpu_gaps|keepalive)$"`: 3/3 passed.
- `tona-check Ornith-1.5-35B "The quick brown fox..." -n 48 --prefill 42` (`TONA_DETERMINISTIC=1`):
  60/60 steps top-1 equal (`1.19e-06` worst relative deviation), 3/3 real prefill cuts (`1 cuts`) state byte-equal,
  prefill vs decode `mean |d nll| 4.06e-05` (0 tokens over 0.01, 20/20 post-prefill top-1 equal).

## Drop record (chunked WY/UT `dn_step_chunk` and grid variants)

- **Chunked WY/UT `C=16` `simdgroup_float8x8` (`dn_step_chunk`):** Measured `994.7 ms` vs `930.2 ms` baseline
  (`+6.9%` slower) on M1 Max because holding `simdgroup_float8x8 s[16]` plus `o0/o1/ws0/ws1/a00/a10/a11/u0/u1/k0/k1/w0/w1`
  exceeded register budget (~62 regs/lane -> stack spill) and incurred 12 threadgroup barriers per 16 tokens, while also
  breaking arbitrary-cut bit-identity. Dropped.
- **`dn_step` 4 rows/simdgroup (`8 TGs/head`, 128 threads):** Measured `1358.0 ms` (`+46%` slower) due to 2× redundant
  global `K`/`Q`/`alpha`/`beta` loads. Dropped.
- **`dn_step` 16 simdgroups/TG (`1 TG/head`, 512 threads, 12.1 KB TG):** Measured `970.1 ms` (`+4.3%` slower) due to
  1 TG/core occupancy drop and 16-simdgroup barrier cost. Dropped.
- **Kept (`2 TGs/head`, 256 threads, 10.1 KB TG <= 16 KB -> 2 TGs/core, 8-token `K`/`Q`/`V`/`alpha`/`beta` TG staging +
  interleaved `dot()`/`simd_sum`):** Measured `734.3 ms` (`-21.1%`), 100% bit-identical to baseline `dn_step`, works in
  both normal and `TONA_DETERMINISTIC=1` modes.
