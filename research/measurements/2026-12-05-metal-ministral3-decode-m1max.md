# Ministral 3 14B Metal decode optimization on Apple M1 Max

## Plan

- **Scope:** Interleaved 3-round A/B comparison of `origin/main` decode (`db701aac`, via `work/build/mtl-fa2/tona-bench`
  whose only diff vs `origin/main` is prefill-only `attend_prefill.metal`, zero diff in decode kernels) vs
  `perf/metal-ministral3-decode` (`work/build/mtl-m3dec/tona-bench`) on Apple M1 Max (32 GiB):
  1. Ministral 3 14B Q4_K_M (`p=64, d=16, --ctx 4096`, 3 rounds interleaved — short context decode)
  2. Ministral 3 14B Q4_K_M (`p=4096, d=16, --ctx 8192`, 3 rounds interleaved — 4K context decode)
  3. Ministral 3 14B Q4_K_M (`p=8192, d=16, --ctx 16384`, 3 rounds interleaved — 8K context decode)
  4. Ornith 1.5 35B-A3B Q4_K_M (`p=512, d=16, --ctx 4096`, 3 rounds interleaved — Rule 1 counter-check for shared
     `ops.metal` and `attend_group.metal`)
- **Hardware ceiling:** Ministral 3 14B Q4_K_M reads ~7.89 GB of weights per token on Apple M1 Max (400 GB/s unified
  memory -> ~50.7 tok/s theoretical short-ctx ceiling; ~43 tok/s at 85% peak). At 4K/8K context, FP16 KV cache adds
  0.67 / 1.34 GB per token (plus `origin/main` `attend_gjoin` overhead, addressed separately in PR #421).
- **Expected duration:** ~21 minutes total.
- **Expectation:** Based on `TONA_METAL_PROFILE=1` (`add_rms` `-40%`, `rope_kv` `-31%`, `attn_qkv` `-50%`,
  `ffn + swiglu` `-41%`, `ffn_down` `-30%`, `attn_out` `-31%`, `lm_head` `-28%`):
  - Ministral 3 14B `p=64` decode: `+50% to +65%` (`~15.5 -> ~24–25 tok/s`)
  - Ministral 3 14B `p=4096` decode: `+35% to +50%` (`~13.5 -> ~19–20 tok/s`)
  - Ministral 3 14B `p=8192` decode: `+25% to +40%` (`~11.8 -> ~15–18 tok/s`)
  - Ornith 1.5 `p=512` decode: `0% to +5%` (shared `add_rms_rows` `float4` + `attend_bk4` 4-cell MLP prefetch)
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
- Load average before run (1, 5, 15 min): 5.67, 4.82, 3.63 (lagging from preceding `tona-check` CPU oracle run)
- CPU use by other programs over 0.5 s before run: 6.0 % of all threads
- Quiet check before run (`2026-12-05 04:55:07`): warning (load average 5.67 lagging a minute; other CPU 6.0 %)
- Quiet check after run (`2026-12-05 05:16:20`): ok
- Base commit: `db701aac`

## Results

All rates are **decode tok/s** (median of 3 interleaved AB/BA/AB rounds, with min..max range):

| Model | Prompt | Base decode (tok/s) | New decode (tok/s) | Delta |
|---|---:|---:|---:|---:|
| Ministral 3 14B Q4_K_M | 64 | 15.64 (15.63..15.68) | **24.11** (24.07..24.12) | **+54.16%** |
| Ministral 3 14B Q4_K_M | 4096 | 13.54 (13.48..13.56) | **19.49** (19.37..19.57) | **+43.94%** |
| Ministral 3 14B Q4_K_M | 8192 | 12.93 (12.87..12.94) | **18.14** (18.14..18.14) | **+40.29%** |
| Ornith 1.5 35B-A3B Q4_K_M | 512 | 42.48 (42.48..42.50) | **43.14** (42.90..43.18) | **+1.55%** |

### Per-part GPU time (`TONA_METAL_PROFILE=1`, Ministral 3 14B `p=64`, 32 decode passes)

| Part | Base (ms) | New (ms) | Delta |
|---|---:|---:|---:|
| `ffn` (`gate+up` + `swiglu`) | 971.0 | **562.8** | **-42.0%** |
| `ffn_down` | 496.5 | **345.5** | **-30.4%** |
| `attn_qkv` | 251.6 | **125.6** | **-50.1%** |
| `attn_out` | 137.2 | **95.1** | **-30.7%** |
| `lm_head` | 87.4 | **63.3** | **-27.6%** |
| `add_rms` | 66.3 | **39.1** | **-41.0%** |
| `rope_kv` | 12.2 | **8.5** | **-30.3%** |
| Total GPU time | 2050.9 | **1267.9** | **-38.2%** |

## Correctness (`TONA_DETERMINISTIC=1`)

- `ctest -R "^(metal_host|gpu_gaps|keepalive|ministral3_metal)$"`: 4/4 passed (`test_ministral3_metal`: 24/24 oracle
  top-1, `0` width/stash bit-diffs, `0` multi-slot bit-diffs, `0 >1e-4` prefill vs decode, `cut bit-exact=1`).
- `tona-check Ministral-3-14B "The quick brown fox..." -n 48 --prefill 42`: 60/60 steps top-1 equal, 3/3 real prefill
  cuts (`1 cuts`) state byte-equal, prefill vs decode `mean |d nll| 2.79e-05` (20/20 post-prefill steps top-1 equal).
- `tona-check Ornith-1.5-35B --ref -n 12 --prefill 42`: 14/14 steps top-1 equal (`1.79e-06`), 3/3 byte-equal cuts,
  prefill vs decode `mean |d nll| 2.42e-05` (5/5 post-prefill top-1 equal, worst `1.94e-06`).

## Drop record

- **FP16 activation cast (`half4` `M3X32H` in `m3_dot32_q4k`):** Measured `24.78–25.18 tok/s` (`+0.6–1.0 tok/s` over
  FP32 `M3X32`) but raised `tona-check` step-0 relative deviation from `3.52e-05` to `2.62e-03` (75× worse). Dropped
  under Rule 3 in favor of pure FP32 `M3X32`.
- **16-lanes/sb (`2` sb/iter, `21.42 tok/s`) and 4-lanes/sb (`8` sb/iter, `22.53 tok/s`):** Both trailed 8-lanes/sb
  (`4` sb/iter, `24.11 tok/s`) because `k=5120` (`20` superblocks) and `k=16384` (`64` superblocks) divide evenly by 4.
  Dropped.
