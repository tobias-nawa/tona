# Metal superblock matvec (`decode_dot.metal`) on Apple M1 Max 32 GB (2026-12-04)

## Plan

- **Scope:** 3-round `tona-bench` (`-d 64 -r 3 --ctx 8192`) on Apple M1 Max 32 GB for:
  1. Ministral 3 14B Instruct `Q4_K_M` (`-p 512` and `-p 4096`) — dense `Q4_K` (6.22 GB) + `Q6_K` (2.01 GB).
  2. Ornith 1.5 35B-A3B `Q4_K_M` (`-p 512`) — MoE `Q4_K`/`Q6_K`.
  3. Inkling 2 Mini `IQ3_S` (`-p 512`) — MoE `IQ4_NL`/`IQ3_XXS`/`IQ3_S`/`Q5_K`/`Q6_K`.
  Expected duration: ~3 minutes total.
- **Expectation:**
  - Ministral 3 14B (`7.85 GB` active weights, 400 GB/s ceiling `51 tok/s`): from `15.11` / `12.59 tok/s` (`512p`/`4096p`) to **22–26 tok/s** (`512p`) and **17–20 tok/s** (`4096p`) based on `Q4K` rising `117 -> 202 GB/s` and `Q6K` rising `185 -> 286 GB/s` in microbenchmarks (±10 % tolerance).
  - Ornith 1.5 (`42.52 tok/s` baseline @ `512p`): **+15–35 %** decode (`48–58 tok/s`).
  - Inkling 2 Mini (`21.95 tok/s` baseline @ `512p`): **+8–15 %** decode (`23.5–25.5 tok/s`) from `Q5_K` LM head + `IQ*` fused dot.
- **Active tooling:** `tona-bench` Release build (`-DTONA_BACKEND_METAL=ON`, `-fno-fast-math`), no `TONA_*` env overrides, `tools/hw_report.py` + `tools/quiet_check.py` before and after.

## Test conditions

```text
### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.41, 2.61, 2.72
- CPU use by other programs over 0.5 s: 6.9 % of all threads
- sandbox: no
- Commit: `db701aac` (dirty tree)

- Quiet check before (2026-12-04 22:50:55): warning (other programs use 6.1 % of all CPU threads)
- Quiet check after  (2026-12-04 22:54:28): ok
```

## Microbenchmark (standalone `mv_*_r4_b1` on M1 Max, DRAM-rotated 600 MB buffer)

| Kernel | Shape | Before (GB/s) | After FP32 (GB/s) | Speedup |
|---|---|---:|---:|---:|
| `mv_Q4K_r4_b1` | `16384x5120` | 117.2 | 195.5 | 1.67x |
| `mv_Q4K_r4_b1` | `5120x5120` | 116.0 | 202.1 | 1.74x |
| `mv_Q6K_r4_b1` | `5120x16384` | 184.6 | 262.6 | 1.42x |
| `mv_Q6K_r4_b1` | `131072x5120` | 201.5 | 286.6 | 1.42x |
| `mv_Q5K_r4_b1` | `201024x2304` | 141.6 | 181.1 | 1.28x |
| `mv_IQ4NL_r4_b1` | `2304x2304` | 133.1 | 139.4 | 1.05x |
| `mv_IQ3S_r4_b1` | `2304x2304` | 70.8 | 78.6 | 1.11x |
| `mv_IQ3XXS_r4_b1` | `2304x2304` | 63.9 | 72.9 | 1.14x |

Note: An FP16 (`half4`) inner dot arm reached `223.7 GB/s` on `Q4K` and `300.6 GB/s` on `Q6K`, but overflowed `half` (`65504`) on real Ministral 3 14B SwiGLU outliers in `ffn_down` (`Q6_K`, `63 * x > 65504 -> NaN`) and was dropped in favor of full FP32 accumulation.

## End-to-end 3-round `tona-bench` (`-d 64 -r 3 --ctx 8192`)

| Model | Prompt | Before decode (tok/s) | After decode median (range, tok/s) | After pass (ms) | After prefill (tok/s) | Decode speedup |
|---|---|---:|---|---:|---:|---:|
| Ministral 3 14B `Q4_K_M` | 512 | 15.11 | **24.19** (24.05–24.29) | 41.34 | 146.72 | **1.60x (+60.1 %)** |
| Ministral 3 14B `Q4_K_M` | 4096 | 12.59 | **20.09** (20.08–20.09) | 49.79 | 124.72 | **1.60x (+59.6 %)** |
| Ornith 1.5 35B-A3B `Q4_K_M` | 512 | 42.52 | **54.36** (53.27–55.12) | 18.40 | 413.94 | **1.28x (+27.8 %)** |
| Inkling 2 Mini `IQ3_S` | 512 | 21.95 | **23.41** (23.41–23.50) | 42.71 | 237.19 | **1.07x (+6.7 %)** |

## Correctness (`TONA_DETERMINISTIC=1 tona-check --ref 6 --widths 42 --prefill 7 --ctx 1024`)

- **Ministral 3 14B `Q4_K_M`:** 6/6 CPU oracle (`1.98e-04`), 0/22 width bit-diffs, byte-equal cut invariance (3 rounds), 4/4 prefill-vs-decode (`5.85e-05`).
- **Inkling 2 Mini `IQ3_S`:** 6/6 CPU oracle, 0/22 width bit-diffs (shared `RowsDotFast` across `mv` and `mvg`), byte-equal cut invariance (3 rounds), 4/4 prefill-vs-decode (`2.68e-05`).
- **Metal `ctest`:** `ministral3_metal`, `inkling2_metal`, `dspark_metal` all pass.
