# Inkling 2 Mini + DSpark Metal optimization on Apple M1 Max 32 GB (2026-12-04)

## Plan

- **Scope:** 3-round measurements on Apple M1 Max 32 GB (`--ctx 8192`):
  1. `tona-bench` plain Inkling 2 Mini `IQ3_S` (`-p 512` and `-p 4096`, `-d 64 -r 3`) plus `b = 1..5` pass costs.
  2. `tona-server` Inkling 2 Mini `IQ3_S` + DSpark `Q8_0` (`TONA_DETERMINISTIC=1`, 3 requests of `128` generated tokens at `~648p` and `~4652p`), verifying Split-K DSpark attention, fused BF16 `markov_w2` + online-softmax pick, fused `inkling_short_conv` + `conv_commit`, `inkling_copy2`, `fast::exp2`, and measured M1 Max `inkling_dspark_costs()`.
  Expected duration: ~3 minutes total.
- **Expectation:**
  - Plain Inkling 2 Mini (`21.95` / `20.85 tok/s` baseline @ `512p`/`4096p`): **+5–12 %** (`23–25 tok/s` @ `512p`, `22–24 tok/s` @ `4096p`).
  - DSpark `~4652p` (`19.59 tok/s` baseline @ `4133p` under `TONA_DETERMINISTIC=1`): **+20–45 %** (`24–29 tok/s`).
  - DSpark `~648p` (`24.96 tok/s` baseline @ `562p` under `TONA_DETERMINISTIC=1`): **+10–25 %** (`27–31 tok/s`).
- **Active tooling:** Release build (`-DTONA_BACKEND_METAL=ON`, `-fno-fast-math`), `tools/hw_report.py` + `tools/quiet_check.py` before and after.

## Test conditions

```text
### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set (TONA_DETERMINISTIC=1 for server DSpark runs)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 5.17, 5.42, 3.93 (before) / 2.67 (fused run)
- CPU use by other programs over 0.5 s: 10.4 % of all threads
- sandbox: no
- Commit: `db701aac` (dirty tree)

- Quiet check before (2026-12-04 23:00:23): warning (other programs use 8.5 % of all CPU threads)
- Quiet check after  (2026-12-04 23:12:57): ok
```

## Measured M1 Max pass costs (`tona-bench`, `-p 512 -d 40 --ctx 4096`)

| Width `b` | Pass time (ms) | Effective decode (tok/s) |
|---:|---:|---:|
| 1 | 42.57 | 23.49 |
| 2 | 54.96 | 36.39 |
| 3 | 68.55 | 43.76 |
| 4 | 76.67 | 52.17 |
| 5 | 90.01 | 55.55 |

Updated `inkling_dspark_costs()` in `engine/backends/metal/arch/inkling2/backend.mm` to `{0.0, 42.6, 55.0, 68.6, 76.7, 90.0, 102.0, 114.0, 126.0}` (`dflash_drf = 10.0`).

## 3-round results (`--ctx 8192`)

| Mode | Prompt | Before (tok/s) | After median (range, tok/s) | After prefill (tok/s) | Speedup |
|---|---|---:|---|---:|---:|
| `tona-bench` plain | 512 | 21.95 | **23.71** (23.35–23.90) | **249.73** (was 237.25) | **+8.0 % decode / +5.3 % prefill** |
| `tona-bench` plain | 4096 | 20.85 | **21.99** (21.93–22.25) | **182.39** (was 158.17) | **+5.5 % decode / +15.3 % prefill** |
| `tona-server` DSpark (`TONA_DETERMINISTIC=1`) | ~648 | 24.96 | **29.80** (27.00–30.60, `2.33` tpp) | — | **+19.4 %** |
| `tona-server` DSpark (`TONA_DETERMINISTIC=1`) | ~4652 | 19.59 | **24.20** (24.20–24.70, `1.81` tpp) | — | **+23.5 %** |

## Correctness

- `ctest -R "inkling2_metal|dspark_metal"`: 2/2 passed (`inkling2_metal` 3.41 s, `dspark_metal` 0.83 s).
- `TONA_DETERMINISTIC=1 TONA_PREFILL_CHUNK=64 tona-check Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf "Hello world" --ref 6 --widths 42 --prefill 7 --ctx 1024`: 6/6 CPU oracle, 0/22 width bit-diffs, byte-equal cut invariance (3 rounds), 4/4 prefill-vs-decode (`3.15e-05`).
