# Shared Metal FP16-tile 4-simdgroup prefill GEMM on M1 Max

## Plan

- **Scope:** Compare `origin/main` against this branch (`perf/metal-gemm-fp16`) on Apple M1 Max (32 GB unified memory) across three distinct Metal model architectures and quantizations:
  1. `Ministral-3-14B-Instruct-2512-Q4_K_M` (dense `Q4_K` + `Q6_K`): 2048-token (`--ctx 4096`) and 4096-token (`--ctx 8192`) prefill, 3 rounds after 1 warmup.
  2. `Ornith 1.5` (`Qwen3.5-35B-A3B` MoE, `IQ4_XS` + `Q4_K` + `Q8_0`): 2048-token (`--ctx 4096`) prefill, 3 rounds after 1 warmup.
  3. `Inkling-2-Mini-GSQ-RCO-IQ3_S` (`IQ3_S`): 2048-token (`--ctx 4096`) prefill, 3 rounds after 1 warmup.
  4. Determinism & cut-invariance verification (`TONA_DETERMINISTIC=1 tona-check --ref 4 -n 12 --prefill 42`) on all three models.
- **Expectation:**
  - Switching the 64×32 threadgroup weight/activation tiles in `gemm.metal` from `float` (18.4 KB -> 1 TG/core) to `half` with 16-byte-aligned stride `GS = 40` (10.5 KB -> 3 TGs/core), using 4 simdgroups (`GTH = 128`, 4×4 `simdgroup_float8x8` accumulators -> 33 % fewer shared-memory loads per MMA), eliminating the scalar transpose in `gemm_load_x` via `simdgroup_load(..., transpose=true)`, and adding coalesced 16-weight/thread `half4` tile loaders for `Q4K`, `Q80`, `BF16`, `IQ4XS`, `IQ3S`, and `NVFP4` should boost dense `Q4_K` and MoE prefill by 12–18 %.
  - Cut invariance must remain 3/3 byte-equal and prefill-vs-decode must pass `tona-check` on all three models.
- **Active tooling:** Release build (`-DCMAKE_BUILD_TYPE=Release`), Metal backend, default switches.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.03, 2.16, 2.41
- CPU use by other programs over 0.5 s: 12.7 % of all threads
- sandbox: no
- Quiet check before (2026-12-05 03:02:42): warning (other programs used 8.6 % of CPU threads momentarily; GPU was idle)
- Quiet check after (2026-12-05 03:10:54): ok

## Results

### 1. 3-round prefill A/B (`tona-bench -d 1 -b 1 -r 3`)

| Model | Prompt | Base prefill (tok/s) | Opt prefill (tok/s) | Speedup |
|---|---:|---:|---:|---:|
| Ministral 3 14B (`Q4_K_M`) | 2048 | 138.52 (138.50–138.55) | **160.84** (160.76–163.27) | **+16.1 %** |
| Ministral 3 14B (`Q4_K_M`) | 4096 | 126.86 (124.66–126.87) | **147.36** (144.98–147.46) | **+16.2 %** |
| Ornith 1.5 (`IQ4_XS`/`Q4_K`/`Q8_0`) | 2048 | 522.34 (522.31–522.46) | **587.21** (586.77–587.42) | **+12.4 %** |
| Inkling 2 Mini (`IQ3_S`) | 2048 | 178.82 (178.79–178.84) | **181.12** (181.11–181.12) | **+1.3 %** |

Note: `GK = 64` (18.9 KB TG memory -> 1 TG/core) was also tested and regressed Ministral 3 14B to 125.84 tok/s, confirming that keeping threadgroup memory under 16 KB (10.5 KB at `GK = 32, GS = 40`) for 3 TGs/core occupancy is critical on M1 Max.

### 2. Determinism & Prefill-vs-Decode Checks

- `TONA_DETERMINISTIC=1 tona-check --ref 4 -n 12 --prefill 42` passed (`rc = 0`, 3/3 byte-equal cuts, all top-1 equal) on Ministral 3 14B, Ornith 1.5, and Inkling 2 Mini.
- `ctest` (`metal_host`, `gpu_gaps`, `keepalive`): 3/3 passed.
