# Metal multi-token verify, native FP16 MMA Q8_0, and Qwen4-35B-A3B MTP pass costs on M1 Max

## Plan

- **Scope:** Compare PR #422 (`perf/metal-qwen4-35b-opt`) against this branch (`perf/metal-qwen4-mtp-opt`) on Apple M1 Max (32 GB unified memory) running `Qwen4-35B-A3B-Q4_K_M` + `mtp-Qwen4-35B-A3B-Q8_0` (`--ctx 8192`):
  1. `tona-bench --mtp` pass costs at widths `b = 1, 2, 3, 4, 8` (`-p 512`, 3 rounds after 1 warmup).
  2. Real `tona-server --mtp` decode throughput (256 tokens, greedy `temperature = 0`, 1 warmup + 3 measured rounds each on a C++20 coding prompt and a technical prose prompt).
  3. Determinism & oracle verification (`TONA_DETERMINISTIC=1 tona-check` with `--ref 6 -n 20 --widths 42 --prefill 42`, plus default MMA oracle check).
- **Expectation:**
  - `dot8_q80` / `dot8_bf16` + `mve_Q4K` / `MvgDot<Q4K>` (32-lane `dot8_q4k` for routed Q4_K experts so `k = 512` `down_exps` keeps all 32 lanes active and `mvg` `MB = 4` avoids register spills) + native FP16 `MmaDec<Q80>` / `MmaDec<F16>` with `min_nb = 3, mma_min_rows = 256` + measured `qwen4_35b_pass_costs()` should cut `b = 2..8` verify pass times by 10–16 % and raise real `tona-server` MTP decode by 15–20 %.
  - Deterministic `tona-check` must achieve 0 width bit-diffs, byte-equal cuts, and exact top-1 match against the CPU reference.
- **Active tooling:** Release build (`-DCMAKE_BUILD_TYPE=Release`), Metal backend, default switches (`TONA_METAL_MMA=1`, `TONA_METAL_MV5=1`).

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.99, 2.78, 3.19
- CPU use by other programs over 0.5 s: 2.9 % of all threads
- sandbox: no
- Quiet check before (2026-12-05 02:24:14): ok
- Quiet check after (2026-12-05 02:27:15): ok

## Findings

1. **Why Q4_K `mvg` spilled with 8-lane `rows_dot_q4k`:** Inlining `rows_dot_q4k` across `MB = 4, 3, 2, 1` in `mvg_Q4K_r4` spilled registers and wasted 50 % of SIMD lanes on `down_exps` (`k = 512`, only 2 superblocks). Routing Q4_K experts through 32-lane `dot8_q4k` for both `b = 1` (`mve_Q4K_r4`) and `b > 1` (`mvg_Q4K_r4`) keeps dense `Q4_K` at 8-lane superblock speed while eliminating register spills, keeping 100 % SIMD utilization on `k = 512`, and preserving strict bit-identity across all pass widths (`0/49` width bit-diffs).
2. **Hyper-connection `BF16 -> Q8_0` (`hc8_`) rejected by quality check:** Quantizing `hc_ffn_*` BF16 tensors to Q8_0 saved only 0.31 ms at `b = 1` while introducing `1.46e-01` relative logit deviation and a top-1 mismatch at step 3 on `tona-check`. Dropped to uphold Rule 3.
3. **Native FP16 `MmaDec<Q80>` / `MmaDec<F16>` + `min_nb = 3, mma_min_rows = 256`:** Decoding `Q8_0` directly into `half4` inside `mvm` and lowering the MMA threshold from `(nb >= 4, rows >= 2048)` to `(nb >= 3, rows >= 256)` accelerates `hc_*_down`, `shexp_gate/up`, `attn_k/v`, and `idx_q` during multi-token verify passes.
4. **Measured Qwen4-35B-A3B `pass_costs()`:** Replaces Coder's hardcoded `44.5..144.4 ms` table (`step = 2.13 ms, fill = 4.0 ms`) with measured Qwen4-35B-A3B M1 Max pass costs (`23.9..74.4 ms`, `step = 1.35 ms, fill = 2.5 ms`).

## Results

### 1. `tona-bench --mtp` pass costs (`-p 512 --ctx 8192`, 3 quiet rounds)

| Width | Base pass (ms) | Opt pass (ms) | Pass delta | Base decode (tok/s) | Opt decode (tok/s) | MTP fill / step (ms) |
|---|---:|---:|---:|---:|---:|---|
| `b = 1` | 25.92 (25.87–26.41) | **24.29** (24.01–24.83) | **-6.3 %** | 31.36 (30.84–31.46) | **33.09** (32.34–33.37) | 1.93 / 1.35 |
| `b = 2` | 39.16 (39.12–39.19) | **34.00** (33.82–34.02) | **-13.2 %** | 43.95 (43.73–43.99) | **49.49** (49.44–49.82) | 2.34 / 1.35 |
| `b = 3` | 48.93 (48.18–49.33) | **43.02** (42.59–43.05) | **-12.1 %** | 53.79 (53.19–54.54) | **60.25** (60.02–60.79) | 2.71 / 1.35 |
| `b = 4` | 55.75 (55.58–55.82) | **48.47** (48.31–48.57) | **-13.1 %** | 63.43 (63.38–63.58) | **71.70** (71.65–72.05) | 3.12 / 1.38 |
| `b = 8` | 88.20 (88.01–88.95) | **74.30** (73.84–74.97) | **-15.8 %** | 83.50 (83.09–83.73) | **97.97** (97.16–98.39) | 3.31 / 1.37 |

Prefill remained steady at **380.9–381.6 tok/s** across all widths.

### 2. Real `tona-server --mtp` decode (`--ctx 8192`, 256 tokens, 3 quiet rounds after 1 warmup)

| Prompt | Base decode (tok/s) | Opt decode (tok/s) | Speedup | Opt tok/pass |
|---|---:|---:|---:|---:|
| C++20 LRU cache (code) | 43.1 (41.7–44.2) | **51.3** (48.2–52.2) | **+19.0 %** | 2.02–2.29 |
| Speculative decoding (prose) | 40.6 (40.2–41.5) | **47.4** (45.8–47.5) | **+16.7 %** | 1.84–1.96 |

### 3. Determinism & Oracle Checks

- `TONA_DETERMINISTIC=1 tona-check` (`--ref 6 -n 20 --widths 42 --prefill 42`):
  - Oracle: **6/6 top-1 equal**, worst relative deviation `2.98e-07`.
  - Width bit-identity: **11 passes, 49 rows, 0 not bit-identical**.
  - Cut invariance: **3/3 rounds byte-equal**.
  - Prefill vs decode: **8/8 top-1 equal**, worst relative deviation `1.07e-06`.
- Default (`TONA_METAL_MMA=1`) `tona-check`: **10/10 top-1 equal**, worst relative deviation `7.89e-07`.
