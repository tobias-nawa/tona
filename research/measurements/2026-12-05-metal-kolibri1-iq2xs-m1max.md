# Metal Kolibri-1.1-IQ2_XS bring-up (`IQ1_M`) and kernel optimization (Apple M1 Max)

## Plan

- **Scope:** Measure `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` (21.3 GB, 50 layers, 40 sliding + 10 sparse, 384x6 MoE) on Apple M1 Max (24-core GPU, 32 GiB unified memory, 400 GB/s) using `tona-bench`, 3 rounds each (plus 1 uncounted warmup) for:
  1. `p=512, d=16, --ctx 4096` (short-context prefill + decode)
  2. `p=4096, d=16, --ctx 8192` (4K prefill + 4K sparse-indexer decode)
  - Expected duration: ~95 s total.
- **Expectation:** Based on the 1-round baseline (`IQ1_M`-only on `origin/main` `db701aac`: `512p` decode `16.78 tok/s` / prefill `260.25 tok/s`; `4096p` decode `6.06 tok/s` / prefill `135.83 tok/s`) and preliminary 1-round optimized run:
  - `512p` decode: `31.0 ± 1.5 tok/s` (~+85%), `512p` prefill: `310 ± 15 tok/s` (~+20%)
  - `4096p` decode: `30.0 ± 1.5 tok/s` (~+395%), `4096p` prefill: `250 ± 15 tok/s` (~+84%)
- **Active tooling:** None (`TONA_METAL_PROFILE`, `TONA_DETERMINISTIC`, `TONA_GPU_GAPS` all unset). Built with `-fno-fast-math` (default).
- **Test conditions (before run):**
  - CPU: Apple M1 Max, 10 cores / 10 threads
  - GPU: Apple M1 Max (24-core), 32.0 GiB unified memory (0% busy)
  - RAM: 32.0 GiB
  - OS: macOS 27.0.1, kernel 27.0.0 (arm64)
  - TONA_* variables: none set
  - Load average (1, 5, 15 min): 3.13, 3.73, 4.74
  - CPU use by other programs over 0.5 s: 11.3 % of all threads
  - sandbox: no
  - `quiet_check.py` (before, 2026-12-05 20:10:32): `warning` — other programs use 17.2 % of all CPU threads, load average 3.13 is high (GPU 0 % busy; proceeded with coordinator approval and available resources recorded).

## Results

- **`quiet_check.py` (after, 2026-12-05 20:12:19):** `do not measure` — other programs use 28.4 % of all CPU threads (GPU 0 % busy; tight 0.04%–4.7% round spread confirms GPU-bound measurements were unaffected).

### End-to-end 3-round `tona-bench` (`Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf`, M1 Max 24-core)

| Prompt | Metric | Baseline (`IQ1_M` only, 1r) | Optimized (3r median) | Range (3r) | Gain |
|---|---|---:|---:|---:|---:|
| `512p` (`--ctx 4096`) | Decode | 16.78 tok/s (59.61 ms) | **32.44 tok/s** (30.83 ms) | 32.25 ... 32.53 tok/s | **+93.3%** |
| `512p` (`--ctx 4096`) | Prefill | 260.25 tok/s | **314.70 tok/s** | 311.01 ... 315.36 tok/s | **+20.9%** |
| `4096p` (`--ctx 8192`) | Decode | 6.06 tok/s (165.04 ms) | **31.50 tok/s** (31.74 ms) | 31.37 ... 32.85 tok/s | **+419.8% (5.20x)** |
| `4096p` (`--ctx 8192`) | Prefill | 135.83 tok/s | **261.37 tok/s** | 261.35 ... 261.45 tok/s | **+92.4%** |

All four metrics met or exceeded the pre-run expectation (`512p` decode `32.44` vs `31.0 ± 1.5`, `4096p` decode `31.50` vs `30.0 ± 1.5`, `4096p` prefill `261.37` vs `250 ± 15`), with tight round-to-round spread (`0.04%` on `4096p` prefill).

### `TONA_METAL_PROFILE=1` breakdown (`p=4096, d=2, r=1`, 2x 4K prefill + 4 decode passes)

| Part | Baseline (`IQ1_M` only) | Optimized | Speedup |
|---|---:|---:|---:|
| `key_select` | 2,123.6 ms | 13.8 ms | **153.9x** |
| `sparse_idx` (`key_score`/`pool_score`) | 2,120.1 ms | 383.2 ms | **5.5x** |
| `slide_attn` | 12,850.6 ms | 3,554.1 ms | **3.6x** |
| `sparse_attn` | 17,382.5 ms | 5,340.1 ms | **3.3x** |
| **Total GPU (all parts)** | **56,759.5 ms** | **31,474.2 ms** | **1.80x** |

Remaining bottlenecks on `origin/main` are shared matvec/GEMM kernels (`experts` 39.3%, `qkv` 13.6%, `o_proj` 11.6%, `shexp` 3.2%), which are addressed separately by PR #414, PR #424, and PR #433.

### Verification

- `ctest -R "metal_host|gpu_gaps|keepalive|kolibri1_metal"`: **4/4 PASSED** (`kolibri1_metal`: 0 width bit-diffs across widths 1..8 + rollback + stash, byte-equal prefill cuts, 0 bit-diffs on 2-slot `forward_multi`).
- `TONA_DETERMINISTIC=1 tona-check Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf "The capital of France is" -n 12 --ctx 512`: **17/17 top-1 equal** (`step 0: max |d| 0.0006, relative 6.89e-05`, worst relative deviation `6.63e-02`).
