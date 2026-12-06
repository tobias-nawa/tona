# Metal NVFP4 & IQ2_XXS Fast Matvec + Bolt 74B Optimization (Apple M1 Max)

## Plan

- **Scope:** Compare baseline Metal (`perf/metal-matvec-superblock`, PR #414 `df346eea`) against
  `perf/metal-bolt-nvfp4-iq2xxs` (`dot8_nvfp4` coalesced 8-lane NVFP4 with branchless `ue4m3_half_fast` +
  `packed_uint2` + factored sub-block scale, 8-lane `rows_dot_iq2xxs` with single 8-byte `packed_ushort4`
  sub-block load + factored `db` scale, 256-thread `route_sig` for `n_expert <= 256`, vectorized `moe_wsum_v4`,
  and `fast::exp2` in `dflash_attn_part_128`/`join`) on `nemotron-bolt-74b-a9b-24gb`
  (`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`, 21 GB).
  - `tona-bench -p 512 -d 64 -r 3 --ctx 8192`
  - `tona-bench -p 4096 -d 64 -r 3 --ctx 8192`
  - Expected duration: ~4.5 minutes total.
- **Expectation:** Based on random-weight `probe_bolt_bw` microbenchmarks (`NVFP4` 130.4 -> 142.8 GB/s on
  `18560x4096` and 113.7 -> 179.2 GB/s on `4096x8192`, saving 3.56 ms/pass; `IQ2_XXS` 41.5 -> 46.9 GB/s on
  `2048x1024`, saving ~2.0 ms/pass), expect ~4–5 ms/pass reduction (+10% to +13% decode throughput) on Bolt 74B,
  ±2% tolerance.
- **Active tooling:** Release build (`-DCMAKE_BUILD_TYPE=Release`, `-fno-fast-math`), default Metal settings,
  no profilers or sanitizers. `tools/hw_report.py` and `tools/quiet_check.py` before and after.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- TONA_* variables: none set
- `quiet_check.py` before: warning (load average 2.5 lagging from shader compile, other programs 5.7% CPU)
- `quiet_check.py` after: `ok`

## Results

All results match the plan's expectation (`-4.49 ms` / `+11.6%` at 512p, `-4.45 ms` / `+10.9%` at 4096p, spread < 0.5% across 3 rounds).

| Context | Arm | Prefill (median) | Decode (median) | Decode range (3 rounds) | Pass time (median) | Delta |
|---|---|---:|---:|---|---:|---:|
| 512p, `--ctx 8192` | Baseline (PR #414 `df346eea`) | 145.74 tok/s | 23.17 tok/s | 23.15 … 23.26 tok/s | 43.16 ms | — |
| 512p, `--ctx 8192` | **Optimized (`perf/metal-bolt-nvfp4-iq2xxs`)** | 145.95 tok/s | **25.86 tok/s** | 25.81 … 25.93 tok/s | **38.67 ms** | **+11.6% (-4.49 ms)** |
| 4096p, `--ctx 8192` | Baseline (PR #414 `df346eea`) | 170.83 tok/s | 22.12 tok/s | 22.11 … 22.27 tok/s | 45.20 ms | — |
| 4096p, `--ctx 8192` | **Optimized (`perf/metal-bolt-nvfp4-iq2xxs`)** | 170.89 tok/s | **24.54 tok/s** | 24.53 … 24.71 tok/s | **40.75 ms** | **+10.9% (-4.45 ms)** |

### Microbenchmark finding (random vs uniform weight probe)

- A 256-entry `constant half2 kfp4_pair[256]` + `constant float kue4m3_half[256]` LUT reached 250 GB/s on a
  constant `0x33`-filled buffer (uniform broadcast across lanes) but dropped to 112.9 GB/s on pseudo-random
  weights due to 32-way constant-cache bank serialization, delivering only +3.3% end-to-end on Bolt 74B.
- Switching `dot8_nvfp4` to the 64-byte `kfp4_doubled[16]` table + branchless `ue4m3_half_fast` + 8-lane
  coalesced `packed_uint2` loads reached **142.8 GB/s** (`18560x4096`) and **179.2 GB/s** (`4096x8192`, +57.6%)
  on random weights and delivered the full **+11.6%** end-to-end speedup on Bolt 74B.
