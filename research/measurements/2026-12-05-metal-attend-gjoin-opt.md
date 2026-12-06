# Metal Parallel `attend_gjoin` & `ATTN_GPARTS = 64` Optimization (Apple M1 Max)

## Plan

- **Scope:** Compare baseline Metal (`origin/main` `db701aac`, `ATTN_GPARTS = 256` + serial per-thread `exp()` loop in `attend_gjoin`) against `perf/metal-attend-gjoin-opt` (`ATTN_GPARTS = 64` + parallel threadgroup `sm_w` weight reduction with `fast::exp2` in `attend_gjoin`, eliminating up to 512x redundant exponentials and halving/quartering partial-sum buffer traffic at 4K–8K+ context).
  - `ministral-3-14b-instruct-2512` (`Q4_K_M`, 40 attention layers, 32Q/8KV, `hd=128`):
    - `tona-bench -p 4096 -d 32 -r 3 --ctx 10240`
    - `tona-bench -p 8192 -d 32 -r 3 --ctx 10240`
  - `ornith-1.5-35b-a3b` (`Q4_K_M`, 10 gated attention layers, 16Q/2KV, `hd=256`):
    - `tona-bench -p 4096 -d 32 -r 3 --ctx 10240`
    - `tona-bench -p 8192 -d 32 -r 3 --ctx 10240`
  - Expected duration: ~15 minutes total.
- **Expectation:** Expect `-5 to -12 ms/pass` on Ministral 3 14B and `-2 to -3 ms/pass` on Ornith 1.5 at 4K–8K context (±2% tolerance).
- **Active tooling:** Release build (`-DCMAKE_BUILD_TYPE=Release`, `-fno-fast-math`), default Metal settings, no profilers or sanitizers. `tools/hw_report.py` and `tools/quiet_check.py` before and after.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- TONA_* variables: none set
- `quiet_check.py` before: warning (load average 3.86 lagging from prior `tona-check`, other programs 5.9% CPU)
- `quiet_check.py` after: `ok`

## Results

Results exceeded the initial expectation on Ministral 3 14B (`-11.73 ms` / `+17.3%` at 4096p and `-17.21 ms` / `+24.2%` at 8192p) and matched the expectation on Ornith 1.5 (`-2.11 ms` / `+8.8%` at 4096p and `-2.60 ms` / `+10.5%` at 8192p).

| Model & Context | Arm | Prefill (median) | Decode (median) | Decode range (3 rounds) | Pass time (median) | Delta |
|---|---|---:|---:|---|---:|---:|
| Ministral 3 14B, 4096p | Baseline (`origin/main`) | 124.75 tok/s | 12.54 tok/s | 12.54 … 12.57 tok/s | 79.72 ms | — |
| Ministral 3 14B, 4096p | **Optimized (`perf/metal-attend-gjoin-opt`)** | 124.74 tok/s | **14.71 tok/s** | 14.68 … 14.77 tok/s | **67.99 ms** | **+17.3% (-11.73 ms)** |
| Ministral 3 14B, 8192p | Baseline (`origin/main`) | 106.75 tok/s | 11.32 tok/s | 11.29 … 11.34 tok/s | 88.32 ms | — |
| Ministral 3 14B, 8192p | **Optimized (`perf/metal-attend-gjoin-opt`)** | 106.71 tok/s | **14.06 tok/s** | 14.03 … 14.14 tok/s | **71.11 ms** | **+24.2% (-17.21 ms)** |
| Ornith 1.5 35B-A3B, 4096p | Baseline (`origin/main`) | 491.62 tok/s | 38.25 tok/s | 38.11 … 38.44 tok/s | 26.14 ms | — |
| Ornith 1.5 35B-A3B, 4096p | **Optimized (`perf/metal-attend-gjoin-opt`)** | 491.73 tok/s | **41.62 tok/s** | 41.30 … 42.81 tok/s | **24.03 ms** | **+8.8% (-2.11 ms)** |
| Ornith 1.5 35B-A3B, 8192p | Baseline (`origin/main`) | 439.97 tok/s | 36.63 tok/s | 36.32 … 36.73 tok/s | 27.30 ms | — |
| Ornith 1.5 35B-A3B, 8192p | **Optimized (`perf/metal-attend-gjoin-opt`)** | 439.85 tok/s | **40.48 tok/s** | 39.95 … 40.52 tok/s | **24.70 ms** | **+10.5% (-2.60 ms)** |
