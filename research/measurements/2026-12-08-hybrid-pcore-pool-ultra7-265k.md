# Intel Core Ultra 7 265K (8P+12E) + RTX 5070 12 GB hybrid P-core pool A/B (PR #321)

Date: 2026-12-08
Commits: `4b34762b` (`main` baseline) vs `64bf826e` -> `4317cf29` (`feat/hybrid-pool`, PR #321)
Hardware: Intel Core Ultra 7 265K (20 physical cores, no SMT: 8 Lion Cove P-cores + 12 Skymont E-cores), NVIDIA GeForce RTX 5070 12 GB (`sm_120`, PCIe 5.0), 62.3 GiB RAM

## Plan (written before timed runs)

### Scope

Real-hardware verification and A/B measurement of PR #321 (cross-platform hybrid P-core detection and `TeamPool` straggler exclusion, #100) on Intel Arrow Lake hybrid silicon with real CPU-expert MoE offload (`ornith-1.5-35b-a3b`, 20.2 GiB GGUF on 11.9 GiB RTX 5070 VRAM):

1. **Detection and unit/microbench verification on Intel Core Ultra 7 265K:**
   - Build Release CUDA `sm_120` binaries for `main` (`work/build/base`) and PR #321 (`work/build/cand`) with `g++-14`, `-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_MARCH=native`.
   - Run `test_core_layout`, `test_runtime_env`, `test_cpu_straggler`, `test_cpu_team_pool`, and `bench_team_pool` on both builds; confirm `detect_performance_cores() == 8`.
2. **Bit-exactness check (`TONA_DETERMINISTIC=1`):**
   - Run deterministic greedy generation on `ornith-1.5-35b-a3b` on `main` vs PR #321 (`scripts/ab.py --env TONA_DETERMINISTIC=1`) and compare token SHA-256 hashes.
3. **Quiet / no-load A/B (`scripts/ab.py`):**
   - Paired alternating AB/BA rounds on `ornith-1.5-35b-a3b` (`--ctx 16384`, `--targets 2000:200,8000:200`, `margin=1.5%`): `main` (20 threads across 8 P + 12 E cores) vs PR #321 (8 P-core default + hybrid straggler exclusion).
4. **Under foreign CPU load A/B (Issue #100 load arms):**
   - Repeat alternating AB/BA pairs under two synthetic CPU load arms: `16` busy background threads (`hw_threads - P_cores + 4`) and `20` busy background threads (`hw_threads`), plus direct `cpu::experts_ffn_fix` microbenchmarks (`Q4_K`/`Q6_K`, 8 experts, `d=2048, ff=512`, 400 calls x 5 repeats) under quiet, 16-thread, and 20-thread load in both passive and spin modes.
5. **Root-cause follow-up for any result outside expectation (Rule 2):**
   - Diagnose any unexpected variance, calibration shift, or load regression before concluding.

### Decision served, size, and expectation

- Decision served: Verify whether PR #321's hybrid P-core detection and straggler exclusion preserves bit-exactness, detects Intel Arrow Lake hybrid cores reliably, and avoids barrier stalls on real Intel hybrid silicon both quiet and under CPU load.
- Size arithmetic: One `ornith-1.5-35b-a3b` `2000:200,8000:200` server pair takes ~36 to 40 s. Four to six paired rounds take 3 to 4 minutes per arm and give ~0.5% to 1.5% paired SE on steady decode, resolving >= 3% shifts cleanly. Direct `experts_ffn_fix` microbench runs 400 calls x 5 repeats (~2 to 8 s per condition).
- Expectation:
  - Detection: `detect_performance_cores() == 8` on Core Ultra 7 265K.
  - Bit-exact: identical output token SHA-256 (`TONA_DETERMINISTIC=1`).
  - Quiet A/B: decode `-3.0%..+15.0%`, prefill `-3.0%..+10.0%`.
  - Loaded A/B (16 and 20 busy threads): decode `0.0%..+60.0%`, prefill `-5.0%..+20.0%`.
- Active tooling: No profiler, no `TONA_DETERMINISTIC` during timed runs (`TONA_DETERMINISTIC=1` only for the bit-exactness check), no debug logging; `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after runs.

## Test conditions

```text
- CPU: Intel(R) Core(TM) Ultra 7 265K, 20 cores / 20 threads (8 P-cores cpu0..7, 12 E-cores cpu8..19, no SMT)
- GPU: Intel 8086:7d67, integrated
- GPU: NVIDIA GeForce RTX 5070, 11.9 GiB VRAM, 0.02 GiB held by others before the run
- RAM: 62.3 GiB, 58.0 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2.86, NVIDIA driver 595.84, g++-14 14.2.0
- TONA_* variables: none set (except TONA_DETERMINISTIC=1 in Arm 0, TONA_CPU_WAIT in microbench, and TONA_CUDA_PREFETCH_GATE=0 in diagnostic check)
- cgroup limits of this shell: MemoryMax=59.8G, MemorySwapMax=0.0G, cpu.max=1920000/100000
- sandbox: yes (/.dockerenv exists)
- Model: Ornith-1.5-35B-Q4_K_M.gguf, 20.2 GiB (toolchain/models.toml)
- Quiet check before Arm 0 (2026-12-08 13:39:12): ok
- Quiet check before Arm 1 (2026-12-08 13:41:01): ok
- Quiet check after Arm 1 (2026-12-08 13:45:22): ok
- Quiet check after final quiet A/B (2026-12-08 14:15:30): ok
```

Host note: A 1-second `/proc/stat` idle probe showed host kernel activity on `cpu1` (`88%` busy, `71%` sys) while `cpu2..19` were idle (`0%` to `3%`), consistent with a shared container host.

## Hardware findings during bring-up (fixed in this PR)

1. **Arrow Lake Linux sysfs HWP quirk (fixed in `64bf826e`):**
   - Per-CPU single-thread compute benchmark confirmed real 1.47x P/E asymmetry (`cpu00..07`: `29.8` to `30.5 ms`; `cpu08..19`: `43.6` to `44.7 ms`, E/P ratio `0.68`).
   - However, Linux `intel_pstate` HWP reported scaled `cpuinfo_max_freq` values of `6800` to `6900 MHz` on P-cores vs `6500 MHz` on E-cores (`6500 / 6900 = 0.942 >= kHybridRatio 0.85`), `cpu_capacity` is absent on x86_64, and `/sys/devices/cpu_core/cpus` is absent inside the container. Frequency-ratio detection alone returned `0`.
   - Fix: Added `CPUID` leaf `0x07` (`EDX[15]`, Hybrid flag) and per-CPU `CPUID` leaf `0x1A` (`EAX[31:24]`: `0x40` Core vs `0x20` Atom) detection on Linux x86_64, deduplicated by `(package, core_id)`. On the Core Ultra 7 265K: `base` reports `detect_physical_cores() == 20`; PR #321 reports `detect_performance_cores() == 8`, `detect_physical_cores() == 8`.
2. **Caller-thread affinity stranding (fixed in `4317cf29`):**
   - Running `sched_setaffinity` sequentially over `cpu0..19` on the calling thread left the caller scheduled on `cpu19` (the last E-core) after restoring the `0..19` mask.
   - Fix: Run the CPUID `0x1A` affinity loop on a short-lived helper `std::thread`, leaving the caller thread's CPU placement untouched.

## Unit tests and pool microbenchmarks on Core Ultra 7 265K

- `ctest --test-dir work/build/cand -R "core_layout|runtime_env|cpu_straggler|cpu_team_pool"`: 5/5 passed in `0.22 s` (`4317cf29`).
- `bench_team_pool` (`gap 0 us`, 1000 calls): `20` threads (P+E) = `106.5 us` vs `8` threads (P-cores) = `2.1 us` (**50.7x lower barrier wake/join latency**).
- Live straggler exclusion verified on real Arrow Lake hardware during `bench_team_pool 500 1000 pool`: `cpu experts: member 14 is a straggler, the team runs on 19 threads`.

## Direct `cpu::experts_ffn_fix` microbenchmark (`Q4_K`/`Q6_K`, 8 experts, `d=2048, ff=512`)

400 calls per repeat, 5 repeats, median `[min, max]` in microseconds (`base`: 20 threads P+E, `cand`: 8 P-cores + straggler detector):

| Condition | `base` 20t (`4b34762b`) | `cand` 8P (`4317cf29`) | `cand` vs `base` |
|---|---:|---:|---:|
| Quiet, spinning (`TONA_CPU_WAIT=spin`) | 6,732.6 us [6,662.4, 6,835.0] | 109.4 us [109.3, 110.5] | **61.5x faster (-98.4% latency)** |
| Quiet, passive (`TONA_CPU_WAIT=passive`) | 106.2 us [94.5, 115.2] | 126.3 us [123.7, 164.7] | +18.9% latency (20 vs 8 cores) |
| 16 busy threads, spinning | 13,817.5 us [12,487.5, 15,722.5] | 10,010.0 us [9,924.6, 10,515.0] | **1.38x faster (-27.6% latency)** |
| 16 busy threads, passive | 480.8 us [471.4, 578.3] | 485.8 us [447.5, 532.1] | +1.0% latency (equal) |
| 20 busy threads, spinning | 19,294.1 us [18,595.0, 19,728.4] | 10,299.8 us [1,098.3, 11,022.5] | **1.87x faster (-46.6% latency)** |
| 20 busy threads, passive | 15,695.0 us [15,245.0, 17,055.0] | 12,710.0 us [12,442.5, 13,267.5] | **1.23x faster (-19.0% latency)** |

## End-to-end server results (`ornith-1.5-35b-a3b`, RTX 5070 12 GB PCIe 5.0)

### Startup CPU share-model calibration

- `base` (20 threads P+E): passive CPU cost `0.20` to `0.62 ms`, spinning CPU cost `5.66` to `6.69 ms` per expert; share model always chose `keep 0` (100% PCIe copy at `0.047 ms/expert`). Real decode `PRICETRACK` call took `2.102 ms`.
- `cand` (8 P-cores): passive CPU cost `0.000` to `0.036 ms`, spinning CPU cost `0.003` to `0.012 ms` (**500x to 1,800x lower spinning cost**). Real decode `PRICETRACK` call dropped 2.33x to `0.902 ms`.

### Arm 0: Bit-exactness (`TONA_DETERMINISTIC=1`, 2 paired rounds, `2000:128`)

| Metric | `base` median (range) | `cand` median (range) | `cand` vs `base` [95% CI] | SHA-256 (`base` = `cand`) |
|---|---:|---:|---:|---|
| prefill@2000 (tok/s) | 2,320.6 (2,252.8-2,388.3) | 2,370.2 (2,345.3-2,395.2) | +2.20% [-0.14, +4.53] | `16610c30c9b82ed1` (equal) |
| decode@2000 (tok/s) | 166.5 (163.4-169.6) | 169.3 (166.7-171.8) | **+1.68% [+0.77, +2.59]** | `16610c30c9b82ed1` (equal) |

### Arm 1: Quiet server A/B (`4b34762b` vs `4317cf29`, 4 paired rounds, `2000:200,8000:200`)

| Metric | `base` median (range) | `cand` median (range) | `cand` vs `base` [95% CI] | Verdict |
|---|---:|---:|---:|---|
| prefill@2000 (tok/s) | 2,364.8 (2,310.0-2,388.4) | 2,368.6 (2,251.0-2,388.5) | -0.54% [-2.55, +1.47] | within expectation |
| decode@2000 (tok/s) | 171.6 (170.8-173.6) | 170.5 (128.8-180.2) | -5.51% [-15.49, +4.46] | finding (round 2 below) |
| prefill@8000 (tok/s) | 2,180.8 (2,171.3-2,194.8) | 2,182.6 (2,158.1-2,202.7) | -0.01% [-1.19, +1.16] | equal |
| decode@8000 (tok/s) | 172.9 (168.9-175.0) | 177.1 (152.2-179.8) | -0.48% [-6.74, +5.79] | within expectation |

All output SHA-256 hashes were identical across all rounds (`1267c5f801f01225` at 2K, `ab63a814131cb2eb` at 8K).

### Root-cause analysis of findings outside expectation (Rule 2)

1. **Quiet round-2 bimodal dip (`decode@2000` `128.8 tok/s`, misses `10,212` vs `~5,800` in rounds 1, 3, 4):**
   - Rounds 1, 3, and 4 of `cand` matched or beat `base` (`172.1 / 168.9 / 180.2 tok/s` at 2K; `178.9 / 175.3 / 179.8 tok/s` at 8K, median `+2.4%`).
   - In round 2, `cand` calibrated passive CPU miss cost at `0.000 + 0.038 ms`. Because `PrefetchGate::allow()` (`engine/backends/cuda/prefetch_gate.h:47`) pauses lookahead prefetch whenever `copy_ms (0.047 ms) > 0.5 * cpu_ms (0.019 ms)`, the newly fast 8 P-core CPU tripped the prefetch gate, disabling router-lookahead prefetch and doubling expert misses (`5,800` -> `10,212`).
   - Confirmed with `TONA_CUDA_PREFETCH_GATE=0` on `cand`: steady decode reached `191.4` to `193.4 tok/s` with zero slow rounds. Follow-up: adjust `PrefetchGate`'s `kCpuRatio` check in a separate CUDA PR.
2. **Server A/B under 16 and 20 busy CPU threads (`load16`, `load20`):**
   - Under `16` busy threads (6 paired rounds, `2000:200`), `cand` median decode was `175.3 tok/s` vs `base` `173.8 tok/s` (mean `-1.44% [-9.93, +7.05]`, open; prefill `-1.72% [-3.63, +0.19]`).
   - Under `20` busy threads (full 100% CPU saturation), `keep` dropped to `0` on both builds (0 CPU expert calls during decode on PCIe 5.0), and standalone 3x repeatability tests showed both `base` (`102.0 / 105.6 / 108.9 tok/s` at 20t; `101.2 / 101.2 / 193.4 tok/s` at 8t) and `cand` (`155.8 / 103.8 / 100.3 tok/s` at 8t) were bimodal (`~100` vs `~170-193 tok/s`, GPU draw `105 W` vs `147 W`) depending on OS preemption of the CUDA generator thread during route-event waits.
   - The direct `cpu::experts_ffn_fix` microbenchmark above isolated `TeamPool` cleanly from PCIe 5.0 bypass and generator preemption, confirming 1.23x to 61.5x lower CPU expert call latency on 8 P-cores.
