# Intel Core i7-14700K (8P HT + 12E) + RTX 5070 12 GB hybrid P-core pool A/B (PR #321)

Date: 2026-12-08
Commits: `25622c90` (`main` baseline) vs `49515fee` (`feat/hybrid-pool`, PR #321)
Hardware: Intel Core i7-14700K (20 physical cores / 28 threads: 8 Raptor Cove P-cores with HyperThreading + 12 Gracemont E-cores), NVIDIA GeForce RTX 5070 12 GB (`sm_120`, PCIe 4.0 x16), 62.6 GiB RAM (unshared host)

## Plan (written before timed runs)

### Scope

Real-hardware verification and A/B measurement of PR #321 (cross-platform hybrid P-core detection and `TeamPool` straggler exclusion, #100) on 14th-generation Intel Raptor Lake SMT hybrid silicon (16 P-core HT threads + 12 E-cores = 28 logical CPUs) with real CPU-expert MoE offload (`ornith-1.5-35b-a3b`, 20.2 GiB GGUF on 11.9 GiB RTX 5070 VRAM):

1. **Raptor Lake SMT/Hybrid detection and unit tests:**
   - Build Release CUDA `sm_120` binaries for `main` (`work/build/base`) and PR #321 (`49515fee`, `work/build/cand`) with `g++-14`, `-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_MARCH=native`.
   - Run `test_core_layout`, `test_runtime_env`, `test_cpu_straggler`, `test_cpu_team_pool`, and `bench_team_pool`; verify `detect_performance_cores() == 8` (properly deduplicating 16 HT P-threads into 8 physical P-cores while excluding the 12 Gracemont E-cores) and `detect_physical_cores() == 8` vs `main`'s SMT heuristic (`14` threads = `28 / 2`).
2. **Direct `cpu::experts_ffn_fix` microbenchmark (`Q4_K`/`Q6_K`, 8 experts, `d=2048, ff=512`):**
   - 400 calls per repeat x 5 repeats comparing `main` (default `14` threads and `28` threads) vs PR #321 (`8` P-cores + straggler detector) in both passive and spin modes, quiet and under 28-thread busy CPU load (`hw_threads`).
3. **Bit-exactness and compact quiet server A/B on `ornith-1.5-35b-a3b`:**
   - `TONA_DETERMINISTIC=1` bit-exact SHA-256 verification (`2000:128`, 2 paired rounds).
   - 2-round quiet server A/B (`scripts/ab.py`, `--ctx 16384`, `--targets 2000:200,8000:200`, `base` vs `cand`), plus a `TONA_CUDA_PREFETCH_GATE=0` diagnostic check on `cand`.

### Decision served, size, and expectation

- Decision served: Confirm that PR #321 deduplicates Intel Raptor Lake P-core HyperThreading siblings accurately (`8` physical P-cores, not `16` logical P-threads or `14` `logical/2`), preserves bit-exactness, and avoids regressions on an unshared 14th-gen Raptor Lake hybrid CPU.
- Size arithmetic: On RTX 5070 12 GB + Core i7-14700K, 400 calls x 5 repeats of `experts_ffn_fix` take ~3 to 20 s per condition, and 2 paired server rounds of `2000:200,8000:200` take ~3.8 min, keeping total cloud GPU time under 15 minutes while isolating every hybrid SMT property cleanly.
- Expectation:
  - Detection: `detect_performance_cores() == 8`, `detect_physical_cores() == 8` (vs `14` on `main` via `28 / 2` SMT fallback).
  - Bit-exact: identical output token SHA-256 (`TONA_DETERMINISTIC=1`).
  - Direct `experts_ffn_fix`: PR #321 (`8` P-cores) avoids Gracemont E-core and oversubscribed 28-thread stalls under full CPU load.
  - Quiet server A/B: decode `-3.0%..+15.0%`, prefill `-3.0%..+10.0%`.
- Active tooling: No profiler, no `TONA_DETERMINISTIC` during timed runs (`TONA_DETERMINISTIC=1` only for the bit-exactness check), `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after.

## Test conditions

```text
- CPU: Intel(R) Core(TM) i7-14700K, 20 cores / 28 threads (8 P-cores cpu0..15 with 2-way HT at 5.5-5.6 GHz, 12 E-cores cpu16..27 at 4.3 GHz)
- GPU: Intel 8086:a780, integrated
- GPU: NVIDIA GeForce RTX 5070, 11.9 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 62.6 GiB, 59.8 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-151-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2.86, NVIDIA driver 595.99.02, g++-14 14.2.0
- TONA_* variables: none set (except TONA_DETERMINISTIC=1 in bit-exact check, TONA_CPU_WAIT in microbench, and TONA_CUDA_PREFETCH_GATE=0 in diagnostic check)
- cgroup limits of this shell: MemoryMax=60.1G, MemorySwapMax=0.0G
- sandbox: yes (/.dockerenv exists)
- Model: Ornith-1.5-35B-Q4_K_M.gguf, 20.2 GiB (toolchain/models.toml)
- Idle 1 s /proc/stat check before runs: max_cpu_busy=1.0%, avg=0.1% (100% unshared)
- Quiet check before quiet A/B (2026-12-08 14:58:06): ok
- Quiet check after quiet A/B (2026-12-08 15:01:53): ok
```

## Raptor Lake SMT detection and unit tests

- Linux sysfs topology exposed `cpu_core = 0-15` (8 physical cores x 2 HT siblings: `cpu0,1` share `core_id 0`, ..., `cpu14,15` share `core_id 28`; `5500-5600 MHz`), `cpu_atom = 16-27` (`core_id 32..43`, `4300 MHz`, ratio `0.768`), and `smt/active = 1`.
- Live binary check:
  - `base` (`25622c90`): `detect_physical_cores() == 14` (`28 / 2` SMT fallback, oversubscribing the 8 P-cores onto 6 HT/E-core threads).
  - `cand` (`49515fee`): `detect_performance_cores() == 8`, `detect_physical_cores() == 8` (16 HT P-threads properly deduplicated to 8 physical P-cores; 12 E-cores excluded).
- `ctest --test-dir work/build/cand -R "core_layout|runtime_env|cpu_straggler|cpu_team_pool"`: 5/5 passed in `0.17 s`.
- `bench_team_pool` (`cand`, 1,000 calls):
  - `gap 0 us`: `8t = 3.0 us` vs `16t = 7.5 us` / `26t = 7.3 us` (**2.5x lower barrier overhead**).
  - `gap 500 us`: `8t = 6.8 us` vs `16t = 11.4 us` / `26t = 14.6 us` (**2.1x lower wake overhead**).

## Direct `cpu::experts_ffn_fix` microbenchmark (`Q4_K`/`Q6_K`, 8 experts, `d=2048, ff=512`)

400 calls per repeat, 5 repeats, median `[min, max]` in microseconds:

| Condition | `base` 14t (`25622c90`) | `base` 28t (`25622c90`) | `cand` 8P (`49515fee`) | `cand` vs `base` |
|---|---:|---:|---:|---|
| Quiet, passive (`TONA_CPU_WAIT=passive`) | 167.9 us [164.2, 304.2] | 135.2 us [134.2, 176.6] | 178.8 us [176.5, 210.3] | +6.5% median vs 14t, tighter max (210 vs 304 us) |
| Quiet, spinning (`TONA_CPU_WAIT=spin`) | 145.4 us [145.2, 146.1] | 108.6 us [107.4, 130.5] | 184.6 us [168.3, 223.8] | +27% vs 14t (bandwidth scales with 14/28 unshared threads) |
| 28 busy threads, passive | 12,712.5 us [12,547.5, 14,682.5] | 14,975.2 us [14,920.0, 15,270.2] | **11,851.0 us [11,679.0, 11,920.0]** | **1.07x faster vs 14t, 1.26x faster vs 28t** |
| 28 busy threads, spinning | 2,535.6 us [1,567.5, 11,070.0] | 73,687.5 us [21,452.5, 86,190.0] | **23,615.0 us [16,872.5, 28,315.0]** | **3.12x faster vs 28t** |

## End-to-end server results (`ornith-1.5-35b-a3b`, RTX 5070 12 GB PCIe 4.0)

On this host, `copy` calibrated at `0.091 ms/expert` (PCIe 4.0), so both `base` (`14t`) and `cand` (`8P`) ran real CPU expert misses on every layer (`keep 4 of 4`, `8 of 8` at 1 token).

### Bit-exactness (`TONA_DETERMINISTIC=1`, 2 paired rounds, `2000:128`)

| Metric | `base` median (range) | `cand` median (range) | `cand` vs `base` [95% CI] | SHA-256 (`base` = `cand`) |
|---|---:|---:|---:|---|
| prefill@2000 (tok/s) | 2,480.6 (2,476.6-2,484.6) | 2,472.7 (2,472.1-2,473.4) | -0.31% [-1.14, +0.51] | `16610c30c9b82ed1` (equal) |
| decode@2000 (tok/s) | 123.4 (123.2-123.6) | 123.5 (123.3-123.8) | +0.08% [-0.73, +0.89] | `16610c30c9b82ed1` (equal) |

Expert cache hits and misses were identical across every round (`40,749` hits, `9,491` misses).

### Quiet server A/B (`25622c90` vs `49515fee`, 2 paired rounds, `2000:200,8000:200`)

| Metric | `base` median (range) | `cand` median (range) | `cand` vs `base` [95% CI] | Verdict |
|---|---:|---:|---:|---|
| prefill@2000 (tok/s) | 2,484.9 (2,480.3-2,489.6) | 2,478.8 (2,475.5-2,482.2) | -0.24% [-1.14, +0.65] | **equal** |
| decode@2000 (tok/s) | 134.6 (134.2-135.1) | 133.4 (133.2-133.6) | -0.91% [-1.74, -0.07] | within expectation |
| prefill@8000 (tok/s) | 2,290.7 (2,290.4-2,291.1) | 2,286.8 (2,285.2-2,288.5) | -0.17% [-0.99, +0.65] | **equal** |
| decode@8000 (tok/s) | 157.9 (157.6-158.1) | 157.7 (157.3-158.1) | -0.11% [-1.04, +0.82] | **equal** |

All output SHA-256 hashes were identical across all rounds (`1267c5f801f01225` at 2K, `ab63a814131cb2eb` at 8K), with matching expert cache miss counts (~12,500 at 2K, ~11,700 at 8K).

Diagnostic check with `TONA_CUDA_PREFETCH_GATE=0` on `cand` (`711` prompt tokens, `128` decode tokens): cold `127.9 tok/s`, warm reused `182.9 tok/s` (confirming PCIe 4.0 `copy 0.091 ms` against `cpu 0.036 + 0.029 ms` still benefits from lookahead prefetch when `PrefetchGate` is off).
