# RTX 4090 24 GB CUDA final 6-model benchmark sweep

Date: 2026-12-07
Branch: `fix/cuda-bolt-long-nan-and-wave5` (combined `origin/main` `f2c3c71a` + Wave 5 `ik_gemm.h` + CUDA resident/borrow planner fix, `sm_89`)
Hardware: RTX 4090 24 GB (`sm_89`), 24 GB resident and `TONA_VRAM_GB=12` offload profiles

## Plan (written before timed runs)

### Scope

One clean, quiet, authoritative RTX 4090 CUDA benchmark sweep covering all 6 cached launch models on the final combined binary (`cuda89`):

1. **24 GB resident (all 6 models):**
   - `ornith-1.5-35b-a3b` (`Q4_K_M`, embedded MTP)
   - `qwen4-35b-a3b` (`Q4_K_M` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`)
   - `nemotron-bolt-74b-a9b-24gb` (24 GB quant + `LiLiCorr` DFlash drafter)
   - `kolibri-1.1-iq2_xs` (`IQ2_XS-GSQ-RCO-2.25bpw`, no drafter)
   - `inkling-2-mini-iq3_s` (`GSQ-RCO-IQ3_S` + `dspark-Inkling-2-Mini-Q8_0.gguf`)
   - `ministral-3-14b` (`Q4_K_M`, no drafter)
   - For each model:
     - `tona-cuda-bench` (`3` quiet runs each, reporting median and `[min, max]`):
       - `4096p` prefill (`--prefill-rounds 1`, cold + warm) + `w=1,4` decode (`--ctx 4608 --gen 64 --widths 1,4`; plus `w=8` for Bolt 74B).
       - `16384p` prefill (`--prefill-rounds 1`, cold + warm) + `w=1,4` decode (`--ctx 16640 --gen 64 --widths 1,4`; `w=1,4,8` for Bolt 74B).
     - Real end-to-end server decode via `tona-server --ctx 16384 --backend cuda` + `scripts/bench-openai.py` (`3` runs per prompt: `csv`, `rust`, `explain`, `long` ~13K code tokens, capturing load time, reported VRAM, and `nvidia-smi` memory used).
2. **`TONA_VRAM_GB=12` (12 GB VRAM cap):**
   - Models: `ornith-1.5-35b-a3b`, `ministral-3-14b`, `inkling-2-mini-iq3_s` (with `#472` loop-core-first placement + Wave 5 `ik_gemm.h`), `qwen4-35b-a3b`.
   - For each model:
     - `tona-cuda-bench` (`3` quiet runs): `4096p` prefill (`--prefill-rounds 1`) + `w=1,4` decode (`--ctx 4608 --gen 64 --widths 1,4`).
     - Real end-to-end server decode via `tona-server --ctx 16384 --backend cuda` + `scripts/bench-openai.py` (`3` runs: `csv`, `rust`, `explain` with default drafter, capturing load time and VRAM used).
3. **Bolt 74B long-context NaN root-cause verification and agent health:**
   - Verify 0 NaNs and bit-identical 13,209-token output (`TONA_DETERMINISTIC=1`) across Bolt resident, Bolt + LiLiCorr (`host_embd`), and Bolt + LiLiCorr (`TONA_CUDA_HOST_EMBD=0` offload).
   - Run `scripts/verify_agent_health.py` (`TONA_DETERMINISTIC=1`, `--ctx 16384`) on Bolt 74B + LiLiCorr, Ornith 1.5, Qwen4-35B-A3B + MTP, and Kolibri 1.1.

### Decision served, size, and expectation

- **Decision served:** Produce complete, reproducible 24 GB and 12 GB RTX 4090 numbers (raw decode, prefill, end-to-end speculated decode, load time, VRAM) for `README.md`, `BENCHMARKS.md`, and `docs/hardware/`, and verify the Bolt 74B resident/borrow fix.
- **Size arithmetic:** Prior RTX 4090 resident sweeps show <= 0.5% spread across quiet runs, and 12 GB offload sweeps show <= 1.5% spread. `3` quiet runs per configuration yield median and `[min, max]` spread tightly enough for documentation tables.
- **Active tooling:** No profiler, no `TONA_DETERMINISTIC`, no debug logging during timed runs; `TONA_DETERMINISTIC=1` used only for parity and agent-health verification; `hw_report.py` and `quiet_check.py` recorded before and after.

## Test conditions

### Full 6-model sweep before/after

```text
- CPU: Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz, 8 cores / 16 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 47.0 GiB, 44.4 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-151-generic (x86_64)
- Driver and toolkit: nvcc 13.3, NVIDIA driver 610.57.04
- TONA_* variables: none set
- cgroup limits of this shell: MemoryMax=45.1G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 0.31, 1.4, 3.05
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.15 GiB
- sandbox: yes (/.dockerenv exists)
- Quiet check (2026-12-07 01:48:46): ok
- Quiet check after (2026-12-07 02:27:46): warning (15 pages/s host swap in container while 44.4 GiB RAM free)
```

### Combined `main` + Wave 5 + Bolt-fix re-run (Bolt 74B + LiLiCorr & post-#472 Inkling 12 GB)

```text
- CPU: Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz, 8 cores / 16 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 47.0 GiB, 44.8 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-151-generic (x86_64)
- Driver and toolkit: nvcc 13.3, NVIDIA driver 610.57.04
- TONA_* variables: none set
- cgroup limits of this shell: MemoryMax=45.1G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 1.17, 4.0, 4.75
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.17 GiB
- sandbox: yes (/.dockerenv exists)
- Quiet check before (2026-12-07 03:03:13): ok
- Quiet check after (2026-12-07 03:08:16): warning (1 page/s host swap in container while 44.8 GiB RAM free)
```

## Results: 24 GB resident (all 6 models)

### Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64 --prefill-rounds 1`, 3 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 11,200 [11,186, 11,200] | 10,958 | 240.76 [240.63, 240.94] | 589.83 [588.79, 590.42] | - |
| Qwen4-35B-A3B (`Q4_K_M`) | 6,517 [6,500, 6,520] | 5,706 | 156.52 [156.40, 156.53] | 436.62 [435.63, 436.94] | - |
| Nemotron Bolt 74B-A9B (24 GB) | 5,820 [5,813, 5,838] | 5,723 | 131.96 [131.90, 131.98] | 394.89 [394.68, 395.44] | 650.26 [648.61, 651.19] |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 4,867 [4,856, 4,879] | 4,932 | 163.19 [163.14, 163.32] | 498.57 [498.03, 498.65] | - |
| Inkling 2 Mini (`IQ3_S`) | 6,551 [6,527, 6,655] | 3,146 | 141.79 [141.74, 141.91] | 312.46 [311.96, 312.58] | - |
| Ministral 3 14B (`Q4_K_M`) | 6,088 [6,084, 6,141] | 6,019 | 90.83 [90.83, 90.84] | 304.97 [304.62, 305.90] | - |

### Raw `tona-cuda-bench` (`16384p`, `--ctx 16640 --gen 64 --prefill-rounds 1`, 3 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 10,148 [10,138, 10,158] | 10,173 | 215.91 [215.82, 216.12] | 483.08 [480.26, 484.05] | - |
| Qwen4-35B-A3B (`Q4_K_M`) | 6,097 [6,088, 6,099] | 5,855 | 152.03 [151.93, 152.11] | 408.81 [408.74, 409.09] | - |
| Nemotron Bolt 74B-A9B (24 GB) | 5,632 [5,631, 5,635] | 5,618 | 127.35 [127.35, 127.37] | 361.83 [361.29, 361.92] | 572.56 [572.25, 572.89] |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 4,377 [4,374, 4,379] | 4,388 | 151.34 [151.27, 151.55] | 469.37 [464.01, 470.47] | - |
| Inkling 2 Mini (`IQ3_S`) | 6,275 [6,275, 6,276] | 4,980 | 133.20 [133.06, 133.23] | 280.86 [280.33, 281.40] | - |
| Ministral 3 14B (`Q4_K_M`) | 5,162 [5,162, 5,167] | 5,144 | 70.37 [70.37, 70.42] | 233.82 [233.05, 234.04] | - |

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, 3 runs)

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | `long` prefill (tok/s) | `long` decode (tok/s) | VRAM reported / peak `nvidia-smi` | Cold load (s) |
|---|---:|---:|---:|---:|---:|---|---:|
| Ornith 1.5 (embedded MTP) | 404.2 [369.3, 404.8] | 390.8 [390.6, 390.9] | 329.9 [323.0, 330.0] | 8,980 [8,958, 10,074] (13,373 tok) | 293.2 [281.3, 298.8] | 22.63 GB / 22,186 MiB (256/256) | 56.8 |
| Qwen4-35B-A3B (`mtp-Q8_0`) | 265.8 [234.9, 266.1] | 269.2 [240.6, 269.7] | 227.7 [201.7, 228.3] | 5,488 [3,326, 5,493] (13,384 tok) | 192.1 [192.1, 200.2] | 23.25 GB / 22,688 MiB (256/256) | 53.1 |
| Bolt 74B (`LiLiCorr`, fixed) | 373.5 [359.9, 373.7] | 333.3 [333.2, 333.4] | 239.4 [236.7, 239.4] | 5,173 [5,167, 5,442] (13,209 tok) | 187.0 [176.9, 206.5] | 23.82 GB / 23,324 MiB (496/496, 0.6 GB pinned) | 54.1 |
| Kolibri 1.1 (history spec) | 309.6 [305.5, 309.8] | 309.9 [309.9, 310.0] | 310.0 [310.0, 310.1] | 4,450 [4,448, 4,523] (12,792 tok) | 314.1 [256.2, 442.7] | 21.66 GB / 21,118 MiB (384/384) | 47.8 |
| Inkling 2 Mini (`DSpark`) | 154.7 [142.0, 155.3] | 172.5 [167.4, 172.7] | 159.8 [153.8, 159.8] | 4,275 [3,811, 4,304] (14,926 tok) | 148.5 [144.5, 148.9] | 12.71 GB / 14,464 MiB (128/128) | 26.5 |
| Ministral 3 14B (none) | 99.2 [96.9, 99.2] | 106.5 [105.2, 106.5] | 99.7 [97.9, 99.7] | 3,570 [3,567, 4,714] (13,196 tok) | 73.8 [73.4, 80.5] | 11.30 GB / 11,184 MiB (dense) | 18.9 |

Cold load times reflect cold OS page cache reads from the container volume; warm page cache loads take `1.4-12.9 s`.

## Results: `TONA_VRAM_GB=12` (12 GB VRAM cap, 4 models)

### Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64 --prefill-rounds 1`, 3 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Placement / hits |
|---|---:|---:|---:|---:|---|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 637 [636, 637] | 635 | 158.34 [158.14, 158.47] | 335.35 [309.94, 336.41] | LRU 96.4% hits |
| Qwen4-35B-A3B (`Q4_K_M`) | 2,998 [2,985, 3,053] | 1,619 | 106.64 [106.61, 112.63] | 216.66 [216.27, 245.21] | LRU 95.1% hits |
| Ministral 3 14B (`Q4_K_M`) | 5,504 [5,502, 5,512] | 5,388 | 90.93 [90.93, 90.94] | 306.31 [306.26, 306.48] | 100% resident |
| Inkling 2 Mini (`IQ3_S`, post-#472 + Wave 5) | 735 [732, 740] | 710 | 94.34 [93.77, 94.50] | 148.57 [147.95, 148.79] | core 128/128, outer 90/128 |

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, 3 runs)

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | VRAM reported / peak `nvidia-smi` | Slots / pinned | Warm load (s) |
|---|---:|---:|---:|---|---|---:|
| Ornith 1.5 (embedded MTP) | 134.2 [103.9, 134.8] | 121.1 [111.2, 125.9] | 169.4 [118.3, 169.9] | 11.97 GB / 12,220 MiB | 123/256, 19.8 GB pinned | 12.5 |
| Qwen4-35B-A3B (`mtp-Q8_0`) | 135.3 [118.1, 136.5] | 145.5 [135.2, 147.0] | 144.6 [85.9, 144.7] | 11.86 GB / 11,922 MiB | 106/256, 18.7 GB pinned | 12.9 |
| Ministral 3 14B (none) | 99.2 [98.6, 99.3] | 106.5 [106.0, 106.5] | 99.6 [98.9, 99.7] | 10.65 GB / 10,564 MiB | dense, 0.0 GB pinned | 1.4 |
| Inkling 2 Mini (`DSpark`, post-#472 + Wave 5) | 32.1 [31.7, 32.1] | 30.7 [30.7, 30.8] | 29.0 [28.9, 29.0] | 10.93 GB / 11,316 MiB | core 128/128, outer 90/128, 1.3 GB pinned | 5.8 |

Compared to pre-#472 uniform `110/128` placement on the same 12 GB cap, post-#472 loop-core-first placement + Wave 5 `ik_gemm.h` improved Inkling 2 Mini 4K warm prefill from `475 -> 735 tok/s` (+54.7%), raw decode `w=1` `59.01 -> 94.34` (+59.9%), `w=4` `75.76 -> 148.57` (+96.1%), and E2E `DSpark` decode from `13.6-16.6 -> 29.0-32.1 tok/s` (+93% to +113%).

## Bolt 74B long-context NaN root-cause fix and verification

- **Root cause:** On RTX 4090 24 GB with `--dflash LiLiCorr`, `try_plan_resident()` failed because `tok_embd` (0.6 GB) + dedicated `prefill_pool_bytes` slightly exceeded `usable_vram_bytes` (and `try_plan_resident()` previously only tried `host_embd` when `mtp_b > 0`). In the offload fallback (`nh_plan.h`, and identically in `plan.h` and `q4_plan.h`), `plan_host_tier()` moved `tok_embd` to host RAM so all experts fit (`slots == n_expert`), `nh_try_borrow()` still set `borrow_prefill_scratch = true`, and `nh_finalize_residency()` set `resident = true`. Because `resident == true` omits `offload_` and skips `pin_host_experts()`, the first chunked prefill (`n >= 64`) overwrote tail MoE expert weights in `borrow_arena_` with prefill scratch floats and executed tail layers on corrupted weights, producing 131,072 NaN target logits (and 917,504 NaN LiLiCorr logits) and `<unk>` output permanently.
- **Fix:**
  1. Generalized `try_plan_resident()` (`plan.h`) so `host_embd` is attempted whenever all-VRAM resident fails and mapped host RAM has headroom (not only for `mtp_b > 0`), keeping Bolt 74B + LiLiCorr 100% resident with dedicated prefill scratch on 24 GB.
  2. Enforced `!(resident && borrow_prefill_scratch)` across all three CUDA planners (`nh_plan.h`, `plan.h`, `q4_plan.h`) and added defense-in-depth `plan.resident` guards in `alloc_borrow_arena()` (`nh_weights.cu`, `weights.cu`, `q4_weights.cu`).
  3. Added regression tests sweeping the tight resident/offload VRAM boundary for Bolt, Ornith, and Qwen4 (`engine/backends/cuda/tests/test_cuda_plan_nh.h`).
- **Verification (`TONA_DETERMINISTIC=1`, 13,209-token `long` prompt, `--ctx 16384`):**
  - Bolt NO dflash (resident, 496 slots, 23.28 GB): 0 warnings, output SHA-256 `2eeea19f70b3e90b`
  - Bolt + LiLiCorr (default, resident + `host_embd`, 496 slots, 23.82 GB): 0 warnings, output SHA-256 `2eeea19f70b3e90b` (exact match)
  - Bolt + LiLiCorr (`TONA_CUDA_HOST_EMBD=0`, offload 235 slots + dedicated scratch, 24.03 GB): 0 warnings, output SHA-256 `2eeea19f70b3e90b` (exact match)
  - All 3 timed `long` runs with LiLiCorr logged 0 NaN warnings.
  - Unit tests passed: `test_cuda_plan`, `test_cuda_lilicorr`, `test_cuda_ik_gemm`.

## Agent health verification (`scripts/verify_agent_health.py`, `TONA_DETERMINISTIC=1`, `--ctx 16384`)

| Model | `long_gen` | `tool_antistall` | `cache_parity` | Notes |
|---|---|---|---|---|
| Bolt 74B + LiLiCorr | PASS | PASS | PASS | 0 warnings |
| Ornith 1.5 | PASS | PASS | PASS | 0 warnings |
| Qwen4-35B-A3B + MTP | FAIL (false positive) | PASS | PASS | `16-gram repeated 4x` on box-drawing rule `'─ ─ ─ ...'` in ASCII diagram |
| Kolibri 1.1 | PASS | PASS | FAIL (`[0, 0, 0]` cache hits) | Follow-up: turn-2/3 prefix cache miss on Kolibri Anthropic messages |
