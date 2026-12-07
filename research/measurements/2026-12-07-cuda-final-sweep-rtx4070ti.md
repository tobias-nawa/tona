# RTX 4070 Ti 12 GB VRAM / 32 GB RAM CUDA 6-model launch sweep and 12 GB fixes

Date: 2026-12-07
Commit: `c31e529` (`main` baseline) + `fix/cuda-12gb-kolibri-inkling-prefill` (IQ1_M CPU experts, Inkling deterministic prefill cache parity, 12 GB `choose_prefill_chunk` 2048 threshold)
Hardware: NVIDIA GeForce RTX 4070 Ti 12 GB (`sm_89`, 12,282 MiB VRAM, 285 W power cap, PCIe 4.0 x8 active link), AMD Ryzen 5 5600X (6 cores / 12 threads, AVX2), 32 GB RAM budget (`TONA_RAM_GB=32` on a 62.7 GiB host)

## Plan (written before timed runs)

### Scope

Real-hardware 12 GB VRAM and 32 GB RAM (`TONA_RAM_GB=32`) CUDA verification and benchmark sweep across all 6 launch models in two disk-safe batches on a 150 GB volume, followed by targeted fixes and post-fix re-verification:

1. **Preflight and unit/device verification:**
   - Clean Release CUDA `sm_89` build (`cmake -S engine -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=89 -DTONA_MARCH=native -DCMAKE_CXX_FLAGS="-Wno-stringop-overflow"` for GCC 13.3).
   - Run `ctest --test-dir build-cuda -L unit --output-on-failure` and `ctest --test-dir build-cuda -R cuda --output-on-failure`.
2. **Batch A (4 models, ~65 GB on disk):**
   - `ministral-3-14b` (`Q4_K_M`, 8.2 GB, dense resident, no drafter)
   - `inkling-2-mini-iq3_s` (`GSQ-RCO-IQ3_S`, 11.4 GB + `dspark-Inkling-2-Mini-Q8_0.gguf`, 0.5 GB) + `scripts/verify_agent_health.py`
   - `ornith-1.5-35b-a3b` (`Q4_K_M`, 21.7 GB, embedded MTP, shipped expert profile) + `scripts/verify_agent_health.py`
   - `nemotron-bolt-74b-a9b-24gb` (22.0 GB + `LiLiCorr` DFlash 1.0 GB, shipped expert profile)
3. **Batch B (2 models, ~56 GB on disk, after removing Batch A `.gguf` files):**
   - `kolibri-1.1-iq2_xs` (`IQ2_XS-GSQ-RCO-2.25bpw`, 21.3 GB, no external drafter) + `scripts/verify_agent_health.py`
   - `qwen4-35b-a3b` (`Q4_K_M`, 32.9 GB + `mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB, shipped expert profile, `TONA_RAM_GB=32`) + `scripts/verify_agent_health.py`
4. **Metrics per model:**
   - Raw 4K warm prefill and decode: `tona-cuda-bench --prompt 4096 --ctx 4608 --gen 64 --widths 1,4` (plus `w=8` for Bolt 74B) `--prefill-rounds 5` (1 cold + 5 warm rounds, reporting 5-round warm median and `[min, max]`).
   - Live end-to-end server decode: `tona-server --backend cuda --ctx 16384` with default drafter and shipped expert profile + `scripts/bench-openai.py` (`5` runs each on `csv`, `rust`, `explain`, reporting median and `[min, max]`, tokens/pass, Tona-reported VRAM, peak `nvidia-smi` MiB, residency/offload split, pinned RAM, `VmHWM`/`RssAnon`, and load time).

### Decision served, size, and expectation

- **Decision served:** Validate real-hardware 12 GB VRAM + 32 GB RAM behavior across all 6 launch models, fix any 12 GB CUDA defects uncovered, and publish authoritative RTX 4070 Ti numbers.
- **Size and cost:** 5 warm prefill rounds and 5 E2E server runs per prompt keep steady-state spread below 1.5% on a quiet GPU while completing all 6 models plus agent-health checks in ~15 minutes of GPU time (plus ~10 minutes for post-fix re-verification of Kolibri 1.1, Inkling 2 Mini, Ornith 1.5, and Nemotron Bolt 74B).
- **Expectation:**
  - `ministral-3-14b`: 100% resident dense under 11 GB VRAM, ~50-60 tok/s decode, ~2,500-3,000 tok/s 4K prefill.
  - `inkling-2-mini-iq3_s` + DSpark: loop-core-first placement fits 128/128 core + ~90-105/128 outer experts in 12 GB VRAM, ~35-70 tok/s E2E decode, ~700-1,000 tok/s 4K prefill, 3/3 agent health.
  - `ornith-1.5-35b-a3b` + embedded MTP: ~115-125/256 slots/layer, ~19.8 GB pinned RAM, ~120-170 tok/s E2E decode; with 2048-token prefill chunks borrowed from tail slots, ~1,800-2,200 tok/s 4K prefill.
  - `nemotron-bolt-74b-a9b-24gb` + LiLiCorr: ~74/496 slots/layer, ~17.6 GB pinned RAM, ~60-90 tok/s E2E decode; with 2048-token prefill chunks, ~1,400-1,700 tok/s 4K prefill.
  - `kolibri-1.1-iq2_xs`: offloads ~180/384 slots/layer with ~19.5 GB pinned RAM on 12 GB VRAM, ~100-120 tok/s plain decode, ~2,000-2,200 tok/s 4K prefill, 4/4 CPU oracle top-1 parity.
  - `qwen4-35b-a3b` + MTP (`TONA_RAM_GB=32`): ~95-110/256 slots/layer and ~18.7 GB pinned RAM (~30.1 GB combined active VRAM + pinned RAM), ~115-145 tok/s E2E decode, ~2,000-2,600 tok/s 4K prefill.
- **Active tooling:** No profiler, no `TONA_DIAG`, `TONA_DETERMINISTIC` unset during timed runs (`TONA_DETERMINISTIC=1` during `verify_agent_health.py` and `tona-check` only). `TONA_RAM_GB=32` set across all benchmark and verification runs. `hw_report.py` and `quiet_check.py` recorded before and after.

## Test conditions

Output of `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD Ryzen 5 5600X 6-Core Processor, 6 cores / 12 threads
- GPU: NVIDIA GeForce RTX 4070 Ti, 12.0 GiB VRAM, 0.01 GiB held by others before the run
- GPU: NVIDIA 10de:2782
- RAM: 62.7 GiB, 57.1 GiB available before baseline (58.8 GiB available after)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: nvcc 13.4, NVIDIA driver 615.71.09
- TONA_* variables: TONA_RAM_GB=32 during all benchmark and agent-health runs
- cgroup limits of this shell: none set
- Load average before baseline (1, 5, 15 min): 0.09, 0.13, 0.17
- Load average after baseline (1, 5, 15 min): 1.18, 1.28, 1.72
- CPU use by other programs over 0.5 s: 0.0% of all threads, swap in use 0.0 GiB
- sandbox: yes (/.dockerenv exists)
- PCIe link: max Gen 4 x16, active slot width x8 (PCIe 4.0 x8), power limit 285.00 W
- Quiet check before baseline Batch A (2026-12-07 08:04:49, 08:29:49): ok
- Quiet check before baseline Batch B (2026-12-07 08:48:26): ok
- Quiet check after baseline Batch B (2026-12-07 08:52:45): ok
- Quiet check before post-fix Kolibri + Inkling run (2026-12-07 09:15:53): ok
- Quiet check before post-fix Ornith + Bolt run (2026-12-07 09:27:25): ok
- Quiet check after post-fix Ornith + Bolt run (2026-12-07 09:32:07): warning (load average 3.82 lagging from host CPU contention during Bolt decode; 0.0 GiB swap)
```

## Build and test verification

- `cmake -S engine -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=89 -DTONA_MARCH=native -DCMAKE_CXX_FLAGS="-Wno-stringop-overflow"`: built cleanly (GCC 13.3 requires `-Wno-stringop-overflow` for a false-positive `-Werror=stringop-overflow` in `test_preempt`).
- RTX 4070 Ti `ctest --test-dir build-cuda -L unit --output-on-failure`: **136/136 passed**, 0 failed (1 skipped: `uring` in container).
- RTX 4070 Ti `ctest --test-dir build-cuda -R cuda --output-on-failure`: **18/18 passed** (5 unit + 12 GPU device tests + `cuda_moe_tc_types`), 0 failed.
- Local Zen 5 `just test` (AVX-512 + AVX2 bit-identity in `test_cpu_experts_avx2` across all 12 formats including `IQ1_M`, all unit tests, mini-model check, pytest gates, 22/22 installer tests, `tona-app`, `tona-parse`): **100% passed**.
- Kolibri 1.1 `IQ2_XS` oracle parity on 12 GB CUDA offload (`TONA_DETERMINISTIC=1 tona-check --backend cuda --ref 4 -n 8`): **4/4 top-1 equal**, worst relative deviation `4.91e-02`.

## Final post-fix results (12 GB VRAM / `TONA_RAM_GB=32`, all 6 models)

### Raw 4K warm prefill and decode (`tona-cuda-bench`, `4096p`, `--ctx 4608 --gen 64 --prefill-rounds 5`)

All 4K warm prefill values are **median [min, max]** across 5 warm rounds (after 1 cold round).

| Model | 4K Prefill warm (tok/s) | 4K Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) | Notes / expert hits |
|---|---:|---:|---:|---:|---:|---|
| Ministral 3 14B (`Q4_K_M`) | 2,691 [2,690, 2,693] | 2,507 | 51.02 | 177.22 | - | 100% resident dense |
| Qwen4 35B-A3B (`Q4_K_M`) | 2,356 [2,354, 2,358] | 2,056 | 86.28 | 218.90 | - | 93.9% (`w=1`), 92.4% (`w=4`) hits |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 2,103 [2,101, 2,105] | 2,077 | 105.74 | 306.48 | - | Fixed (`IQ1_M` CPU misses); 100.0% warm hits |
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 2,069 [2,068, 2,069] | 2,056 | 109.74 (116.79 quiet) | 228.81 (239.15 quiet) | - | Up from 724 tok/s (+185.8%) via 2048-chunk borrow |
| Nemotron Bolt 74B-A9B (24 GB) | 1,555 [1,555, 1,555] | 1,532 | 46.22 (50.50 quiet) | 98.73 (112.32 quiet) | 125.38 (158.61 quiet) | Up from 635 tok/s (+144.9%) via 2048-chunk borrow |
| Inkling 2 Mini (`IQ3_S`) | 932 [932, 932] | 887 | 94.00 | 192.31 | - | Core 128/128, outer 100/128 |

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, `TONA_RAM_GB=32`, 5 runs per prompt)

All rates are **median [min, max]** in tok/s across 5 runs per prompt (200 max tokens, greedy, thinking off).

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | tok/pass (`csv`/`rust`/`explain`) | VRAM reported / peak `nvidia-smi` | Residency / offload split | Pinned RAM / `RssAnon` / `VmHWM` | Load (s) |
|---|---:|---:|---:|---|---|---|---|---:|
| Ornith 1.5 (embedded MTP) | 164.0 [138.0, 169.4] | 127.3 [120.7, 138.9] (144.8 quiet) | 160.6 [128.1, 165.5] (169.5 quiet) | 2.97 / 2.94 / 2.16 | 11.44 GB / 11,511 MiB | 116/256 slots/layer | 19.8 GB / 245 MiB / 39.11 GiB | 14.6 |
| Qwen4 35B-A3B (`mtp-Q8_0`) | 120.9 [113.8, 121.1] | 137.1 [120.2, 137.5] | 124.1 [116.7, 124.9] | 2.49 / 2.58 / 2.01 | 11.37 GB / 11,265 MiB | 99/256 slots/layer | 18.7 GB / 381 MiB / 38.82 GiB | 17.7 |
| Kolibri 1.1 (`IQ2_XS`, history spec) | 115.7 [88.3, 115.9] | 358.8 [326.4, 359.2]* | 370.5 [331.6, 371.1]* | 1.02 / 4.26* / 4.44* | 11.31 GB / 11,055 MiB | 181/384 slots/layer | 19.5 GB / 208 MiB / 38.45 GiB | 13.2 |
| Nemotron Bolt 74B (`LiLiCorr`) | 85.6 [58.6, 87.1] (70.9 loaded) | 78.3 [70.9, 80.5] (68.2 loaded) | 60.1 [52.9, 61.2] (52.0 loaded) | 5.90 / 4.76 / 3.12 | 11.47 GB / 11,463 MiB | 74/496 slots/layer | 17.6 GB / 265 MiB / 38.36 GiB | 15.8 |
| Inkling 2 Mini (`DSpark`) | 65.7 [64.6, 65.7] | 60.2 [60.2, 60.3] | 58.3 [58.1, 58.3] | 2.27 / 2.06 / 2.05 | 11.23 GB / 11,413 MiB | core 128/128, outer 100/128 (avg 113) | 1.0 GB / 451 MiB / 11.85 GiB | 3.3 |
| Ministral 3 14B (none) | 55.0 [54.9, 55.1] | 59.4 [59.3, 59.4] | 55.3 [55.2, 55.3] | 1.00 / 1.08 / 1.00 | 10.96 GB / 10,671 MiB | 100% resident dense | 0.0 GB / 178 MiB / 7.74 GiB | 1.0 |

\*Kolibri 1.1 `IQ2_XS` repeats phrases under greedy (`temperature=0`, `enable_thinking=false`) English prompts on `rust` and `explain`, inflating history speculation acceptance to `4.26-4.44 tok/pass` (same behavior seen at `309.6-310.0 tok/s` on RTX 4090); `csv` completes cleanly in 87 tokens at `115.7 tok/s` (`1.02 tok/pass`).

Note on `VmHWM`: on the 62.7 GiB host, Linux retains clean file-backed `mmap` pages of the GGUF in page cache alongside the pinned expert arenas, raising `VmHWM` to ~38-39 GiB even though non-reclaimable pinned RAM + `RssAnon` fits inside 32 GB RAM for every model (peak `19.8 GB` pinned for Ornith, `18.7 GB` pinned for Qwen4-35B-A3B).

### Before/after summary of the three 12 GB CUDA fixes

| Fix | Baseline (`c31e529`) on RTX 4070 Ti | Post-fix on RTX 4070 Ti | Verification |
|---|---|---|---|
| **Priority 1:** `IQ1_M` (type 29) in `engine/cpu/experts/` (AVX-512 + AVX2) | Kolibri 1.1 `IQ2_XS` decode crashes (`cpu::experts: format not supported`, HTTP 500) | Decode works cleanly: `105.74` raw `w=1`, `115.7` E2E `csv`, `2,103` 4K prefill | `test_cpu_experts_avx2` AVX2 == AVX-512 bit-identical (`< 1e-5` vs `dequantize_row`); `tona-check --ref 4` 4/4 top-1 equal |
| **Priority 2:** Inkling 2 Mini CUDA deterministic prefill stride (`ik_prefill_step_chunk`) | `verify_agent_health.py` `cache_parity` FAIL (`b62b7bed46a8 != 9645023780a0`) | `verify_agent_health.py` **3/3 PASS** (`long_gen`, `tool_antistall`, `cache_parity`) | Zero speed change on normal runs (`65.7/60.2/58.3` tok/s, `932` 4K prefill); unit-tested in `test_inkling_cuda_plan` |
| **Priority 3:** 12 GB prefill chunk threshold (`12 GiB -> 9 GiB` usable) in `plan.h` + `nh_plan.h` | Ornith 1.5 4K warm prefill `724 tok/s`, Bolt 74B `635 tok/s` (both stuck at `chunk = 512`) | Ornith 1.5 `2,069 tok/s` (**+185.8%**, 2.86x), Bolt 74B `1,555 tok/s` (**+144.9%**, 2.45x) | Same `116/256` (Ornith) and `74/496` (Bolt) VRAM slots via tail-layer borrow; unit-tested in `test_cuda_plan` |

### Agent health verification (`scripts/verify_agent_health.py`, `TONA_DETERMINISTIC=1`, `--ctx 16384`, `TONA_RAM_GB=32`)

| Model | `long_gen` | `tool_antistall` | `cache_parity` | Notes |
|---|---|---|---|---|
| Ornith 1.5 (embedded MTP) | PASS | PASS | PASS | 3/3 clean pass (before and after 2048-chunk fix) |
| Inkling 2 Mini (`DSpark`) | PASS | PASS | PASS | **3/3 clean pass** after `ik_prefill_step_chunk` fix |
| Qwen4 35B-A3B (`mtp-Q8_0`) | FAIL (false positive) | PASS | PASS | Known `16-gram repeated 4x` on ASCII box-drawing rule `'┌ ─ ─ ─ ─ ─ ─ ┐ ┌ ─ ─ ─ ─ ─ ─ ┐'` |
| Kolibri 1.1 (`IQ2_XS`) | FAIL (greedy loop) | PASS | PASS | Greedy English repetition loop in `IQ2_XS` (`tool_antistall` and `cache_parity` both PASS) |

## Findings against the plan

1. **Kolibri 1.1 `IQ2_XS` 12 GB CUDA offload fixed via exact integer `IQ1_M` (type 29) CPU expert kernels:** `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` contains 15 `IQ1_M` (type 29) expert tensors alongside `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`. Scaling `8 * (grid[j] +- 0.125) = 8 * grid[j] +- 1` in `{-9, -7, -1, +1, +7, +9}` and folding the exact `0.125f` factor into `scales8<29>` avoids any per-8-value bias term, matches `dequantize_row` to `< 1e-5`, stays bit-identical between AVX2 and AVX-512, and matches the FP32 CPU oracle 4/4 top-1 on 12 GB CUDA offload.
2. **Inkling 2 Mini CUDA `cache_parity` fixed cleanly without hurting production prefill speed:** Wide passes (`n > 8`) use F16 GEMM + F16 Tensor-Core attention + float clip while narrow decode (`n <= 8`) uses Q8_0 matvec + F32 SIMT attention + double clip, causing greedy divergence between cached multi-turn decode and fresh single-shot prefill. Stepping `prefill()` in width-bit-identical `<= 8`-token passes under `TONA_DETERMINISTIC=1` (when `nll == nullptr`) makes `verify_agent_health.py` pass 3/3 while leaving normal production prefill (`932 tok/s`) and `tona-check --prefill` (`nll != nullptr`) untouched.
3. **12 GB GPU prefill chunk threshold unlocked 2.45-2.86x faster 4K prefill on Ornith 1.5 and Bolt 74B:** Both `choose_prefill_chunk` (`plan.h`) and `choose_nh_prefill_chunk` (`nh_plan.h`) gated `chunk = 2048` on `usable_vram >= 12 GiB`, which physical 12 GB GPUs (`12,282 MiB` minus 768 MiB reserve = ~11.2 GiB usable) never reached. Lowering the threshold to `9 GiB` usable keeps 8 GB GPUs at `512` while enabling `2048`-token tail-borrowed prefill on all 12 GB GPUs with zero loss of decode expert slots.
4. **Qwen4 35B-A3B + MTP (34.9 GB) runs cleanly inside 12 GB VRAM + 32 GB RAM:** Loads in `17.7 s` with `99/256` VRAM slots (`11.37 GB` reported, `11,265 MiB` peak `nvidia-smi`) and `18.7 GB` pinned RAM (~30.1 GB combined active footprint, 0 swap), delivering `120.9-137.1 tok/s` E2E decode and `2,356 tok/s` 4K warm prefill.
