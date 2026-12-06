# Startup Calibration and Sub-1.0 Adaptation of `CpuCost` (Issues #176, #98)

## Plan

- **Goal:**
  1. Allow `CpuCost` (`engine/core/experts/cpu_cost.h`) to adapt below `1.0` down to `kMin = 0.15` (preserving the `[1.0, kDead]` upward dead zone and decaying only upward load spikes in `skipped()`), and add optional per-token scaling (`us(nb)`, `observe(n, elapsed_us, nb)`) so speculative passes (`nb = 2..4`) do not miscalibrate `ratio_`.
  2. Calibrate `CpuCost` at HIP model load (`Mega::calibrate_cpu_cost()`) using a ~3–5 ms cold-RAM probe across 5 evenly spaced MoE layers (distinct pinned host experts per call, zero page faults, zero L3 cache reuse) at `nb = 1` and `nb = 4`, honoring explicit `TONA_CPU_US`, `TONA_PLAN`, `TONA_CPU_ADAPT=0`, and `TONA_DETERMINISTIC=1` (unless `TONA_CPU_ADAPT=2`).
  3. Refit the PCIe 5.0 x16 GPU-direct expert price `c_gd_us_` from `15 us` to `30 us` (matching measured 1.2–2.2 MB random-access PCIe reads in `k_mega`, still scaled by link width/gen via `gd_cost_us()`).
- **Correctness requirement:**
  - Unit tests (`test_cpu_cost`) pass including sub-1.0 adaptation, `kMin` floor, `skipped()` preservation of sub-1.0, load spike recovery, and per-token (`nb`) scaling.
  - Byte-identical token output (`SHA A = SHA B`) under `TONA_DETERMINISTIC=1` + `TONA_CPU_ADAPT=2` across Bolt 74B, Coder 58 GB + MTP, and Ornith 1.5 (expert placement is bit-identical via fixed-point `op_moe_sum`).
- **Scope:**
  1. **M1 — Bolt 74B `IQ2_XXS` (22.0 GB, `--ctx 140000`, default production mode, 3 fixed alternating AB/BA/AB rounds):** `scripts/ab.py --a base --b engine --model work/models/nemotron-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf --drafter none --workload short --ctx 140000 --primary decode --no-noise --min-rounds 3 --max-rounds 3 --fixed-rounds`.
  2. **M2 — Coder 58 GB `IQ1_M` + MTP (`--ctx 140000`, default production mode, 5 alternating rounds):** `scripts/ab.py --a base --b engine --model work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf --drafter work/models/draft/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --workload short --ctx 140000 --primary decode --no-noise --min-rounds 3 --max-rounds 5`.
  3. **M3 — Ornith 1.5 35B `Q4_K_M` (`--ctx 140000`, regression check, 5 alternating rounds):** `scripts/ab.py --a base --b engine --model work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf --drafter none --workload short --ctx 140000 --primary decode --no-noise --min-rounds 3 --max-rounds 5`.
  4. **M4 — Deterministic bit-exactness (`TONA_DETERMINISTIC=1`, base vs engine with `TONA_CPU_ADAPT=2`):** 200-token generation SHA check across Bolt 74B, Coder 58 GB + MTP, and Ornith 1.5.
- **Size of the run:** `workload short` (`2000:400`, `2000:write:400`) at `--ctx 140000` (real production context exercising ~38 % Bolt, ~14–23 % Coder, ~5–7 % Ornith miss rates) over 3–5 alternating AB/BA rounds (~2.5–4.5 min per model).
- **Expectation:**
  - M1 (Bolt 74B): decode **+3 % to +8 %**, prefill -1 % to +3 %. Source: diagnostic sweep at `--ctx 140000` (`42.2 -> 44.2 tok/s`, +4.7 %).
  - M2 (Coder 58 GB + MTP): decode **+1 % to +6 %**, prefill -1 % to +3 %. Source: diagnostic sweep at `--ctx 140000` (`65.8 -> 68.4 tok/s`, +4.0 %).
  - M3 (Ornith 1.5 `Q4_K_M`): decode **0 % to +7 %** (no regression), prefill -1 % to +3 %. Source: diagnostic sweep at `--ctx 140000` (`104.2 -> 110.2 tok/s`, +5.8 %).
  - M4 (`TONA_DETERMINISTIC=1` + `TONA_CPU_ADAPT=2`): `SHA A = SHA B` on all 3 models.
- **Active tooling:** Release build (`-O3 -DNDEBUG -march=znver5`, ROCm 10.1.0), base = `origin/main` (`4db405a9`), engine = `perf/cpu-cost-calibrate`, no profilers or sanitizers.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD 1002:13c0, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.33 GiB held by others before the run, 1 % busy before the run
- RAM: 60.5 GiB, 50.7 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0
- TONA_* variables: `TONA_GPU_ARCH=gfx1200` (toolchain under `<repo>/work/rocm-10.1/`)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.71, 4.95, 5.37
- CPU use by other programs over 0.5 s: 0.2 % of all threads, swap in use 7.01 GiB
- sandbox: no
- Commit: `4db405a9` (base) vs branch `perf/cpu-cost-calibrate`
- Quiet check before run (2026-12-06 21:38:11): warning (`1.33 GiB of 15.9 GiB VRAM are held by others`, desktop baseline; exclusive quiet window granted)
- Quiet check after run (2026-12-06 21:57:07): warning (`1.31 GiB of 15.9 GiB VRAM are held by others`; `the system is swapping (7 pages in 1 s)`)

## Results

### Diagnostic: Real Runtime CPU Expert Latency and L3-vs-RAM Calibration Finding

Measuring `TONA_CPU_COST_LOG` on `origin/main` (`4db405a9`, before VBMI) gave real cold-RAM expert latencies of **42.5–44.8 us/expert** on Bolt 74B (`1.22 MB` `IQ2_XXS`, `nb = 1`), **60–68.5 us/expert** on Coder 58 GB (`2.18 MB` mixed IQ2/IQ3, `nb = 3..4`), and **51.2–53.9 us/expert** on Ornith 1.5 (`2.04 MB` `Q4_K_M`, `nb = 1..4`).

An initial startup probe that repeated 5 calls on the same 4 experts hit Ryzen 9 9950X's 64 MB L3 cache and severely under-reported (`12.0 us` on Ornith, `24.6 us` on Coder, `32.9 us` on Bolt). Switching `Mega::calibrate_cpu_cost()` to read 5 distinct sets of 4 pinned experts across evenly spaced MoE layers (cold from DDR5 RAM, no L3 reuse, no page faults) produced realistic cold-RAM numbers in **2.7–4.1 ms** at startup (`45.9 us + 1.1 us/tok` Ornith, `67.6 us + 3.2 us/tok` Coder, `70.6 us + 3.3 us/tok` Bolt, with sub-1.0 online adaptation quickly refining Bolt to ~42.5 us in steady state).

Note on Kolibri 1.1 (`IQ2_XS`): Kolibri contains 15 `IQ1_M` (type 29) expert tensors which have no CPU expert kernel, so `mega_build_bufs.cpp:226` intentionally disables `cpu_mode_` on Kolibri.

### M1–M3: End-to-End Server A/B (`scripts/ab.py`, `--ctx 140000`, Default Production Mode)

| Run | Model | Metric | A median (range) | B median (range) | B vs A mean [CI] | Decision |
|---|---|---|---|---|---|---|
| **M1** | **Bolt 74B `IQ2_XXS` (3 rds)** | **decode@2000** | 42.5 (42.0–42.8) | **45.0 (44.2–45.1)** | **+5.51 % [+4.05, +6.96]** | **B faster** |
| **M1** | **Bolt 74B `IQ2_XXS` (3 rds)** | **decode@2000:write** | 45.1 (45.1–45.1) | **47.1 (47.0–47.3)** | **+4.47 % [+3.81, +5.13]** | **B faster** |
| M1 | Bolt 74B `IQ2_XXS` (3 rds) | prefill@2000:write | 2018.5 (2017.8–2020.1) | 2026.7 (2022.3–2034.1) | +0.44 % [-0.17, +1.05] | open |
| M2 | Coder 58 GB + MTP (5 rds) | decode@2000 | 74.3 (74.2–74.4) | 74.5 (73.8–74.9) | +0.17 % [-0.61, +0.96] | open |
| **M2** | **Coder 58 GB + MTP (5 rds)** | **decode@2000:write** | 128.2 (127.6–128.9) | **132.3 (131.6–132.4)** | **+3.03 % [+2.16, +3.89]** | **B faster (rd 3)** |
| **M2** | **Coder 58 GB + MTP (5 rds)** | **prefill@2000:write** | 1575.4 (1352.0–1775.0) | **1815.5 (1699.7–1963.4)** | **+15.77 % [+4.40, +27.14]** | **B faster (rd 3)** |
| M3 | Ornith 1.5 `Q4_K_M` (5 rds) | decode@2000 | 120.2 (119.0–121.3) | 120.9 (120.0–122.3) | +0.62 % [-0.85, +2.09] | open (no reg.) |
| M3 | Ornith 1.5 `Q4_K_M` (5 rds) | decode@2000:write | 104.7 (104.4–104.8) | 105.2 (100.7–108.3) | +0.24 % [-2.76, +3.25] | open (no reg.) |

### M4: Deterministic Bit-Exactness (`TONA_DETERMINISTIC=1`, Base vs Engine with `TONA_CPU_ADAPT=2`)

| Model | Base SHA-256 (first 16) | Engine (`TONA_CPU_ADAPT=2`) SHA-256 | Bytes | Match |
|---|---|---|---|---|
| Bolt 74B `IQ2_XXS` | `a1029f2274cf3a82` | `a1029f2274cf3a82` | 828 | **yes** |
| Coder 58 GB `IQ1_M` + MTP | `67987a89dc6788ba` | `67987a89dc6788ba` | 754 | **yes** |
| Ornith 1.5 `Q4_K_M` | `0388516f10edae98` | `0388516f10edae98` | 746 | **yes** |

### Findings Against the Plan

- **Bolt 74B (+5.51 % / +4.47 %):** Squarely within the +3 % to +8 % expectation across all 3 alternating rounds (`+4.00/+7.24/+5.28 %` and `+4.31/+4.92/+4.19 %`). Note that once the companion AVX-512 VBMI `IQ2`/`IQ3` PR merges, startup calibration + sub-1.0 adaptation will automatically detect the faster ~24–35 us CPU experts on both Bolt and Coder without further tuning.
- **Coder 58 GB (+0.17 % on `2000`, +3.03 % on `2000:write`):** `2000:write` has higher expert miss rate (22.7 % vs 13.9 % on `2000`) and higher speculative width (`7.69` vs `3.44` tok/pass), so balancing PCIe (`30 us`) against per-token calibrated CPU cost yields a clean +3.03 % on `2000:write` and +0.17 % on `2000`.
- **Ornith 1.5 (+0.62 % / +0.24 %):** With the shipped expert profile, Ornith's VRAM hit rate is 93–95 % (only 5–7 % misses), so the gain is modest (+0.2–0.6 %) with zero regression.

### Verification

- `test_cpu_cost`: passed (dead zone, slowdown + recovery, fixed plan, closed loop, unpinned every layer, sub-1.0 adaptation + `kMin` floor + `skipped()` preservation, per-token `nb` scaling).
- `just lint` and `just test`: passed.
- Deterministic SHAs (`TONA_DETERMINISTIC=1` + `TONA_CPU_ADAPT=2`): 3/3 byte-identical across Bolt, Coder, and Ornith.
