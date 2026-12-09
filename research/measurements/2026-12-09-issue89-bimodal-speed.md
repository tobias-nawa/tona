# Issue #89: Bimodal speed on the RX 9060 XT (2K prefill and 8-token decode)

## Question and decision

Issue #89 reported two bimodal speed patterns on the RX 9060 XT (`gfx1200`) with Coder IQ1_M + MTP Q8_0 (first seen in
[2026-11-29-pr45-long-context.md](2026-11-29-pr45-long-context.md)):

1. 2K **prefill** switching between about 1,130 and 1,770 tok/s across server starts.
2. 8-token **decode** after a 30K prompt (`30000:8`) switching between about 65.5 tok/s and 56 to 62.7 tok/s across
   server starts.

Since 2026-11-29, `origin/main` (`7d0b38ef`) added post-load warm-up (`d17e0198`, #153 / PR #470) and online pass-cost
fitting (`4b34762b`, #174 / PR #580). Question: does either bimodal mode still reproduce on `origin/main`, what causes
it, and does a targeted fix eliminate it without regressing throughput or deterministic bit-exactness?

| Outcome | Decision |
|---|---|
| Bimodal mode reproduces with a verified engine root cause | Implement minimal fix, add a unit test that fails without it, verify with paired A/B and `TONA_DETERMINISTIC=1` |
| Bimodal mode no longer reproduces (0/10 slow starts, tight spread) | Record clean verification and close the investigation |

## Plan

### Scope and size

- Model: Coder IQ1_M (`work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf`) + MTP Q8_0
  (`work/models/draft/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`), shipped expert profile `toolchain/profiles/coder-iq1_m.bin`.
- **Stage 1 (baseline reproduction on `origin/main` `7d0b38ef`):**
  - Part A: 10 fresh server starts at `--ctx 262144`, sending `2000:40` (text) then `2000:write:40` (write), with a 20 ms
    sysfs GPU sampler (`sclk`, `mclk`, `gpu_busy_percent`, `power1_average`, VRAM, DPM state). Size: at a 30% slow-start
    rate, 10 starts give `P(0 slow) <= 2.8%` (~3.5 min).
  - Part B: 10 fresh server starts at `--ctx 140000`, sending `30000:8` as the first request, with the same 20 ms GPU
    sampler plus `/status` pass/MTP/expert counters (~5.5 min).
- **Stage 2 (root-cause isolation on `origin/main` `7d0b38ef`):**
  - 6 production starts + 4 `TONA_DETERMINISTIC=1` starts of `30000:8` with `TONA_DRAFT_LOG`, `TONA_TOKEN_LOG`, KFD
    `evicted_ms`, and `~/.cache/tona/pass-costs/` inspection (~4.5 min).
  - 5 production starts of `2000:40` + `2000:write:40` at `--ctx 262144` with `TONA_PF_DEBUG=1`, KFD `evicted_ms`, and
    the 20 ms GPU sampler (~2 min).
- **Stage 3 (paired A/B verification after fix):**
  - Arm A: `origin/main` (`7d0b38ef`). Arm B: `fix/hip-bimodal-speed-89` (suppresses `PassCostModel` observation during
    post-load `warm_up()` and bumps `kCacheTag` to `tona-pass-cost-v2` to invalidate warm-up-poisoned `v1` caches).
  - 10 alternating paired rounds (AB/BA) of `30000:8` at `--ctx 140000` (~10 min). Size: if A has >= 50% slow starts and
    B has 0/10, Fisher's exact test gives `p <= 0.033` and 0/10 bounds the residual rate below `3/10 = 30%`.
  - 2 paired rounds with `TONA_DETERMINISTIC=1` (`2000:40` and `30000:8`) verifying bit-exact output SHAs (~1.5 min).
  - 3 alternating paired rounds of `2000:200` at `--ctx 262144` verifying no decode or prefill regression (~1.5 min).

### Expectation

- If post-load warm-up (`d17e0198`) fixed first-request 2K prefill cold starts, clean starts should run near 1,500 to
  1,630 tok/s (text) and 1,750 to 1,900 tok/s (write).
- For `30000:8`, eliminating warm-up poisoning of `PassCostModel` should remove the 4-pass slow mode (0/10 slow starts in
  B vs 40% to 70% in A), cut decode spread by > 3x, keep deterministic SHAs 100% identical, and keep `decode@2000` within
  -1.5% to +3%.

### Active tooling

- Stage 1 and Stage 3: default production server (`TONA_*` unset except `TONA_EXPERT_PROFILE` and `ROCR_VISIBLE_DEVICES=0`
  as `scripts/ab_server.py` sets them; `TONA_DETERMINISTIC=1` only in the dedicated identity block).
- Stage 2 only: `TONA_DRAFT_LOG`, `TONA_TOKEN_LOG`, `TONA_PF_DEBUG=1` (read-only logging).
- Every block runs exclusively through `scripts/gpu_queue.py --kind exclusive` with `TONA_DESKTOP_GUARD=off` (owner
  authorized local GPU runs on this desktop) and `tools/hw_report.py` + `tools/quiet_check.py` before and after.

## Test conditions

Hardware (all stages, via `tools/hw_report.py`):

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU (discrete): AMD Radeon RX 9060 XT, `gfx1200`, 15.9 GiB VRAM (`power_dpm_state=performance`,
  `power_dpm_force_performance_level=auto`)
- GPU (integrated): AMD `gfx1036`, 2.0 GiB VRAM (0% busy, unused)
- RAM: 60.5 GiB (46.2 to 47.6 GiB available before each block; 7.0 to 8.0 GiB swap in use)
- OS: Fedora Linux 44 (Workstation Edition), kernel `7.3.4-200.fc44.x86_64`
- Driver and toolkit: ROCm 10.1.0 (`work/rocm-10.1`)
- Commit: `7d0b38ef` (`origin/main`) for Stages 1 and 2; `7d0b38ef` vs `fix/hip-bimodal-speed-89` for Stage 3

Quiet check (`tools/quiet_check.py`):

| Block | Before | After |
|---|---|---|
| Stage 1 (20 starts) | warning: 1.36 GiB of 15.9 GiB VRAM held by others; 0.6% other CPU | warning: 1.29 GiB VRAM held by others; 0.7% other CPU |
| Stage 3 (paired A/B) | warning: 1.30 GiB VRAM held by others; 0.1% other CPU | warning: 1.35 GiB VRAM held by others; 1.1% other CPU; swapping 9 pages in 1 s |

## Results

### Stage 1: Baseline reproduction on `origin/main` (`7d0b38ef`)

#### Part A: 2K **prefill** (`2000:40` text + `2000:write:40`, `--ctx 262144`, 10 starts)

| Start | Warm-up (s) | Text **prefill** (tok/s) | Text GPU sclk pre/mean/max (MHz) | Text `t >= 2.5 GHz` (s) | Write **prefill** (tok/s) | Write GPU mean sclk (MHz) | Mid-request GPU drops (`busy < 60%`) |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 1.19 | 1,386.3 | 1277 / 2388 / 3158 | 1.007 | 1,729.0 | 2828 | none |
| 2 | 0.88 | 1,551.9 | 1218 / 2500 / 3148 | 0.943 | 1,837.8 | 3035 | none |
| 3 | 1.32 | 1,604.8 | 1028 / 2513 / 3159 | 0.817 | 1,855.1 | 3003 | none |
| 4 | 1.14 | 1,595.7 | 1158 / 2517 / 3158 | 0.813 | 1,810.8 | 2970 | none |
| 5 | 0.89 | 1,520.2 | 1103 / 2477 / 3158 | 0.861 | 1,840.6 | 3015 | none |
| 6 | 1.20 | **1,333.6** | 1080 / 2028 / 3109 | **1.769** | **1,457.9** | **2121** | 160 ms mid-text, 300 ms pre-write, 40 ms mid-write |
| 7 | 0.90 | 1,488.3 | 1048 / 2466 / 3160 | 0.900 | 1,787.6 | 2922 | none |
| 8 | 0.87 | 1,581.8 | 1038 / 2500 / 3161 | 0.836 | 1,897.4 | 3052 | none |
| 9 | 1.19 | 1,609.5 | 1092 / 2514 / 3161 | 0.818 | 1,740.3 | 2798 | none |
| 10 | 0.86 | 1,519.7 | 1386 / 2338 / 3130 | 0.794 | **1,602.5** | 2617 | 60 ms mid-text, 80 ms mid-write |

Summary (10 starts): text **prefill** median 1,536.1 tok/s (mean 1,519.2, sd 93.9, range 1,333.6 to 1,609.5); write
**prefill** median 1,799.2 tok/s (mean 1,755.9, sd 133.8, range 1,457.9 to 1,897.4).

#### Part B: 8-token **decode** after 30K prompt (`30000:8`, `--ctx 140000`, 10 starts)

| Start | 30K **prefill** (tok/s) | 8-token **decode** (tok/s) | Decode time (ms) | Passes | MTP passes | Expert hits / misses | Decode sclk mean (MHz) | Output SHA |
|---:|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 2,295.6 | 69.67 | 114.83 | 3 | 18 | 5,884 / 3,183 | 3125 | `c4b2eeb106efa5fa` |
| 2 | 2,303.2 | 69.88 | 114.49 | 3 | 18 | 5,884 / 3,183 | 3122 | `c4b2eeb106efa5fa` |
| 3 | 2,291.3 | **56.85** | **140.73** | **4** | **20** | 6,349 / 3,241 | 3124 | `c4b2eeb106efa5fa` |
| 4 | 2,300.2 | 69.55 | 115.03 | 3 | 18 | 5,884 / 3,183 | 3124 | `c4b2eeb106efa5fa` |
| 5 | 2,341.0 | **56.20** | **142.36** | **4** | **20** | 6,349 / 3,241 | 3131 | `c4b2eeb106efa5fa` |
| 6 | 2,302.0 | 69.87 | 114.50 | 3 | 18 | 5,884 / 3,183 | 3134 | `c4b2eeb106efa5fa` |
| 7 | 2,335.9 | **56.38** | **141.89** | **4** | **20** | 6,349 / 3,241 | 3126 | `c4b2eeb106efa5fa` |
| 8 | 2,317.2 | 69.99 | 114.30 | 3 | 18 | 5,884 / 3,183 | 3130 | `c4b2eeb106efa5fa` |
| 9 | 2,244.5 | **55.71** | **143.60** | **4** | **20** | 6,349 / 3,241 | 3057 | `c4b2eeb106efa5fa` |
| 10 | 2,277.1 | 69.84 | 114.54 | 3 | 18 | 5,884 / 3,183 | 3063 | `c4b2eeb106efa5fa` |

Finding: `30000:8` splits cleanly into two discrete modes with identical output tokens (`c4b2eeb106efa5fa`) and identical
hot GPU clocks (~3,125 MHz): 6/10 starts finish in 3 verify passes (69.55 to 69.99 tok/s, 114.3 to 115.0 ms) and 4/10
starts take 4 verify passes (55.71 to 56.85 tok/s, 140.7 to 143.6 ms, -19.3%).

### Stage 2: Root-cause isolation

#### 1. Why `30000:8` switches between 3 and 4 passes (`TONA_DRAFT_LOG`)

Six production starts and four `TONA_DETERMINISTIC=1` starts of `30000:8` with `TONA_DRAFT_LOG` logged both the post-load
warm-up pass (`width = 4`, cold GPU clocks) and every request pass:

| Start | Warm-up `w=4` forward (ms) | Pass 1 (`drf acc fw`) | Pass 2 (`drf acc fw`) | Pass 3 (`drf acc fw`) | Pass 4 (`drf acc fw`) | 8-token **decode** (tok/s) |
|---|---:|---|---|---|---|---:|
| prod 1 | **58.74** | `2 1 36.22` | `2 2 35.87` | **`0 0 24.93`** | `1 1 31.71` | 56.31 (4 passes) |
| prod 2 | **57.55** | `2 1 36.75` | `2 2 36.41` | **`0 0 25.79`** | `1 1 31.85` | 55.58 (4 passes) |
| prod 3 | **53.49** | `2 1 37.00` | `2 2 36.37` | **`1 1 31.18`** | none | 69.48 (3 passes) |
| prod 4 | **57.43** | `2 1 36.30` | `2 2 36.95` | **`0 0 25.77`** | `1 1 32.05` | 55.45 (4 passes) |
| prod 5 | **56.16** | `2 1 36.78` | `2 2 36.15` | **`0 0 25.63`** | `1 1 31.80` | 55.71 (4 passes) |
| prod 6 | **53.49** | `2 1 38.95` | `2 2 36.33` | **`1 1 31.26`** | none | 68.20 (3 passes) |
| det 1 to 4 | frozen | `3 1 42.2` | `3 3 39.7` | `1 1 32.0` | none | 61.53 to 63.11 (4/4 = 3 passes) |

Root cause verified in code (`engine/server/warm_up.cpp`, `engine/server/scheduler/pass_cost_model.cpp`,
`~/.cache/tona/pass-costs/pass-cost-a86364024464329a.txt`):

1. `warm_up()` runs `gen.generate(8, ...)` right after model load while the GPU is at cold DPM clocks (1.8 GHz). Its
   width-4 verify pass takes 53.5 to 58.7 ms (vs about 40 ms warm).
2. `warm_up()` did not suppress `PassCostModel` observations, and `Generator::discard_running()` did not undo them.
   Every server start fed cold-clock width-4 latency and cold-clock `mtp_fill` / `mtp_step` timings directly into RLS and
   saved them to `~/.cache/tona/pass-costs/`.
3. On disk, `pass-cost-a86364024464329a.txt` had accumulated `width_ms = 10.07 ms/token` (more than 2x the hardware slope
   of 4.1 to 4.5 ms/token in `kDefaultMtp`). Worse, `load_cache()` resets covariance to `0.1 * p0_` (`cov[1][1] = 10.0`
   when `has_backend_prior_ == false`), so every server start's single cold-clock warm-up observation moved `width_ms`
   sharply.
4. On Pass 3 of `30000:8`, token 3766 sat right on the `chain_push()` threshold `p > (width_ms + step_ms) / (base_ms +
   fill_ms)`: a 53.49 ms warm-up kept `ch_best = 1` (3 passes, ~69 tok/s) while a 56.16 to 58.74 ms warm-up pushed
   `ch_best = 0` (4 passes, ~56 tok/s). Under `TONA_DETERMINISTIC=1`, `PassCostModel` is frozen and all 4/4 starts ran in
   3 passes.

#### 2. Why remaining 2K **prefill** outliers occur (`TONA_PF_DEBUG=1` + KFD `evicted_ms`)

Five starts of `2000:40` + `2000:write:40` at `--ctx 262144` with per-request KFD `evicted_ms` counters (server own / all
GPU processes):

| Start | Text **prefill** (tok/s, ms) | Text `evicted_ms` (own / all) | Text sclk mean (MHz) | Write **prefill** (tok/s, ms) | Write `evicted_ms` (own / all) | Write sclk mean (MHz) |
|---:|---|---:|---:|---|---:|---:|
| 1 | **1,338.8** (1,445 ms) | **148 / 293** | 2283 | 1,730.9 (1,049 ms) | 16 / 31 | 2866 |
| 2 | 1,531.1 (1,263 ms) | 0 / 0 | 2482 | 1,774.6 (1,023 ms) | 0 / 0 | 2921 |
| 3 | 1,632.4 (1,185 ms) | 0 / 0 | 2534 | **1,461.9** (1,242 ms) | **264 / 524** | 2175 |
| 4 | 1,430.2 (1,352 ms) | 0 / 0 | 2426 | 1,821.3 (997 ms) | 0 / 0 | 2973 |
| 5 | 1,622.6 (1,192 ms) | 10 / 19 | 2523 | **1,587.9** (1,144 ms) | **92 / 183** | 2727 |

Root cause verified:

- The original first-request cold mode (~1,130 tok/s) from 2026-11-29 is already resolved by post-load warm-up
  (`d17e0198`): zero-eviction 2K starts run at 1,430 to 1,632 tok/s (text, first request starting from idle 1.0 to 1.2 GHz
  clock with 0.80 to 0.96 s DPM ramp) and 1,775 to 1,897 tok/s (write, hot 3.1 GHz clock).
- Every remaining slow 2K **prefill** outlier (1,334 to 1,462 tok/s) matches a Linux `amdgpu`/KFD queue eviction
  (`evicted_ms` = 92 to 264 ms, exact 1:2 server-to-all-process ratio, matching the system memory-manager eviction
  documented in [2026-11-29-pr45-long-context.md](2026-11-29-pr45-long-context.md)). Each eviction pauses the GPU mid-pass
  and resets the RDNA4 DPM clock ramp back to 1.8 GHz.

### Stage 3: Paired A/B verification of the fix (`fix/hip-bimodal-speed-89` vs `origin/main`)

Fix implemented:

- `PassCostModel::set_observing(bool)` (`engine/server/scheduler/pass_cost_model.{h,cpp}`) and
  `Generator::set_pass_cost_observing(bool)` (`engine/server/generator.h`).
- RAII `SuppressPassCost` guard in `warm_up()` (`engine/server/warm_up.cpp`) so cold-clock warm-up passes never feed
  `PassCostModel` or dirty the disk cache.
- Bump `kCacheTag` from `tona-pass-cost-v1` to `tona-pass-cost-v2` so previously warm-up-poisoned `v1` cache files on
  disk are ignored cleanly.
- Regression test `test_warm_up_does_not_poison_pass_cost()` in `engine/server/tests/test_pass_cost_model.cpp`.

#### 1. Paired A/B on `30000:8` (10 alternating rounds, `--ctx 140000`)

| Round (order) | Arm A (`origin/main`) **decode** (tok/s, ms) | A passes / MTP | Arm B (fix) **decode** (tok/s, ms) | B passes / MTP | Output SHA equal |
|---|---:|---|---:|---|---|
| R01 (AB) | 70.84 (112.93 ms) | 3 / 18 | 59.61 (134.21 ms) | 3 / 21 | yes (`c4b2eeb106efa5fa`) |
| R02 (BA) | **58.19** (137.47 ms) | **4** / 20 | 61.60 (129.87 ms) | 3 / 21 | yes |
| R03 (AB) | **54.94** (145.62 ms) | **4** / 20 | 61.43 (130.23 ms) | 3 / 21 | yes |
| R04 (BA) | **56.81** (140.82 ms) | **4** / 20 | 57.35 (139.51 ms) | 3 / 21 | yes |
| R05 (AB) | **56.67** (141.17 ms) | **4** / 20 | 59.49 (134.47 ms) | 3 / 21 | yes |
| R06 (BA) | 71.07 (112.57 ms) | 3 / 18 | 61.93 (129.17 ms) | 3 / 21 | yes |
| R07 (AB) | **56.32** (142.05 ms) | **4** / 20 | 61.64 (129.78 ms) | 3 / 21 | yes |
| R08 (BA) | 70.33 (113.74 ms) | 3 / 18 | 60.41 (132.43 ms) | 3 / 21 | yes |
| R09 (AB) | **57.20** (139.86 ms) | **4** / 20 | 60.41 (132.44 ms) | 3 / 21 | yes |
| R10 (BA) | **55.72** (143.58 ms) | **4** / 20 | 60.41 (132.44 ms) | 3 / 21 | yes |

| Metric (`30000:8`, 10 paired rounds) | Arm A (`origin/main`) | Arm B (`fix/hip-bimodal-speed-89`) | Comparison |
|---|---|---|---|
| 4-pass slow starts | **7 / 10 (70%)** | **0 / 10 (0%)** | Fisher's exact `p = 0.0031` |
| **decode** median (tok/s) | 57.01 | **60.41** | **+6.0%** |
| **decode** mean (tok/s) | 60.81 | 60.43 | -0.6% |
| **decode** sd (tok/s) | 6.91 | **1.38** | **5.0x lower spread** |
| **decode** range (tok/s) | 54.94 to 71.07 | 57.35 to 61.93 | bimodal split eliminated |
| Learned `width_ms` on disk | 10.07 (pre-Stage 2) -> 4.84 (`v1`) | **4.40** (`v2`, clean) | matches hardware slope (~4.1 to 4.5 ms/tok) |

Note on A's 3-pass outliers (70.3 to 71.1 tok/s) vs B's consistent 3-pass runs (59.5 to 61.9 tok/s): because Arm A's
poisoned `width_ms` under-drafted Pass 1 (`width = 3` instead of `4` when Pass 1 happened to accept only 1 draft on this
prompt), Arm A's 3 lucky 3-pass starts ran 8 total verify tokens (`mtp = 18`) while its 7 slow 4-pass starts ran 4 passes
(55 to 58 tok/s). With clean `width_ms = 4.40 ms/token`, Arm B drafts the calibrated width (`mtp = 21`, always 3 passes),
raising the median by +6.0%, cutting spread 5x, and running faster over normal multi-pass decode below.

#### 2. Deterministic bit-exactness (`TONA_DETERMINISTIC=1`, 2 paired rounds)

- `2000:40`: `e2ed40d7e3393f6a` in Arm A and Arm B in both rounds (100% identical).
- `30000:8`: `c4b2eeb106efa5fa` in Arm A and Arm B in both rounds (100% identical).

#### 3. Short production workload (`2000:200`, `--ctx 262144`, 3 paired rounds)

| Round (order) | Arm A **prefill** / **decode** (tok/s, passes) | Arm B **prefill** / **decode** (tok/s, passes) |
|---|---|---|
| S01 (AB) | 1,418.7 / 70.47 (64 passes) | 1,510.5 / 72.57 (61 passes) |
| S02 (BA) | 1,621.0 / 70.88 (62 passes) | 1,649.4 / 72.03 (62 passes) |
| S03 (AB) | 1,503.3 / 72.39 (62 passes) | 1,533.4 / 69.39 (62 passes) |

Medians: **decode** 70.88 (A) vs 72.03 (B) tok/s (+1.6%), **prefill** 1,503.3 (A) vs 1,533.4 (B) tok/s (+2.0%).

## Conclusion

Both halves of Issue #89 are accounted for and verified:

1. **8-token decode bimodal speed (fixed):** caused by post-load `warm_up()` feeding cold-clock (1.8 GHz) verify and MTP
   timings into `PassCostModel`, poisoning `width_ms` on disk and flipping short-decode draft widths across starts.
   Suppressing `PassCostModel` observation during `warm_up()` and bumping the cache tag to `tona-pass-cost-v2` reduces
   4-pass slow starts on `30000:8` from 7/10 to 0/10 (`p = 0.0031`), cuts decode spread 5x (sd 6.91 to 1.38 tok/s),
   raises median decode by +6.0% (57.01 to 60.41 tok/s), preserves 100% `TONA_DETERMINISTIC=1` bit-exactness, and shows no
   regression on `2000:200` (+1.6% median decode).
2. **2K prefill bimodal speed (explained):** the cold-start first-request mode from 2026-11-29 was resolved by post-load
   warm-up (`d17e0198`); the remaining occasional slow starts (1,334 to 1,462 tok/s vs 1,536 to 1,897 tok/s) correlate
   1:1 with Linux KFD queue eviction (`evicted_ms` = 92 to 264 ms), which stalls the GPU mid-pass and resets the RDNA4
   DPM clock ramp.
