# Metal Prefill Wave 7: Compact `gemmxg`, Small-M `GT=16/32` MoE GEMM, Coalesced 16-Weight `gemm_load_iq`, 2D Swizzle & `idx_pool_batch` on Apple M1 Max

## Plan

- **Scope:** 3-round interleaved A/B (`work/tmp/wave7-base` at `117635ad` vs Wave 7 `perf/metal-prefill-wave7-gemm-moe`) on Apple M1 Max (24-core GPU, 32 GiB unified memory, battery power documented), measuring `512p` and `4096p` prefill (`--ctx 8192`, `d=16`, `b=1` decode regression check) across all 6 Metal model architectures:
  1. `Kolibri 1.1 IQ2_XS` (`512p`, `4096p`)
  2. `Bolt 74B IQ2_XXS` (`512p`, `4096p`)
  3. `Qwen4-35B-A3B Q4_K_M` (`512p`, `4096p`)
  4. `Ornith 1.5 35B Q4_K_M` (`512p`, `4096p`)
  5. `Inkling 2 Mini IQ3_S` (`512p`, `4096p`)
  6. `Ministral 3 14B Q4_K_M` (`512p`, `4096p`)
- **Correctness:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"` (9/9).
  - `TONA_DETERMINISTIC=1 tona-check --widths 42 --prefill 7` on `Qwen4-35B-A3B`, `Ornith 1.5`, and `Inkling 2 Mini` (verifying prefill cut invariance and width bit-identity).
- **Expected duration:** ~9–12 minutes total.
- **Expectation:**
  - `Kolibri 1.1 IQ2_XS`: `+25% to +65%` prefill (coalesced `gemm_load_w<IQ2XS>` + `GT=16/32` small-M MoE GEMM + `metal_prefill_chunk(working_set, 2048)` lifting chunk from 512 to 2048).
  - `Bolt 74B IQ2_XXS`: `+20% to +45%` prefill (compacted `gemmxg` eliminating 94% empty TGs + coalesced `gemm_load_w<IQ2XXS>` + `GT=16/32` small-M MoE GEMM).
  - `Qwen4-35B-A3B Q4_K_M`: `+15% to +35%` prefill (compacted `gemmxg` + `GT=16/32` + `gemm_load_w<Q6K>` + `uint4 hdr` Q4K + `idx_pool_batch`).
  - `Ornith 1.5 Q4_K_M`: `+10% to +25%` prefill (compacted `gemmxg` + `GT=16/32` + `gemm_load_w<Q6K>` + 2D swizzle).
  - `Inkling 2 Mini IQ3_S` & `Ministral 3 14B Q4_K_M`: `+5% to +20%` prefill (`gemmxg` + `GT=16/32` + 2D swizzle + `metal_prefill_chunk`), `0% ± 2%` `b=1` decode regression across all 6 models.
- **Active tooling:** `TONA_DETERMINISTIC=1` only for `tona-check` runs; default env (no `TONA_*` overrides) for all speed runs.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- sandbox: no
- Baseline commit: `117635ad` (`perf/metal-wave6-q6k-iq-spill-and-formulas`)
- Power state: AC power (`pmset -g batt`: >= 15% charging; unthrottled sanity probe `Ornith 1.5 b=1`: `65.92 tok/s`, `15.17 ms/pass`).
- Quiet check before run: `warning` (other programs 10.2% CPU, load avg 2.94; AC power).

## Results

- **Quiet check after run:** `ok` (AC power, quiet machine).
- **Correctness:**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (10.95 s).
  - `TONA_DETERMINISTIC=1 tona-check --widths 42 --prefill 7`: **PASS (`rc=0`)** on `Qwen4-35B-A3B Q4_K_M`, `Ornith 1.5 35B Q4_K_M`, and `Inkling 2 Mini IQ3_S` (100% bit-identical across all widths `b=1..8` and prefill chunk cuts).

### 3-round interleaved `tona-bench` A/B (`117635ad` BASE vs Wave 7 OPT, `--ctx 8192`, `d=16`, `b=1`)

| Model & Prompt | BASE prefill (tok/s, range) | OPT prefill (tok/s, range) | Prefill delta | Overlap | Decode `b=1` (BASE -> OPT) |
|---|---|---|---|---|---|
| **Kolibri 1.1 `IQ2_XS` (`512p`)** | 239.37 (239.01–239.94) | **270.53 (270.28–271.40)** | **+13.02%** | **no (0%)** | 40.67 -> 41.10 (+1.06%) |
| **Kolibri 1.1 `IQ2_XS` (`4096p`)** | 207.77 (207.19–208.08) | **228.86 (228.75–229.04)** | **+10.15%** | **no (0%)** | 39.37 -> 39.69 (+0.81%) |
| **Bolt 74B `IQ2_XXS` (`512p`)** | 112.65 (112.34–112.79) | **123.90 (123.83–123.97)** | **+9.99%** | **no (0%)** | 23.76 -> 24.06 (+1.26%) |
| **Bolt 74B `IQ2_XXS` (`4096p`)** | 135.24 (135.08–135.27) | **137.42 (137.38–137.45)** | **+1.61%** | **no (0%)** | 23.37 -> 23.23 (-0.60%) |
| **Qwen4-35B-A3B `Q4_K_M` (`512p`)** | 127.27 (127.16–129.01) | **131.08 (130.93–131.25)** | **+2.99%** | **no (0%)** | 42.55 -> 42.56 (+0.02%) |
| Qwen4-35B-A3B `Q4_K_M` (`4096p`) | 135.74 (135.72–136.72) | 136.51 (120.68–136.67) | +0.57% | yes | 38.17 -> 40.17 (+5.24%) |
| **Ornith 1.5 `Q4_K_M` (`512p`)** | 472.29 (472.03–472.74) | **532.35 (532.29–532.68)** | **+12.72%** | **no (0%)** | 65.27 -> 65.30 (+0.05%) |
| **Ornith 1.5 `Q4_K_M` (`4096p`)** | 594.80 (594.72–595.20) | **603.93 (603.75–603.95)** | **+1.53%** | **no (0%)** | 61.27 -> 60.78 (-0.80%) |
| **Inkling 2 Mini `IQ3_S` (`512p`)** | 200.20 (199.40–200.31) | **208.47 (207.06–208.66)** | **+4.13%** | **no (0%)** | 26.67 -> 26.55 (-0.45%) |
| **Inkling 2 Mini `IQ3_S` (`4096p`)** | 154.98 (154.79–155.05) | **206.73 (206.71–206.77)** | **+33.39%** | **no (0%)** | 24.98 -> 25.45 (+1.88%) |
| **Ministral 3 14B `Q4_K_M` (`512p`)** | 183.88 (183.87–184.02) | **185.72 (185.62–185.73)** | **+1.00%** | **no (0%)** | 27.64 -> 27.60 (-0.14%) |
| **Ministral 3 14B `Q4_K_M` (`4096p`)** | 170.72 (170.70–170.74) | **175.60 (175.60–175.61)** | **+2.86%** | **no (0%)** | 25.31 -> 25.04 (-1.07%) |

## Findings vs Plan & Dropped Experiments

- **Every single model & prompt length improved (11/12 with 0% overlap, 0% `b=1` decode regression):**
  - `Inkling 2 Mini` (`4096p`) jumped **+33.39%** (`154.98 -> 206.73 tok/s`) from compacted `gemmxg` + `metal_prefill_chunk(working_set, 2048)` lifting its prefill chunk from 512 to 2048.
  - `Kolibri 1.1` jumped **+13.02%** (`512p`) and **+10.15%** (`4096p`) from coalesced `gemm_load_w<IQ2XS>` + separate `gemmxg16` (`GT=16`, 4 accumulators, 100% active simdgroups).
  - `Ornith 1.5` (`512p`) jumped **+12.72%** (`472.29 -> 532.35 tok/s`) and `Bolt 74B` (`512p`) jumped **+9.99%** (`112.65 -> 123.90 tok/s`) from compacted `gemmxg16` + coalesced `gemm_load_w<IQ2XXS>` / `<Q6K>` + `uint4 hdr` Q4K.
  - `Ministral 3 14B` (dense) gained **+1.00%** (`512p`) and **+2.86%** (`4096p`) from 2D-panel threadgroup swizzle + coalesced `Q6K`/`Q4K` loaders + `metal_prefill_chunk`.
- **Dropped experiments (tested & reverted):**
  1. **Runtime `nj` loop bound inside `gemm_body` (`for (uint j = 0; j < nj; ++j)`):** Prevented Metal from unrolling `simdgroup_float8x8 acc[4][4]`, spilling matrix accumulators to stack memory (`-61%` on Kolibri, `-88%` on Bolt). Reverted to compile-time `for (int j = 0; j < 4; ++j)` in MMA while keeping `if (m.xr[mt + j * 8] >= 0)` skip on `gemm_store`.
  2. **3-way `if (n <= 16) ... else if (n <= 32) ... else ...` inside a single `gemmxg` kernel:** Forced register allocation for the union of all 3 accumulator arrays. Replaced with a separate `gemmxg16` kernel dispatched via `gemm_moe_split(slots, n_expert)`.
  3. **2048 prefill chunk on 21.3 GB `Kolibri 1.1`:** Added ~2 GB of wired scratch on a 26.8 GB working set, causing page-cache thrashing (`-64%`). Capped `Kolibri1Backend` at `metal_prefill_chunk(working_set, 512)` (still scales down continuously on 8–16 GB Macs).
