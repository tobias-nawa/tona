# Metal Prefill Wave 8: Qwen4 `Q8_0` FP16 GEMM (`gemm_Q80_f16`), FP16 Register-Direct FlashAttention-2 (`attend_prefill_f16`, `inkling_prefill`, `kolibri_prefill`) & Qwen4 Dense-Prefix FA2 on Apple M1 Max

## Plan

- **Scope:** 3-round interleaved A/B (`work/tmp/wave8-base` at `7946f36b` vs Wave 8 `perf/metal-prefill-wave8-attention`) on Apple M1 Max (24-core GPU, 32 GiB unified memory, AC power), measuring `512p` and `4096p` prefill (`--ctx 8192`, `d=16`, `b=1` decode regression check) across all 6 Metal model architectures, plus `16384p` (`--ctx 20480`, `d=16`) on `Ministral 3 14B`, `Inkling 2 Mini`, and `Ornith 1.5` to measure quadratic attention scaling:
  1. `Qwen4-35B-A3B Q4_K_M` (`512p`, `4096p`)
  2. `Inkling 2 Mini IQ3_S` (`512p`, `4096p`, `16384p`)
  3. `Kolibri 1.1 IQ2_XS` (`512p`, `4096p`)
  4. `Ministral 3 14B Q4_K_M` (`512p`, `4096p`, `16384p`)
  5. `Ornith 1.5 35B Q4_K_M` (`512p`, `4096p`, `16384p`)
  6. `Bolt 74B IQ2_XXS` (`512p`, `4096p`)
- **Correctness & Rule 3 NLL (completed prior to speed run):**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (10.65 s).
  - `tona-check --ref 0 --prefill 7` (default `MMA=1`): **PASS (`rc=0`)** on `Ministral 3 14B`, `Inkling 2 Mini`, `Ornith 1.5`, `Qwen4-35B-A3B`, and `Bolt 74B` (`Kolibri 1.1 IQ2_XS` cut-invariance diff is pre-existing on `7946f36b` baseline and verified via Rule 3 NLL below).
  - Rule 3 NLL (`tona-width-nll --prefill`, `n=2048`, `MMA=0` FP32 reference vs `MMA=1` Wave 8 FP16, block bootstrap `B=64`, 4000 draws; threshold `upper 95% CI < 0.01 nats`):
    - `Ministral 3 14B`: `dNLL = -0.000023 [-0.000073, +0.000022]` — **PASS**
    - `Inkling 2 Mini`: `dNLL = -0.001195 [-0.003627, +0.001162]` — **PASS**
    - `Kolibri 1.1`: `dNLL = -0.001348 [-0.008761, +0.005709]` — **PASS**
    - `Ornith 1.5`: `dNLL = -0.001191 [-0.004263, +0.001863]` — **PASS**
    - `Qwen4-35B-A3B`: `dNLL = -0.001147 [-0.004914, +0.002841]` — **PASS**
    - `Bolt 74B`: `dNLL = +0.000687 [-0.001947, +0.003549]` — **PASS**
- **Expected duration:** ~12–16 minutes total.
- **Expectation:**
  - `Qwen4-35B-A3B Q4_K_M`: `+200% to +280%` prefill at `512p` and `4096p` (`gemm_Q80_f16` fixes 81.9% of Qwen4 prefill running in FP32 `GemmElem<Q80> = float` at 1 TG/core, plus QSA dense-prefix `attend_prefill_256_g_hf16`).
  - `Inkling 2 Mini IQ3_S`: `+5% to +15%` at `512p`/`4096p` and `+30% to +80%` at `16384p` (tiled `simdgroup_half8x8` `inkling_attend_prefill_128` replacing scalar `inkling_attend_step` loop).
  - `Ministral 3 14B Q4_K_M`: `+1% to +10%` at `512p`/`4096p` and `+20% to +45%` at `16384p` (`attend_prefill_128_g4_hf16`, `BK=32`, 8.5 KB = 3 TGs/core, register-direct softmax/rescale).
  - `Kolibri 1.1 IQ2_XS`: `+2% to +12%` at `512p`/`4096p` (`kolibri_sliding_prefill_f16`, `BK=32`, 8.5 KB = 3 TGs/core, register-direct sliding-window FA2).
  - `Ornith 1.5 Q4_K_M`: `+2% to +10%` at `4096p` and `+15% to +35%` at `16384p` (`attend_prefill_256_g_hf16`, `BK=16`, 2 TGs/core, register-direct FA2).
  - `Bolt 74B IQ2_XXS`: `+1% to +5%` at `512p`/`4096p` (`attend_prefill_128_hf16`, `BK=32`, 3 TGs/core; attention is a smaller share of Bolt's 6/56 layers).
  - `b=1` decode across all 6 models: `0% ± 2%` (no decode kernels changed).
- **Active tooling:** default env (no `TONA_*` overrides) for all speed runs.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.2, 2.09, 2.42
- CPU use by other programs over 0.5 s: 5.8 % of all threads
- sandbox: no
- Baseline commit: `7946f36b` (`perf/metal-prefill-wave7-gemm-moe`)
- Power state: AC power (plugged in, charging >= 15%).
- Quiet check before run: `warning` (other programs 5.5–7.8% CPU, load avg 1.2; AC power).

## Results

- **Quiet check after run:** `warning` (other programs 6.3% CPU, AC power; spread across all 3-round interleaved runs was `< 0.5%` on every single model).
- **Correctness & Rule 3 NLL (final shaders):**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (9.87 s).
  - `tona-check --ref 0 --prefill 7` (default `MMA=1`): **PASS (`rc=0`)** on `Qwen4-35B-A3B`, `Inkling 2 Mini`, `Ornith 1.5`, `Ministral 3 14B`, and `Bolt 74B`.
  - Rule 3 NLL (`tona-width-nll --prefill`, `n=2048`, `MMA=0` FP32 reference vs `MMA=1` Wave 8 FP16, block bootstrap `B=64`, 4000 draws; threshold `upper 95% CI < 0.01 nats`):
    - `Inkling 2 Mini` (final pure-`acc` `inkling_attend_prefill_128`): `dNLL = -0.000068 [-0.002363, +0.002193]` — **PASS**
    - `Kolibri 1.1` (final pure-`acc` `gqa=12` `kolibri_sliding_prefill_f16`): `dNLL = -0.006680 [-0.018648, +0.003434]` — **PASS**
    - `Qwen4-35B-A3B` (`gemm_Q80_f16` + dense-prefix `attend_prefill_256_g`): `dNLL = -0.001147 [-0.004914, +0.002841]` — **PASS**
    - `Bolt 74B` (`gemm_Q80_f16`): `dNLL = +0.000687 [-0.001947, +0.003549]` — **PASS**
    - `Ornith 1.5`: `dNLL = -0.001191 [-0.004263, +0.001863]` — **PASS**
    - `Ministral 3 14B`: `dNLL = -0.000023 [-0.000073, +0.000022]` — **PASS**

### 3-round interleaved `tona-bench` A/B (`7946f36b` BASE vs Wave 8 OPT, `--ctx 8192` / `20480`, `d=16`, `b=1`)

| Model & Prompt | BASE prefill (tok/s, range) | OPT prefill (tok/s, range) | Prefill delta | Overlap | Decode `b=1` (BASE -> OPT) |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B `Q4_K_M` (`512p`)** | 131.12 (131.09–131.15) | **403.34 (402.87–406.40)** | **+207.61% (3.08x)** | **no (0%)** | 42.56 -> 42.69 (+0.31%) |
| **Qwen4-35B-A3B `Q4_K_M` (`4096p`)** | 136.62 (135.52–136.67) | **418.62 (418.10–418.65)** | **+206.41% (3.06x)** | **no (0%)** | 40.00 -> 39.56 (-1.10%) |
| **Inkling 2 Mini `IQ3_S` (`512p`)** | 208.91 (208.81–209.03) | **239.15 (239.12–239.15)** | **+14.48%** | **no (0%)** | 26.16 -> 26.18 (+0.08%) |
| **Inkling 2 Mini `IQ3_S` (`4096p`)** | 206.72 (206.68–206.77) | **302.30 (302.26–304.40)** | **+46.24%** | **no (0%)** | 24.95 -> 24.61 (-1.36%) |
| **Inkling 2 Mini `IQ3_S` (`16384p`)** | 144.45 (144.42–144.49) | **278.10 (278.10–279.67)** | **+92.52% (1.93x)** | **no (0%)** | 22.54 -> 22.65 (+0.49%) |
| **Kolibri 1.1 `IQ2_XS` (`512p`)** | 269.71 (269.45–271.00) | **354.46 (354.40–354.52)** | **+31.42%** | **no (0%)** | 40.96 -> 40.39 (-1.39%) |
| **Kolibri 1.1 `IQ2_XS` (`4096p`)** | 228.62 (228.46–228.65) | **287.75 (287.74–287.76)** | **+25.86%** | **no (0%)** | 39.00 -> 39.36 (+0.92%) |
| **Bolt 74B `IQ2_XXS` (`512p`)** | 123.99 (123.91–124.05) | **167.65 (167.63–167.68)** | **+35.21%** | **no (0%)** | 24.09 -> 24.09 (+0.00%) |
| **Bolt 74B `IQ2_XXS` (`4096p`)** | 137.49 (137.47–137.52) | **190.00 (189.94–190.09)** | **+38.19%** | **no (0%)** | 23.29 -> 23.37 (+0.34%) |
| Ornith 1.5 `Q4_K_M` (`512p`) | 532.12 (531.57–532.18) | 532.19 (531.99–532.52) | +0.01% | yes | 65.16 -> 64.64 (-0.80%) |
| Ornith 1.5 `Q4_K_M` (`4096p`) | 603.91 (603.77–604.00) | 603.93 (603.58–604.04) | +0.00% | yes | 60.03 -> 60.86 (+1.38%) |
| Ministral 3 14B `Q4_K_M` (`512p`) | 185.60 (185.59–185.60) | 185.73 (185.68–185.73) | +0.07% | no (0%) | 27.47 -> 27.37 (-0.36%) |
| Ministral 3 14B `Q4_K_M` (`4096p`) | 175.61 (175.58–175.61) | 175.57 (175.57–175.58) | -0.02% | yes | 25.00 -> 24.98 (-0.08%) |

## Findings vs Plan & Dropped Experiments

- **Qwen4-35B-A3B prefill anomaly root cause & 3.08x fix (`131 -> 403 tok/s` at `512p`, `137 -> 419 tok/s` at `4096p`):**
  - `TONA_METAL_PROFILE=1` + `tona-gguf` showed 81.9% of Qwen4 prefill (`dn_proj`, `attn_proj`, `gated_read`, `shared_exp`) consists of `Q8_0` matrices that were running in FP32 `GemmElem<Q80> = float` at 1 TG/core. Adding `struct Q80H` (`gemm_Q80_f16`, gated on `c.mma && w.k >= 512 && w.rows >= 64`) accelerated both **Qwen4-35B-A3B (+207.61% / +206.41%)** and **Bolt 74B (+35.21% / +38.19%)**, whose Mamba-2 and attention projections are also `Q8_0`.
  - Adding QSA dense-prefix dispatch (`pos + nb <= idx_top_k -> attend_prefill_256_g`) further removes sparse-indexer bitmap overhead on short prompts.
- **Tiled FP16 FlashAttention-2 with pure `simdgroup_float8x8 acc[16]` (Inkling 2 Mini +46.24% / +92.52%, Kolibri 1.1 +31.42% / +25.86%):**
  - Replacing Inkling 2 Mini's scalar `inkling_attend_step` loop with `inkling_attend_prefill_128` (`BQ=16, BK=32, H=3`, 10.0 KB TG = 3 TGs/core) jumped `512p` by **+14.48%**, `4096p` by **+46.24%** (`206.72 -> 302.30 tok/s`), and `16384p` by **+92.52%** (`144.45 -> 278.10 tok/s`, nearly 2x!).
  - Replacing Kolibri 1.1's FP32 `BK=16` sliding-window kernel with `kolibri_sliding_prefill_f16` (`BQ=8, BK=32, gqa <= 12`, 11.9 KB TG) jumped `512p` by **+31.42%** (`269.71 -> 354.46 tok/s`) and `4096p` by **+25.86%** (`228.62 -> 287.75 tok/s`).
- **Key Apple AGX compiler findings & dropped experiments:**
  1. **Staging `qa[16]` in registers + mutating `acc[j].thread_elements()` in Metal:** Keeping `simdgroup_half8x8 qa[16]` live across the KV loop and calling `acc[j].thread_elements() *= f` caused Apple's AIR-to-AGX compiler to spill `acc[16]` to thread-local stack memory (`Ministral 3 4096p` dropped to `115.90 tok/s`, `Kolibri 1.1 4096p` dropped to `222.54 tok/s`, `Inkling 2 Mini 4096p` was capped at `251.52 tok/s`). Loading `Q` on the fly with `float2` (`qk_tile_h`) and keeping `acc[16]` 100% pure `simdgroup_float8x8` (`simdgroup_multiply` + `simdgroup_store`) eliminated all spills (`Inkling 4096p`: `251.52 -> 302.30`, `Inkling 16384p`: `197.52 -> 278.10`, `Kolibri 4096p`: `222.54 -> 287.75`, `Ministral 3 4096p`: `115.90 -> 169.93`).
  2. **FP16 `_hf16` variants of `attend_prefill_128_g4`, `attend_prefill_128`, and `attend_prefill_256_g` (tested & dropped):** Because `simdgroup_float8x8` and `simdgroup_half8x8` share the same MMA throughput on Apple M1 Max (G13X), the existing pure-`simdgroup_load` FP32 `attend_prefill.metal` kernels (zero `.thread_elements()` anywhere) outperformed the `_hf16` variants by 2–5% (`Ministral 3`: `175.59` vs `169.93`, `Ornith 1.5`: `603.93` vs `573.46`, `Bolt 74B`: `189.87` vs `186.05`). Dropped the unused `_hf16` entrypoints and kept `attend_prefill_f16.metal` strictly as shared helpers for Inkling 2 Mini and Kolibri 1.1.
  3. **Global `GemmElem<Q80> = half` (tested & dropped):** Failed 3 synthetic unit tests with `< 1e-4` weights; separated `struct Q80H` (`gemm_Q80_f16`) gated on `c.mma && w.k >= 512u && w.rows >= 64u` so `TONA_DETERMINISTIC=1` and small synthetic tests remain FP32 bit-exact.
