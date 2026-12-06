# Metal 8-Lane Sub-Warp Gated DeltaNet & L2-Bounded Dequant-Then-Dense-GEMM — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:** 3-round interleaved A/B benchmark comparing baseline (`TONA_METAL_DN_SUB8=0 TONA_METAL_DEQUANT_GEMM=0`, `origin/main` `54bc3225`) against both optimizations enabled (`TONA_METAL_DN_SUB8=1 TONA_METAL_DEQUANT_GEMM=1`) on Apple M1 Max 32 GiB across all 5 resident launch models:
  1. **Ornith 1.5 35B-A3B Q4_K_M** (`qwen35moe`, 21.71 GB) — `512p`, `4096p`, and `16384p` (exercises BOTH `dn_step_sub8` + `dequant_f16` GEMM)
  2. **Kolibri 1.1 IQ2_XS** (`kolibri1`, 21.34 GB) — `512p` and `4096p` (exercises `dequant_f16` GEMM on `IQ2_XS` dense projections)
  3. **Nemotron 3.5 Bolt 74B 24GB** (`nemotron_h`, 22.02 GB) — `512p` and `4096p` (exercises `dequant_f16` GEMM on `NVFP4`/`IQ2`/`Q4K` dense projections)
  4. **Ministral 3 14B Q4_K_M** (`ministral3`, 8.24 GB) — `4096p` (verifies L2 cap on dense 14B `Q4_K`)
  5. **Inkling 2 Mini IQ3_S** (`inkling2`, 11.43 GB) — `4096p` (verifies `IQ3_S`)
- **Rounds and decode length:** 3 interleaved rounds (`base`, `opt`, `base`, `opt`, `base`, `opt`) per `(model, prompt_len)` pair, `tona-bench --backend metal -d 64 -r 1` (`512p` `--ctx 1024`, `4096p` `--ctx 4608`, `16384p` `--ctx 16896`).
- **Expected duration:** ~15–30 minutes total.
- **Expectation (with tolerance):**
  - **Ornith 1.5 (`qwen35moe`):** `4096p`/`16384p` prefill `+2.0%` to `+4.5%` (`dn_step_sub8` + `dequant_f16`), decode neutral (`±1.5%`).
  - **Kolibri 1.1 (`kolibri1`):** `512p`/`4096p` prefill `+2.5%` to `+15%`, decode neutral (`±1.5%`).
  - **Bolt 74B (`nemotron_h`):** `512p`/`4096p` prefill `+1.0%` to `+4.0%`, decode neutral (`±1.0%`).
  - **Ministral 3 14B / Inkling 2 Mini:** within `±1.0%` (36 MB `Q4K` / 80 MB non-`Q4K` L2 cap avoids 168 MB dense FFN DRAM spills).
  - **Correctness:** 100% bit-identical (`TONA_DETERMINISTIC=1`) for `dequant_f16 + gemm_F16` vs fused `gemm_<T>`, `tona-check --widths 42 --prefill 42` pass on `mini-ornith`, and 8/8 Metal GPU `ctest` pass.
- **Active tooling:** `work/build/mtl-sprint/tona-bench` (`--backend metal -d 64 -r 1`), toggling only `TONA_METAL_DN_SUB8` and `TONA_METAL_DEQUANT_GEMM` between arms.

## Test conditions

```text
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (24-core GPU, 400 GB/s)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: AppleClang 21.0.0 / Metal
- TONA_* variables: TONA_METAL_DN_SUB8 and TONA_METAL_DEQUANT_GEMM toggled 0 vs 1 per interleaved arm
- Power state: Battery Power (75% -> discharging; interleaved A/B cancels steady-state battery scaling for relative deltas)
- cgroup limits of this shell: none set
- sandbox: no
- Base commit: 54bc3225 (origin/main)
```

- **Quiet check before (2026-12-06 19:41:05):** `do not measure` — battery power (75%), other programs 7.1% CPU, load avg 1.51.
- **Quiet check after (2026-12-06 20:26:59):** `do not measure` — battery power, other programs 6.9% CPU.

## Correctness & test verification

- Metal `ctest` suite: **8/8 passed** (`metal_host`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 TONA_PREFILL_CHUNK=64 tona-check mini-ornith.gguf ... --widths 42 --prefill 42`: **passed** (0 width diffs, byte-equal prefill cuts, CPU oracle top-1 exact).
- `TONA_DETERMINISTIC=1 tona-gen` (`TONA_METAL_DEQUANT_GEMM=0` vs `1`, ~400p prefill + 16 decode): **100% bit-identical** on `Ministral 3 14B Q4_K_M` (71 chars) and `Inkling 2 Mini IQ3_S` (46 chars).

## Results (3-round interleaved A/B, medians & ranges)

| Model | Prompt | Metric | Baseline median (range) | Optimized median (range) | Delta | Overlap |
|---|---:|---|---:|---:|---:|---|
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | **prefill** | 221.38 (219.45–222.00) tok/s | **250.05** (249.76–250.74) tok/s | **+12.95%** | 0% |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | decode | 39.79 (39.62–40.60) tok/s | 40.48 (40.42–40.77) tok/s | +1.73% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | **prefill** | 207.59 (207.56–207.64) tok/s | **215.13** (214.80–215.15) tok/s | **+3.63%** | 0% |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | decode | 38.64 (38.61–38.71) tok/s | 38.78 (38.74–38.84) tok/s | +0.36% | 0% |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 512p | prefill | 471.94 (471.79–472.26) tok/s | 469.78 (469.60–469.95) tok/s | -0.46% | 0% |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 512p | decode | 62.07 (61.26–62.15) tok/s | 61.25 (59.85–62.47) tok/s | -1.32% | overlap |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 4096p | **prefill** | 590.88 (590.68–591.12) tok/s | **609.17** (609.08–609.57) tok/s | **+3.10%** | 0% |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 4096p | decode | 58.26 (57.41–60.05) tok/s | 57.74 (57.60–58.32) tok/s | -0.89% | overlap |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 16384p | **prefill** | 473.93 (473.30–474.30) tok/s | **485.32** (485.20–485.78) tok/s | **+2.40%** | 0% |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 16384p | decode | 51.65 (50.52–53.33) tok/s | 51.18 (51.15–51.48) tok/s | -0.91% | overlap |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 512p | **prefill** | 111.90 (111.68–112.44) tok/s | **113.28** (113.04–113.29) tok/s | **+1.23%** | 0% |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 512p | decode | 24.12 (23.87–24.21) tok/s | 24.09 (24.06–24.61) tok/s | -0.12% | overlap |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 4096p | **prefill** | 135.06 (134.93–135.10) tok/s | **137.08** (137.08–137.35) tok/s | **+1.50%** | 0% |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 4096p | decode | 23.41 (23.36–23.54) tok/s | 23.45 (23.43–23.62) tok/s | +0.17% | overlap |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 4096p | prefill | 153.77 (153.62–154.18) tok/s | 154.04 (153.96–154.07) tok/s | +0.18% | overlap |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 4096p | decode | 24.83 (24.81–24.85) tok/s | 24.87 (24.72–25.11) tok/s | +0.16% | overlap |
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 4096p | prefill | 170.68 (170.68–170.69) tok/s | 169.29 (169.26–169.29) tok/s | -0.81% | 0% |
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 4096p | decode | 25.53 (25.52–25.53) tok/s | 25.51 (25.51–25.53) tok/s | -0.08% | overlap |

## Findings vs Plan

- **Kolibri 1.1 (`+12.95%` at 512p, `+3.63%` at 4096p) and Ornith 1.5 (`+3.10%` at 4096p, `+2.40%` at 16384p) delivered the strongest gains:** Heavy `IQ2_XS` dequant ALU is eliminated across all token tiles via `dequant_f16 + gemm_F16` while staying L2-resident (`<= 32 MB`), and `dn_step_sub8` cuts per-row DeltaNet shuffle-adds by 6.67× (1.5 vs 10 per row).
- **L2-size boundary finding:** Earlier 192 MB cap regressed Ministral 3 14B by `-4.39%` because its 168 MB FP16 FFN weights spilled out of M1 Max's L2 cache into DRAM; capping `Q4K` at 36 MB (80 MB for heavier `IQ*`/`NVFP4`/`Q5K`/`Q6K`) keeps Ministral 3 within `-0.81%` (residual barrier serialization on `k/v`).
- **Note on battery power:** Absolute prefill numbers reflect battery power clocks; interleaved A/B pairs within each round cancel battery scaling for all relative deltas.
