# Metal Decode Wave 2 (8-Lane Q4K/Q6K, Fused Expert SwiGLU, Q8_0/F32/IQ3_S) — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:** 3-round interleaved A/B decode benchmark comparing `origin/main` (`54bc3225`, `work/tmp/wave2-base/tona-bench`) against `perf/metal-decode-wave2` (`work/build/mtl-sprint/tona-bench`) on Apple M1 Max 32 GiB across all 5 resident launch models:
  1. **Ornith 1.5 35B-A3B Q4_K_M** (`qwen35moe`, 2.02 GB/tok active: 57% `Q4_K`, 39% `Q6_K`, 4% `F32`) — `512p` (`--ctx 1024`) and `4096p` (`--ctx 4608`), exercising 8-lane `mve_q4k`/`mvg_Q4K` (`k >= 1024`), fused `mve_swiglu_q4k`, 8-lane `rows_dot_q6k_8`, and `rows_dot_f32`
  2. **Inkling 2 Mini IQ3_S** (`inkling2`, 27% `Q5_K`, 16% `IQ4_NL`, 13% `Q6_K`, 9% `F32`, `IQ3_S`) — `512p` and `4096p`, exercising `rows_dot_q6k_8`, `rows_dot_q5k` (`uint4 hdr`), `rows_dot_q80`, `rows_dot_f32`, and `rows_dot_iq3s`
  3. **Kolibri 1.1 IQ2_XS** (`kolibri1`, 2.26 GB/tok active: 52% `Q5_K`, 14% `Q6_K`, 8% `F32`, 8% `Q8_0`) — `512p` and `4096p`, exercising `rows_dot_q6k_8`, `rows_dot_q5k` (`uint4 hdr`), `rows_dot_q80`, and `rows_dot_f32`
  4. **Ministral 3 14B Q4_K_M** (`ministral3`, 7.85 GB/tok active) — `512p` counter-check (uses `m3_mv_*`)
  5. **Nemotron 3.5 Bolt 74B 24GB** (`nemotron_h`) — `512p` counter-check
- **Rounds and decode length:** 3 interleaved rounds (`base`, `opt`, `base`, `opt`, `base`, `opt`) per `(model, prompt_len)` pair, `tona-bench --backend metal -d 64 -r 1`.
- **Expected duration:** ~15–20 minutes total.
- **Expectation (with tolerance):**
  - **Ornith 1.5 (`qwen35moe`):** decode `+3.5%` to `+7.0%` at `512p` and `4096p` (8-lane `mve_q4k` + fused `mve_swiglu_q4k` + 8-lane `rows_dot_q6k_8`), prefill neutral (`±1.0%`).
  - **Inkling 2 Mini (`inkling2`):** decode `+1.0%` to `+3.0%` (`rows_dot_q6k_8` + `rows_dot_q80` + `rows_dot_f32` + `rows_dot_iq3s`), prefill neutral (`±1.0%`).
  - **Kolibri 1.1 (`kolibri1`):** decode `+0.2%` to `+1.5%`, prefill neutral (`±1.0%`).
  - **Ministral 3 14B / Bolt 74B:** decode and prefill neutral (`±1.0%`).
  - **Correctness:** 9/9 Metal `ctest` passing, `tona-check --widths 42 --prefill 42` passing on `mini-ornith`, and `TONA_DETERMINISTIC=1 tona-gen` matching baseline tokens.
- **Active tooling:** `work/tmp/wave2-base/tona-bench` (`origin/main`) vs `work/build/mtl-sprint/tona-bench` (`perf/metal-decode-wave2`), `--backend metal -d 64 -r 1`, no `TONA_*` overrides during speed runs.

## Test conditions

```text
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (24-core GPU, 400 GB/s)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: AppleClang 21.0.0 / Metal
- TONA_* variables: none set during speed runs (TONA_DETERMINISTIC=1 only in correctness checks)
- Power state: AC power
- cgroup limits of this shell: none set
- sandbox: no
- Base commit: 54bc3225 (origin/main)
```

- **Quiet check before (2026-12-06 20:56:57):** `warning` — other programs 10.1% CPU, load avg 2.95 (lagging from preceding build/tests).
- **Quiet check after (2026-12-06 21:14:17):** `warning` — other programs 11.0% CPU.

## Correctness & test verification

- Metal `ctest` suite: **9/9 passed** (`metal_host`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `metal_fp16_audit`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 TONA_PREFILL_CHUNK=64 tona-check mini-ornith.gguf Hello --backend metal --widths 42 --prefill 42 -n 16`: **passed** (0 width diffs, byte-equal prefill cuts, CPU oracle top-1 exact).
- `TONA_DETERMINISTIC=1 tona-gen` (`origin/main` vs `perf/metal-decode-wave2`, 32 decode tokens): **100% identical** on:
  - `Ornith 1.5 35B-A3B Q4_K_M` (104 chars)
  - `Kolibri 1.1 IQ2_XS` (151 chars)
  - `Inkling 2 Mini IQ3_S` (71 chars)

## Results (3-round interleaved A/B, medians & ranges)

| Model | Prompt | Metric | Baseline median (range) | Wave 2 median (range) | Delta | Overlap |
|---|---:|---|---:|---:|---:|---|
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 512p | **decode** | 61.49 (61.20–61.74) tok/s | **64.58** (64.56–64.80) tok/s | **+5.03%** | 0% |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 512p | prefill | 472.66 tok/s | 472.85 tok/s | +0.04% | overlap |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 4096p | **decode** | 59.04 (58.91–61.55) tok/s | **61.22** (60.58–61.34) tok/s | **+3.69%** | overlap |
| **Ornith 1.5 35B-A3B** (`qwen35moe`) | 4096p | prefill | 591.17 tok/s | 590.97 tok/s | -0.03% | overlap |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 512p | decode | 26.82 (26.82–26.93) tok/s | 26.74 (26.61–26.87) tok/s | -0.30% | overlap |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 512p | prefill | 199.19 tok/s | 200.24 tok/s | +0.53% | 0% |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 4096p | **decode** | 25.15 (24.98–25.25) tok/s | **25.44** (24.96–25.58) tok/s | **+1.15%** | overlap |
| **Inkling 2 Mini IQ3_S** (`inkling2`) | 4096p | prefill | 153.86 tok/s | 153.90 tok/s | +0.03% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | **decode** | 39.64 (39.59–39.67) tok/s | **39.99** (39.95–40.05) tok/s | **+0.88%** | 0% |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | prefill | 239.19 tok/s | 238.71 tok/s | -0.20% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | **decode** | 39.11 (38.88–39.24) tok/s | **39.26** (38.99–39.28) tok/s | **+0.38%** | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | prefill | 207.76 tok/s | 207.90 tok/s | +0.07% | overlap |
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 512p | decode | 27.92 (27.89–27.96) tok/s | 27.92 (27.03–27.92) tok/s | +0.00% | overlap |
| **Ministral 3 14B Q4_K_M** (`ministral3`) | 512p | prefill | 183.90 tok/s | 183.82 tok/s | -0.04% | overlap |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 512p | decode | 24.14 (24.06–24.21) tok/s | **24.15** (24.13–24.24) tok/s | **+0.04%** | overlap |
| **Bolt 74B-A9B 24GB** (`nemotron_h`) | 512p | prefill | 112.14 tok/s | 111.97 tok/s | -0.15% | overlap |

## Decode Bandwidth Audit & Drop Record

- **Active decode weight audit on Apple M1 Max (24-core GPU):**
  - `Ministral 3 14B`: `7.85 GB/tok` (74% `Q4_K`, 26% `Q6_K`) — already at `28.3 tok/s` (`87%` of the `32.6 tok/s` zero-ALU bandwidth ceiling measured in `2026-12-05-metal-ministral3-decode-m1max.md` on the 24-core M1 Max).
  - `Ornith 1.5 35B-A3B`: `2.02 GB/tok` active (57% `Q4_K`, 39% `Q6_K`, 4% `F32`) — upgrading `mve_q4k`/`mvg_Q4K` (`k >= 1024`) to 8-lane `rows_dot_q4k`, fusing `mve_swiglu_q4k` (eliminating 40 `swiglu` dispatches + 40 barriers/token), and upgrading `rows_dot_q6k` (`k >= 1024`) to 8-lane superblocks delivered **+5.03%** (`512p`, 0% overlap) and **+3.69%** (`4096p`).
  - `Kolibri 1.1 IQ2_XS`: `2.26 GB/tok` active (52% `Q5_K`, 14% `Q6_K`, 8% `F32`, 8% `Q8_0`) — `TONA_METAL_PROFILE=1` showed 91% of GPU time in matvecs (`experts` 26.9%, `shexp` 25.7%, `qkv` 17.8%, `o_proj` 10.6%, `router` 7.9%). Wave 2 delivered **+0.62%** (`512p`, 0% overlap) and **+0.38%** (`4096p`).
  - `Inkling 2 Mini IQ3_S`: `27% Q5_K, 16% IQ4_NL, 13% Q6_K, 9% F32, IQ3_S` — Wave 2 delivered **+1.15%** (`4096p`) and neutral (`-0.30%`, `512p`).
- **Drop record — 2-lane `rows_dot_q80` (`Q8_0`):**
  - Bolt 74B has 114 `Q8_0` tensors including a 570 MB `output.weight` (`4096 x 131072`). 2-lane `rows_dot_q80` (16 `x` registers + 4 `packed_ushort4` loads/row) regressed Bolt 74B decode by `-1.03%` (`24.16 -> 23.91 tok/s`). Dropping `rows_dot_q80` while keeping low-register 4-lane `rows_dot_fast32<Q80>` + `dot8_q80` recovered Bolt 74B to `+0.04%` (`24.14 -> 24.15 tok/s`) and further improved Kolibri 1.1 `512p` to `+0.88%` (`39.64 -> 39.99 tok/s`, 0% overlap).
- **Drop record — 8-lane `Q5_K` with hoisted `l0..l3/h0..h3` + `0x6400u` FP16 magic:**
  - Tested on Kolibri 1.1 (`52% Q5_K`) and Inkling 2 Mini (`27% Q5_K`); regressed decode by `-2.72%` (`43.06 -> 41.89`) and `-1.17%` (`27.34 -> 27.02`) due to holding both `q` and `qh` (`uint4` + `uint4`) alongside 34 `x` registers (`>80` registers/thread -> low occupancy on 24-core M1 Max). Even 16-lane `Q5_K` with `0x6400u` deinterleaving regressed `lm_head` (`36.1 -> 40.3 ms`) and `qkv` (`391.9 -> 400.4 ms`). Dropped in favor of keeping 16-lane `rows_dot_q5k` low-register with coalesced `uint4 hdr`.
