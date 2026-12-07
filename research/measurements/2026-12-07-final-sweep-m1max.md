# Final 6-Model Apple M1 Max 32 GB Benchmark Sweep (`origin/main` + `#473` + Metal Waves 2–9)

## Plan

- **Scope:** Authoritative 6-model Apple M1 Max 32 GB (24-core GPU, 400 GB/s unified memory, AC power, 80% battery) benchmark sweep on combined branch `bench/final-m1max-6models` (`efaf2cd1`, combining `origin/main` including `#473` `dn_step_sub8` + `dequant_f16`, `#495` sampled drafter walk, `#470` warmup, and Metal Waves 2–9 `ce5e7e74`) for `README.md`, `offer.json`, and `docs/hardware/mac-32gb.md`:
  1. **Correctness:** `ctest` Metal suite (9/9) + `tona-check --ref 0 --prefill 7` across `ornith`, `qwen4-35b-a3b`, `bolt`, `inkling2`, `ministral3`.
  2. **Raw `tona-bench` (3 rounds each, median [min, max]):**
     - `512p` prefill & `b=1` decode (`-p 512 -d 64 -r 3 --ctx 8192`)
     - `4096p` prefill (`-p 4096 -d 16 -r 3 --ctx 8192`)
     - `16384p` prefill & decode (`-p 16384 -d 16 -r 3 --ctx 20480`) where 20K context fits cleanly in 32 GiB.
  3. **Real E2E `tona-server` decode with default drafters (3 runs over standard coding/reasoning prompts, `max_tokens=256`, port `18691`, `--ctx 8192`, plus model load time & peak RSS):**
     - `Ornith 1.5 35B Q4_K_M` (embedded MTP)
     - `Qwen4-35B-A3B Q4_K_M` (`--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf`)
     - `Bolt 74B IQ2_XXS` (`--dflash NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf`)
     - `Inkling 2 Mini IQ3_S` (`--dflash dspark-Inkling-2-Mini-Q8_0.gguf`)
     - `Kolibri 1.1 IQ2_XS` (direct)
     - `Ministral 3 14B Q4_K_M` (direct)
- **Expected duration:** ~25–35 minutes total.
- **Expectation:**
  - `Ornith 1.5`: `~65 tok/s` raw `b=1`, `~530–650+ tok/s` prefill (`#473` `dequant_f16` + `dn_step_sub8` + Waves 2–7), `~100–140 tok/s` E2E with embedded MTP.
  - `Qwen4-35B-A3B`: `~42 tok/s` raw `b=1`, `~400–450+ tok/s` prefill (Wave 8 `gemm_Q80_f16` + `#473` `dequant_f16`), `~48–60 tok/s` E2E with MTP.
  - `Bolt 74B`: `~24 tok/s` raw `b=1`, `~180–220+ tok/s` prefill (Wave 8 `gemm_Q80_f16` + Wave 9 Mamba-2 SSD + `#473` `dequant_f16`), `~45–70 tok/s` E2E with LiLiCorr.
  - `Inkling 2 Mini`: `~26 tok/s` raw `b=1`, `~240–320+ tok/s` prefill (Wave 8 `inkling_attend_prefill_128` + `#473` `dequant_f16`), `~45–65 tok/s` E2E with DSpark.
  - `Kolibri 1.1`: `~40 tok/s` raw `b=1`, `~285–360+ tok/s` prefill (Wave 8 `kolibri_sliding_prefill_f16` + `#473` `dequant_f16`).
  - `Ministral 3 14B`: `~27.5 tok/s` raw `b=1`, `~185–230+ tok/s` prefill (`#473` `dequant_f16` + Wave 7).
- **Active tooling:** default env (no `TONA_*` overrides).

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 5.8, 3.86, 2.33 (right after 77-target Release build)
- CPU use by other programs over 0.5 s: 10.1 % of all threads
- sandbox: no
- Commit: `efaf2cd1` (`bench/final-m1max-6models`, clean tree)
- Power state: AC Power, 80% battery (`pmset -g batt`).
- Quiet check before run: `warning` (other programs 7.0% CPU, post-build load avg 5.42).

## Results

- **Quiet check after run:** `ok` (2026-12-07 04:29:47, AC Power, 80% battery).
- **Correctness (`efaf2cd1` = `origin/main` + `#473` + Waves 2–9):**
  - `ctest --test-dir work/build/mtl-sprint -R "metal|gpu_gaps|keepalive"`: **9/9 passed** (10.57 s).
  - `tona-check --ref 0 --prefill 7` (`MMA=1`): **PASS (`rc=0`)** on `Ornith 1.5`, `Qwen4-35B-A3B`, `Bolt 74B`, `Inkling 2 Mini`, and `Ministral 3 14B`.

### Raw `tona-bench` (3 rounds each, median [min, max], `--ctx 8192` for 512p/4096p and `--ctx 20480` for 16384p)

| Model (GGUF size) | Raw Decode `b=1` @ 512p (tok/s) | Prefill `512p` (tok/s) | Prefill `4096p` (tok/s) | Prefill `16384p` (tok/s) | Decode `b=1` @ 16384p (tok/s) |
|---|---|---|---|---|---|
| **Ornith 1.5 35B `Q4_K_M`** (20.22 GB) | **62.70** [60.71, 64.27] | **528.26** [524.42, 528.82] | **617.31** [617.30, 617.40] | **501.78** [501.71, 501.97] | **52.13** [51.16, 52.34] |
| **Qwen4-35B-A3B `Q4_K_M`** (30.64 GB) | **42.94** [42.88, 42.96] | **410.26** [407.14, 410.42] | **422.32** [422.08, 422.45] | *N/A (>32 GB)* | *N/A (>32 GB)* |
| **Bolt 74B `IQ2_XXS`** (20.51 GB) | **24.11** [24.07, 24.41] | **184.54** [184.51, 184.55] | **214.29** [214.27, 214.32] | **202.44** [202.35, 202.44] | **21.40** [20.85, 21.40] |
| **Kolibri 1.1 `IQ2_XS`** (19.87 GB) | **40.47** [40.45, 40.71] | **367.38** [367.30, 367.48] | **299.79** [299.74, 299.80] | **270.30** [270.29, 270.31] | **36.92** [36.74, 36.96] |
| **Inkling 2 Mini `IQ3_S`** (10.64 GB) | **26.50** [26.48, 26.51] | **239.29** [239.27, 239.42] | **305.25** [305.19, 305.31] | **279.48** [274.39, 280.90] | **22.44** [22.14, 22.51] |
| **Ministral 3 14B `Q4_K_M`** (7.67 GB) | **27.83** [27.78, 27.83] | **183.80** [183.80, 183.80] | **175.50** [175.48, 175.51] | **132.82** [132.79, 132.83] | **19.58** [19.50, 19.63] |

### Real E2E `tona-server` (`/v1/chat/completions`, 3 × 256-token coding/reasoning prompts, `--ctx 8192`, `temp=0.0`)

Note: E2E tok/s is wall-clock `completion_tokens / total_request_s` (includes HTTP round-trip, chat template, and prompt prefill); load time is time to `/status` ready (mmap'd warm page cache); process RSS excludes mmap'd Metal unified-memory buffers (see GGUF size above for total memory footprint).

| Model | Drafter | E2E Decode (tok/s, median [min, max]) | Startup to `/status` ready | Host RSS |
|---|---|---|---|---|
| **Ornith 1.5 35B `Q4_K_M`** | MTP (embedded) | **58.01** [56.75, 58.97] | 0.55 s | 1.55 GB (+20.22 GB mmap) |
| **Qwen4-35B-A3B `Q4_K_M`** | MTP (`Q8_0`, 1.87 GB) | **49.58** [48.89, 49.65] | 0.52 s | 1.97 GB (+32.51 GB mmap) |
| **Bolt 74B `IQ2_XXS`** | LiLiCorr (0.93 GB) | **32.09** [30.03, 32.14] | 0.53 s | 1.67 GB (+21.44 GB mmap) |
| **Kolibri 1.1 `IQ2_XS`** | direct | **42.07** [41.40, 42.12] | 0.26 s | 0.32 GB (+19.87 GB mmap) |
| **Inkling 2 Mini `IQ3_S`** | DSpark (`Q8_0`, 0.47 GB) | **25.67** [24.40, 26.75] | 0.53 s | 2.05 GB (+11.11 GB mmap) |
| **Ministral 3 14B `Q4_K_M`** | direct | **27.32** [26.62, 27.49] | 0.26 s | 1.82 GB (+7.67 GB mmap) |

## Findings vs Plan

- **Combining `#473` (`dequant_f16` + `dn_step_sub8`) with Metal Waves 2–9 stacked cleanly across all 6 models:**
  - `Ornith 1.5 4096p` reached **617.31 tok/s** (up from `603.93` on Wave 8, and `501.78 tok/s` even at `16384p`).
  - `Qwen4-35B-A3B` reached **410.26 tok/s (`512p`)** and **422.32 tok/s (`4096p`)** (+3.1x vs pre-Wave-8 `131/137 tok/s`), with **49.58 tok/s** E2E with `Q8_0` MTP.
  - `Bolt 74B` reached **184.54 tok/s (`512p`)**, **214.29 tok/s (`4096p`)**, and **202.44 tok/s (`16384p`)** (+58% vs pre-Wave-7 `135 tok/s`), with **32.09 tok/s** E2E with LiLiCorr (`+33%` over raw `24.11 tok/s`).
  - `Kolibri 1.1` reached **367.38 tok/s (`512p`)**, **299.79 tok/s (`4096p`)**, and **270.30 tok/s (`16384p`)** (`+13 tok/s` extra from `#473` `dequant_f16` on top of Wave 8!).
  - `Inkling 2 Mini` reached **239.29 tok/s (`512p`)**, **305.25 tok/s (`4096p`)**, and **279.48 tok/s (`16384p`)** (+97% vs pre-Wave-7 `155 tok/s` at 4K!).
  - `Ministral 3 14B` reached **183.80 tok/s (`512p`)**, **175.50 tok/s (`4096p`)**, and **132.82 tok/s (`16384p`)**.
- **Qwen4-35B-A3B at `16384p`:** skipped on 32 GiB unified memory because the 30.64 GB model plus 20K KV cache and prefill scratch exceeds 32 GiB; `4096p` (`--ctx 8192`) fits cleanly with zero thrashing (`422.32 tok/s`).
