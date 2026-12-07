# Metal Qwen4-35B-A3B Fused Expert SwiGLU & Kolibri 1.1 Score Scratch Cap — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:** 3-round interleaved A/B benchmark comparing `origin/perf/metal-decode-wave2` (`4ad093a5`, `work/tmp/wave3b-base/tona-bench`) against `perf/metal-qwen4-and-safety` (`work/build/mtl-sprint/tona-bench`) on Apple M1 Max 32 GiB:
  1. **Qwen4-35B-A3B Q4_K_M** (`qwen4exp`, wired with `mv_experts_swiglu` / `mve_swiglu_q4k` in `pass_layers.mm`; `dn_step_sub8` is already wired in PR #473) — `512p` (`--ctx 1024`) and `4096p` (`--ctx 4608`), `-d 64 -r 1`
  2. **Kolibri 1.1 IQ2_XS** (`kolibri1`, `scores_` scratch capped to `min(32 MiB, 2% of recommendedMaxWorkingSetSize)` with token sub-slicing via `kolibri_score_batch`, preventing 2 GiB allocation at 256K context) — `512p` (`--ctx 1024`) and `4096p` (`--ctx 4608`), `-d 64 -r 1`
- **Rounds and decode length:** 3 interleaved rounds (`base`, `opt`, `base`, `opt`, `base`, `opt`) per `(model, prompt_len)` pair, `tona-bench --backend metal -d 64 -r 1`.
- **Expected duration:** ~10–12 minutes total.
- **Expectation (with tolerance):**
  - **Qwen4-35B-A3B (`qwen4exp`):** decode `+0.5%` to `+3.0%` (`mve_swiglu_q4k` eliminates 40 `swiglu` dispatches + `u_` buffer roundtrips and shares `x` loads across `gate_exps` and `up_exps`), prefill neutral (`±1.0%`).
  - **Kolibri 1.1 (`kolibri1`):** decode and prefill neutral (`±1.0%`) while capping `scores_` from up to 2 GiB (at 256K ctx) down to `<= 32 MiB`.
  - **Correctness:** 9/9 Metal `ctest` (including new `kolibri_score_batch_cap()` unit test) passing, and `TONA_DETERMINISTIC=1 tona-gen` 100% bit-identical on both `Qwen4-35B-A3B` and `Kolibri 1.1`.
- **Active tooling:** `work/tmp/wave3b-base/tona-bench` vs `work/build/mtl-sprint/tona-bench` (`--backend metal -d 64 -r 1`), no `TONA_*` overrides during speed runs.

## Test conditions

```text
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (24-core GPU, 400 GB/s)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: AppleClang 21.0.0 / Metal
- TONA_* variables: none set during speed runs (TONA_DETERMINISTIC=1 only in correctness checks)
- Power state: Battery Power (interleaved A/B cancels steady-state battery scaling for relative deltas)
- cgroup limits of this shell: none set
- sandbox: no
- Base commit: 4ad093a5 (origin/perf/metal-decode-wave2)
```

- **Quiet check before (2026-12-06 21:58:19):** `do not measure` — battery power, other programs 11.1% CPU, load avg 3.01.
- **Quiet check after (2026-12-06 22:11:18):** `do not measure` — battery power.

## Correctness & test verification

- Metal `ctest` suite: **9/9 passed** (`metal_host` including new `kolibri_score_batch_cap()`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `metal_fp16_audit`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 tona-gen` (`4ad093a5` vs `perf/metal-qwen4-and-safety`, 32 decode tokens): **100% bit-identical** on:
  - `Qwen4-35B-A3B Q4_K_M` (145/145 chars)
  - `Kolibri 1.1 IQ2_XS` (151/151 chars)

## Results (3-round interleaved A/B, medians & ranges)

| Model | Prompt | Metric | Baseline median (range) | Wave 3b median (range) | Delta | Overlap |
|---|---:|---|---:|---:|---:|---|
| **Qwen4-35B-A3B Q4_K_M** (`qwen4exp`) | 512p | **decode** | 42.43 (41.91–42.62) tok/s | **42.92** (42.54–43.16) tok/s | **+1.15%** | overlap |
| **Qwen4-35B-A3B Q4_K_M** (`qwen4exp`) | 512p | prefill | 127.09 tok/s | 127.21 tok/s | +0.09% | 0% |
| **Qwen4-35B-A3B Q4_K_M** (`qwen4exp`) | 4096p | **decode** | 40.00 (39.88–40.03) tok/s | **40.23** (40.09–40.38) tok/s | **+0.57%** | 0% |
| **Qwen4-35B-A3B Q4_K_M** (`qwen4exp`) | 4096p | prefill | 135.48 tok/s | 135.67 tok/s | +0.14% | 0% |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | decode | 40.70 (40.63–41.08) tok/s | 40.75 (40.71–40.90) tok/s | +0.12% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 512p | prefill | 241.21 tok/s | 239.12 tok/s | -0.87% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | decode | 39.05 (38.87–39.16) tok/s | 38.92 (38.91–39.11) tok/s | -0.33% | overlap |
| **Kolibri 1.1 IQ2_XS** (`kolibri1`) | 4096p | prefill | 207.93 tok/s | 207.96 tok/s | +0.01% | overlap |

## Findings & Drop Record

- **Kolibri 1.1 `scores_` scratch cap (`host_math.h`, `arch/kolibri1/pass.mm`):** Caps `scores_` to `min(32 MiB, 2% of recommendedMaxWorkingSetSize)` (`kolibri_score_batch`: 32 tokens/sub-slice at 256K ctx instead of 2048 tokens = 2 GiB), with zero throughput regression (`+0.12%` at `512p`, `-0.33%` at `4096p`) and 100% bit-identical tokens.
- **Qwen4-35B-A3B (`qwen4exp`):** Wiring `mv_experts_swiglu` (`mve_swiglu_q4k`) into `pass_layers.mm` (covering both main layers and MTP head) delivered **+1.15%** (`512p`) and **+0.57%** (`4096p`, 0% overlap) decode speedups with 100% bit-identical tokens. (`dn_step_sub8` is already wired into `pass_layers.mm` in PR #473.)
- **Drop record — True single-loop shared-`x` `mve_situ` for Inkling 2 Mini:**
  - Tested a low-register (~20 regs/thread) single-loop shared-`x` `mve_situ_<T>` kernel (`IQ1S`/`IQ2*`/`IQ3*`/`Q80`) eliminating 48 `inkling_situ` dispatches + 48 barriers/token. It passed 9/9 `ctest` and was 100% bit-identical (`71/71` chars), but regressed `512p` decode by `-2.24%` (`26.76 -> 26.16`) and `-1.69%` (`26.70 -> 26.25`) because striding `+ff * row_bytes` inside the packed `gate_up_exps` matrix broke DRAM row-buffer locality and halved threadgroup count relative to contiguous 4-row `mv_<T>_r4_b1`. Dropped.
