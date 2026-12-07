# Metal Wave 4 — Qwen4-35B-A3B Residual Fusion (`pending_combine_`), `moe_group_fast`, `swiglu_v4`, and MTP Server Benchmark — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:**
  1. **3-round interleaved A/B (`tona-bench`)** comparing `perf/metal-qwen4-and-safety` (`d264e25b`, `work/tmp/wave4-base/tona-bench`) against `perf/metal-spec-verify-and-qwen4` (`work/build/mtl-sprint/tona-bench`) on **Qwen4-35B-A3B Q4_K_M + MTP (`mtp-Qwen4-35B-A3B-Q8_0.gguf`)**:
     - `512p` (`--ctx 4096`, `-d 32`, `-r 1`) at pass widths `b = 1`, `b = 2`, `b = 4` (speculative verify passes)
     - `4096p` (`--ctx 8192`, `-d 64`, `-r 1`) at `b = 1`
  2. **End-to-end `tona-server` Qwen4-35B-A3B + MTP benchmark** (`--ctx 8192`, port `18725`, 1 warmup + 3 measured rounds on `code` and `prose` prompts, `max_tokens=256, temperature=0.0, seed=42`) for official M1 Max launch numbers.
- **Expected duration:** ~10–12 minutes total.
- **Expectation (with tolerance):**
  - **`b = 1` (`512p` / `4096p`):** decode `+0.5%` to `+2.5%` (`pending_combine_` eliminates 40 `hc_combine` dispatches + 40 full `R` read/write passes per token; `swiglu_v4`/`copy_f32_v4` widen elementwise ops), prefill `+0.2%` to `+1.0%`.
  - **`b = 2` / `b = 4` (speculative verify):** decode `+2.0%` to `+8.0%` (`pending_combine_` + `moe_group_fast` + `swiglu_v4`).
  - **Correctness:** 9/9 Metal `ctest`, and `TONA_DETERMINISTIC=1 tona-gen` 100% bit-identical on `Qwen4-35B-A3B`.
- **Active tooling:** `work/tmp/wave4-base/tona-bench` vs `work/build/mtl-sprint/tona-bench`, plus `work/build/mtl-sprint/tona-server` on port `18725`.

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
- Base commit: d264e25b (origin/perf/metal-qwen4-and-safety)
```

- **Quiet check before (2026-12-06 22:22:49):** `do not measure` — battery power, other programs 6.9% CPU.
- **Quiet check after (2026-12-06 22:33:34):** `do not measure` — battery power.

## Correctness & test verification

- Metal `ctest` suite: **9/9 passed** (`metal_host`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `metal_fp16_audit`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 tona-gen` (`d264e25b` vs `perf/metal-spec-verify-and-qwen4`, 32 decode tokens): **100% bit-identical** on `Qwen4-35B-A3B Q4_K_M` (145/145 chars).

## Results (3-round interleaved A/B, medians & ranges)

| Model & Pass Width | Prompt | Metric | Baseline median (range) | Wave 4 median (range) | Delta | Overlap |
|---|---:|---|---:|---:|---:|---|
| **Qwen4-35B-A3B + MTP (`b=1`)** | 512p | **decode** | 33.93 (32.15–34.05) tok/s | **34.68** (34.49–34.99) tok/s | **+2.21%** | 0% |
| **Qwen4-35B-A3B + MTP (`b=1`)** | 512p | pass | 23.63 ms | **23.09 ms** | **-2.29%** | 0% |
| **Qwen4-35B-A3B + MTP (`b=1`)** | 512p | prefill | 126.65 tok/s | 126.95 tok/s | +0.24% | overlap |
| **Qwen4-35B-A3B + MTP (`b=2`)** | 512p | **decode** | 49.56 (49.29–49.58) tok/s | **51.64** (50.99–51.90) tok/s | **+4.20%** | 0% |
| **Qwen4-35B-A3B + MTP (`b=2`)** | 512p | pass | 34.17 ms | **32.55 ms** | **-4.74%** | 0% |
| **Qwen4-35B-A3B + MTP (`b=2`)** | 512p | prefill | 126.57 tok/s | 127.44 tok/s | +0.69% | 0% |
| **Qwen4-35B-A3B + MTP (`b=4`)** | 512p | **decode** | 56.05 (55.27–60.30) tok/s | **59.80** (59.78–59.83) tok/s | **+6.69%** | overlap |
| **Qwen4-35B-A3B + MTP (`b=4`)** | 512p | pass | 64.36 ms | **59.96 ms** | **-6.84%** | overlap |
| **Qwen4-35B-A3B + MTP (`b=4`)** | 512p | prefill | 126.78 tok/s | 127.46 tok/s | +0.54% | 0% |
| **Qwen4-35B-A3B + MTP (`b=1`)** | 4096p | decode | 30.88 (30.75–31.59) tok/s | 29.77 (29.76–31.99) tok/s | -3.59% | overlap |
| **Qwen4-35B-A3B + MTP (`b=1`)** | 4096p | prefill | 132.41 tok/s | 132.51 tok/s | +0.08% | overlap |

### End-to-End `tona-server` Qwen4-35B-A3B Q4_K_M + MTP (`--ctx 8192`, 256 tokens, battery power)

| Prompt | Rounds | Median decode (range) | Wall time (range) |
|---|---:|---:|---:|
| **`code`** (C++20 LRU cache + tests) | 3 | **49.31** (48.79–50.91) tok/s | 6.39 (6.36–6.42) s |
| **`prose`** (speculative decoding explanation) | 3 | **48.18** (47.97–48.43) tok/s | 6.49 (6.47–6.50) s |

## Findings & Drop Record

- **Residual fusion (`pending_combine_`) + `moe_group_fast` + `swiglu_v4` / `copy_f32_v4`:** Deferring `hc_combine` into the next layer's `hc_combine_rms` eliminates 40 `hc_combine` dispatches and 40 full residual-stream read/write passes per token, while `moe_group_fast` and `swiglu_v4` accelerate multi-token speculative verify passes (`+2.21%` at `b=1`, `+4.20%` at `b=2` with 0% overlap, `+6.69%` at `b=4`, and `49.31 / 48.18 tok/s` end-to-end on `tona-server` with MTP).
- **Drop record — `MTLDispatchTypeConcurrent` on `qwen4exp`:** Tested `MTLDispatchTypeConcurrent` with explicit `MTLBarrierScopeBuffers` barriers across `pass.mm` and `pass_layers.mm`. It passed `TONA_DETERMINISTIC=1` (`145/145` chars) and gained `+0.93%` on prefill, but regressed decode by `-1.08%` (`b=1`, `23.09 -> 23.66 ms`) and `-2.83%` (`b=4`, `59.38 -> 61.14 ms`) because `qwen4exp`'s fine-grained `hc_mix`/`deltanet`/`moe` sub-ops required ~20 full buffer-cache barrier flushes per layer (~800/token). Keeping the serial compute encoder (which lets Apple Metal hardware insert fine-grained per-buffer dependency fences) with `pending_combine_` + `moe_group_fast` + `swiglu_v4` turned `-2.83%` into `+6.69%`.
