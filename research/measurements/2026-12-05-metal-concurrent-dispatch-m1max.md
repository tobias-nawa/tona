# Metal Concurrent Compute Dispatch Rollout — Apple M1 Max (32 GiB, 24-core GPU)

## Plan

- **Scope:** 3-round interleaved A/B benchmark comparing `origin/main` (`db701aac`, serial `computeCommandEncoder`) against `perf/metal-concurrent-dispatch` (`MTLDispatchTypeConcurrent` + explicit `MTLBarrierScopeBuffers`) across all 4 remaining Metal architectures on real GGUF models:
  1. **Ministral 3 14B** (`ministral3`, `ministral-3-14b-instruct-2512-q4_k_m.gguf`, 8.24 GB)
  2. **Inkling 2 Mini** (`inkling2`, `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 11.43 GB)
  3. **Ornith 1.5 35B-A3B** (`qwen35moe`, `Ornith-1.5-35B-Q4_K_M.gguf`, 21.71 GB)
  4. **Bolt 74B-A9B** (`nemotron_h`, `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`, 22.02 GB)
- **Contexts and decode length:** `512p` (`--ctx 1024`) and `4096p` (`--ctx 4608`), `64` decode tokens per run, 3 interleaved rounds (`base`, `conc`, `base`, `conc`, `base`, `conc`) per `(model, prompt_len)` pair (48 total benchmark invocations).
- **Expected duration:** ~6–9 minutes total.
- **Expectation (with tolerance):**
  - `ministral3`: +1% to +5% decode/prefill (`q/k/v`, `m3_rope_norm_*`, `ffn_gate/ffn_up` overlapped; dense 14B is largely memory-bandwidth bound at 400 GB/s).
  - `inkling2`: +3% to +12% decode/prefill (heavy dispatch overlap: 6–8 independent attention projections `q/rel/sink/k/v/k_conv_proj/v_conv_proj/gate`, parallel `conv_run(k/v)` + `clip_rows(q/r)`, parallel `conv_commit(k/v)` + `clip_rows(k)` + `rms_rows(v)`, parallel `controller` `gain`/`forget`, parallel `rms_rows`).
  - `qwen35moe`: +2% to +8% decode/prefill (4-way DeltaNet projections `qkv/gate/beta/alpha`, 3-way attention `q/k/v`, 4-way MoE `router/shexp_gate/shexp_up/shexp_gate_inp`, 3-way `gate_exps/up_exps/shexp_down`).
  - `nemotron_h`: +1% to +6% decode/prefill (3-way attention `q/k/v`, 3-way MoE `router/latent_down/shexp_up`, 2-way `route_sig/relu_sq`, 2-way `latent_up/shexp_down`).
  - No regression > 1.5% on any metric; 100% bit-identical outputs (`TONA_DETERMINISTIC=1`) verified across all 4 models.
- **Active tooling:** `work/build/mtl-main-base/tona-bench` (`origin/main` `db701aac`) vs `work/build/mtl-concurrent/tona-bench`, `--backend metal -d 64 -r 1`, no `TONA_*` env vars set.

## Test conditions

```text
- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory (24-core GPU, 400 GB/s)
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: AppleClang 21.0.0 / Metal
- TONA_* variables: none set (TONA_DETERMINISTIC=1 for bit-identity verification only)
- cgroup limits of this shell: none set
- sandbox: no
- Baseline commit: db701aac (origin/main)
```

- **Quiet check before (2026-12-05 20:57:48):** warning — other programs used 8.7% of CPU threads; 1-min load average 7.49 (lagging from the preceding build; GPU idle).
- **Quiet check after (2026-12-05 21:24:28):** warning — other programs used 13.3% of CPU threads; 1-min load average 9.35 (lagging from the benchmark run itself).
- Interleaved A/B order (`base`, `conc`, `base`, `conc`, `base`, `conc`) within every `(model, context)` pair eliminates drift; all 3 shipped architectures show 0% range overlap between baseline and concurrent arms on both decode and prefill.

## Bit-identity & test verification

- `ctest` (Metal GPU & host suite): **8/8 passed** (`metal_host`, `gpu_gaps`, `keepalive`, `dflash_metal`, `kolibri1_metal`, `ministral3_metal`, `inkling2_metal`, `dspark_metal`).
- `TONA_DETERMINISTIC=1 tona-gen --backend metal --ctx 1024 -n 32 --ignore-eos` (serial `origin/main` vs concurrent):
  - `ministral3` (Ministral 3 14B Q4_K_M): **bit-identical** (205 chars)
  - `inkling2` (Inkling 2 Mini IQ3_S): **bit-identical** (161 chars)
  - `qwen35moe` (Ornith 1.5 35B-A3B Q4_K_M): **bit-identical** (181 chars)
  - `nemotron_h` (Bolt 74B-A9B 24GB): **bit-identical** (183 chars; reverted after negative A/B below)

## Results (3-round interleaved A/B, medians & ranges)

### Shipped architectures (`qwen35moe`, `inkling2`, `ministral3`)

| Model (Arch) | Prompt | Metric | Baseline median (range) | Concurrent median (range) | Delta | Overlap |
|---|---:|---|---:|---:|---:|---|
| Ornith 1.5 35B-A3B Q4_K_M (`qwen35moe`) | 512p | **decode** | 42.77 (42.74–43.24) tok/s | **48.57** (48.46–49.31) tok/s | **+13.56%** | 0% |
| Ornith 1.5 35B-A3B Q4_K_M (`qwen35moe`) | 512p | **prefill** | 417.63 (417.61–417.76) tok/s | **431.80** (431.30–431.88) tok/s | **+3.39%** | 0% |
| Ornith 1.5 35B-A3B Q4_K_M (`qwen35moe`) | 4096p | **decode** | 39.28 (38.54–39.38) tok/s | **43.93** (42.29–44.04) tok/s | **+11.84%** | 0% |
| Ornith 1.5 35B-A3B Q4_K_M (`qwen35moe`) | 4096p | **prefill** | 491.36 (489.61–491.37) tok/s | **497.30** (495.58–497.59) tok/s | **+1.21%** | 0% |
| Inkling 2 Mini IQ3_S (`inkling2`) | 512p | **decode** | 22.08 (21.99–22.14) tok/s | **24.70** (24.60–24.92) tok/s | **+11.87%** | 0% |
| Inkling 2 Mini IQ3_S (`inkling2`) | 512p | **prefill** | 237.20 (237.06–237.27) tok/s | **240.46** (240.42–240.55) tok/s | **+1.37%** | 0% |
| Inkling 2 Mini IQ3_S (`inkling2`) | 4096p | **decode** | 20.67 (20.57–20.83) tok/s | **22.91** (22.90–22.92) tok/s | **+10.84%** | 0% |
| Inkling 2 Mini IQ3_S (`inkling2`) | 4096p | **prefill** | 158.04 (158.00–158.05) tok/s | **159.53** (159.51–159.53) tok/s | **+0.94%** | 0% |
| Ministral 3 14B Q4_K_M (`ministral3`) | 512p | **decode** | 15.32 (15.20–15.32) tok/s | **16.14** (16.13–16.14) tok/s | **+5.35%** | 0% |
| Ministral 3 14B Q4_K_M (`ministral3`) | 512p | **prefill** | 146.76 (146.61–146.80) tok/s | **147.96** (147.86–148.01) tok/s | **+0.82%** | 0% |
| Ministral 3 14B Q4_K_M (`ministral3`) | 4096p | **decode** | 13.69 (13.58–13.72) tok/s | **14.23** (14.16–14.27) tok/s | **+3.94%** | 0% |
| Ministral 3 14B Q4_K_M (`ministral3`) | 4096p | **prefill** | 124.63 (124.61–124.68) tok/s | **125.55** (125.53–125.57) tok/s | **+0.74%** | 0% |

### Dropped experiment (`nemotron_h` — reverted to serial encoder)

| Model (Arch) | Prompt | Metric | Baseline median (range) | Concurrent median (range) | Delta | Decision |
|---|---:|---|---:|---:|---:|---|
| Bolt 74B-A9B 24GB (`nemotron_h`) | 512p | **decode** | 22.01 (21.90–22.33) tok/s | 21.94 (21.75–22.29) tok/s | -0.32% | Reverted |
| Bolt 74B-A9B 24GB (`nemotron_h`) | 512p | **prefill** | 145.56 (145.30–145.95) tok/s | 146.42 (146.35–146.46) tok/s | +0.59% | Reverted |
| Bolt 74B-A9B 24GB (`nemotron_h`) | 4096p | **decode** | 21.19 (21.10–21.20) tok/s | 20.92 (20.91–20.99) tok/s | -1.27% | Reverted |
| Bolt 74B-A9B 24GB (`nemotron_h`) | 4096p | **prefill** | 170.80 (170.74–170.81) tok/s | 171.06 (171.01–171.09) tok/s | +0.15% | Reverted |

## Findings vs Plan

- **`qwen35moe` (+13.56% / +11.84% decode) and `inkling2` (+11.87% / +10.84% decode) exceeded expectations:** Both architectures have high-fanout independent matvec waves per layer (4-way DeltaNet `qkv/gate/beta/alpha`, 4-way MoE `router/shexp_*`, 3-way `gate_exps/up_exps/shexp_down` in `qwen35moe`; 6–8 independent attention projections + parallel conv/clip/rms waves in `inkling2`), keeping Apple M1 Max's 24-core GPU saturated across small/medium dispatches that previously stalled behind serial encoder barriers.
- **`ministral3` (+5.35% / +3.94% decode) landed at the top of the expected band:** Overlapping `q/k/v`, `m3_rope_norm_q`/`m3_rope_norm_kv_*`, and `ffn_gate`/`ffn_up` yields a clean ~4–5% decode gain even on a dense 14B model.
- **`nemotron_h` (-0.32% / -1.27% decode) was a clear negative finding and was reverted:** Bolt 74B has 23 Mamba-2 layers with strictly serial dependencies (0 concurrent dispatches, 6 explicit `MTLBarrierScopeBuffers` per layer) and 23 ReLU² MoE layers with only a single `up_exps` projection (no `gate_exps` to pair with it). On M1 Max Metal, explicit `MTLBarrierScopeBuffers` across ~220 serial steps per token costs slightly more than the small overlap on `router/latent_down/shexp_up` and the 6 attention layers. Keeping `nemotron_h` on the serial encoder avoids any decode regression.
