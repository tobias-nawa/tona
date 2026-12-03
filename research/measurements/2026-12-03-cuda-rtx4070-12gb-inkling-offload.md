# RTX 4070 12 GB — Inkling-2-Mini (+ DSpark) CUDA Zero-Copy MoE Offload Benchmark (2026-12-03)

## Plan

- **Decision served:** Measure real 12 GB VRAM (`RTX 4070`, `sm_89`, PCIe 3.0 x16) throughput, memory footprint, load time, and bit-exact equivalence for `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` with zero-copy MoE host-RAM expert offload (`feat/inkling-cuda-offload-opt`, commit `0fa05f8`, `#363`), both **Plain** (no drafter) and **+ DSpark** (`--dflash dspark-Inkling-2-Mini-Q8_0.gguf`), using the default VRAM reserve out-of-the-box. Compare against the earlier resident-only RTX 4070 plain baseline ([2026-12-03-cuda-rtx4070-12gb-suite.md](2026-12-03-cuda-rtx4070-12gb-suite.md)) where default reserve and `--dflash` both failed to load.
- **Scope:** Two configurations on the same `tona-server --backend cuda --ctx 8192` binary (`0fa05f8`, built with `g++-14` host, `g++-13` CUDA host compiler, `nvcc 12.6`, `-DTONA_CUDA_ARCHS=89 -DTONA_MARCH=x86-64-v3`, remote-only `CUDAToolkit 12.6` version line in `engine/backends/cuda/CMakeLists.txt`):
  1. **Inkling-2-Mini + DSpark (`--dflash`)** — 3 fresh-server rounds, greedy (`temperature: 0`, `enable_thinking: False`), prompts `512:200` (490 tokens) and `4096:200` (4,079 tokens) from the repository code corpus.
  2. **Inkling-2-Mini Plain (no drafter)** — 3 fresh-server rounds, identical prompts and settings.
  - Expected duration: ~3.5 minutes total across all 6 server launches (~125 s for DSpark, ~65 s for Plain).
- **Size:** 3 fresh-server rounds × 2 prompt lengths (`512`, `4096`) × 200 decode tokens per arm = 6 requests per arm (12 total). Three rounds is the minimum needed to report median and min–max spread and detect cold-start clock ramp (`r1` vs warm `r2–r3`, ~10 % on this VM) while keeping cloud GPU runtime under 4 minutes.
- **Expectation:**
  - Based on the RTX 4090 `TONA_VRAM_GB=12` simulated cap in PR `#369` (`10.22 GB` VRAM + `1.0 GB` host RAM -> `56.20 / 54.85 tok/s` plain decode, `323.7 tok/s` 4K prefill) and the earlier RTX 4070 12 GB resident plain baseline (`89.79 / 86.24 tok/s` decode, `1,674.88 tok/s` 4K prefill with `TONA_VRAM_RESERVE_MB=128`):
    - **Plain offload (default reserve):** fits cleanly out-of-the-box with `< 0.5 GB` host RAM spilled; decode `55–85 tok/s` (±15 %), 4K prefill `300–600 tok/s` (±25 %, PCIe 3.0 x16 stalled on spilled expert slots).
    - **+ DSpark (`--dflash`, default reserve):** fits cleanly out-of-the-box with `~0.7–1.2 GB` host RAM spilled, `2.0–2.5 tok/pass` accepted, and **100 % identical output SHA** to Plain under `TONA_DETERMINISTIC=1`. Whether DSpark beats Plain on a 12 GB PCIe 3.0 x16 card is the core open question (more spilled experts + multi-token verify reads vs speculative token acceptance).
- **Active tooling:** `TONA_DETERMINISTIC=1`, `TONA_RAM_GB=32`, default `TONA_VRAM_RESERVE_MB`, CUDA Graph capture enabled (default), `tools/hw_report.py` and `tools/quiet_check.py --json` before and after each arm, `nvidia-smi` peak GPU memory polling, `/proc/<pid>/status` host RAM polling. No profilers enabled.

## Test conditions

Output of `python3 tools/hw_report.py --model <repo>/work/models/inkling-2-mini-iq3_s/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` before the DSpark arm (Plain arm immediately followed on the same idle machine, `loadavg1` 5.12 -> 5.23, `101.2 -> 100.7 GiB` available RAM):

```text
### Test conditions

- CPU: Intel(R) Xeon(R) CPU E5-2680 v3 @ 2.50GHz, 24 cores / 48 threads
- GPU: NVIDIA GeForce RTX 4070, 12.0 GiB VRAM, 0.0 GiB held by others before the run
- GPU: NVIDIA 10de:2709
- GPU: NVIDIA 10de:2709
- GPU: NVIDIA 10de:2786
- RAM: 125.7 GiB, 101.1 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 5.15.0-139-generic (x86_64)
- Driver and toolkit: cuda 12.6, nvcc 12.6, NVIDIA driver 560.35.03
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 10.99, 10.58, 6.83
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.7 GiB
- sandbox: yes (/.dockerenv exists)
- Commit: `0fa05f8` (clean tree)
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB (recognized by name and size: toolchain/models.toml)
```

Note on container hardware lines: the container exposes one RTX 4070 (`12,282 MiB` VRAM, `150 W` power cap, PCIe Gen 3 x16) via `nvidia-smi`; the additional PCI IDs are host devices invisible to CUDA. `TONA_DETERMINISTIC=1` and `TONA_RAM_GB=32` were passed to `tona-server` by the runner.

### Quiet checks

| Arm | `quiet_check.py` before | `quiet_check.py` after | `compare.changed` | CPU busy (before / after) | GPU busy / used VRAM |
|---|---|---|---|---|---|
| Inkling-2-Mini + DSpark (`--dflash`) | `ok` (0 findings) | `ok` (0 findings) | `false` | 0.0 % / 0.0 % | 0 % / 0.002 GiB |
| Inkling-2-Mini Plain (no drafter) | `ok` (0 findings) | `ok` (0 findings) | `false` | 0.0 % / 0.0 % | 0 % / 0.002 GiB |

## Results

### Summary (3 rounds, median [min–max])

| Mode | Experts in VRAM | Host RAM offloaded | Peak VRAM (`nvidia-smi`) | Load time (wall / engine) | Decode 512 | Decode 4K | Prefill 512 | Prefill 4K | Mean tok/pass (512 / 4K) | Output SHA (512 / 4K) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Plain (offload, default reserve)** | **127 / 128** | **71.0 MiB** (`0.074 GB`) | **11,326 MiB** (11.06 GiB) | **4.01 s** [4.01–4.05] (`3.39 s`) | **80.70 tok/s** [80.61–80.74] | **78.84 tok/s** [78.64–78.91] | **389.80 tok/s** [383.49–396.65] | **496.52 tok/s** [495.48–496.86] | 1.000 / 1.005 | `a6cdf45aa4fbb79c` / `b62bf7e21b468f81` (3/3) |
| **+ DSpark (`--dflash`, default reserve)** | **118 / 128** | **709.5 MiB** (`0.744 GB`) | **11,342 MiB** (11.08 GiB) | **5.01 s** [5.01–10.06] (`4.76 s`) | **37.38 tok/s** [35.79–37.43] | **35.53 tok/s** [32.68–35.55] | **188.13 tok/s** [187.31–190.33] | **208.85 tok/s** [207.61–208.95] | **2.222 / 2.151** | `a6cdf45aa4fbb79c` / `b62bf7e21b468f81` (3/3) |
| *Earlier resident Plain (`41f2c7d`, `TONA_VRAM_RESERVE_MB=128`)* | *128 / 128* | *0 MiB* | *11,714 MiB* (11.44 GiB) | — | *89.79 tok/s* [78.26–89.87] | *86.24 tok/s* [76.42–86.24] | *809.37 tok/s* [735.86–854.02] | *1,674.88 tok/s* [1,552.04–1,686.78] | *1.000 / 1.005* | *DSpark failed to load* |

### Memory & Placement Details

- **Plain:** `inkling offload: 127/128 experts/layer in VRAM (11.19 GB total), 0.07 GB in host RAM`; KV cache int8 `0.27 GB` in VRAM; server `RssAnon` `587.4 MiB`, `VmHWM` `11,185.2 MiB` (includes mmap file pages).
- **+ DSpark:** `inkling offload: 118/128 experts/layer in VRAM (11.19 GB total), 0.74 GB in host RAM`; KV cache int8 `0.27 GB` in VRAM; server `RssAnon` `649.6 MiB`, `VmHWM` `12,353.7 MiB` (includes mmap file pages).
- **Determinism & Plain-vs-DSpark equivalence:** Hashing `content + "\0" + reasoning_content` (covering reasoning tokens emitted on the 4K prompt) produced identical SHA-256 prefixes across all 6 rounds (`3 Plain + 3 DSpark`):
  - `512` (490 prompt tokens, 200 generated): `a6cdf45aa4fbb79c` (6/6 identical).
  - `4096` (4,079 prompt tokens, 200 generated): `b62bf7e21b468f81` (6/6 identical).

### Per-Round Raw Numbers

| Arm | Round | Load (wall / engine) | Prefill 512 (tok/s) | Decode 512 (tok/s) | tok/pass 512 | Prefill 4K (tok/s) | Decode 4K (tok/s) | tok/pass 4K | Peak VRAM (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| **Plain** | r1 | 4.05 s / 3.53 s | 383.49 | 80.70 | 1.000 | 496.86 | 78.91 | 1.005 | 11,326 |
| **Plain** | r2 | 4.01 s / 3.39 s | 389.80 | 80.74 | 1.000 | 495.48 | 78.64 | 1.005 | 11,326 |
| **Plain** | r3 | 4.01 s / 3.35 s | 396.65 | 80.61 | 1.000 | 496.52 | 78.84 | 1.005 | 11,326 |
| **+ DSpark** | r1 | 10.06 s / 9.34 s | 187.31 | 35.79 | 2.222 | 207.61 | 32.68 | 2.151 | 11,342 |
| **+ DSpark** | r2 | 5.01 s / 4.76 s | 188.13 | 37.38 | 2.222 | 208.85 | 35.53 | 2.151 | 11,342 |
| **+ DSpark** | r3 | 5.01 s / 4.72 s | 190.33 | 37.43 | 2.222 | 208.95 | 35.55 | 2.151 | 11,342 |

Round 1 of `+ DSpark` loaded the model files cold from disk (`10.06 s` wall vs `5.01 s` page-cache warm in r2–r3) and showed the usual ~5–8 % idle-to-boost GPU ramp on decode (`32.68` vs `35.53–35.55 tok/s`).

## Reading against the plan

1. **Out-of-the-box 12 GB fit and bit-exactness confirmed:** Both Plain and `+ DSpark` loaded cleanly at default VRAM reserve (`11,326` and `11,342 MiB` peak VRAM on `12,282 MiB` total, ~940 MiB headroom) with `quiet_check.py` `ok -> ok` and 100 % identical output SHAs (`Plain == DSpark` on both 512 and 4K prompts).
2. **Plain offload exceeds expectation (`80.70 / 78.84 tok/s` decode):** Because real 12 GB fits `127/128` experts per layer in VRAM (only `71 MiB` spilled to mapped host RAM), Plain decode retains **89.9 % (512)** and **91.4 % (4K)** of the earlier resident-only hack (`89.79 / 86.24 tok/s` with `TONA_VRAM_RESERVE_MB=128`), with tight `< 0.4 %` round-to-round spread.
3. **Finding — Prefill drops 3.4× even with 1 spilled expert/layer (`1,674.9 -> 496.5 tok/s` at 4K):** Every 4K prefill chunk activates nearly all 128 experts per layer; reading even 1 expert/layer directly over zero-copy PCIe 3.0 x16 inside the grouped GEMM stalls the layer's prefill pass.
4. **Finding — DSpark is 2.16× slower than Plain on 12 GB PCIe 3.0 x16 (`37.38 / 35.53` vs `80.70 / 78.84 tok/s`):** Loading DSpark (~670 MB weights + scratch) displaces 9 additional experts per layer to host RAM (`118/128` resident, `709.5 MiB` spilled instead of `71.0 MiB`). During speculative verify, evaluating multiple draft tokens in parallel multiplies zero-copy host-RAM expert reads across PCIe 3.0 x16, costing more than the `2.15–2.22 tok/pass` speculative gain recovers, and cutting 4K prefill another 2.38× (`496.5 -> 208.9 tok/s`).
5. **Actionable follow-ups:**
   - On 12 GB CUDA cards, run **Inkling-2-Mini Plain** (`80.7 / 78.8 tok/s`) by default rather than attaching DSpark (`37.4 / 35.5 tok/s`) unless DSpark is restricted to GPUs where Inkling + DSpark fit 100 % in VRAM (16 GB+).
   - Adding hot-expert frequency placement (profile-guided pinning of the top-N experts per layer in VRAM) and/or double-buffered host-to-VRAM staging for spilled experts during prefill would reduce PCIe stalls on both 8 GB and 12 GB cards.
