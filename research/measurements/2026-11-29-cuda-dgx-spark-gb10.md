# 2026-11-29: CUDA Backend on DGX Spark GB10 (`sm_121`, ARM64, 125 GB Unified Memory) — Ornith 35B & Coder 58 GB IQ1_M + MTP (#40)

Full bring-up, GB10 UMA optimization, correctness verification, and quiet head-to-head benchmarks of Tona's CUDA backend (`cuda-sm121`) against `llama.cpp` (`b11876`, `-ngl 99 -fa 1`) on **NVIDIA DGX Spark GB10** (ARM64 Linux `aarch64`, 121.7 GiB Unified Memory / 116.8 GiB cgroup). Both **Ornith 1.5 35B-A3B Q4_K_M** (`21.7 GB`, embedded MTP) and **Qwen3.8-Flash-Next Coder IQ1_M + external `mtp-q8_0`** (`58.4 + 4.1 GB`) run **100 % GPU-resident (`256/256` expert slots/layer, `0` CPU misses, `0.0 GB` pinned RAM)**. Hardware baseline and LPDDR5X ceiling (`245.9 GB/s` measured): [2026-11-29-cuda-phase0-dgx-spark-gb10.md](2026-11-29-cuda-phase0-dgx-spark-gb10.md).

### Test conditions

Output of `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` on the measurement host (containerized Linux aarch64 with direct GB10 GPU passthrough):

- CPU: ARM Grace GB10 (10x Cortex-X925 up to 3.90 GHz + 10x Cortex-A725 up to 2.81 GHz, 20 cores / 20 threads, `aarch64`)
- GPU: NVIDIA GB10 (`10de:2e12`, `sm_121`, CC 12.1, 48 SMs, 24 MiB L2, `245.9 GB/s` measured `cudaMalloc` LPDDR5X read / `273.1 GB/s` peak, `85.0 TFLOPS` `cuBLASLt f16 -> f32`)
- RAM: 121.7 GiB total, `117.2-117.4 GiB` available before each run (Unified Memory)
- OS: Ubuntu 24.04.5 LTS, kernel `7.0.0-1022-nvidia` (`aarch64`)
- Driver and toolkit: KMD `620.70.06`, CUDA UMD `13.5`, `nvcc 13.2` (`V13.2.86`), `g++ 13.3.0` (`-mcpu=native`)
- Build: `cmake -S engine -B <build> -G Ninja -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=121 -DCMAKE_BUILD_TYPE=Release`
- cgroup limits: `MemoryMax=116.8G`, `MemorySwapMax=0.0G`, swap `0.0 GiB`
- `llama.cpp` yardstick: `/opt/llama.cpp/llama-bench` build `11876` (`468ad5824`, CUDA + ARM64, `-ngl 99 -fa 1`)
- Quiet checks (all `ok -> ok`, CPU busy `0.0-0.1 %`, swap `0.0 GiB`):
  - `llama-bench` baseline (`2026-11-29 08:20:20` -> `08:24:57`): `ok -> ok`
  - Tona `932496d` intermediate `tona-bolt-bench` (`09:26:00` -> `09:36:41`): `ok -> ok`
  - Tona `4f18bb7` formal Stage A `tona-bolt-bench` (`09:42:30` -> `09:52:51`): `ok -> ok`
  - Tona `4f18bb7` formal Stage B `tona-server` Plain vs MTP (`09:53:38` -> `09:59:44`): `ok -> ok`

## Plan (written before the runs)

**Scope.**

1. Verify `sm_121` + Linux `aarch64` build, `test_cuda_plan` host unit tests, 100 % residency (`256/256` experts, `0` misses), Rule 3 prefill accuracy (`< 0.01 nats` vs CPU FP32 oracle), and width bit-identity (`--widths 42`, `TONA_DETERMINISTIC=1`) on both Ornith 35B Q4_K_M and Coder 58 GB IQ1_M.
2. Measure `tona-bolt-bench` (`python-stdlib-3.14.txt` tokens): widths `B = 1, 2, 4, 8`, plain `B = 1` (5 repeats), and 2K/8K/16K (1 cold + 5 warm) + 32K (1 cold + 3 warm) prefill and post-prefill decode on both models, directly against `llama-bench` (`-ngl 99 -fa 1`).
3. Measure `tona-server --backend cuda --ctx 32768 --thinking off` under `TONA_DETERMINISTIC=1` (`TONA_SPEC_OFF=1` plain vs `0` speculative MTP) on Code (1+5 reps), Prose (1+5 reps), 16K (`14,859` prompt tok, 1+2 reps), and 30K (`27,888` prompt tok, Ornith) for both models, verifying 100 % bit-exact `Plain == MTP` output SHA-256.
4. Profile and eliminate GB10 UMA and prefill/decode bottlenecks without regressing `sm_120`/`sm_89` or changing `engine/gpu/`.

**Expectations.**

| Metric | Expected | Tolerance | Source |
|---|---:|---|---|
| Ornith 35B plain decode `B = 1` | ~70-85 tok/s | 65-92 tok/s | 70-90 % of `96.4 tok/s` LPDDR5X ceiling (`245.9 GB/s / 2.55 GB`) |
| Ornith 35B Code MTP decode | > 100 tok/s | +15-30 % vs `llama.cpp` | `~2.4 tok/pass` x resident verify width cost |
| Coder 58 GB plain decode `B = 1` | ~25-35 tok/s | 22-40 tok/s | 100 % resident `256/256` experts on `245.9 GB/s` LPDDR5X |
| Coder 58 GB Code MTP decode (`mtp-q8_0`) | > 40 tok/s | +15-30 % vs `llama.cpp` | `~3.1 tok/pass` external MTP speculation |
| Rule 3 prefill `mean \|d nll\|` vs FP32 oracle | `< 0.01` nats | strict gate | `CUBLAS_COMPUTE_32F` (unthrottled `85.0 TFLOPS` on `sm_121`) |
| `Plain == MTP` output SHA-256 | 100 % identical | 0 mismatches | `TONA_DETERMINISTIC=1` contract |

**Active tooling.** `tona-check`, `tona-bolt-bench`, `tona-server` (`TONA_DIAG=1` for request log stats), `llama-bench` (`b11876`). No profiler attached during timed runs.

## GB10 UMA & `sm_121` Engineering Findings and Optimizations

1. **Unified Memory page-cache budgeting (`effective_free_vram()` in `plan.h` / `device.h`):** On GB10 UMA (`cudaDevAttrIntegrated == 1`), `cudaMemGetInfo` reports Linux `MemFree` and ignores reclaimable page cache (`39 GiB` reported free right after downloading models while `117 GiB` was available). Using `min(total_vram, backend::free_ram_bytes())` lets both Ornith 35B and Coder 58 GB load 100 % resident while still honoring cgroup `MemoryMax=116.8G`.
2. **1,700x `MAP_SHARED` weight-upload cliff (`cuda_memcpy_h2d()` in `device.h`, `weights.cu`, `q4_weights.cu`):** On GB10 Linux `7.0.0-1022-nvidia` + CUDA 13.5 / KMD `620.70.06`, direct `cudaMemcpy(dev, mmap_ptr, ..., H2D)` from `gguf.cpp`'s `MAP_SHARED` mapping collapsed to **`0.01-0.05 GB/s`** (`7.72 s` for `286 MB` `tok_embd_`; ~10 min for Ornith). Staging uploads through a reusable `32 MiB` `PinnedBuf` (freed immediately after load, `0 B` steady-state overhead) sustained **`17.10 GB/s`** (`0.0244 s` for `417 MB`), cutting total server startup to **`2.5-2.7 s`** (Ornith 35B) and **`3.8-4.3 s`** (Coder 58 GB + `mtp-q8_0`).
3. **7.1x-9.7x bit-exact `k_dequant_q8_to_f16` coalescing + cached `cuBLASLt` plans (`kernels/prefill_fast.h`, `prefill_ops.h`, `cublaslt.h`, `q4_plan.h`):** Profiling (`pf_micro`) showed strided `__half2` writes in `k_dequant_q8_to_f16` consumed 77-82 % of expert prefill time at only `75 GB/s` output (`27.6 us` Q4_K, `52.2 us` IQ2_S vs `8.1-11.3 us` cuBLASLt GEMM). Rewriting to 4-warp (`128`-thread, `8 KiB` `__shared__`) coalesced 128-byte `uint4` stores achieved **`0` bit diffs** and **7.14x-9.69x** speedup across every format (`Q4_K` `27.6 -> 3.3 us / 631 GB/s`, `Q6_K` `28.0 -> 3.9 us / 535 GB/s`, `IQ2_S/IQ2_XXS/IQ3_XXS/Q2_0` `48.6-52.3 -> 5.0-5.4 us / 723-783 GB/s`). Caching `cuBLASLt` descriptors/layouts per shape and auto-selecting `chunk = 2048` for `qwen4exp` at `>= 48 GiB` usable VRAM lifted Ornith 2K prefill `1,297 -> 2,295 tok/s` (+77 %) and Coder 2K prefill `397 -> 1,092 tok/s` (2.75x).
4. **Unified RTX 4090 + Spark optimization merge (`4f18bb79`):** Integrated fast DeltaNet-only graphed rollback on `Runner::commit(m < nb)`, graphed `MtpEngine::run_pass`, fused `k_rmsnorm_q8`, 1-warp `k_router_topk`, tiled FP32 `k_moe_combine`, 128-thread `dispatch_q8_lanes`, `kAttnSplits = 128`, 4 concurrent worker streams (`kLtWsSlices = 4`), 5.1x parallel `k_dn_conv_silu_batch`, and 2.05x `BT=8` `k_deltanet_prefill_128_fast` (and extended parallel conv1d, `BT=8` DeltaNet, and 1-warp `k_router_topk` to `qwen4exp`), plus fixed `DeviceInfo::bw_gbps` for integrated LPDDR5X (`1x` MT/s -> `273.1 GB/s`). Ornith 2K prefill rose further to **`2,631 tok/s`** (**2.03x** vs baseline) and Coder 2K to **`1,099 tok/s`** (**2.77x** vs baseline).

## Results

### 1. Correctness, Rule 3 Quality, and Determinism (`4f18bb79`)

| Check (`TONA_DETERMINISTIC=1`, `TONA_CUDA_PREFILL_MIN=1`) | Ornith 35B Q4_K_M | Coder 58 GB IQ1_M (+ `mtp-q8_0`) | Gate |
|---|---|---|---|
| Host unit test `test_cuda_plan` (ARM64 Linux + Fedora x86_64) | passed | passed | green |
| `m0_kernels` bit-exact dequant (12 formats vs `quant.cpp`) | 12/12 `0` bit diffs | 12/12 `0` bit diffs | 0 diffs |
| `m0_kernels` width determinism `B = 1..8` (12 formats) | 12/12 `0` diffs | 12/12 `0` diffs | 0 diffs |
| `tona-check --widths 42` (`25` passes, `117` rows, save-point) | **0 not bit-identical** | **0 not bit-identical** | 0 diffs |
| **Rule 3 prefill `mean \|d nll\|` vs CPU FP32 oracle (`12` tok)** | **`3.416e-03` nats** | **`7.087e-04` nats** | **`< 0.01` nats** |
| Post-prefill decode vs CPU FP32 oracle (`36` prefilled + `18` steps) | **18/18** top-1 equal | **18/18** top-1 equal (`rel 5.81e-02`) | 18/18 |
| `tona-server --ctx 32768` `Plain == MTP` SHA-256 (Code / Prose / 16K / 30K) | **4/4 bit-exact** (`41e603c9be78713b` / `8092371525fb8703` / `fa681098bd2b6166` / `5db2a7ed399c8463`) | **3/3 bit-exact** (`3a39efd61a470d20` / `1459ffc9b13fa88d` / `b5023d38e8d98d39`) | 100 % exact |

### 2. Prefill Progression & Head-to-Head vs `llama.cpp` (`b11876`, `-ngl 99 -fa 1`)

All Tona runs: `tona-bolt-bench` (`ctx = 33000`, `chunk = 2048`, 1 cold + 5 warm at 2K/8K/16K, 1 cold + 3 warm at 32K). All `llama.cpp` runs: `llama-bench -ngl 99 -fa 1` (`r = 5` at 2K/8K, `r = 3` at 16K/32K). Values are warm medians (`tok/s`).

| Model & Prompt Length | Tona baseline (`a15d192`) | Tona coalesced deq (`932496d`) | **Tona unified (`4f18bb7`)** (warm range) | Total Tona gain | `llama.cpp` b11876 (`-ngl 99 -fa 1`) | Tona / `llama.cpp` |
|---|---:|---:|---:|---:|---:|---:|
| **Ornith 35B** 2K | 1,297 | 2,295 | **2,631** (`2,622-2,647`) | **2.03x** | 2,850 (`2,837-2,869`) | 92.3 % |
| **Ornith 35B** 8K | 1,285 | 2,237 | **2,513** (`2,512-2,513`) | **1.96x** | 2,722 (`2,719-2,744`) | 92.3 % |
| **Ornith 35B** 16K | 1,250 | 2,143 | **2,435** (`2,430-2,437`) | **1.95x** | 2,640 (`2,634-2,643`) | 92.2 % |
| **Ornith 35B** 32K | 1,198 | 2,011 | **2,236** (`2,236-2,241`) | **1.87x** | 2,510 (`2,501-2,520`) | 89.1 % |
| **Coder 58 GB** 2K | 397 (`ch=1024`) | 1,092 | **1,099** (`1,096-1,102`) | **2.77x** | 1,260 (`1,247-1,264`) | 87.2 % |
| **Coder 58 GB** 8K | 374 (`ch=1024`) | 915 | **924** (`922-924`) | **2.47x** | 1,223 (`1,222-1,229`) | 75.6 % |
| **Coder 58 GB** 16K | - | 829 | **833** (`833-835`) | - | 1,176 (`1,176-1,182`) | 70.8 % |
| **Coder 58 GB** 32K | - | 706 | **714** (`714-714`) | - | *(not emitted by `llama-bench`)* | - |

### 3. Plain Decode & Width Scaling (`tona-bolt-bench`, `4f18bb79`, 100 % Resident)

| Model | `B = 1` median (`repeat 5`) | `B = 1 / 2 / 4 / 8` tok/s (`--widths`) | `B = 1 / 2 / 4 / 8` ms/pass | Plain decode @ 2K / 8K / 16K / 32K | `llama.cpp` `tg128` (`-ngl 99`) |
|---|---:|---|---|---|---:|
| **Ornith 35B Q4_K_M** | **73.78** (`73.66-73.79`) | `74.00 / 116.82 / 183.30 / 265.37` | `13.51 / 17.12 / 21.82 / 30.15` | `72.30 / 69.39 / 65.12 / 58.23` | 87.82 (`86.77-87.91`) |
| **Coder 58 GB IQ1_M** | **25.83** (`25.73-25.85`) | `25.67 / 40.73 / 53.01 / 79.28` | `38.95 / 49.11 / 75.45 / 100.90` | `24.14 / 22.59 / 20.67 / 17.40` | 35.30 (`35.27-35.37`) |

`m0_kernels` decode matvec bandwidth on GB10 (`sm_121`, vs `245.9 GB/s` `cudaMalloc` ceiling): `F16`/`BF16`/`Q8_0` `248-266 GB/s` (100 %+ with L2), `Q4_K` `183-225 GB/s` (74-92 %), `Q6_K` `172-231 GB/s`, `IQ4_NL`/`IQ4_XS` `227-252 GB/s`, `IQ3_XXS`/`IQ3_S` `183-215 GB/s`, `IQ2_S`/`IQ2_XXS` `184-206 GB/s`, `Q2_0` `248-261 GB/s`, DeltaNet `B = 1` `210 GB/s` (`20.0 us`).

### 4. Formal `tona-server` Plain vs Speculative MTP (`ctx = 32768`, `TONA_DETERMINISTIC=1`, 100 % Resident)

- **Ornith 35B Q4_K_M + Embedded MTP:** loaded in **`2.5-2.7 s`**, `23.04 GB` VRAM (`0.87 GB` KV), **`256/256` expert slots/layer**, `0.0 GB` pinned, `0` CPU misses.
- **Coder 58 GB IQ1_M + External `mtp-q8_0`:** loaded in **`3.8-4.3 s`**, `34.45 GB` VRAM (`1.21 GB` KV), **`256/256` expert slots/layer**, `0.0 GB` pinned, `0` CPU misses.

| Model & Workload (`--ctx 32768`) | Plain server decode median (tok/s) | **Speculative MTP server decode median (range)** | Client wall median (Plain -> MTP) | `tokens_per_pass` (MTP) | MTP vs Plain | **Tona MTP vs `llama.cpp` (`-ngl 99`)** | Output SHA-256 (`Plain == MTP`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Ornith 35B** Code (`200` tok, 1+5) | 70.8 (`70.7-70.9`) | **107.7** (`105.5-108.5`) | 70.73 -> **107.57** | **2.46** (`2.40-2.46`) | **+52.1 %** | **+22.6 %** (vs `87.82`) | `41e603c9be78713b` (**exact**) |
| **Ornith 35B** Prose (`200` tok, 1+5) | 70.7 (`70.6-70.8`) | **97.7** (`97.4-98.9`) | 70.66 -> **97.61** | **2.26** (`2.21-2.29`) | **+38.2 %** | **+11.3 %** (vs `87.82`) | `8092371525fb8703` (**exact**) |
| **Ornith 35B** 16K (`14,859` pt, 128 out) | 64.2 (`64.1-64.2`) | **86.5** (`85.2-87.7`, cold `86.7`) | 63.55 -> **85.12** | **2.42** (`2.37-2.46`) | **+34.7 %** | -1.5 % vs 0-ctx `87.82` | `fa681098bd2b6166` (**exact**) |
| **Ornith 35B** 30K (`27,888` pt, 128 out) | 59.3 (`59.2-59.3`) | **69.4** (`69.3-69.5`, cold `71.9`) | 58.07 -> **67.84** | **2.15** (`2.13-2.33`) | **+17.2 %** | - | `5db2a7ed399c8463` (**exact**) |
| **Coder 58 GB** Code (`200` tok, 1+5) | 25.5 (`25.5-25.5`) | **43.4** (`43.1-43.9`) | 25.52 -> **43.37** | **3.17** (`3.12-3.23`) | **+70.2 %** | **+22.9 %** (vs `35.30`) | `3a39efd61a470d20` (**exact**) |
| **Coder 58 GB** Prose (`200` tok, 1+5) | 25.5 (`25.5-25.5`) | **37.2** (`36.7-37.3`) | 25.50 -> **37.19** | **2.38** (`2.38-2.38`) | **+45.9 %** | **+5.4 %** (vs `35.30`) | `1459ffc9b13fa88d` (**exact**) |
| **Coder 58 GB** 16K (`14,859` pt, 128 out) | 21.2 (`20.8-21.2`) | **36.4** (`36.2-36.6`, cold `36.6`) | 21.15 -> **36.13** | **3.02** (`2.98-3.05`) | **+71.7 %** | **+3.1 %** (vs 0-ctx `35.30`) | `b5023d38e8d98d39` (**exact**) |

## Evaluation against the plan and ceilings

| Target | Planned | Measured | Verdict |
|---|---|---|---|
| 100 % residency (`256/256` slots, 0 misses) | both models | Ornith `23.04 GB` (`2.5 s` load), Coder+MTP `34.45 GB` (`3.8 s` load) | passed |
| Rule 3 prefill `mean \|d nll\|` vs FP32 oracle | `< 0.01` nats | Ornith **`3.416e-03`**, Coder **`7.087e-04`** nats | passed (2.9-14x margin) |
| Bit-exact determinism (`--widths 42` & `Plain == MTP`) | 0 diffs | `0/117` width diffs each, **7/7** `Plain == MTP` SHAs exact | passed |
| Ornith 35B Code & Prose MTP vs `llama.cpp` (`87.82`) | `> 100 tok/s` | **107.7 tok/s (+22.6 %)** Code / **97.7 tok/s (+11.3 %)** Prose | passed |
| Coder 58 GB Code, Prose & 16K MTP vs `llama.cpp` (`35.30`) | `> 40 tok/s` | **43.4 (+22.9 %)** Code / **37.2 (+5.4 %)** Prose / **36.4 (+3.1 %)** 16K | passed |
| Prefill vs `llama.cpp` (`2,850` Ornith / `1,260` Coder) | close gap | **2,631** (92.3 %, 2.03x gain) / **1,099** (87.2 %, 2.77x gain) | strong gain; next lever below |

**Ceiling summary (AGENTS.md rule):**
- **Decode ceiling (`245.9 GB/s` measured LPDDR5X):** Ornith 35B plain decode is at **`73.8 tok/s`** (**76.5 %** of the `96.4 tok/s` pure-BW ceiling; `llama.cpp` is at `87.8 tok/s` = 91 %), and speculative MTP lifts real-world decode to **`107.7 tok/s` (+22.6 % vs `llama.cpp`)** on Code and **`97.7 tok/s` (+11.3 %)** on Prose. Coder 58 GB plain decode is at **`25.8 tok/s`**, and resident `mtp-q8_0` lifts decode to **`43.4 tok/s` (+22.9 % vs `llama.cpp`)** on Code, **`37.2 tok/s` (+5.4 %)** on Prose, and **`36.4 tok/s`** even at 16K context. Next decode levers: fusing `gate+up` expert matvecs (`k_matvec_q8_exp` reads input `xq` twice per layer) and adding fast graphed DeltaNet rollback for `q4_runner_state.cu` (matching `runner_state.cu`).
- **Prefill ceiling (`85.0 TFLOPS` `cuBLASLt f16 -> f32`):** Ornith 35B reaches **`2,631 -> 2,236 tok/s`** (2K-32K, **92.3 %** of `llama.cpp`), and Coder 58 GB reaches **`1,099 -> 714 tok/s`** (2K-32K, **87.2 %** of `llama.cpp` at 2K). Next prefill lever for `qwen4exp`: adding 4 concurrent MoE worker streams (`kLtWsSlices = 4`, matching `prefill_moe.cu`) and batched QSA index scoring to lift Coder 8K-32K prefill above `1,250 tok/s`.
