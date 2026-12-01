# CUDA M4c: `nemotron_h_moe` (Nemotron 3.5 Bolt 74B-A9B, 22.02 GB) on RTX 5060 Ti 16 GB (#40)

Date: 2026-11-29
Branch: `feat/cuda-m4b` (commits `a5ef0aae` through `a0c73a9f`, built on top of M4b `5050fe46`)
Target model: `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` (74.04B total / 9B active, 22.02 GB on disk, 88 blocks: 40 Mamba-2 SSM + 8 plain GQA `HD = 128` + 40 uneven Latent MoE with 240–496 `IQ2_XXS` experts / `latent = 1024` / ungated squared-ReLU / sigmoid+bias routing / `NVFP4` dense & shared-expert weights, no drafter).

## Plan

### Scope

1. Verify correctness, determinism, placement invariance, and Rule 3 prefill quality on synthetic mini `nemotron_h_moe` (`mini-bolt-f32.gguf`, `mini-bolt.gguf`), Ornith 35B + Coder 58 GB zero-regression, and full 22.02 GB Bolt 74B:
   - Standalone NVFP4 (`type 40`) device dequant (`k_dequant_q8_to_f16<40>`) and int8 matvec (`k_matvec_q8<40>`) unit check against `model/quant.cpp::dequantize_row`.
   - `tona-check` against `cpu/ref_nemotron_h.cpp`: decode top-1 agreement, width determinism (`--widths 42`, save/load/stash, fast GPU-only Mamba-2 `replay_recurrent`), placement invariance (default GPU offloaded vs `TONA_CUDA_FILL_K=0` vs `TONA_EXPERT_SLOTS=0` 100 % CPU AVX2), and Rule 3 `cuBLASLt` Tensor-Core prefill `mean |d nll| < 0.01 nats` + post-prefill decode top-1.
   - `tona-server` deterministic SHA-256 verification (`TONA_DETERMINISTIC=1`, `TONA_SPEC_OFF=1` vs `0` history suffix drafts) on Code, Prose, 16K, and 32K prompts.
2. Formal quiet benchmark suite on a single NVIDIA GeForce RTX 5060 Ti 16 GB (`CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24` within the 30.7-core container quota, `quiet_check.py ok -> ok`):
   - **Prefill** (`tona-bolt-bench`, default `chunk = 2048` with tail-borrowed workspace, 1 cold + 5 warm rounds for 2K/8K/16K at `ctx = 18000`, 1 cold + 3 warm for 32K at `ctx = 36000`).
   - **Decode** (`tona-bolt-bench`, `ctx = 18000`, `prompt = 2048`, `gen = 128`, 1 cold + 5 warm rounds `--repeat 6`, plus teacher-forced width sweep `B = 1..8`).
   - **Server end-to-end deterministic decode** (`tona-server --ctx 18000` / `36000`, `TONA_DETERMINISTIC=1`, Code 200 tok, Prose 200 tok, 16K 128 tok, 32K 128 tok; 1 cold + 5 warm reps at 18K, 1 cold + 3 warm at 32K).
   - **Baseline** (`llama.cpp` b11876 `llama-bench`, single GPU `CUDA_VISIBLE_DEVICES=0`, `-ngl 99 -t 24`): tightest 16 GB fit **`-ncmoe 38`** (`-ncmoe 36` OOMs in `ssm_scan_ssd`; 5 reps for `pp2048..16384` + `tg128`, 3 reps for `pp32768`) and all-CPU experts (`-ot exps=CPU`, 3 reps).
   - **Bonus cross-model prefill re-spot** (1 cold + 3 warm reps on Ornith 35B and Coder 58 GB) quantifying the RTX 5060 Ti gain from coalesced `k_dequant_q8_to_f16` + cached `CublasLt::LtPlan`.

### Expectation

- **Correctness & Rule 3:** Full 22.02 GB Bolt 74B `18/18` decode top-1 equal vs `cpu/ref_nemotron_h.cpp` (`worst rel ~ 1–2 %`), Rule 3 `cuBLASLt` prefill `mean |d nll| < 0.01 nats` with 100 % post-prefill top-1 match, `0` width bit-diffs (`--widths 42`), 100 % bit-exact placement invariance across GPU/CPU expert splits, and 100 % bit-exact `tona-server` SHAs across all warm reps and `TONA_SPEC_OFF=1` vs `0`.
- **Prefill (Bolt 74B on 16 GB VRAM, `chunk = 2048`):** `1,250–1,550 tok/s` across 2K–32K (bounded by ~7.5 GB host-expert PCIe 4.0 x8 streaming + Tensor-Core GEMMs + `HD = 128` TC FA2), beating `llama.cpp -ncmoe 38` (`~720–730 tok/s`) by `+75–105 %` (`~2.0x`).
- **Decode (`B = 1`):**
  - Warm `tona-bolt-bench` (`ctx = 18000`, ~95 % hits, ~16 CPU misses/tok): `~38–44 tok/s` (matching/beating reference RDNA4 `40.3 tok/s` and `llama.cpp -ot exps=CPU` `~40 tok/s`, trailing `llama.cpp -ncmoe 38` `~50 tok/s` by ~15–20 % due to AVX2 bit-exact CPU miss latency + 0-miss GPU launch/router overhead before `bolt_opt2` + LiLiCorr DFlash).
  - Width scaling (`B = 2..8`): `~65–165 tok/s` (`28–50 ms/pass`), providing a wide verification headroom for future LiLiCorr DFlash speculation.
  - `tona-server` (200-token diverse Code/Prose/16K/32K responses with ~42 % VRAM expert residency): `~24–30 tok/s` plain, flat across 16K–32K context thanks to constant-time Mamba-2 and only 8 GQA layers.

### Active Tooling

- `TONA_BACKEND=cuda`, `CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24` (inside 30.7-core container quota).
- `TONA_DETERMINISTIC=1` on all `tona-server` runs; `TONA_SPEC_OFF=1` vs `0` for plain vs history-suffix-draft SHA parity.
- No profilers, trace dumps, or debug switches enabled during timed runs.

## Test Conditions

Captured via `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads (container cgroup quota: `30.7` cores)
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 0.0 GiB held by others before the run (`CUDA_VISIBLE_DEVICES=0`, single GPU)
- RAM: 503.5 GiB, 370.0 GiB available before the run (cgroup `MemoryMax=241.7G`, `MemorySwapMax=0.0G`)
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (`x86_64`)
- Driver and toolkit: CUDA 13.2, `nvcc 13.2`, NVIDIA driver `595.104.02`
- `TONA_*` variables: `TONA_BACKEND=cuda` (plus `TONA_DETERMINISTIC=1`, `TONA_SPEC_OFF=1/0`, `OMP_NUM_THREADS=24` per run)
- Load average (1, 5, 15 min): `1.97, 2.90, 3.74`; CPU use by other programs over 0.5 s: `0.0 %`; swap in use: `0.0 GiB`
- Commit: `a0c73a9` (clean tree)
- Quiet check BEFORE (`2026-11-29 09:47:49 UTC`): **ok**
- Quiet check AFTER (`2026-11-29 10:19:49 UTC`): **ok**

## Key Engineering Highlights & Optimizations Landed in M4c

1. **Full `ArchId::NemotronHMoe` CUDA implementation (`a5ef0aae`, `059a6ffe`, `b4af9ba5`, `e7196320`):**
   - Native `NVFP4` (`type 40`: E2M1 + UE4M3 block-16 scales + per-tensor F32 scale) dequant/matvec kernels, uneven per-layer Latent MoE (`240–496` `IQ2_XXS` experts, sigmoid+bias routing, ungated squared-ReLU), plain GQA (`HD = 128` Tensor-Core FlashAttention-2 `m16n8k16` prefill + 64-split F16-tile decode), 2-arena VRAM packing (`weight_arena_` + `borrow_arena_`, zero 2 MiB slab fragmentation, `15.77 GB` VRAM / `150` min expert slots/layer at `ctx = 18000`), and fast GPU-only Mamba-2 `replay_recurrent`.
2. **4.53x Bolt prefill & cross-model speedup (`a772aedd`, `a0c73a9f`):**
   - Ported 4-warp 8 KiB `__shared__` coalesced 128-byte `uint4`-store `k_dequant_q8_to_f16` (including `type 40` NVFP4) and cached `CublasLt::LtPlan` descriptors/layouts (from DGX Spark `932496d6`), eliminating ~230K cuBLASLt API create/destroy calls per chunk and strided `__half2` dequant stores.
   - Replaced slow `ldexpf()` in `ue4m3_half_dev` with bit-exact 3-instruction IEEE exponent shifting (matching `gpu/matvec_q8_nvfp4.h`).
   - Replaced 1/64-rate FP64 `double` + 16x `__syncthreads()` Mamba-2 scan with a unified 32-thread warp-only FP32 `k_mamba_scan_warp_128` (`sv[8][4]` in registers + `mb_halve` butterfly matching `gpu/mamba_dev.h`), bit-identical across decode `B = 1..8`, `replay_recurrent`, and prefill.
   - Added 32 MiB staged `PinnedBuf` H2D weight upload in `nh_weights.cu`, set default Bolt prefill chunk to `2048` on `>= 12 GiB` GPUs, and calibrated `cuda_pass_costs_nemotron_h()`.

## Correctness, Determinism & Rule 3 Quality Verification

| Check | Model / Scope | Result | Gate |
|---|---|---|---|
| NVFP4 (`type 40`) standalone unit check | `k_dequant_q8_to_f16<40>` & `k_matvec_q8<40>` vs `quant.cpp` | `dequant_to_f16` **`max_diff = 0.00e+00`** (`0` NaN); `matvec_q8` `rel = 2.94e-03` | PASS |
| Mini `nemotron_h_moe` (F32) | `mini-bolt-f32.gguf` (`--widths 42`, `--prefill 8`) | **17/17** top-1 equal (`worst rel 2.17e-05`), **0/27** width diffs, **5/5** post-prefill top-1 (`rel 3.48e-04`) | PASS |
| Mini `nemotron_h_moe` (quantized) | `mini-bolt.gguf` (NVFP4 + IQ2_XXS + Q8_0, `--widths 42`) | **0/40** width bit-diffs (`9` passes, save at 8) | PASS |
| Full Bolt 74B decode vs CPU FP32 oracle | `tona-check` (`a772aedd`, 18 steps) | **18/18** top-1 equal (`worst rel 1.38e-02`, typical `3.27e-03 .. 9.83e-03`) | PASS |
| Full Bolt 74B Rule 3 cuBLASLt prefill | `TONA_CUDA_PREFILL_MIN=8 --prefill 12 -n 3` (`a772aedd`) | `mean \|d nll\|` prefill vs FP32 oracle **`4.617e-04 nats`** (decode `1.615e-02`); **6/6** post-prefill top-1 equal | PASS (`< 0.01`) |
| Full Bolt 74B width determinism & rollback | `--widths 42` (`a772aedd`) | **0/40** width bit-diffs (`9` passes, save point at 8, GPU-only `replay_recurrent`) | PASS |
| Full Bolt 74B placement invariance | Default (`95.5 %` GPU) vs `FILL_K=0` (`51.1 %`, >20K experts moved) vs `EXPERT_SLOTS=0` (100 % CPU AVX2) | **100 % bit-identical** (`52d50424f9bf456f`; `0.1850 / 0.2793 / 0.1747` exact logit diffs) | PASS |
| `tona-server` bit-exact `Plain == History-Drafts` | `TONA_DETERMINISTIC=1`, `ctx = 18000` & `36000` | Code 12/12 **`1d9f6c2f63f0bfd9`**, Prose 12/12 **`15c2e1f9a76c76fd`**, 16K 12/12 **`3fb5399da0d8c881`**, 32K 4/4 **`1bbb1dfdebc0b821`** | PASS |
| Zero-regression check (Ornith 35B & Coder 58 GB) | `tona-check -n 2` (`e7196320`) | Ornith **3/3** top-1 (`rel 6.90e-02`), Coder `rel 1.60e-02` | PASS |
| Host unit tests (`ctest -L unit`) | `test_cuda_plan` (incl. `test_nh_plan` 16 GB offload + 24 GB resident) | PASS (Linux CPU + VM CUDA) | PASS |

## Prefill Results (Bolt 74B-A9B, Single RTX 5060 Ti 16 GB)

Tona uses default `chunk = 2048` with tail-borrowed workspace (zero static prefill pool during decode), `ctx = 18000` (2K/8K/16K) and `ctx = 36000` (32K). All runs use `CUDA_VISIBLE_DEVICES=0`, `OMP_NUM_THREADS=24`.

| Prompt | Tona CUDA Warm Median (prefill tok/s) | Tona Spread (warm reps) | Tona Cold (round 0) | `llama.cpp` `-ncmoe 38` (prefill tok/s, 5 reps) | `llama.cpp` `-ot exps=CPU` (prefill tok/s, 3 reps) | Tona vs `-ncmoe 38` | Tona vs `-ot exps=CPU` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2K** (`2047`) | **1,333** | 1,332–1,333 (5) | 1,229 | 730.51 ± 3.66 | 399.21 ± 2.64 | **+82.5 %** | **3.34x** |
| **8K** (`8191`) | **1,461** | 1,461–1,462 (5) | 1,430 | 731.30 ± 2.65 | 402.09 ± 0.91 | **+99.8 %** | **3.63x** |
| **16K** (`16383`) | **1,472** | 1,472–1,476 (5) | 1,461 | 726.03 ± 1.89 | 400.15 ± 2.26 | **+102.7 %** | **3.68x** |
| **32K** (`32767`) | **1,404** | 1,403–1,405 (3) | 1,399 | 718.10 ± 0.91 (3) | — | **+95.5 %** | — |

Prefill evolution during M4c development: initial v1 (`e7196320`, `chunk = 1024`) ran at `309 / 324 / 326 tok/s` (2K / 8K / 16K). Coalesced `k_dequant_q8_to_f16` + cached `CublasLt::LtPlan` + warp-only FP32 Mamba-2 + fast `ue4m3` (`a772aedd`) jumped `chunk = 1024` to `993 / 1,194 tok/s` (3.2–3.7x), and defaulting `chunk = 2048` (`a0c73a9f`) halved host-expert PCIe traffic per 2K tokens to **`1,333 / 1,461 / 1,472 / 1,404 tok/s`** (**4.53x** over v1, **2.03x** `llama.cpp -ncmoe 38` at 16K, and within 7 % of the reference RX 9060 XT PCIe 5.0 x16 rate `1,578 tok/s` over a 4x narrower PCIe 4.0 x8 link).

## Decode Results (Bolt 74B-A9B, Single RTX 5060 Ti 16 GB)

### 1. `tona-bolt-bench` Greedy Decode & Width Scaling (`ctx = 18000`, `prompt = 2048`, `gen = 128`)

| Benchmark | Warm Median (decode tok/s) | Spread / Cold | Pass Time (ms/pass) | Expert Hit Rate / Misses per tok | Output Hash |
|---|---:|---:|---:|---:|---|
| **Tona `B = 1`** (`--repeat 6`, 5 warm) | **40.72** | 40.70–40.77 (cold 31.35) | **24.56** | 95.5 % / 16.2 | `52d50424f9bf456f` (6/6) |
| **`llama.cpp -ot exps=CPU`** (`tg128`, 3 reps) | 40.02 ± 0.14 | — | 24.99 | 0 % GPU | — |
| **`llama.cpp -ncmoe 38`** (`tg128`, 5 reps) | 50.24 ± 0.11 | — | 19.90 | ~55 % static layers | — |
| **Tona width `B = 2`** (teacher-forced) | **69.68** | — | **28.70** | 96.4 % / 13.0 | — |
| **Tona width `B = 3`** (teacher-forced) | **98.13** | — | **30.57** | 97.8 % / 7.8 | — |
| **Tona width `B = 4`** (teacher-forced) | **113.29** | — | **35.31** | 97.6 % / 8.8 | — |
| **Tona width `B = 5`** (teacher-forced) | **136.95** | — | **36.51** | 98.3 % / 6.2 | — |
| **Tona width `B = 6`** (teacher-forced) | **143.16** | — | **41.91** | 98.1 % / 7.0 | — |
| **Tona width `B = 7`** (teacher-forced) | **161.36** | — | **43.38** | 98.5 % / 5.4 | — |
| **Tona width `B = 8`** (teacher-forced) | **162.78** | — | **49.15** | 98.3 % / 6.2 | — |

### 2. `tona-server` End-to-End Deterministic Decode (`TONA_DETERMINISTIC=1`, 150 min slots @ `ctx = 18000`, 148 @ `ctx = 36000`)

| Workload | Prompt / Gen Tokens | Plain Warm Median (`TONA_SPEC_OFF=1`) | Plain Spread (warm) | Default Warm Median (`TONA_SPEC_OFF=0`) | Default Spread (warm) | SHA-256 Prefix (Plain == Default) |
|---|---:|---:|---:|---:|---:|---|
| **Code** (`ctx = 18000`) | 65 / 200 | **24.28 tok/s** | 23.76–24.36 (5) | **24.00 tok/s** | 23.89–24.54 (5) | `1d9f6c2f63f0bfd9` (12/12) |
| **Prose** (`ctx = 18000`) | 57 / 200 | **25.16 tok/s** | 24.89–25.33 (5) | **25.01 tok/s** | 24.72–25.19 (5) | `15c2e1f9a76c76fd` (12/12) |
| **16K** (`ctx = 18000`) | 16,267 / 128 | **27.00 tok/s** | 25.57–27.16 (5) | **26.91 tok/s** | 24.98–27.36 (5) | `3fb5399da0d8c881` (12/12) |
| **32K** (`ctx = 36000`) | 32,509 / 128 | **28.40 tok/s** | 26.69–28.44 (3) | — | — | `1bbb1dfdebc0b821` (4/4) |

## Bonus: Cross-Model Prefill Speedup on RTX 5060 Ti (`a0c73a9f`)

Porting coalesced `k_dequant_q8_to_f16` + cached `CublasLt::LtPlan` immediately accelerated Ornith 35B and Coder 58 GB prefill on RTX 5060 Ti (`ctx = 18000`, 1 cold + 3 warm reps, `OMP_NUM_THREADS=24`):

| Model | Prompt | Prior M4a/M4b Warm (prefill tok/s) | New `a0c73a9f` Warm Median (prefill tok/s) | Spread (3 warm) | Cold (round 0) | Gain vs M4a/M4b | vs `llama.cpp` Tightest Fit |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ornith 35B (`Q4_K_M`)** | **2K** | 1,770 | **2,277** | 2,276–2,277 | 1,979 | **+28.6 %** | **2.29x** (`-ncmoe 12` `992.4`) |
| **Ornith 35B (`Q4_K_M`)** | **8K** | 1,776 | **2,373** | 2,372–2,374 | 2,286 | **+33.6 %** | **2.42x** (`-ncmoe 12` `980.5`) |
| **Ornith 35B (`Q4_K_M`)** | **16K** | 1,711 | **2,294** | 2,294–2,296 | 2,254 | **+34.1 %** | **2.37x** (`-ncmoe 12` `967.2`) |
| **Coder 58 GB (`IQ1_M`)** | **2K** | 662 | **790** | 790–790 | 752 | **+19.3 %** | **+56.0 %** (`-ncmoe 29` `506.3`) |
| **Coder 58 GB (`IQ1_M`)** | **8K** | 621 | **721** | 720–721 | 714 | **+16.1 %** | **+47.6 %** (`-ncmoe 29` `488.6`) |
| **Coder 58 GB (`IQ1_M`)** | **16K** | 570 | **653** | 653–653 | 651 | **+14.6 %** | **+80.6 %** (`-ot exps=CPU` `361.5`) |

## Analysis Against Plan & Next Steps

- **Prefill (exceeded plan):** `1,333 / 1,461 / 1,472 / 1,404 tok/s` across 2K–32K landed at the top of expectation (`+82.5 %` to `+102.7 %` vs `llama.cpp -ncmoe 38`), with `< 0.3 %` spread across warm reps. Coalesced dequant + cached cuBLASLt also boosted Ornith 35B to **`2,373 tok/s`** (`2.42x` `llama.cpp`) and Coder 58 GB to **`790 tok/s`** (`+56.0 %` vs `llama.cpp`).
- **Decode & bottleneck diagnosis (within plan):**
  - Linear regression across `OMP = 8/12/24` and `FILL_K = 0/2` isolates the two components of Bolt 74B `B = 1` decode (`24.5 ms` warm at 16.2 misses/tok): **`19.8 ms`** 0-miss GPU pass + **`4.6 ms`** AVX2 CPU miss compute (`0.284 ms/miss`). On diverse 200-token `tona-server` outputs (`24.3–28.4 tok/s`), higher working-set entropy across uneven `240–496`-expert layers (~42 % VRAM residency) raises miss count to ~50–70/tok; notably, 32K context (`28.40 tok/s`) shows zero slowdown over 16K (`27.00 tok/s`) because Bolt has only 8 GQA layers.
  - **Next optimizations (immediately actionable):**
    1. Apply the portable RTX 4090 optimization set (`k_router_sigmoid_topk` 8-warp parallel scan saving ~1.5 ms/tok, fused `k_rmsnorm_q8<16>`, fused `k_relu_sq_q8`, tiled `k_latent_moe_combine`, 4-stream parallel MoE prefill, parallel `k_mamba_conv_silu_batch`).
    2. Merge `origin/main` (which adds the LiLiCorr DFlash HIP drafter) and implement **LiLiCorr DFlash on CUDA**: with `NhRunner` already delivering **`113.3–162.8 tok/s` at `B = 4..8`**, a 3–5 tok/pass drafter will multiply Bolt 74B real-world decode by 2.5–4x on RTX 5060 Ti (and 300–400+ tok/s on 24 GB+ GPUs where Bolt is 100 % VRAM-resident).
