# RTX 5080 16 GB VRAM / 64 GB RAM CUDA 6-model sweep, Granite Docling V2 verify, and PrefetchGate A/B

Date: 2026-12-08
Commit: `25622c90` (`origin/main`)
Hardware: NVIDIA GeForce RTX 5080 16 GB (`sm_120`, 16,303 MiB VRAM, PCIe 4.0 x16), AMD Ryzen 9 5950X (16 cores / 32 threads), 62.7 GiB RAM

## Plan (written before timed runs)

### Scope

Real-hardware Blackwell (`sm_120`) 16 GB VRAM / 64 GB RAM CUDA verification and benchmark sweep on an unshared Linux host with an 80 GB container disk (downloading, measuring, and removing one model at a time):

1. Preflight, Blackwell hardware verification, and CUDA stability tests:
   - Clean Release CUDA `sm_120` build (`cmake -S engine -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_PORTABLE_X86=OFF -DTONA_MARCH=native`).
   - Run `test_cuda_granite_docling` (PR #555 Granite Docling V2 native CUDA GPU backend on live Blackwell `sm_120`), `test_cuda_plan` (including PR #576 CUDA desktop stability tests), and all CUDA device and host tests (`ctest -R "^(cuda_|qwen3_embed_cuda|inkling_cuda_plan|vram_reserve)"`).
2. Quiet 7-model RTX 5080 16 GB sweep (one model on disk at a time):
   - Models 1-7:
     1. `ministral-3-14b` (8.2 GB, dense 14B)
     2. `inkling-2-mini-iq3_s` + `dspark-inkling-2-mini-q8_0` (11.9 GB)
     3. `kolibri-1.1-iq2_xs` (21.3 GB)
     4. `ornith-1.5-35b-a3b` (21.7 GB, embedded MTP), plus a 2-round paired interleaved A/B check (`GATE=1` vs `GATE=0`, `A/B/B/A`, 3 runs per prompt) of `TONA_CUDA_PREFETCH_GATE` on `tona-server` + `scripts/bench-openai.py` (`csv`, `rust`, `explain`) to test whether the issue #321 `PrefetchGate` dip reproduces on RTX 5080 16 GB.
     5. `nemotron-bolt-74b-a9b-24gb` + `lilicorr-bolt-74b-a9b-24gb` (23.0 GB)
     6. `qwen4-35b-a3b` + `mtp-qwen4-35b-a3b-q8_0` (34.9 GB)
     7. `coder-iq1_m` + `mtp-q8_0` (62.5 GB, conditional on free disk space and clean SHA-256 verification).
   - For each model:
     - Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64 --prefill-rounds 3`, `--widths 1,4` or `1,4,8` for Bolt 74B, 3 runs = 9 warm prefill rounds and 3 decode runs per width).
     - End-to-end `tona-server --ctx 16384` (with drafter where supported) + `scripts/bench-openai.py` (`csv`, `rust`, `explain`, `long` at ~12.8K-14.9K tokens, 3 runs each), recording peak `nvidia-smi` VRAM and load time.
   - Expected total duration: 40-60 minutes across downloads, build, hardware tests, and model sweeps.

### Decision served, size, and expectation

- Decision served: Publish measured RTX 5080 16 GB (`sm_120`, PCIe 4.0 x16) throughput, VRAM placement, and Blackwell Granite Docling V2 GPU parity numbers, and determine whether `PrefetchGate` (#321) causes a decode regression on RTX 5080 16 GB.
- Size arithmetic: Unshared GPU/PCIe runs show under 2% steady-state variance after warm-up (per [2026-12-07-cuda-final-sweep-rtx4060ti.md](2026-12-07-cuda-final-sweep-rtx4060ti.md)). 3 runs per prompt on `scripts/bench-openai.py` and 3 runs (9 warm prefill rounds) on `tona-cuda-bench` separate cold run 1 from warm steady state while keeping per-model runtime near 3-6 minutes. For `PrefetchGate` A/B on Ornith 1.5, a 2-round paired interleaved check (`A/B/B/A`, 3 prompts each) detects any >3% shift in ~2 minutes.
- Expectation (with tolerance):
  - `test_cuda_granite_docling`: 100% pass vs CPU oracle (`< 5e-2` decoder/multimodal logits, `< 5e-3` SigLIP2 features, DeepStack, and router logit).
  - `ministral-3-14b` (8.24 GB dense, 100% VRAM resident): decode `75-115 tok/s`, 4K prefill `3,000-7,000 tok/s`.
  - `inkling-2-mini-iq3_s` + `dspark` (11.9 GB, 100% VRAM resident): decode `90-180 tok/s`, 4K prefill `1,500-4,000 tok/s`.
  - `kolibri-1.1-iq2_xs` (21.3 GB): raw `w=1` decode `90-140 tok/s`, E2E `csv` `100-150 tok/s`, 4K prefill `2,000-4,500 tok/s`.
  - `ornith-1.5-35b-a3b` (21.7 GB, embedded MTP): E2E decode `100-170 tok/s`, 4K prefill `1,500-3,500 tok/s`; `PrefetchGate=0` vs `1` within +-5% unless PCIe contention triggers the #321 dip.
  - `nemotron-bolt-74b-a9b-24gb` + `LiLiCorr` (23.0 GB): E2E decode `40-85 tok/s`, 4K prefill `1,200-2,800 tok/s`.
  - `qwen4-35b-a3b` + `mtp-q8_0` (34.9 GB): E2E decode `80-140 tok/s`, 4K prefill `1,500-3,500 tok/s`.
  - `coder-iq1_m` + `mtp-q8_0` (62.5 GB): E2E decode `40-90 tok/s`, 4K prefill `1,000-2,500 tok/s`.
- Active tooling: No profiler, no `TONA_DETERMINISTIC`, and no debug logging during timed runs; `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after the sweep.

## Test conditions

```text
### Before (2026-12-08 14:41 UTC, post-CUDA-init quiet check at 14:47:40 UTC)
- CPU: AMD Ryzen 9 5950X 16-Core Processor, 16 cores / 32 threads
- GPU: NVIDIA GeForce RTX 5080, 15.9 GiB VRAM (16,303 MiB), 0.0 GiB held by others before the run
- PCIe link: PCIe 4.0 x16 (gen 4, width 16 active/max under load; gen 2 x16 idle)
- RAM: 62.7 GiB, 59.9 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2.86, NVIDIA driver 595.91.07, g++-14 14.2.0
- TONA_* variables: none set (except TONA_CUDA_PREFETCH_GATE=0|1 during the Ornith 1.5 A/B)
- cgroup limits of this shell: MemoryMax=60.2G, MemorySwapMax=0.0G
- Load average before (1, 5, 15 min): 0.57, 0.25, 0.18
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 0.05 GiB
- sandbox: yes (/.dockerenv exists)
- Commit: `25622c9` (clean tree)
- Quiet check before first CUDA context (14:41:49): NVIDIA Persistence Mode idle counter reported 100 % GPU util at 31 C, 42 W, 2 MiB VRAM, 0 processes; after first CUDA test context exited it reset to 0 % util, 39.2 W, 31 C, 2 MiB VRAM
- Quiet check post-CUDA-tests (14:47:40): ok
- Quiet check before ministral-3-14b (14:51:31): ok
- Quiet check before inkling-2-mini (15:10:12): ok
- Quiet check before kolibri-1.1 (15:34:34): ok
- Quiet check before ornith-1.5 (15:42:26): ok
- Quiet check before bolt-74b (15:51:44): ok
- Quiet check before qwen4-35b (16:01:01): ok

### After (2026-12-08 17:02:29 UTC)
- Load average after (1, 5, 15 min): 0.30, 0.30, 0.28
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 0.05 GiB
- GPU after: 29 C, 27.92 W, 0 % util, 2 MiB / 16,303 MiB VRAM
- Quiet check after (17:02:29): ok
```

## Build and Blackwell (`sm_120`) hardware verification

- Release build (`-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_MARCH=native`, `g++-14` + `nvcc 13.2.86`): 259/259 targets built cleanly.
- `ctest --test-dir build-cuda --output-on-failure -R "^(cuda_|qwen3_embed_cuda|inkling_cuda_plan|vram_reserve)"`: 22/22 passed (100%, 45.09 s):
  - 14/14 GPU tests: `cuda_granite_docling` (0.59 s), `cuda_lilicorr` (0.32 s), `cuda_matvec` (7.07 s), `cuda_deltanet` (0.28 s), `cuda_ik_gemm` (1.23 s), `cuda_ik_expert_gemm` (1.73 s), `cuda_dense_gemm` (0.70 s), `cuda_ik_conv` (0.25 s), `cuda_ik_attn` (10.65 s), `cuda_ik_mix` (0.33 s), `cuda_ik_quant` (0.27 s), `cuda_ik_moe` (19.27 s), `cuda_ik_head` (2.06 s), `qwen3_embed_cuda` (0.30 s).
  - 7/7 host unit tests + `cuda_moe_tc_types`: `vram_reserve`, `cuda_plan` (including PR #576 WDDM/headroom/vram_tick stability tests), `inkling_cuda_plan`, `cuda_kolibri_ops`, `cuda_dll_search`, `cuda_prices`, `cuda_granite_docling_plan`, `cuda_moe_tc_types`.
- Granite Docling V2 CUDA (`test_cuda_granite_docling`, PR #555): printed `cuda_granite_docling: ok` on live Blackwell `sm_120`, passing both synthetic 500M (`hd=64`, SigLIP2 vision + coarse/fine connector + density router + DeepStack + multimodal prefill) and 2B (`hd=128`, Tensor-Core FlashAttention-2) parity checks against `ref::GraniteDoclingOracle` (`max_abs_diff < 5e-2` decoder/multimodal logits, `< 5e-3` SigLIP2 features, DeepStack tensors, and router logit) plus `set_image_rows` and KV stash/unstash round-trip.

## Results: 6-model RTX 5080 16 GB VRAM / 64 GB RAM sweep

### Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64 --prefill-rounds 3`, 3 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) | Peak `nvidia-smi` / placement |
|---|---:|---:|---:|---:|---:|---|
| Ministral 3 14B (`Q4_K_M`) | 3,977 [3,974, 3,980] | 3,884 [3,874, 3,888] | 76.22 [76.20, 76.27] | 237.81 [237.71, 237.86] | - | 8,894 MiB, 100% resident dense |
| Inkling 2 Mini (`IQ3_S`) | 4,250 [4,249, 4,251] | 2,264 [2,261, 2,267] | 117.06 [116.95, 117.06] | 243.21 [243.10, 243.23] | - | 12,744 MiB, 100% resident (`128/128`) |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 2,138 [2,135, 2,140] | 2,138 [2,135, 2,139] | 124.16 [124.15, 124.42] | 343.95 [343.88, 344.15] | - | 14,950 MiB, 100.0% decode hits |
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 4,242 [4,237, 4,245] | 4,214 [4,207, 4,215] | 171.53 [171.48, 171.69] | 395.43 [392.16, 397.08] | - | 15,380 MiB, 98.2% decode hits |
| Nemotron Bolt 74B-A9B (24GB)\* | 2,921 [2,917, 2,923] | 2,893 [2,893, 2,894] | 96.68 [87.09, 96.88] | 232.36 [210.09, 233.06] | 341.40 [296.89, 341.79] | 15,134 MiB, 92.5%-95.2% decode hits |
| Qwen4-35B-A3B (`Q4_K_M`) | 1,334 [1,334, 1,335] | 1,286 [1,285, 1,287] | 127.58 [127.57, 127.61] | 335.22 [335.13, 335.87] | - | 15,022 MiB, 98.8% decode hits |

\*On Nemotron Bolt 74B raw run 2, startup miss-share calibration selected CPU-compute (`27.1` CPU / `0.0` PCIe misses/tok -> `87.09` / `210.09` / `296.89 tok/s`), whereas runs 1 and 3 selected GPU PCIe read (`0.2` CPU / `19.2` PCIe misses/tok -> `96.88` / `232.36` / `341.40` and `96.68` / `233.06` / `341.79 tok/s`).

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, 3 runs)

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | `long` prefill (tok/s) | `long` decode (tok/s) | Tok/pass (`csv`/`rust`/`explain`) | VRAM reported / peak `nvidia-smi` | Slots / pinned RAM | Load (s) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| Ministral 3 14B (none) | 90.2 [90.2, 90.2] | 95.9 [95.9, 96.0] | 90.5 [90.5, 90.6] | 2,574 [2,565, 3,306]\* | 56.0 [56.0, 56.0] | 1.00 / 1.08 / 1.00 | 10.97 GB / 10,734 MiB | dense / 0.0 GB | 3.4 |
| Inkling 2 Mini (`DSpark Q8_0`) | 123.7 [122.4, 124.0] | 133.6 [132.8, 134.3] | 132.2 [132.2, 132.3] | 3,265 [3,121, 3,268] | 115.9 [112.4, 118.5] | 1.76 / 2.06 / 2.05 | 12.71 GB / 14,286 MiB | 128/128 / 0.0 GB | 5.1 |
| Kolibri 1.1 (history spec) | 134.2 [110.5, 135.2] | 136.1 [124.8, 136.4] | 135.0 [116.7, 135.4] | 2,068 [2,041, 2,074] | 124.9 [110.7, 125.5] | 1.00 / 1.01 / 1.00 | 15.37 GB / 14,988 MiB | 262/384 / 19.5 GB | 21.1 |
| Ornith 1.5 (embedded MTP) | 265.3 [245.6, 280.8] | 236.0 [232.5, 242.4] | 261.5 [228.6, 262.3] | 3,670 [3,662, 3,851] | 193.5 [193.3, 200.1] | 2.88 / 2.60 / 2.25 | 15.47 GB / 15,446 MiB | 169/256 / 19.8 GB | 21.0 |
| Bolt 74B (`LiLiCorr`) | 219.0 [218.2, 226.3] | 197.6 [193.2, 198.6] | 146.5 [143.9, 146.7] | 2,570 [2,567, 2,644] | 125.0 [120.4, 131.0] | 6.03 / 5.00 / 3.43 | 15.50 GB / 15,364 MiB | 131/496 / 17.6 GB | 19.7 |
| Qwen4-35B-A3B (`mtp-Q8_0`) | 196.0 [189.6, 196.1] | 196.7 [192.5, 199.1] | 178.4 [170.1, 180.8] | 1,254 [1,249, 1,256] | 153.6 [153.4, 159.5] | 2.52 / 2.62 / 2.03 | 15.33 GB / 15,072 MiB | 155/256 / 18.7 GB | 20.1 |

\*On Ministral 3 14B `long` (13,196 tokens), run 1 prefilled in 3.99 s (`3,306 tok/s`, no prior conversation to stash); runs 2 and 3 included `1.14-1.15 s` to stash the prior 2,162 MB KV snapshot into RAM (`5.13-5.14 s` total = `2,565-2,574 tok/s`). Prompt token counts for `long` were 13,196 (Ministral 3), 14,926 (Inkling 2 Mini), 12,792 (Kolibri 1.1), 13,373 (Ornith 1.5), 13,209 (Bolt 74B), and 13,384 (Qwen4-35B-A3B).

### PrefetchGate (`#321`) paired interleaved A/B on Ornith 1.5 35B-A3B (`--ctx 16384`, 3 runs per server launch)

| Round / setting | `csv` median [min, max] (tok/s) | `rust` median [min, max] (tok/s) | `explain` median [min, max] (tok/s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|
| R1 `TONA_CUDA_PREFETCH_GATE=1` (default) | 271.2 [250.7, 271.7] | 293.6 [236.1, 303.0]\* | 246.8 [212.9, 250.3] | 15,436 |
| R1 `TONA_CUDA_PREFETCH_GATE=0` | 266.4 [236.4, 271.2] | 239.6 [232.6, 240.8] | 233.6 [221.3, 236.7] | 15,446 |
| R2 `TONA_CUDA_PREFETCH_GATE=0` | 265.2 [244.7, 271.1] | 244.8 [241.7, 248.9] | 233.5 [218.9, 234.0] | 15,434 |
| R2 `TONA_CUDA_PREFETCH_GATE=1` (default) | 270.0 [225.9, 273.3] | 235.3 [225.8, 240.0] | 252.3 [207.0, 257.4] | 15,446 |
| Mean of medians (`GATE=1` vs `GATE=0`) | 270.6 vs 265.8 (+1.8%) | 264.5 vs 242.2 (+9.2%)\* | 249.6 vs 233.6 (+6.9%) | 15,441 vs 15,440 |

\*R1 `GATE=1` `rust` triggered extra history speculation (`3.21 tok/pass` on runs 2-3 vs `2.97 tok/pass` on R2 `GATE=1`); comparing `csv` and `explain` (where history speculation is 0 passes across all runs), default `TONA_CUDA_PREFETCH_GATE=1` consistently outperformed `0` by `+1.8%` (`csv`) and `+6.9%` (`explain`).

### Model #7 (`coder-iq1_m` + `mtp-q8_0`, 62.5 GB) note

Measurement of `coder-iq1_m` (58.41 GB across two shards) + `mtp-q8_0` (4.14 GB) was aborted after confirming host-level silent bit-flips on the rented machine once >55 GB of files occupied disk/page cache: shard 1 (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf`) passed exact SHA-256 (`bfa3644d...`) after download, then hashed differently (`a4d48ac0...`) on a later read of the unmodified file from disk, and `00002-of-00002.gguf` and `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` similarly flipped across re-reads/downloads. All six models <= 35 GB passed exact SHA-256 verification and ran cleanly without error.

## Reading against plan

- `test_cuda_granite_docling` and all 22/22 CUDA tests matched the expectation (100% pass on live Blackwell `sm_120`).
- Ministral 3 14B (`90.2-95.9 tok/s` E2E, `3,977 tok/s` 4K prefill), Inkling 2 Mini (`123.7-133.6 tok/s` E2E, `4,250 tok/s` 4K prefill), and Kolibri 1.1 (`134.2-136.1 tok/s` E2E, `2,138 tok/s` 4K prefill) landed right inside the planned bands (with Inkling 4K prefill slightly above the `4,000 tok/s` upper bound because 100% residency on Blackwell Tensor Cores ran `4,250 tok/s`).
- Ornith 1.5 (`236.0-265.3 tok/s` E2E, `4,242 tok/s` 4K prefill), Bolt 74B (`146.5-219.0 tok/s` E2E, `2,921 tok/s` 4K prefill), and Qwen4-35B-A3B (`178.4-196.7 tok/s` E2E) exceeded the planned decode bands: 16 GB VRAM held `169/256` (Ornith, 98.2% hits), `155/256` (Qwen4, 98.8% hits), and `131/496` (Bolt, ~95% hits) experts, while PCIe 4.0 x16 handled the remaining misses with low stall overhead alongside MTP and LiLiCorr (`2.5-6.0 tok/pass`).
- Qwen4-35B-A3B 4K prefill (`1,334 tok/s`) was below the `1,500-3,500 tok/s` expectation because host PLE row fetches and 3-part GGUF offload cap its prefill throughput relative to Ornith 1.5 (`4,242 tok/s`).
- `PrefetchGate` (`#321`): The hypothesized regression did not reproduce on RTX 5080 16 GB; default `TONA_CUDA_PREFETCH_GATE=1` beat `0` by `+1.8%` on `csv` and `+6.9%` on `explain`, so keeping `PrefetchGate` enabled by default is confirmed for RTX 5080 16 GB.
- Model #7 (`coder-iq1_m`) was not measured on this host due to the >55 GB storage/RAM bit-flip documented above; it remains pending a clean 64 GB host.
