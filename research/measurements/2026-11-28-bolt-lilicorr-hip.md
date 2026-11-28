# Bolt 74B-A9B LiLiCorr DFlash HIP Backend (Phase 1b, #36)

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.57 GiB held by others before the run, 9 % busy before the run
- RAM: 60.5 GiB, 53.8 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999 (ROCm 10.1 toolchain)
- TONA_* variables: none set globally (per-arm flags listed in Plan)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.46, 2.62, 2.87
- CPU use by other programs over 0.5 s: 0.0 % of all threads, swap in use 3.87 GiB
- sandbox: yes (Standard Sandbox Mode with local GPU access)
- Base commit: `c902e721` (`main`; ISA baseline `work/build/golden-win1b`)
- Candidate branch: `feat/lilicorr-phase1b` merged with `main` (`work/build/lilicorr-1b`)

- Quiet check before (2026-11-28 22:35:38): warning (`1.57 GiB of 15.9 GiB VRAM are held by others`; `the system is swapping (31 pages in 1 s)`; 0.0 % CPU by other programs, 53.8 GiB RAM available)
- Quiet check after (2026-11-28 22:48:19): warning (`1.55 GiB of 15.9 GiB VRAM are held by others`)

## Plan

- **Scope:**
  1. **GPU scorer oracle check (`test_gpu_lilicorr`):** standalone HIP `LiLiCorrGpu` vs CPU `ref::LiLiCorr::evaluate` on F32 (+ ties + NaN) and NVFP4 weights.
  2. **R2 kernel identity (`scripts/isa-diff.py`):** compare `work/build/golden-win1b` vs `work/build/lilicorr-1b` to verify zero ISA or resource changes on `NemotronHProfile`, `Qwen4ExpProfile`, `Qwen4Exp512Profile`, and `Qwen35MoeProfile`.
  3. **Deterministic identity and live scorer cross-check (`TONA_DETERMINISTIC=1`):** Bolt 74B-A9B base (no drafter) vs `--dflash` with `TONA_LILICORR_CHECK=1`, greedy 256 tokens on prose and code prompts (`enable_thinking=false`), verifying bit-identical output SHAs and 0 scorer mismatches.
  4. **GPU vs CPU scorer kill-switch (`TONA_LILICORR_CPU=1`) and `DRAFT_PROF` breakdown:** 1 round each on short prose and code (256 tokens, greedy) comparing GPU scorer vs `TONA_LILICORR_CPU=1`, plus `TONA_MEGA_PROF=1` `DRAFT_PROF` timing split (`dflash_backbone` vs `lilicorr_scorer`).
  5. **Multi-round alternating A/B speed benchmark (`TONA_DESKTOP_GUARD=off`, `TONA_SEQS=1`, `--ctx 32768`, 3 alternating AB/BA rounds = 6 server starts, expected duration ~7 min):**
     - Arm A: Bolt 74B-A9B 24GB (`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`, no drafter).
     - Arm B: Bolt 74B-A9B 24GB + `--dflash NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr.gguf` (`t_drf = 11.5 ms`, GPU scorer, BF16 WMMA).
     - Workloads (greedy `temperature=0`, `enable_thinking=false`, 256 decode tokens each): `short_prose` (56 prompt tokens), `short_code` (60 prompt tokens), `mid_4k` (3,458 prompt tokens from `bench/corpus/python-stdlib-3.14.txt`), `mid_16k` (12,849 prompt tokens from `bench/corpus/python-stdlib-3.14.txt`). Records both prefill tok/s and decode tok/s + tokens/pass with median and min-max spread.
- **Expectation:**
  - `test_gpu_lilicorr`: `gpu_lilicorr: ok` (max error < 1e-3 F32, < 2e-3 NVFP4).
  - R2 `isa-diff.py`: 0 removed functions, 0 resource diffs, 100 % byte-identical ISA on all existing `k_mega` profiles (`NemotronHProfile` W1/W4/W8 VGPR spills `18 / 98 / 97`).
  - Deterministic check: 100 % bit-identical SHAs between base and `--dflash`, 0 `LILICORR_CHECK` mismatches.
  - Short prose and code decode: base `38-43 tok/s` (`2026-11-20-ornith-bolt-clean-state.md`: `40.1-40.3 tok/s`), `--dflash` `52-62 tok/s` (+30 to +55 %, `3.0-3.6 tok/pass`).
  - Medium context (4K / 16K): prefill base `1,400-1,700 tok/s`, `--dflash` within `-8 to +2 %` (6 feature taps, `inject_draft` on the last 1,024 tokens, and ~950 MB fewer VRAM expert slots); decode base `37-41 tok/s`, `--dflash` `48-60 tok/s` (+25 to +50 %).
  - GPU vs CPU scorer: GPU scorer >= 2.0x faster end-to-end; `DRAFT_PROF` total `10-13 ms` (`8-9.5 ms` backbone + `2-3.5 ms` scorer).
- **Active tooling:** ROCm 10.1 (`toolchain/env.sh`), `test_gpu_lilicorr`, `scripts/isa-diff.py`, `tona-server` `/v1/chat/completions` and `/status` (`TONA_DESKTOP_GUARD=off`, `TONA_SEQS=1`); `TONA_MEGA_PROF=1` only in the dedicated breakdown run, never in the A/B speed rounds.

## Results

### 1. GPU scorer oracle check (`test_gpu_lilicorr`)

- Result: **`gpu_lilicorr: ok`** (F32 + ties + NaN handling + NVFP4 weights match `ref::LiLiCorr::evaluate` within tolerance).

### 2. R2 kernel identity (`scripts/isa-diff.py`)

`python3 scripts/isa-diff.py work/build/golden-win1b work/build/lilicorr-1b`:
- **0 removed functions**, **0 resource diffs** across all existing kernels.
- `k_mega<1/4/8, NemotronHProfile>`: **100 % byte-identical ISA** (`vgpr_spill_count = 18 / 98 / 97`, unchanged from `golden-win1b`).
- `k_mega<1/4/8, Qwen4ExpProfile>`, `Qwen4Exp512Profile`, `Qwen35MoeProfile`: **100 % byte-identical ISA**.
- New drafter-only kernels (isolated in `arch/nemotron_h/draft_kernel.hip` and `lilicorr_gpu_kernels.hip`):
  - `k_mega<1/4/8, NemotronHDraftProfile>`: `vgpr_spill_count = 26 / 37 / 66`.
  - `k_lc_linear` (BM=64 x BN=32 x BK=32 FP32 register-tiled GEMM): `vgpr_count = 94`, `vgpr_spill_count = 0`, `sgpr_spill_count = 0`, `lds = 13,312 B`.
  - All other `k_lc_*` kernels (`feat_pack`, `topk_part`, `topk_finish`, `combine`, `rmsnorm`, `attn`, `factor_in`, `l2norm`, `cosine`): `0` VGPR/SGPR spills.

### 3. Deterministic identity and live scorer cross-check (`TONA_DETERMINISTIC=1`)

| Workload (256 tokens, greedy) | Base SHA (no drafter) | `--dflash` + `TONA_LILICORR_CHECK=1` SHA | Bit-identical | `LILICORR_CHECK` mismatches |
|---|---|---|---|---:|
| `short_prose` (56 prompt) | `b54bed5261789225` | `b54bed5261789225` | **yes** | **0** |
| `short_code` (60 prompt) | `c76e4a591c53dee9` | `c76e4a591c53dee9` | **yes** | **0** |

### 4. GPU vs CPU scorer kill-switch (`TONA_LILICORR_CPU=1`) and `DRAFT_PROF`

| Mode (`--dflash`, `TONA_MEGA_PROF=1`, 256 tokens) | `short_prose` decode | `short_code` decode | tok/pass (prose / code) | SHA match (GPU = CPU) |
|---|---:|---:|---:|---|
| GPU scorer (`LiLiCorrGpu`) | **53.71 tok/s** | **55.93 tok/s** | 3.20 / 3.15 | **yes** (`c3589efd6ecf531b` / `74c4de3cbb6b7d54`) |
| CPU fallback (`TONA_LILICORR_CPU=1`) | 19.79 tok/s | 19.84 tok/s | 3.20 / 3.15 | yes |
| **Speedup (GPU vs CPU scorer)** | **2.71x** | **2.82x** | identical | identical |

- `DRAFT_PROF` (10 windows x 16 drafts = 160 drafts, GPU scorer):
  - `dflash_backbone`: **8.73 ms median** (range `8.50-9.14 ms`)
  - `lilicorr_scorer`: **2.44 ms median** (range `2.12-2.81 ms`)
  - Total draft step: **11.10 ms median** (range `10.63-11.94 ms`; calibrated `PassCosts::dflash_drf = 11.5 ms`).

### 5. Multi-round alternating AB/BA benchmark (3 rounds = 6 starts, `--ctx 32768`, `TONA_SEQS=1`)

Startup memory counters:
- Arm A (base, no drafter): load `5.0 s`, VRAM `13.64 GB`, **142 expert slots/layer**, `17.1 GB` pinned RAM.
- Arm B (`--dflash` LiLiCorr): load `4.9 s`, VRAM `13.54 GB`, **115 expert slots/layer** (-27 slots/layer for the 1.0 GB drafter in VRAM), `17.1 GB` pinned RAM.

| Workload (256 decode, greedy) | Prompt tokens | Decode A median (range) | Decode B median (range) | Decode B vs A | B tok/pass | Prefill A median (range) | Prefill B median (range) | Prefill B vs A | Verdict vs plan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `short_prose` | 56 | 41.19 (40.26-41.25) tok/s | **54.87 (54.07-55.64) tok/s** | **+33.2 %** | 3.20 | 130.5 (130.5-130.5) tok/s | 127.1 (126.8-132.4) tok/s | -2.6 % | within plan |
| `short_code` | 60 | 44.52 (44.38-44.55) tok/s | **58.13 (57.66-58.16) tok/s** | **+30.6 %** | 3.15 | 197.7 (197.6-198.3) tok/s | 190.0 (189.6-190.4) tok/s | -3.9 % | within plan |
| `mid_4k` | 3,458 | 42.36 (41.40-42.39) tok/s | **55.65 (54.90-55.73) tok/s** | **+31.4 %** | 3.12 | 1,832.5 (1,818.3-1,834.3) tok/s | 1,577.2 (1,575.1-1,578.0) tok/s | **-13.9 %** | **Finding** (prefill) |
| `mid_16k` | 12,849 | 42.12 (40.40-42.16) tok/s | **57.34 (57.34-57.36) tok/s** | **+36.1 %** | 3.24 | 1,962.9 (1,954.8-1,963.2) tok/s | 1,645.1 (1,645.1-1,645.5) tok/s | **-16.2 %** | **Finding** (prefill) |

- **Output consistency across rounds:** every workload produced identical SHAs across all 3 rounds within Arm A and within Arm B (production mode differs between A and B due to wide WMMA verify passes at width 6-8; under `TONA_DETERMINISTIC=1` outputs are 100 % bit-identical, see Section 3).
- **Finding (medium-context prefill `-13.9 % / -16.2 %`, outside `-8 to +2 %` plan expectation):** Loading the 1.0 GB LiLiCorr drafter in VRAM reduced Bolt's VRAM expert cache from **142 to 115 slots/layer**, crossing below the ~122-slot threshold where Bolt's prefill planner switches from layered prefill back to chunk-by-chunk prefill (`research/measurements/2026-11-20-bolt-determinism.md`), plus `inject_draft` over the trailing 1,024 prompt tokens. Even at 115 slots, `--dflash` prefill (`1,577-1,645 tok/s`) matches the prior 70-slot Bolt baseline (`1,578-1,624 tok/s`, `2026-11-20-ornith-bolt-clean-state.md`). Because `--dflash` is opt-in, base Bolt prefill and decode are completely unaffected (100 % byte-identical ISA).
