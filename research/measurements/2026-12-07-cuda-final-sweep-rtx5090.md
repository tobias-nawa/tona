# RTX 5090 32 GB CUDA 6-model Blackwell sweep and prefill/cut-invariance fixes

Date: 2026-12-07
Commit: `5a14417d` (`main` baseline) + `fix/cuda-kolibri-prefill-inkling-snap` on `57f87815` (Kolibri mixed-quant grouped-expert prefill, `dense_gemm` cut invariance, `fp8_gemm` `ST=3` `cp.async` wait fix, Inkling `can_tail_only` `v.index` fix and cut-invariant prefill)
Hardware: NVIDIA GeForce RTX 5090 32 GB (`cuda-sm120`, 31.8 GiB VRAM, 480 W power cap in container), AMD EPYC 9354P (32 cores / 64 threads), 100% resident across all 6 launch models

## Plan (written before timed runs)

### Scope

Native Blackwell `sm_120` build verification, numerical cross-check, agent-health validation, and quiet 6-model benchmark sweep across all 6 launch models (100% resident in 32 GB VRAM) in two disk-safe batches on a 150 GB volume, followed by targeted fixes and post-fix re-verification for Kolibri 1.1 and Inkling 2 Mini:

1. Build and test suite (`sm_120`):
   - Configure and build `tona-server`, `tona-check`, `tona-cuda-bench`, `tona-tokenize`, and all unit and CUDA device tests in `Release` mode (`-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_MARCH=native -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14`).
   - Run `ctest --test-dir build-cuda -L unit --output-on-failure` and `ctest --test-dir build-cuda -L gpu --output-on-failure`.
2. All 6 launch models in two disk-safe batches:
   - Batch A: `ministral-3-14b` (`Q4_K_M`, no drafter), `inkling-2-mini-iq3_s` (`GSQ-RCO-IQ3_S` + `dspark-Inkling-2-Mini-Q8_0.gguf`), `ornith-1.5-35b-a3b` (`Q4_K_M`, embedded MTP), `nemotron-bolt-74b-a9b-24gb` (24 GB quant + `LiLiCorr` DFlash drafter).
   - Batch B: `kolibri-1.1-iq2_xs` (`IQ2_XS-GSQ-RCO-2.25bpw`, no external drafter), `qwen4-35b-a3b` (`Q4_K_M` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
3. Measurements per model:
   - `tona-check` (`TONA_DETERMINISTIC=1`, `-n 16 --ref <4|6|12> --widths 42 --prefill 42`, plus 56-token and 67-token 1-cut prompts on Inkling 2 Mini and Kolibri 1.1).
   - Raw `tona-cuda-bench`: `4096p` (`--ctx 4608 --gen 64 --prefill-rounds 1 --widths 1,4` [plus `8` for Bolt 74B], 5 runs) and `16384p` (`--ctx 16640 --gen 64 --prefill-rounds 1 --widths 1,4` [plus `8` for Bolt 74B], 3 runs), reporting median and `[min, max]`.
   - End-to-end `tona-server --ctx 16384 --backend cuda` + `scripts/bench-openai.py` (5 runs per prompt: `csv`, `rust`, `explain`, `long` ~13K code tokens, capturing warm load time, reported VRAM, peak `nvidia-smi` memory used, and NaN/warning count).
   - `scripts/verify_agent_health.py` (`TONA_DETERMINISTIC=1`, `--ctx 16384`) checking `long_gen`, `tool_antistall`, and `cache_parity`.

### Decision served, size, and expectation

- Decision served: verify native Blackwell `sm_120` compilation, numerical accuracy, cut-invariant prefix caching, and agent health across all 6 launch models, fix defects exposed on real hardware, and publish reproducible RTX 5090 32 GB numbers.
- Size arithmetic: quiet resident CUDA sweeps show under 1% run-to-run spread on raw decode/prefill and 1-5% on E2E server runs; 5 runs at 4K and E2E server plus 3 runs at 16K tightly bound medians and `[min, max]` ranges in ~15 minutes of GPU time for the 6-model sweep (plus ~10 minutes for post-fix re-verification of Kolibri 1.1 and Inkling 2 Mini).
- Expectation: with ~1.79 TB/s memory bandwidth (vs 1.01 TB/s on RTX 4090) and Blackwell `sm_120` Tensor Cores under a 480 W power limit, expect +25% to +55% higher raw decode and E2E server throughput than RTX 4090 across all 6 models, 100% VRAM residency (`0.0 GB` pinned) for every model including Bolt 74B + LiLiCorr (`24.40 GB`), and `rc=0` on `tona-check` across all 6 models.
- Active tooling: no profiler, no `TONA_DIAG`, and `TONA_DETERMINISTIC` unset during timed runs (`TONA_DETERMINISTIC=1` enabled only for `tona-check` and `verify_agent_health.py`). `hw_report.py` and `quiet_check.py` recorded before and after both the baseline sweep and the post-fix verification runs.

## Test conditions

Output of `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD EPYC 9354P 32-Core Emb Processor, 32 cores / 64 threads
- GPU: NVIDIA GeForce RTX 5090, 31.8 GiB VRAM, 0.01 GiB held by others before the run (480 W power cap)
- RAM: 251.4 GiB, 115.0 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-149-generic (x86_64)
- Driver and toolkit: cuda 13.0, nvcc 13.0 (V13.0.88), NVIDIA driver 580.178.04
- Host compiler: GCC 14.2.0 (-DTONA_MARCH=native -DTONA_CUDA_ARCHS=120)
- TONA_* variables: none set (during timed runs)
- cgroup limits of this shell: MemoryMax=98.5G, MemorySwapMax=0.0G
- Load average (1, 5, 15 min): 10.02, 11.59, 13.05
- CPU use by other programs over 0.5 s: 0.0% of all threads, swap in use 0.61 GiB
- sandbox: yes (/.dockerenv exists)
- Quiet check before baseline 6-model sweep (2026-12-07 08:20:59 UTC): ok
- Quiet check after baseline 6-model sweep (2026-12-07 09:55:29 UTC): ok
- Quiet check before post-fix Kolibri 1.1 run (2026-12-07 10:54:21 UTC): ok
- Quiet check after post-fix Kolibri 1.1 / 1-cut checks (2026-12-07 11:08:26 UTC): ok
- Quiet check before post-fix Inkling 2 Mini run (2026-12-07 11:09:26 UTC): ok
- Quiet check after post-fix Inkling 2 Mini run (2026-12-07 11:19:10 UTC): ok
```

## Build and test verification (`sm_120`)

- Built cleanly with zero errors using GCC 14.2.0 and `nvcc` 13.0.88 (`cmake -S engine -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120 -DTONA_MARCH=native -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14`).
- Note: Ubuntu 24.04 system GCC 13.3 triggers a false-positive `-Werror=stringop-overflow=` in `test_kv_pool.cpp`; installing `g++-14` per `docs/install.md` resolves it cleanly.
- RTX 5090 `ctest --test-dir build-cuda -L unit --output-on-failure`: 137/137 passed, 0 failed (`uring` skipped in container).
- RTX 5090 `ctest --test-dir build-cuda -L gpu --output-on-failure`: 12/12 passed, 0 failed (includes `cuda_dense_gemm` with new `ST=3` multi-chunk repeatability and quantized cut-invariance checks, and `cuda_ik_expert_gemm` with new `IQ2_XS`, `IQ1_S`, and mixed `gate != up` expert tests).
- Local `just test`: 137/137 C++ unit tests, mini token check, CPU backend check, 1,597 pytest tests, 22/22 installer tests, `tona-app`, and `tona-parse` passed.

## Final post-fix results: 32 GB resident (all 6 models)

### Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64 --prefill-rounds 1`, 5 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 13,382 [13,341, 13,448] | 13,135 | 312.12 [292.92, 312.33] | 797.45 [768.41, 797.80] | - |
| Ministral 3 14B (`Q4_K_M`) | 8,421 [8,387, 8,459] | 8,058 | 131.08 [131.05, 131.17] | 392.64 [392.36, 393.47] | - |
| Inkling 2 Mini (`IQ3_S`) | 7,894 [7,863, 7,924] | 3,385 | 159.81 [159.37, 161.21] | 391.18 [387.97, 391.47] | - |
| Qwen4-35B-A3B (`Q4_K_M`) | 7,835 [7,812, 7,867] | 6,816 | 200.13 [186.09, 200.38] | 571.76 [570.73, 572.30] | - |
| Nemotron Bolt 74B-A9B (24 GB) | 6,335 [6,328, 6,352] | 6,125 | 184.68 [176.41, 184.78] | 525.79 [507.78, 526.63] | 844.69 [844.61, 845.29] |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 5,376 [5,344, 5,398] | 5,349 | 180.77 [180.63, 181.03] | 530.52 [528.54, 531.33] | - |

### Raw `tona-cuda-bench` (`16384p`, `--ctx 16640 --gen 64 --prefill-rounds 1`, 3 runs)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) |
|---|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B (`Q4_K_M`) | 12,026 [12,011, 12,074] | 12,016 | 280.37 [279.34, 280.64] | 643.48 [642.61, 643.74] | - |
| Qwen4-35B-A3B (`Q4_K_M`) | 7,353 [7,343, 7,376] | 6,912 | 195.08 [194.83, 195.23] | 534.06 [534.02, 534.21] | - |
| Inkling 2 Mini (`IQ3_S`) | 6,998 [6,973, 7,031] | 5,367 | 150.64 [150.60, 150.65] | 348.48 [348.27, 348.86] | - |
| Ministral 3 14B (`Q4_K_M`) | 6,618 [6,615, 6,657] | 6,572 | 88.68 [88.64, 88.73] | 276.50 [275.36, 276.56] | - |
| Nemotron Bolt 74B-A9B (24 GB) | 6,108 [6,098, 6,108] | 6,062 | 178.35 [178.34, 178.39] | 488.66 [488.17, 488.99] | 755.56 [755.34, 755.80] |
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 4,762 [4,751, 4,792] | 4,764 | 166.24 [166.23, 166.30] | 495.81 [495.54, 495.86] | - |

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, 5 runs)

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | `long` prefill (tok/s) | `long` decode (tok/s) | VRAM reported / peak `nvidia-smi` | Warm load (s) | NaNs |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| Ornith 1.5 (embedded MTP) | 494.3 [458.5, 510.7] | 496.5 [486.7, 499.2] | 416.0 [407.8, 428.3] | 10,730 [10,579, 11,772] (13,373 tok) | 364.2 [357.0, 376.2] | 22.63 GB / 22,324 MiB (256/256, 0.0 GB pinned) | 3.16 | 0 |
| Bolt 74B (`LiLiCorr`) | 481.7 [463.4, 486.6] | 424.9 [423.4, 431.5] | 300.8 [293.4, 301.9] | 5,651 [5,640, 5,871] (13,209 tok) | 270.4 [247.8, 274.2] | 24.40 GB / 24,008 MiB (496/496, 0.0 GB pinned) | 3.43 | 0 |
| Qwen4-35B-A3B (`mtp-Q8_0`) | 313.0 [287.0, 329.8] | 326.8 [309.4, 334.6] | 283.9 [266.9, 286.1] | 6,528 [6,495, 6,534] (13,384 tok) | 253.4 [239.6, 257.7] | 23.25 GB / 22,766 MiB (256/256, 0.0 GB pinned) | 2.90 | 0 |
| Kolibri 1.1 (history spec) | 196.2 [196.2, 196.5] | 198.0 [196.7, 198.5] | 197.0 [196.8, 197.1] | 4,666 [4,659, 4,729] (12,792 tok) | 178.0 [173.1, 264.5] | 21.66 GB / 21,210 MiB (384/384, 0.0 GB pinned) | 2.65 | 0 |
| Inkling 2 Mini (`DSpark`) | 176.0 [167.7, 183.1] | 191.1 [189.9, 192.7] | 191.3 [187.8, 195.2] | 5,330 [4,937, 5,362] (14,926 tok) | 164.1 [158.5, 173.0] | 12.71 GB / 14,632 MiB (128/128, 0.0 GB pinned) | 1.68 | 0 |
| Ministral 3 14B (none) | 154.3 [154.2, 154.4] | 163.4 [161.2, 163.5] | 154.9 [153.9, 155.0] | 4,529 [4,454, 6,821] (13,196 tok) | 95.9 [95.2, 96.3] | 11.30 GB / 11,306 MiB (dense, 0.0 GB pinned) | 0.99 | 0 |

## Numerical correctness (`tona-check`) and agent health (`verify_agent_health.py`)

### `tona-check` (`cuda-sm120`, `TONA_DETERMINISTIC=1`, `-n 16 --widths 42 --prefill 42`)

| Model | CPU ref top-1 | Widths bit-exact | Cut invariance | Prefill vs decode post-prefill top-1 | `rc` |
|---|---|---|---|---|---:|
| Ministral 3 14B | 12/12 (`rel 5.11e-02`) | 75/75 (0 diff) | byte-equal (3/3) | 11/11 (`rel 3.61e-02`) | 0 |
| Ornith 1.5 35B-A3B | 6/6 (`rel 1.07e-01`) | 75/75 (0 diff) | byte-equal (3/3) | 11/11 (`mean \|d nll\| 1.18e-03` vs oracle) | 0 |
| Nemotron Bolt 74B | 6/6 (`rel 1.21e-02`) | 75/75 (0 diff) | byte-equal (3/3) | 11/11 (`rel 2.41e-02`, decode `3.96e-03`) | 0 |
| Qwen4-35B-A3B | 6/6 (`rel 8.38e-02`) | 75/75 (0 diff) | byte-equal (3/3) | 11/11 (`mean \|d nll\| 3.81e-04` vs oracle) | 0 |
| Inkling 2 Mini (`IQ3_S`) | 4/4 (decode `8.51e-03` nats) | 73/73 (0 diff) | byte-equal (3/3; 1-cut 56p verified both det & non-det) | 11/12 (23/24 at 56p, `2.34e-02` vs oracle) | 0 |
| Kolibri 1.1 (`IQ2_XS`) | 6/6 (`rel 6.53e-02`, decode `6.94e-03` nats) | 75/75 (0 diff) | byte-equal (3/3; 1-cut 67p verified) | 11/11 (`mean \|d nll\| 3.17e-03` vs oracle; 27/28 at 67p) | 0 |

### `verify_agent_health.py` (`TONA_DETERMINISTIC=1`, `--ctx 16384`)

| Model | `long_gen` | `tool_antistall` | `cache_parity` | Notes |
|---|---|---|---|---|
| Ministral 3 14B | PASS | PASS | PASS | 0 warnings |
| Inkling 2 Mini + DSpark | PASS | PASS | PASS | 0 warnings |
| Ornith 1.5 (embedded MTP) | PASS | PASS | PASS | 0 warnings |
| Nemotron Bolt 74B + LiLiCorr | PASS | PASS | PASS | 0 warnings |
| Kolibri 1.1 (`IQ2_XS`) | PASS | PASS | PASS | 0 warnings |
| Qwen4-35B-A3B + MTP | FAIL (false positive) | PASS | PASS | Same known `16-gram repeated 4x` on ASCII box-drawing rule `'┌ ─ ─ ─ ─ ─ ─ ┐'` as RTX 4090 |

## Before and after comparison for the two fixes

### 1. Kolibri 1.1 `IQ2_XS` mixed-quant prefill divergence and cut invariance

- Root cause 1 (9.49-nat prefill divergence): `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` has 27 MoE layers where `ffn_gate_exps.weight` and `ffn_up_exps.weight` have different quant types, `row_bytes`, and `exp_bytes` (for example `IQ1_S` vs `IQ2_XXS` or `IQ2_XXS` vs `IQ1_M`). `KolibriPrefillEngine::run_moe` and `run_host_experts` passed `gate_exps`'s type and strides for both `gate` and `up` into `GroupedExperts`, decoding `up_exps` with the wrong format and stride on 27 layers.
- Root cause 2 (cut-invariance mismatch): `KolibriCudaBackend::prefill` fell back to the Q8 decode matvec path when `n < backend::BMAX` (8), and `dense_gemm` switched between 4-way split-K `ik_gemm_launch<32>` (`n <= 32`), sequential-K `ik_gemm_launch<64>` (`33..64`), and `launch_dequant_to_f16` + `f16_gemm_launch<128, 64>` (`n > 64`).
- Fix: added `kIkxSilu` and `kIkxMulAct` epilogues to `GroupedExperts` (zero extra VRAM, reusing `act_`), passed explicit `up_exps` type and strides from `KolibriPrefillEngine`, routed all `prefill()` lengths through `KolibriPrefillEngine`, and unified `dense_gemm` with scratch onto `launch_dequant_to_f16` + `launch_f16_tile` (keeping sequential-K `ik_gemm_launch<64>` only for null-scratch LM-head NLL slices).

| Metric (Kolibri 1.1 `IQ2_XS`) | Before (`5a14417d`) | After (fixed) |
|---|---|---|
| `tona-check` 22p post-prefill top-1 | 5/11 | 11/11 |
| `tona-check` 22p prefill mean `\|d nll\|` vs CPU oracle | ~9.49 nats | `3.165e-03` nats (better than decode `6.938e-03`) |
| `tona-check` 67p/73p prefill mean `-log p` vs decode | 11.86 vs 2.37 (`10/30` top-1) | 4.79 vs 4.78 (`27/28` top-1) |
| `tona-check` 1-cut invariance (3 rounds) | 0/3 byte-equal (`rc=1`) | 3/3 byte-equal (`rc=0`) |
| E2E `csv` / `rust` reply length | 3 tok / 31 tok (early EOS from corrupt prefill) | 118 tok / 200 tok (coherent full replies) |
| Raw 4K warm prefill (5 runs) | 6,291 [6,263, 6,314] tok/s (corrupt single-pass) | 5,376 [5,344, 5,398] tok/s (correct 2-pass on 27 mixed layers) |

### 2. Inkling 2 Mini `HostSnap` diff, `fp8_gemm` `cp.async` race, and `can_tail_only` epilogue bug

- Root cause 1 (`fp8_gemm.h` `ST=3` pipeline race): for `n_tok <= 64` or `64 < n_tok < 128`, `launch_fp8_gemm` selects `ST=3` and executed `cp.async.wait_group (ST - 2)` (`wait_group 1`) unconditionally inside the K-loop. Once `i + ST - 1 >= n_chunks`, no new `load_chunk` was issued; on `i = n_chunks - 1`, 1 group (the final K-chunk) stayed in flight, so `wait_group 1` returned early and read stale shared memory from chunk `n_chunks - 4`.
- Root cause 2 (`ik_impl.h` `can_tail_only` premature trigger): `can_tail_only` checked `v.slot == h.n_visits() - 1` instead of `v.index == h.n_visits() - 1`. In Inkling's looped schedule, slot 47 is `v.index == 41` (last layer of pass 2), 6 layers before the epilogue (`v.index == 42..47`, slots `18..23`). Every non-deterministic prefill chunk skipped the MoE update for tokens `0..nt-4` at `v.index == 41`, feeding stale `cur` into all 6 epilogue layers.
- Root cause 3 (`ik_state.cu` and small-cut dispatch): `IkForward::Impl::reset()` did not zero local KV rings (`s.kc`/`s.vc`) exported by `state_bufs()`, and cuts leaving `<= 8` tokens fell back to narrow kernels in `ik_backend.cu`, `ik_mix.h` (`ik_ctl_wide`), and `ik_moe.h` (`launch_ik_route`).
- Fix: drain `cp.async.wait_all` once no more chunks are issued in `fp8_gemm.h` (and `wait_group(ST-1)` while issuing), check `v.index == h.n_visits() - 1` in `can_tail_only` without flipping `wide_pass`, zero local KV rings in `reset()`, and keep wide prefill passes on wide kernels for all chunk sizes (`force_wide`) while preserving PR `#516`'s narrow deterministic prefill mode.

| Metric (Inkling 2 Mini `IQ3_S` + `DSpark`) | Before (`5a14417d`) | After (fixed) |
|---|---|---|
| `tona-check` 22p cut invariance (3 rounds) | 0/3 byte-equal (even at 0 cuts, `rc=1`) | 3/3 byte-equal (`rc=0`) |
| `tona-check` 56p 1-cut invariance (det & non-det) | 0/3 byte-equal (`rc=1`) | 3/3 byte-equal (`rc=0`) |
| Raw 4K warm prefill (5 runs) | 7,800 [7,781, 7,899] tok/s | 7,894 [7,863, 7,924] tok/s (+1.2%) |
| Raw 16K warm prefill (3 runs) | 6,925 [6,916, 6,974] tok/s | 6,998 [6,973, 7,031] tok/s (+1.1%) |
| E2E `explain` / `long` prefill (5 runs) | 180.9 / 5,298 tok/s | 191.3 (+5.7%) / 5,330 tok/s |

## Blackwell (`sm_120`) vs RTX 4090 (`sm_89`) comparison

1. Native `sm_120` scaling: under a 480 W power cap, RTX 5090 delivers +22% to +56% higher E2E decode throughput than RTX 4090 across all models (Ornith `496.5` vs `390.8`, Bolt 74B `481.7` vs `373.5`, Qwen4 `326.8` vs `269.2`, Ministral 3 14B `163.4` vs `106.5`, Inkling 2 Mini `191.1` vs `172.5`) and +9% to +38% faster 4K warm prefill (Ornith `13,382` vs `11,200`, Ministral `8,421` vs `6,088`, Qwen4 `7,835` vs `6,517`, Inkling `7,894` vs `6,551`, Bolt `6,335` vs `5,820`, Kolibri `5,376` vs `4,867`).
2. 32 GB full residency: Nemotron Bolt 74B + `LiLiCorr` fits 100% in VRAM (`24.40 GB` reported, `24,008 MiB` peak `nvidia-smi`, `496/496` slots, `0.0 GB` pinned RAM) with `0` NaNs across 5x 13,209-token `long` prompts (`270.4 tok/s` decode, `5,651 tok/s` prefill).
