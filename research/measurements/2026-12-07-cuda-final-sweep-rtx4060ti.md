# RTX 4060 Ti 8 GB VRAM / 64 GB RAM CUDA 6-model launch sweep and 8 GB optimizations

Date: 2026-12-07
Commit: `5a14417` (`main` baseline) -> `57f8781` (PR #516: `IQ1_M` CPU experts, Inkling deterministic prefill cache parity) -> `perf/cuda-8gb-prefill-and-inkling-dspark` (formula-based 8 GB tail-borrowed 2048-token prefill for Ornith 1.5 and Nemotron Bolt 74B, plus Inkling 2 Mini DSpark loop-core residency guard)
Hardware: NVIDIA GeForce RTX 4060 Ti 8 GB (`sm_89`, 8,188 MiB VRAM, PCIe 3.0 x8 active/max link), Intel Core i7-6700 (4 cores / 8 threads, AVX2), 62.7 GiB RAM

## Plan (written before timed runs)

### Scope

Real-hardware 8 GB VRAM / 64 GB RAM CUDA verification and benchmark sweep across all 6 launch models in two disk-safe batches (150 GB container volume), followed by post-PR #516 re-verification and targeted 8 GB CUDA optimizations:

1. **Preflight and unit/device verification:**
   - Clean Release CUDA `sm_89` build (`cmake -S engine -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=89 -DTONA_MARCH=x86-64-v3`).
   - Run `ctest --test-dir build-cuda -L unit --output-on-failure` and `ctest --test-dir build-cuda -R cuda --output-on-failure`.
2. **Round 1 baseline sweep (`5a14417`, two disk-safe batches):**
   - Batch A (~65 GB on disk): `inkling-2-mini-iq3_s` (+ `dspark-Inkling-2-Mini-Q8_0.gguf`), `ornith-1.5-35b-a3b` (embedded MTP), `ministral-3-14b` (dense 8.24 GB), `nemotron-bolt-74b-a9b-24gb` (+ `LiLiCorr`).
   - Batch B (~56 GB on disk, after deleting Batch A `.gguf` files): `kolibri-1.1-iq2_xs` (`2.25bpw`), `qwen4-35b-a3b` (+ `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
3. **Round 2 post-PR #516 re-verification and 8 GB optimizations:**
   - Re-verify `kolibri-1.1-iq2_xs` (5-run raw 4K + E2E server + `verify_agent_health.py`) and `inkling-2-mini-iq3_s` (`verify_agent_health.py` 3/3).
   - Measure `inkling-2-mini-iq3_s` WITH vs WITHOUT `--dflash` on 8 GB VRAM (`--ctx 16384`, 5 runs each), then verify automatic DSpark loop-core residency guard (`ik_should_skip_drafter`).
   - Sweep `TONA_CUDA_PREFILL_CHUNK` (`512`, `1024`, `2048`) on Ornith 1.5 and Nemotron Bolt 74B, then verify formula-based auto-borrow 2048-token prefill (5 warm rounds, peak `nvidia-smi` VRAM, E2E decode with zero slot loss, and `tona-check --prefill` parity).

### Decision served, size, and expectation

- Decision served: Publish authoritative 8 GB VRAM / 64 GB RAM CUDA throughput, VRAM residency, and agent-health results across all 6 launch models and land formula-based 8 GB CUDA prefill and Inkling loop-core placement wins without changing 12/16/24 GB behavior.
- Size arithmetic: Offload runs over PCIe 3.0 x8 show 0.2% to 4% steady-state variance (higher on cold run-1 cache warming). 5 runs per prompt and 5 warm prefill rounds separate cold warming from warm steady state and produce tight median and `[min, max]` spreads (~2 hours total GPU time across Round 1 and Round 2).
- Expectation:
  - Ornith 1.5 and Qwen4-35B-A3B offload cleanly in ~7.0-7.2 GB VRAM and reach 45-60 tok/s E2E decode.
  - Kolibri 1.1 `IQ2_XS` works cleanly post-PR #516 at >60 tok/s raw decode and >1,000 tok/s 4K prefill.
  - Upgrading 8 GB Ornith 1.5 and Bolt 74B prefill from 512 to 2048 via tail-layer borrow cuts PCIe sweeps by 4x (~2.5-3.0x faster 4K prefill) with zero decode slot loss.
  - Skipping DSpark automatically when it evicts Inkling 2 Mini looped core experts improves 8 GB E2E decode by >50% while leaving 12/16/24 GB GPUs unchanged.
  - Ministral 3 14B (8.24 GB dense) refuses cleanly on 8.0 GiB VRAM.
- Active tooling: No profiler, no `TONA_DETERMINISTIC`, and no debug logging during timed runs (`TONA_DETERMINISTIC=1` used only in `scripts/verify_agent_health.py` and `tona-check`); `tools/hw_report.py` and `tools/quiet_check.py` recorded before and after every batch.

## Test conditions

### Preflight and Round 1 (`5a14417`)

```text
- CPU: Intel(R) Core(TM) i7-6700 CPU @ 3.40GHz, 4 cores / 8 threads
- GPU: Intel 8086:1912, integrated
- GPU: NVIDIA GeForce RTX 4060 Ti, 8.0 GiB VRAM, 0.0 GiB held by others before the run
- PCIe link: PCIe 3.0 x8 (max gen 3, width 8)
- RAM: 62.7 GiB, 59.5-60.3 GiB available before runs
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2.86, NVIDIA driver 595.99.02, g++-14 14.2.0
- TONA_* variables: none set (except TONA_CUDA_PREFILL_CHUNK during chunk sweep)
- cgroup limits of this shell: none set
- sandbox: yes (/.dockerenv exists)
- Preflight quiet check (2026-12-07 07:57:56): ok
- Batch A quiet check before (2026-12-07 08:43:27): ok
- Batch A quiet check after (2026-12-07 09:54:49): warning (1-min load 2.88 lagging after agent-health run; 0 competing processes)
- Batch B quiet check before (2026-12-07 10:22:55): ok
- Batch B quiet check after (2026-12-07 10:31:35): ok
```

### Round 2 (post-PR #516 `6b35c52` and final 8 GB patch)

```text
- Load average before Round 2 Part 1 (1, 5, 15 min): 0.20, 0.50, 1.19; CPU use by others: 0.0%
- Round 2 Part 1 quiet check before (2026-12-07 11:10:18): ok
- Round 2 Part 1 quiet check after (2026-12-07 11:48:10): ok
- Round 2 post-patch verify quiet check before (2026-12-07 12:04:32): ok
- Round 2 post-patch Inkling auto-skip quiet check before (2026-12-07 12:18:24): ok
```

## Build and test suite verification

- `ctest --test-dir build-cuda -L unit --output-on-failure`: 136/137 passed, 1 skipped (`uring` unavailable in container), 0 failed (62.29 s).
- `ctest --test-dir build-cuda -R cuda --output-on-failure`: 18/18 passed (100%, 68.81 s).
- Post-patch host unit tests: `cuda_plan` (including `test_ornith_8gb_borrow_plan` and `test_nh_8gb_borrow`) and `inkling_cuda_plan` (including `test_drafter_core_residency_guard`) passed 100%.

## Final post-fix results: 6-model 8 GB VRAM / 64 GB RAM sweep

### Raw `tona-cuda-bench` (`4096p`, `--ctx 4608 --gen 64`, 5 runs / 5 warm rounds)

| Model | Prefill warm (tok/s) | Prefill cold (tok/s) | Decode `w=1` (tok/s) | Decode `w=4` (tok/s) | Decode `w=8` (tok/s) | Peak `nvidia-smi` / placement |
|---|---:|---:|---:|---:|---:|---|
| Kolibri 1.1 (`IQ2_XS` 2.25bpw) | 1,060 [1,034, 1,061] | 1,058 [1,023, 1,058] | 65.66 [65.42, 66.12] | 170.30 [166.98, 171.15] | - | 6,920 MiB, 97.3% hits |
| Ornith 1.5 35B-A3B (`Q4_K_M`, auto 2048) | 801 [800, 801] | 798 | 44.55 (steady 47.41) | 70.46 (steady 77.42) | - | 7,272 MiB, tail-borrowed 2048 |
| Qwen4-35B-A3B (`Q4_K_M`) | 785 [785, 786] | 770 [743, 771] | 41.93 [41.90, 42.03] | 86.34 [86.18, 86.87] | - | 7,048 MiB, 80.9% hits |
| Nemotron Bolt 74B-A9B (24 GB, auto 2048) | 660 [659, 660] | 656 | 17.39 (steady 18.98) | 24.43 (steady 27.12) | 27.08 (steady 30.54) | 7,118 MiB, tail-borrowed 2048 |
| Inkling 2 Mini (`IQ3_S`) | 93 [93, 93] | 92 [92, 93] | 15.90 [15.87, 15.90] | 17.82 [17.82, 17.84] | - | 6,980 MB VRAM, core 128/128, outer 5/128 |
| Ministral 3 14B (`Q4_K_M`) | N/A | N/A | N/A | N/A | - | Clean refusal: `CUDA mistral3: insufficient VRAM for weights and minimum context` |

### End-to-end `tona-server` + `scripts/bench-openai.py` (`--ctx 16384`, 5 runs)

| Model (drafter) | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | Tok/pass (`csv`/`rust`/`explain`) | VRAM reported / peak `nvidia-smi` | Slots / pinned host RAM | Load (s) |
|---|---:|---:|---:|---|---|---|---:|
| Kolibri 1.1 (history spec)\* | 74.7 [45.9, 75.2] | 240.6 [186.8, 241.3] | 228.9 [172.5, 231.8] | 1.02 / 4.26 / 4.26 | 7.05 GB / 6,910 MiB | 96/384, 19.5 GB pinned | 11.5 |
| Ornith 1.5 (embedded MTP) | 59.3 [32.8, 59.8] | 54.5 [52.6, 54.8] | 59.2 [33.2, 59.6] | 2.88-2.97 / 2.94 / 2.16 | 7.16 GB / 7,288 MiB | 60/256, 19.8 GB pinned | 12.2 |
| Qwen4-35B-A3B (`mtp-Q8_0`) | 50.2 [34.0, 50.4] | 44.0 [38.3, 49.5] | 45.5 [44.0, 45.7] | 2.49 / 2.58 / 2.01 | 7.05 GB / 7,048 MiB | 38/256, 18.7 GB pinned | 11.3 |
| Bolt 74B (`LiLiCorr`) | 19.4 [18.8, 19.6] | 18.1 [17.9, 18.1] | 15.6 [15.5, 15.7] | 6.03 / 4.76 / 3.16 | 7.20 GB / 7,292 MiB | 14/496, 17.6 GB pinned | 11.8 |
| Inkling 2 Mini (auto-skip DSpark) | 13.7 [13.6, 13.7] | 13.3 [13.2, 13.3] | 13.6 [13.5, 13.6] | 1.00 / 1.04 / 1.00 | 6.98 GB / 7,212 MiB | core 122/128, outer 0/128, 4.6 GB pinned | 20.9 |
| Ministral 3 14B (none) | Refused (>8 GB) | Refused | Refused | - | 130 MiB peak | dense 8.24 GB | - |

\*Kolibri 1.1 `IQ2_XS` repeats phrases under greedy English prompts on `rust` and `explain`, inflating history speculation acceptance to `4.26 tok/pass` (matching RTX 4070 Ti and RTX 4090); `csv` completes cleanly in 87 tokens at `74.7 tok/s` (`1.02 tok/pass`).

## Before/after summary of the 8 GB CUDA optimizations

### 1. Inkling 2 Mini DSpark loop-core residency guard (`ik_vram_plan.h`, `ik_backend.cu`)

| Configuration (`--ctx 16384`, 5 runs) | Core / outer slots | `csv` (tok/s) | `rust` (tok/s) | `explain` (tok/s) | Peak VRAM | Agent health |
|---|---|---:|---:|---:|---:|---|
| Baseline WITH `--dflash` (`57f8781`) | core 106/128, outer 0/128 | 8.3 [8.2, 8.3] | 8.1 [8.1, 8.1] | 7.3 [7.3, 7.3] | 7,242 MiB | 3/3 PASS |
| Manual WITHOUT `--dflash` (`57f8781`) | core 122/128, outer 0/128 | 13.7 [13.7, 13.8] | 13.3 [13.3, 13.3] | 13.6 [13.6, 13.6] | 7,266 MiB | 3/3 PASS |
| Patched WITH `--dflash` CLI (auto-skip) | core 122/128, outer 0/128 | **13.7** (+65.1%) | **13.3** (+64.2%) | **13.6** (+86.3%) | 7,212 MiB | **3/3 PASS** |

When `--dflash` is supplied on tight 8 GB VRAM where reserving `kDrafterVram` (640 MiB) drops looped core residency below `n_expert`, `ik_should_skip_drafter()` skips DSpark automatically (overridable via `TONA_CUDA_FORCE_DRAFTER=1`). On 12 GB, 16 GB, and 24 GB GPUs, looped core stays `128/128` resident with DSpark, so DSpark remains enabled unchanged.

### 2. Formula-based 8 GB tail-borrowed prefill chunking (`plan.h`, `nh_plan.h`)

| Model | Chunk 512 (baseline) | Chunk 1024 | Chunk 2048 (patched auto) | Speedup | Decode slots (`--ctx 16384`) | Peak VRAM | Parity (`tona-check --prefill 42 --ref 12`) |
|---|---:|---:|---:|---:|---|---:|---|
| Ornith 1.5 35B-A3B | 262 [262, 262] | 462 [461, 462] | **801** [800, 801] | **+205.7% (3.06x)** | 60/256 -> 60/256 (0 lost) | 7,276 -> 7,272 MiB | 12/12 top-1 equal, `mean |d nll|` `4.588e-03` |
| Nemotron Bolt 74B-A9B | 245 [244, 245] | 411 [411, 411] | **660** [659, 660] | **+169.4% (2.69x)** | 14/496 -> 14/496 (0 lost) | 7,058 -> 7,118 MiB (server 7,292) | 12/12 + 6/6 post-prefill top-1 equal |

### Agent health verification (`scripts/verify_agent_health.py`, `TONA_DETERMINISTIC=1`, `--ctx 16384`)

| Model (drafter) | `long_gen` | `tool_antistall` | `cache_parity` | Notes |
|---|---|---|---|---|
| Ornith 1.5 (embedded MTP) | PASS | PASS | PASS | 3/3 clean pass (54.2 s) |
| Nemotron Bolt 74B (`LiLiCorr`) | PASS | PASS | PASS | 3/3 clean pass (89.2 s) |
| Inkling 2 Mini (`--dflash`, auto-skip) | PASS | PASS | PASS | 3/3 clean pass (143.0 s; also 3/3 with DSpark on PR #516) |
| Qwen4-35B-A3B (`mtp-Q8_0`) | FAIL (false positive) | PASS | PASS | Known `16-gram repeated 4x` on ASCII box-drawing rule `'┌ ─ ─ ─ ─ ─ ─ ┐ ┌ ─ ─ ─ ─ ─ ─ ┐'` |
| Kolibri 1.1 (`IQ2_XS`) | FAIL (greedy loop) | PASS | PASS | Same greedy English repetition in `IQ2_XS` as RTX 4070 Ti (`tool_antistall` and `cache_parity` PASS) |
| Ministral 3 14B (`Q4_K_M`) | N/A | N/A | N/A | Clean refusal at `--ctx 16384` and `--ctx 4096` (needs >= 12 GB VRAM) |
