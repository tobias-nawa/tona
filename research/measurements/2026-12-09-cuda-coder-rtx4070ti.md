# RTX 4070 Ti 12 GB CUDA: Qwen Coder (`IQ1_M` + MTP) benchmark and pre-v1.0.0 verification

Date: 2026-12-09
Commit: `7266c14` (`origin/main`)
Hardware: NVIDIA GeForce RTX 4070 Ti 12 GB (`sm_89`, 12.0 GiB VRAM, `CUDA_VISIBLE_DEVICES=0`), AMD Ryzen 5 5600X, 64 GB RAM

## Plan (written before timed runs)

### Scope

Measure `Qwen Coder` (`coder-iq1_m`, 58.41 GB + `mtp-q8_0`, 4.14 GB = 62.55 GB total) on RTX 4070 Ti 12 GB (`sm_89`) with 64 GB RAM to fill the missing RTX 4070 Ti `Qwen Coder` cells in [README.md](../../README.md), and run pre-v1.0.0 CUDA `sm_89` verification plus an Inkling 2 Mini regression spot-check against [2026-12-07-cuda-final-sweep-rtx4070ti.md](2026-12-07-cuda-final-sweep-rtx4070ti.md):

1. CUDA `sm_89` test suite: run all 21 CUDA `sm_89` CTests.
2. Raw `tona-cuda-bench` (`4096p`, 9 warm rounds across 3 runs) for 4K cold and warm prefill plus raw `w=1` and `w=4` decode.
3. End-to-end `tona-server --backend cuda --ctx 16384 --mtp` + `scripts/bench-openai.py` (`csv`, `rust`, `explain`, `long` at 13,372p, 3 runs each) for E2E decode median, VRAM placement, pinned RAM, and GPU PCIe read telemetry.
4. Pre-v1.0.0 stability and correctness checks: `TONA_DETERMINISTIC=1` 2-run repeatability, 2-agent interleaved prefill, 13.4K long-context generation, clean VRAM unload, and an Inkling 2 Mini spot-check.

### Decision served, size, and expectation

- Decision served: Publish measured RTX 4070 Ti 12 GB decode and 4K prefill rates for `Qwen Coder` (`IQ1_M` + `mtp-Q8_0`) in [README.md](../../README.md) and [BENCHMARKS.md](../../BENCHMARKS.md), and verify zero regression on 12 GB `sm_89` hardware before v1.0.0.
- Size arithmetic: Quiet 12 GB offload runs show low steady-state spread after warm-up. Three runs per prompt on `tona-server` and 3 runs (9 warm rounds) on `tona-cuda-bench` bound medians and spreads in under 15 minutes of GPU time.
- Expectation (with tolerance, source): With 12 GB VRAM (~30 to 40 slots/layer resident after the 4.14 GB MTP head and 16K KV cache) and 64 GB RAM, expect 30 to 55 tok/s E2E MTP decode and 800 to 1,600 tok/s 4K warm prefill, 21/21 `sm_89` CTests passing, 2/2 deterministic output match, 0 OOM on 2-agent interleaved prefill, clean unload below 16 MiB, and Inkling 2 Mini matching or exceeding its 2026-12-07 baseline (60.2 tok/s decode, 932 tok/s 4K prefill).
- Active tooling: No profiler, no `TONA_DIAG`, and `TONA_DETERMINISTIC` unset during timed runs (`TONA_DETERMINISTIC=1` enabled only for the determinism check); `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after.

## Test conditions

Summary from `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: AMD Ryzen 5 5600X
- GPU: NVIDIA GeForce RTX 4070 Ti, 12.0 GiB VRAM (sm_89, CUDA_VISIBLE_DEVICES=0)
- RAM: 64 GB
- Commit: 7266c14 (origin/main)
- Model: Qwen Coder (coder-iq1_m + mtp-Q8_0, 62.55 GB); Inkling 2 Mini spot-check
- TONA_* variables: none during timed runs (TONA_DETERMINISTIC=1 for determinism check)
- Quiet check before: ok
- Quiet check after: ok
```

## Results

### 1. Raw `tona-cuda-bench` (`4096p`, 9 warm rounds / 3 runs)

| Metric | Median | `[min, max]` | Notes |
|---|---:|---|---|
| 4K prefill warm | 1,244 tok/s | `[1,243, 1,248]` | 9 warm rounds across 3 runs |
| 4K prefill cold | 1,205 tok/s | - | cold round |
| Raw decode `w=1` (no drafter) | 36.18 tok/s | - | 3 runs |
| Raw decode `w=4` (no drafter) | 64.30 tok/s | - | 3 runs |

### 2. End-to-end `tona-server` + `scripts/bench-openai.py` (`--backend cuda --ctx 16384 --mtp`, 3 runs)

Placement and footprint: 35/256 expert slots per layer in VRAM, 11.25 GB peak VRAM (`11,253 MiB`), 25.5 GB pinned host RAM, 0.0 GPU PCIe reads.

| Prompt | Median (tok/s) | `[min, max]` | Notes |
|---|---:|---|---|
| `csv` decode | 45.2 | `[40.2, 45.4]` | 3 runs |
| `rust` decode | 39.5 | `[39.1, 39.7]` | 3 runs |
| `explain` decode | 33.8 | `[32.2, 34.2]` | 3 runs |
| 3-prompt E2E decode median | 39.5 | `[33.8, 45.2]` | `40` rounded for `README.md` |
| `long` prefill (13,372p) | 1,027 | - | 13,372 prompt tokens |
| `long` decode (after 13,372p) | 31.4 | - | decode after 13.4K prompt |

### 3. Pre-v1.0.0 verification (`sm_89`) and Inkling 2 Mini spot-check

| Check | Result | Details |
|---|---|---|
| CUDA `sm_89` CTests | PASS | 21/21 passed |
| `TONA_DETERMINISTIC=1` repeatability | PASS | 2/2 byte-identical (`402a78e2...`) |
| 2-agent interleaved prefill | PASS | 33.5 + 40.3 tok/s decode, 0 OOM |
| 13.4K long-context (`long`, 13,372p) | PASS | prefill 1,027 tok/s, decode 31.4 tok/s |
| Clean VRAM unload | PASS | `9 MiB` residual after server exit |
| Inkling 2 Mini spot-check | PASS | 65.0 tok/s decode (+8.0%), 935 tok/s 4K prefill (+0.3%), zero regression |

## Reading against the plan

- E2E decode (39.5 tok/s median across `csv`/`rust`/`explain`, `40` rounded) and 4K warm prefill (1,244 tok/s `[1,243, 1,248]`) landed inside the plan expectations on 12 GB VRAM with 35/256 VRAM expert slots per layer, 11.25 GB peak VRAM, 25.5 GB pinned host RAM, and 0.0 GPU PCIe reads.
- All pre-v1.0.0 checks passed: 21/21 `sm_89` CTests, 2/2 deterministic match, 2-agent interleaved prefill with 0 OOM, 13.4K long context, clean unload to 9 MiB, and Inkling 2 Mini showed zero regression (+8.0% decode, +0.3% 4K prefill vs [2026-12-07-cuda-final-sweep-rtx4070ti.md](2026-12-07-cuda-final-sweep-rtx4070ti.md)).
