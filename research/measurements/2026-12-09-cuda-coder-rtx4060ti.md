# RTX 4060 Ti 8 GB CUDA: Qwen Coder (`IQ1_M`) benchmark and pre-v1.0.0 verification

Date: 2026-12-09
Commit: `7266c14` (`origin/main`)
Hardware: NVIDIA GeForce RTX 4060 Ti 8 GB (`sm_89`, 8.0 GiB / 8,188 MiB VRAM, PCIe 3.0 x8, 160 W cap), Intel Core i7-6700 (4 cores / 8 threads), 62.7 GiB RAM

## Plan (written before timed runs)

### Scope

Measure `Qwen Coder` (`IQ1_M`, 62.55 GB; external MTP auto-skipped by `q4_plan.h` on 8 GB VRAM) on RTX 4060 Ti 8 GB (`sm_89`) with 62.7 GiB RAM to fill the missing RTX 4060 Ti `Qwen Coder` cells in [README.md](../../README.md), and run pre-v1.0.0 CUDA `sm_89` verification plus an Inkling 2 Mini 8 GB regression spot-check against [2026-12-07-cuda-final-sweep-rtx4060ti.md](2026-12-07-cuda-final-sweep-rtx4060ti.md):

1. CUDA `sm_89` test suite: run all 21 CUDA `sm_89` CTests.
2. Raw `tona-cuda-bench` (`4096p`, 3 runs) for 4K cold and warm prefill plus raw `w=1` and `w=4` decode medians and `[min, max]` spreads.
3. End-to-end `tona-server --backend cuda --ctx 16384` + `scripts/bench-openai.py` (`csv`, `rust`, `explain`, `long` at 13,373p, 3 runs each) for E2E decode median, VRAM placement, pinned RAM, and load time.
4. Pre-v1.0.0 stability and correctness checks: `TONA_DETERMINISTIC=1` 2-run repeatability (including cross-GPU bit-identity check against RTX 5090 32 GB in [2026-12-08-cuda-coder-rtx5090.md](2026-12-08-cuda-coder-rtx5090.md)), 2-agent interleaved prefill, 13.4K long-context generation, clean VRAM unload, and an Inkling 2 Mini 8 GB spot-check.

### Decision served, size, and expectation

- Decision served: Publish measured RTX 4060 Ti 8 GB decode and 4K prefill rates for `Qwen Coder` (`IQ1_M`) in [README.md](../../README.md) and [BENCHMARKS.md](../../BENCHMARKS.md), confirm `q4_plan.h` external MTP auto-skip keeps 8 GB VRAM stable, and verify zero regression on 8 GB `sm_89` hardware before v1.0.0.
- Size arithmetic: Heavy PCIe 3.0 x8 and 4-core CPU offload runs show wider cold-to-warm variance across prompts. Three runs per prompt on `tona-server` and 3 runs on `tona-cuda-bench` establish medians and `[min, max]` ranges within ~20 minutes of GPU time.
- Expectation (with tolerance, source): With 8 GB VRAM (~20 to 25 expert slots/layer after auto-skipping the 4.14 GB external MTP head) and a 4-core/8-thread i7-6700 over PCIe 3.0 x8, expect 8 to 18 tok/s E2E decode and 300 to 600 tok/s 4K warm prefill, peak VRAM below 7.5 GiB, 21/21 `sm_89` CTests passing, 2/2 deterministic output match, 0 OOM on 2-agent interleaved prefill, clean unload below 16 MiB, and Inkling 2 Mini 8 GB matching or exceeding its 2026-12-07 baseline (13.6 tok/s decode, 93 tok/s 4K prefill).
- Active tooling: No profiler, no `TONA_DIAG`, and `TONA_DETERMINISTIC` unset during timed runs (`TONA_DETERMINISTIC=1` enabled only for the determinism check); `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after.

## Test conditions

Summary from `python3 tools/hw_report.py` and `python3 tools/quiet_check.py`:

```text
- CPU: Intel Core i7-6700, 4 cores / 8 threads
- GPU: NVIDIA GeForce RTX 4060 Ti, 8.0 GiB VRAM (8,188 MiB), PCIe 3.0 x8, 160 W power cap
- RAM: 62.7 GiB
- OS: Ubuntu 24.04.5 LTS (x86_64)
- Driver and toolkit: CUDA 13.2, NVIDIA driver 595.99.02
- Host compiler: GCC 13.3.0
- Commit: 7266c14 (origin/main)
- Model: Qwen Coder (coder-iq1_m, 62.55 GB; external MTP auto-skipped by q4_plan.h on 8 GB VRAM); Inkling 2 Mini 8 GB spot-check
- TONA_* variables: none during timed runs (TONA_DETERMINISTIC=1 for determinism check)
- Quiet check before: ok
- Quiet check after: ok
```

## Results

### 1. Raw `tona-cuda-bench` (`4096p`, 3 runs)

| Metric | Median | `[min, max]` | Notes |
|---|---:|---|---|
| 4K prefill warm | 441 tok/s | `[435, 441]` | 3 runs |
| 4K prefill cold | 423 tok/s | `[423, 430]` | first pass per run |
| Raw decode `w=1` (no drafter) | 13.98 tok/s | `[13.86, 14.08]` | 3 runs |
| Raw decode `w=4` (no drafter) | 18.88 tok/s | `[16.83, 19.13]` | 3 runs |

### 2. End-to-end `tona-server` + `scripts/bench-openai.py` (`--backend cuda --ctx 16384`, 3 runs)

Placement and footprint: external MTP auto-skipped by `q4_plan.h` on 8 GB VRAM; 22/256 expert slots per layer in VRAM, 7.11 GB VRAM reported (`7,076 MiB / 8,188 MiB` peak `nvidia-smi`), 25.5 GB pinned host RAM, 53.3 s load time.

| Prompt | Median (tok/s) | `[min, max]` | Notes |
|---|---:|---|---|
| `csv` decode | 13.0 | `[7.7, 13.5]` | 3 runs |
| `rust` decode | 10.1 | `[9.7, 13.4]` | 3 runs |
| `explain` decode | 12.5 | `[8.0, 12.6]` | 3 runs |
| 3-prompt E2E decode median | 12.5 | `[10.1, 13.0]` | `13` rounded for `README.md` |
| `long` prefill (13,373p) | 399 | - | 13,373 prompt tokens |
| `long` decode (after 13,373p) | 8.2 | - | decode after 13.4K prompt |

### 3. Pre-v1.0.0 verification (`sm_89`) and Inkling 2 Mini 8 GB spot-check

| Check | Result | Details |
|---|---|---|
| CUDA `sm_89` CTests | PASS | 21/21 passed |
| `TONA_DETERMINISTIC=1` repeatability | PASS | 2/2 byte-identical (`0121a224...`, bit-identical to RTX 5090 32 GB) |
| 2-agent interleaved prefill | PASS | 12.5 + 12.4 tok/s decode, `7,076 MiB` peak VRAM, 0 OOM |
| 13.4K long-context (`long`, 13,373p) | PASS | prefill 399 tok/s, decode 8.2 tok/s |
| Clean VRAM unload | PASS | `2 MiB` residual after server exit |
| Inkling 2 Mini 8 GB spot-check | PASS | 101 tok/s 4K prefill (+8.6%), 13.7 tok/s E2E decode (+0.7%), zero regression |

## Reading against the plan

- E2E decode (12.5 tok/s median across `csv`/`rust`/`explain`, `13` rounded) and 4K warm prefill (441 tok/s `[435, 441]`) landed inside the plan expectations on 8 GB VRAM. Auto-skipping external MTP in `q4_plan.h` kept 22/256 expert slots per layer in VRAM and held peak VRAM at 7,076 MiB / 8,188 MiB.
- Under `TONA_DETERMINISTIC=1`, RTX 4060 Ti 8 GB (22/256 VRAM slots, heavy CPU offload on `sm_89`) produced the same `0121a224...` SHA-256 hash as RTX 5090 32 GB (247/256 VRAM slots on `sm_120`, [2026-12-08-cuda-coder-rtx5090.md](2026-12-08-cuda-coder-rtx5090.md)). That matches bit-for-bit across architectures and VRAM residency splits.
- All pre-v1.0.0 checks passed: 21/21 `sm_89` CTests, 2-agent interleaved prefill at 7,076 MiB peak with 0 OOM, 13.4K long context, clean unload to 2 MiB, and Inkling 2 Mini 8 GB showed zero regression (+8.6% 4K prefill, +0.7% E2E decode vs [2026-12-07-cuda-final-sweep-rtx4060ti.md](2026-12-07-cuda-final-sweep-rtx4060ti.md)).
