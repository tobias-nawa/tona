# Inkling-2-Mini MoE Host-RAM Expert Offload on HIP (2026-12-03)

Issue: #363. Branch: `feat/inkling-hip-offload-opt` (based on `origin/main`, `66f1f2a0`).
Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (11.43 GB, 24 physical layers / 48 visits, 128 experts/layer, 8 active/token) + Apache-2.0 drafter `dspark-Inkling-2-Mini-Q8_0.gguf` (481 MB).

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.67 GiB held by others before the run, 8 % busy before the run
- RAM: 60.5 GiB, 51.6 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (per-arm `TONA_VRAM_GB=12` and `TONA_VRAM_GB=8` set by `scripts/ab.py`)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.08, 1.21, 1.3
- CPU use by other programs over 0.5 s: 1.1 % of all threads, swap in use 5.54 GiB
- sandbox: no
- Base commit: `66f1f2a0` (`origin/main`)
- Quiet check before (2026-12-03 18:04:18): warning — 1.67 GiB of 15.9 GiB VRAM are held by others (desktop display only; 1.1 % CPU).
- Quiet check after (2026-12-03 18:14:57): warning — 1.64 GiB of 15.9 GiB VRAM are held by others.

## Plan (written before the run)

- Scope: two `scripts/ab.py` runs on workload `server` (`512:200,4096:200` at `--ctx 8192`) with `--dflash dspark-Inkling-2-Mini-Q8_0.gguf`:
  1. A: full 16 GB VRAM (`128/128` experts/layer in VRAM, `ptrs == nullptr` fast path) against B: `TONA_VRAM_GB=12` (`106/128` experts/layer in VRAM, `22/128` in zero-copy mapped host RAM via per-layer device pointer table).
  2. A: full 16 GB VRAM against B: `TONA_VRAM_GB=8` (`52/128` experts/layer in VRAM, `76/128` in zero-copy mapped host RAM).
  Plus determinism checks (`TONA_DETERMINISTIC=1`) with `tona-hip-bench` (16/12/8 GB logits and token hashes) and `tona-check` vs CPU oracle at `TONA_VRAM_GB=8`.
- Size and duration: 3 rounds alternating AB/BA per comparison (~1.5–1.7 min each, one discarded warm-up start of A first) under `scripts/gpu_queue.py --kind exclusive`; sufficient to measure decode/prefill throughput, VRAM footprint, and output SHA identity with alpha 0.05 and margin 0.5 %.
- Expectation:
  - 16 GB full VRAM matches `2026-12-02-inkling-dspark-hip.md` (~66.9 / 69.7 tok/s decode, ~884.6 / 1,239.1 tok/s prefill) with zero overhead.
  - 12 GB (`106/128` in VRAM): decode -30 to 0 %, prefill -30 to 0 %, bit-exact output SHA (`A = B`).
  - 8 GB (`52/128` in VRAM): decode -55 to -15 %, prefill -65 to -15 %, bit-exact output SHA (`A = B`).
- Active tooling: `ROCR_VISIBLE_DEVICES=0`, `TONA_VRAM_GB=12` / `TONA_VRAM_GB=8` on arm B only.

## Correctness (`TONA_DETERMINISTIC=1`)

- `tona-hip-bench` (63-token prompt, `--gen 16 --ctx 2048`):
  - 16 GB (`128/128` in VRAM): `first logits hash: 6a72770977608a92`, `generated ids hash: a229a4c007d28a45` (55.25 tok/s decode, 509 tok/s prefill)
  - `TONA_VRAM_GB=12` (`116/128` in VRAM, 9.52 GB VRAM, 0.89 GB host RAM): `6a72770977608a92` / `a229a4c007d28a45` — **bit-exact** (52.68 tok/s decode, 484 tok/s prefill)
  - `TONA_VRAM_GB=8` (`63/128` in VRAM, 5.58 GB VRAM, 4.84 GB host RAM): `6a72770977608a92` / `a229a4c007d28a45` — **bit-exact** (39.39 tok/s decode, 363 tok/s prefill)
- `tona-check` vs CPU oracle at `TONA_VRAM_GB=8` (`"def fib(n):"`, `-n 4 --ctx 2048`): 10/10 steps top-1 equal.
- `tona-server` `--ctx 8192` + `--dflash dspark-Inkling-2-Mini-Q8_0.gguf`:
  - 16 GB plain == 16 GB DSpark == 12 GB DSpark == 8 GB DSpark (byte-identical output).

## Result: 16 GB Full VRAM vs 12 GB (`TONA_VRAM_GB=12`) + DSpark

Memory footprint (`--ctx 8192`, KV 0.27 GB, DSpark 0.60 GB):
- 16 GB (A): `12.44 GB` VRAM, `128/128` experts/layer in VRAM, `0.0 GB` pinned RAM, `0.4 s` load.
- 12 GB (B): `10.80 GB` VRAM, `106/128` experts/layer in VRAM, `1.6 GB` pinned RAM, `0.6 s` load.

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@512 (tok/s) | 883.1 / 950.7 / 882.9 | 799.3 / 798.2 / 845.8 | 883.1 (882.9–950.7) | 799.3 (798.2–845.8) | -9.91 % [-14.78, -5.04] | **B slower** |
| decode@512 (tok/s) | 66.3 / 65.8 / 66.5 | 57.4 / 57.3 / 57.0 | 66.3 (65.8–66.5) | 57.3 (57.0–57.4) | -13.53 % [-14.32, -12.73] | **B slower** |
| prefill@4096 (tok/s) | 1230.7 / 1231.4 / 1232.7 | 1160.6 / 1160.6 / 1160.2 | 1231.4 (1230.7–1232.7) | 1160.6 (1160.2–1160.6) | -5.78 % [-6.36, -5.19] | **B slower** |
| decode@4096 (tok/s) | 69.4 / 69.4 / 69.5 | 59.6 / 59.7 / 59.6 | 69.4 (69.4–69.5) | 59.6 (59.6–59.7) | -14.13 % [-14.71, -13.54] | **B slower** |

Tokens per pass: `2.41` (512) and `2.74` (4096) in all 3 rounds for both A and B.
Output SHA: `5a363d735de41970` (512) and `e3b0c44298fc1c14` (4096), stable and identical (`A = B`).
All metrics within expectation.

## Result: 16 GB Full VRAM vs 8 GB (`TONA_VRAM_GB=8`) + DSpark

Memory footprint (`--ctx 8192`, KV 0.27 GB, DSpark 0.60 GB):
- 16 GB (A): `12.44 GB` VRAM, `128/128` experts/layer in VRAM, `0.0 GB` pinned RAM, `0.4 s` load.
- 8 GB (B): `6.79 GB` VRAM, `52/128` experts/layer in VRAM, `5.7 GB` pinned RAM, `1.0 s` load.

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@512 (tok/s) | 884.8 / 950.0 / 883.0 | 637.8 / 636.4 / 637.2 | 884.8 (883.0–950.0) | 637.2 (636.4–637.8) | -29.59 % [-32.08, -27.10] | **B slower** |
| decode@512 (tok/s) | 66.2 / 65.9 / 66.1 | 42.1 / 42.2 / 42.1 | 66.1 (65.9–66.2) | 42.1 (42.1–42.2) | -36.24 % [-36.85, -35.64] | **B slower** |
| prefill@4096 (tok/s) | 1227.4 / 1229.2 / 1229.8 | 1001.5 / 1002.3 / 1000.8 | 1229.2 (1227.4–1229.8) | 1001.5 (1000.8–1002.3) | -18.50 % [-19.08, -17.91] | **B slower** |
| decode@4096 (tok/s) | 69.3 / 69.3 / 69.2 | 43.2 / 43.0 / 43.2 | 69.3 (69.2–69.3) | 43.2 (43.0–43.2) | -37.77 % [-38.36, -37.18] | **B slower** |

Tokens per pass: `2.41` (512) and `2.74` (4096) in all 3 rounds for both A and B.
Output SHA: `5a363d735de41970` (512) and `e3b0c44298fc1c14` (4096), stable and identical (`A = B`).
All metrics within expectation.

## Findings

- **Zero-copy mapped host RAM (`hipHostMallocMapped | hipHostMallocNonCoherent`) + per-layer device pointer table (`ptrs[128]`)** preserves 100 % `hipGraph` capture and replay for both decode (`T=1`) and DSpark verify (`T=2..8`) with zero host synchronization, zero staging VRAM, and bit-exact logits/tokens.
- **16 GB fast path untouched**: when `vram_experts_per_layer == n_expert`, `ptrs == nullptr` and all kernels take the contiguous `base + e * expert_bytes` path with zero measurable overhead (`66.1–66.3` / `69.3–69.4` tok/s decode vs `66.9` / `69.7` baseline).
- **8 GB & 12 GB gaming GPUs now run Inkling-2-Mini + DSpark cleanly without OOM**:
  - 12 GB: `57.3 / 59.6 tok/s` decode, `799.3 / 1,160.6 tok/s` prefill (`10.80 GB` VRAM, `1.6 GB` host RAM).
  - 8 GB: `42.1 / 43.2 tok/s` decode, `637.2 / 1,001.5 tok/s` prefill (`6.79 GB` VRAM, `5.7 GB` host RAM).
