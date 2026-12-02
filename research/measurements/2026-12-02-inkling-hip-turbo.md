# Inkling-2-Mini HIP decode and prefill turbo (2026-12-02)

Issue #49. Baseline `origin/main` (`13d1d7ec`, `work/base-main`) against `perf/inkling-hip-turbo` (`work/build/hip`).

## Plan

- Decision it serves: whether the fused decode kernels, grouped-head split-K decode attention, 512-token prefill chunk,
  2D parallel short-conv, WMMA BF16 controller/router GEMMs, and last-layer tail-only prefill FFN land as the Inkling
  HIP default (all changes are inside `engine/backends/hip/runtime/inkling/` and `engine/backends/hip/module.cmake`;
  other HIP backends are untouched).
- Scope: `scripts/ab.py`, A = `work/base-main` (`13d1d7ec`), B = `work/build/hip` (`perf/inkling-hip-turbo`), model
  `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, no drafter, no expert profile, server workload `--targets 512:200,4096:200` at
  `--ctx 8192`, 2 rounds fixed (AB, BA) plus one discarded warm-up start of A, queued as `exclusive` via
  `scripts/gpu_queue.py`. Duration: ~1.5 minutes.
- Size: 2 paired rounds (4 measured starts) at both 512 and 4096 prompt tokens with 200 decoded tokens each; prior
  runs on this workload (`2026-12-01-inkling-hip-decode-speed.md`) showed < 0.5 % spread, easily resolving +25 % to
  +70 % gains.
- Expectation (source: `TONA_INKLING_PROF=1` eager decode 27.1 -> 20.5 ms and prefill 660 -> 1,258 tok/s):
  - decode: +15 to +60 %
  - prefill: +50 to +150 %
- Active tooling: none (`ROCR_VISIBLE_DEVICES=0` only).

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.84 GiB held by others before the run, 10 % busy before the run
- RAM: 60.5 GiB, 45.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (queue lock held by `scripts/gpu_queue.py --kind exclusive`)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 9.45, 9.58, 8.84
- CPU use by other programs over 0.5 s: 33.4 % of all threads, swap in use 6.7 GiB
- sandbox: no
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB

Quiet check before (2026-12-02 19:32): do not measure (29.8 % CPU used by other programs, load average 9.45, 1.84 GiB
VRAM held by desktop). Quiet check after (2026-12-02 19:38): warning (12.8 % CPU, load average 18.26, 1.85 GiB VRAM
held, swap 1 page/s). The run ran under `scripts/gpu_queue.py --kind exclusive`, and both rounds agreed within 0.5 %.

## Result

A = `13d1d7ec` (`origin/main`), B = `perf/inkling-hip-turbo`; 2 rounds (AB, BA), 200 decoded tokens, `--ctx 8192`,
no drafter.

| Metric | A median (range), tok/s | B median (range), tok/s | B vs A, mean [95 % CI] | Plan |
|---|---:|---:|---:|---|
| Decode @ 512 | 48.0 (47.9–48.0) | 60.6 (60.5–60.7) | +26.33 % [+25.47, +27.18] | +15 to +60 %: inside |
| Decode @ 4096 | 40.0 (40.0–40.1) | 55.6 (55.4–55.7) | +38.74 % [+37.86, +39.62] | +15 to +60 %: inside |
| Prefill @ 512 | 621.7 (615.7–627.7) | 1,056.9 (1,055.0–1,058.8) | +70.02 % [+67.64, +72.39] | +50 to +150 %: inside |
| Prefill @ 4096 | 630.6 (630.3–630.9) | 1,081.5 (1,080.4–1,082.6) | +71.51 % [+70.69, +72.33] | +50 to +150 %: inside |

## Quality (rule 3)

Paired Delta(-log p) with 95 % block-bootstrap interval (`tona-logits-dump --nll-out`, `scripts/nll-pair.py`,
`scripts/nll-compare.py`) against `origin/main` (`13d1d7ec`):

| Path | Tokens | Delta(-log p) [95 % CI] | Logits check (`tools/logits_compare.py`) |
|---|---:|---|---|
| Prefill (1024 tokens, `--prefill --nll-out`) | 1023 | +0.0010 [-0.0011, +0.0032] | upper bound 0.0032 < 0.01 nat pass bound |
| Decode (256 tokens, `--last 256 --nll-out`) | 255 | +0.0020 [-0.0008, +0.0053] | mean KL 0.000994, 0 top-1 outside top-5 |
| Prefill 512 + Decode 32 (`--prefill --last 32`) | 32 | — | 100 % top-1 equal, mean KL 0.000336 |

## DSpark drafter feasibility assessment (Lever 3)

- Weights and licence are already verified in `research/77-inkling-speed.md` (section 5): official DSpark head
  (`dspark-Inkling-2-Mini-Q8_0.gguf`, 504 MB, Apache-2.0) and third-party DFlash2 head (`model.safetensors`, 990 MB).
- Expected gain on RX 9060 XT: +53 % to +58 % decode (taking 60.6 tok/s toward ~90–95 tok/s at w = 4, acceptance ~0.74).
- Implementation scope: requires (1) a DSpark/DFlash GGUF loader & 3-layer forward pass for Inkling's `target_visits`
  (visits 5, 23, 41, 48), (2) a fixed-width `verify(w=4)` HIP graph in `inkling::Forward` (with `save()`/`restore()`
  already implemented in `forward.hip:139-147` for conv states), and (3) wiring `Backend::draft()` into `inkling::Backend`.
  Estimated effort: ~1–2 days in a dedicated follow-up PR.
