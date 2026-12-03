# Inkling-2-Mini HIP decode and prefill turbo (2026-12-02)

Issue #49. Baseline `origin/main` (`13d1d7ec`, `work/base-main`) against `perf/inkling-hip-turbo` (`work/build/hip`).

## Plan

- Decision it serves: whether the fused decode kernels, grouped-head split-K decode attention, FP16 KV cache,
  1024-token prefill chunk, 2D parallel short-conv, WMMA BF16 controller/router GEMMs, `situ_f16`, and last-layer
  tail-only prefill FFN land as the Inkling HIP default (all changes are inside `engine/backends/hip/runtime/inkling/`
  and `engine/backends/hip/module.cmake`; other HIP backends are untouched).
- Scope: `scripts/ab.py`, A = `work/base-main` (`13d1d7ec`), B = `work/build/hip` (`perf/inkling-hip-turbo`), model
  `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, no drafter, no expert profile, server workload `--targets 512:200,4096:200` at
  `--ctx 8192`, 2 rounds fixed (AB, BA) plus one discarded warm-up start of A, queued as `exclusive` via
  `scripts/gpu_queue.py`. Duration: ~1.5 minutes.
- Size: 2 paired rounds (4 measured starts) at both 512 and 4096 prompt tokens with 200 decoded tokens each; prior
  runs on this workload (`2026-12-01-inkling-hip-decode-speed.md`) showed < 0.5 % spread, easily resolving +25 % to
  +97 % gains.
- Expectation (source: Round 2 `ab.py` +26 %/+39 % decode and +70 %/+72 % prefill plus `kChunk = 1024`, FP16 KV, and
  `situ_f16`):
  - decode: +20 to +60 %
  - prefill: +60 to +180 %
- Active tooling: none (`ROCR_VISIBLE_DEVICES=0` only).

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.28 GiB held by others before the run, 9 % busy before the run
- RAM: 60.5 GiB, 49.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set (queue lock held by `scripts/gpu_queue.py --kind exclusive`)
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 7.01, 7.7, 8.81
- CPU use by other programs over 0.5 s: 10.2 % of all threads, swap in use 5.39 GiB
- sandbox: no
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB

Quiet check before (2026-12-02 19:46): warning (1.28 GiB VRAM held by desktop; 0 % CPU warning). Quiet check after
(2026-12-02 19:53): warning (1.28 GiB VRAM held by desktop, swap 4 pages/s). The run ran under
`scripts/gpu_queue.py --kind exclusive`; decode spread was 0.0 tok/s across both rounds.

## Result

A = `13d1d7ec` (`origin/main`), B = `perf/inkling-hip-turbo`; 2 rounds (AB, BA), 200 decoded tokens, `--ctx 8192`,
no drafter.

| Metric | A median (range), tok/s | B median (range), tok/s | B vs A, mean [95 % CI] | Plan |
|---|---:|---:|---:|---|
| Decode @ 512 | 47.9 (47.9–48.0) | 61.1 (61.1–61.1) | +27.43 % [+26.61, +28.25] | +20 to +60 %: inside |
| Decode @ 4096 | 40.0 (40.0–40.0) | 56.4 (56.4–56.4) | +40.83 % [+40.02, +41.65] | +20 to +60 %: inside |
| Prefill @ 512 | 616.1 (615.8–616.4) | 1,066.3 (1,064.8–1,067.7) | +73.08 % [+72.19, +73.97] | +60 to +180 %: inside |
| Prefill @ 4096 | 630.7 (630.5–630.9) | 1,245.5 (1,245.0–1,245.9) | +97.46 % [+96.65, +98.28] | +60 to +180 %: inside |

## Quality (rule 3)

Paired Delta(-log p) with 95 % block-bootstrap interval (`tona-logits-dump --nll-out`, `scripts/nll-pair.py`,
`scripts/nll-compare.py`) against `origin/main` (`13d1d7ec`):

| Path | Tokens | Delta(-log p) [95 % CI] | Verdict |
|---|---:|---|---|
| Prefill (1024 tokens, `--prefill --nll-out`) | 1023 | +0.0024 [-0.0001, +0.0058] | pass (upper bound 0.0058 < 0.01 nat) |
| Decode (256 tokens, `--last 256 --nll-out`) | 255 | +0.0037 [-0.0023, +0.0097] | pass (upper bound 0.0097 < 0.01 nat) |

## DSpark drafter feasibility assessment (Lever 3)

- Weights and licence are already verified in `research/77-inkling-speed.md` (section 5): official DSpark head
  (`dspark-Inkling-2-Mini-Q8_0.gguf`, 504 MB, Apache-2.0) and third-party DFlash2 head (`model.safetensors`, 990 MB).
- Expected gain on RX 9060 XT: +53 % to +58 % decode (taking 61.1 tok/s toward ~93–97 tok/s at w = 4, acceptance ~0.74).
- FP16 KV cache in this PR halves KV VRAM per position (64 KB -> 32 KB), leaving ample 16 GB VRAM headroom for the
  504 MB DSpark drafter and its compact draft KV cache in the follow-up PR (`feat/inkling-dspark-hip`).
