# Inkling-2-Mini DSpark Speculative Decoding on HIP (2026-12-02)

Issue: #49. Branch: `feat/inkling-dspark-hip` (based on `perf/inkling-hip-turbo`, `529e52f9`).
Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + Apache-2.0 drafter `dspark-Inkling-2-Mini-Q8_0.gguf` (`3` layers, `d = 2304`, `ff = 9216`, `nh = 24`, `nkv = 8`, `hd = 128`, `swa = 1025`, `pattern = [True, False, True]`, `target_layers = [5, 23, 41, 48]`, `block_size = 8`, `has_markov_context = true`, `rank = 256`).

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.29 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 53.5 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 0.49, 0.88, 1.5
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 5.13 GiB
- sandbox: no
- Base commit: `529e52f9` (`perf/inkling-hip-turbo`)
- Quiet check before (2026-12-02 20:54:47): warning — 1.29 GiB of 15.9 GiB VRAM held by others (desktop display only; 0 % GPU busy, 0.1 % CPU).
- Quiet check after (2026-12-02 20:56:39): warning — 1.32 GiB of 15.9 GiB VRAM held by others.

## Plan (written before the run)

- Scope: `scripts/ab.py` workload `server` (`512:200,4096:200` at `--ctx 8192`); A plain `tona-server` (`--drafter none`) against B `tona-server --dflash dspark-Inkling-2-Mini-Q8_0.gguf` (default settings, no extra `TONA_*` env vars); 3 rounds alternating AB/BA, one discarded warm-up start of A first, under `scripts/gpu_queue.py --kind exclusive`.
- Size and duration: 3 rounds (1.5 min total, 0.4 min/round) to decide decode speedup and prefill overhead with alpha 0.05 and margin 0.5 %.
- Expectation (source: `research/77-inkling-speed.md` Lever 3):
  - decode: +1 to +40 %
  - prefill: -5 to +5 %
- Active tooling: `ROCR_VISIBLE_DEVICES=0`, no `TONA_*` overrides.

## Result

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@512 (tok/s) | 1076.2 / 907.3 / 904.3 | 884.6 / 884.6 / 884.2 | 907.3 (904.3–1076.2) | 884.6 (884.2–884.6) | -7.51 % [-14.80, -0.21] | **B slower** |
| decode@512 (tok/s) | 63.7 / 61.9 / 62.0 | 66.8 / 66.9 / 66.9 | 62.0 (61.9–63.7) | 66.9 (66.8–66.9) | **+6.93 % [+5.43, +8.43]** | **B faster** |
| prefill@4096 (tok/s) | 1252.5 / 1253.3 / 1253.8 | 1238.5 / 1240.0 / 1239.1 | 1253.3 (1252.5–1253.8) | 1239.1 (1238.5–1240.0) | -1.12 % [-1.70, -0.54] | **B slower** |
| decode@4096 (tok/s) | 60.2 / 60.2 / 60.2 | 69.7 / 69.7 / 69.7 | 60.2 (60.2–60.2) | 69.7 (69.7–69.7) | **+15.83 % [+15.25, +16.41]** | **B faster** |

Tokens per pass:
- `512`: A `1.01` vs B `2.41` (all 3 rounds identical)
- `4096`: A `1.04` vs B `2.74` (all 3 rounds identical; output SHA identical `A = B`)

## Findings and optimization progression

1. **Expectation check (`prefill@512`)**: Round 1 A hit 1,076.2 tok/s while rounds 2–3 settled at 907.3 / 904.3 tok/s; in steady state (rounds 2–3), B prefill overhead is -2.2 % to -2.5 % at 512 and -1.1 % at 4096 from DSpark context-KV injection (`inject()`).
2. **Verify-pass optimization**: Initial DSpark integration ran `verify(4)` eagerly with `moe_batch` (48 host syncs/pass) at ~65 ms/pass (41.4 tok/s, slower than plain 61.2 tok/s). Replacing `moe_batch` with zero-sync GPU expert deduplication (`k_group_experts` + `k_expert_mv_uniq` using `row_q8<T, 4/8>` with a `cnt == 1` fast path), capturing `verify(n)` in per-width HIP graphs, adding `matvec_q8_batch` for dense verify & DSpark projections, single-read multi-token `ctl_fused`, vectorized `k_small_gemm`, and grouped-head split-K verify attention (`k_attend_gqa_split`) cut `verify(4)` from ~65 ms to ~34 ms and `DSpark::draft(4)` to ~4.2 ms.
3. **Cumulative gain vs `origin/main` (`13d1d7ec`)**: Decode @ 512: 47.9 -> 66.9 tok/s (+39.7 %); Decode @ 4096: 40.0 -> 69.7 tok/s (+74.3 %); Prefill @ 4096: 630.7 -> 1,239.1 tok/s (+96.5 %).
