# Mac: Ministral 3 runs its mat-vecs through the shared Metal kernels, 2026-12-23

Apple M1 Max, 32 GB, Ministral 3 14B Instruct Q4_K_M, Metal backend. Before: `e2b8f744`, where passes of 1 to 4 tokens
use the Ministral-specific decode kernels (`m3_mv_q4k`, `m3_mv_q6k`, the fused `m3_mv_qkv_q4k` and `m3_mv_swiglu_q4k`,
each for B = 1 to 4) and wider passes the shared path of `matmul.mm`. After: every width takes the shared path; the
Ministral kernels are removed. Measured on the M1 Max only.

## Pass time by width

`tona-bench MODEL --backend metal -p 2048 -d 64 -b N -r 3`, median of 3 rounds in ms per pass (spread at most 1%
unless given). "Generic" is the shared path at every width (a temporary switch on `cb1a8213`, the same kernels as the
branch). One warm-up per run; arms alternating per N.

| N | before, normal mode | generic, normal mode | before, `TONA_DETERMINISTIC=1` | generic, `TONA_DETERMINISTIC=1` |
|---|---:|---:|---:|---:|
| 1 | 38.44 | 36.60 | 38.29 | 36.60 |
| 2 | 86.46 | 70.62 | 86.41 | 70.68 |
| 3 | 321.39 | 98.52 | 321.10 | -: not measured |
| 4 | 427.69 | 116.58 | 427.84 | 499.54 |
| 5 | 135.67 | 135.65 | 740.76 (446 to 742) | -: not measured |
| 6 | 127.11 | 127.06 | 447.48 | -: not measured |
| 8 | 168.99 | 168.78 | 634.82 (563 to 644) | 783.49 (594 to 984) |

- Before, passes of 3 and 4 tokens cost 8 to 11 times a pass of 1 token. The Ministral kernels have no MMA branch; the
  shared path takes the half MMA kernel (`mvm_`) from 3 tokens on (`use_mma` in `matmul.mm`), from 5 tokens on it was
  already the path before.
- In deterministic mode MMA is off and the shared `mv_*_b3`/`b4` kernels are slow on these dense matrices as well
  (N=4 499.5 ms). Inkling and Ornith do not show it (N=1 to 4, normal and deterministic: linear growth, N=4 at most
  4.7 times N=1, Ornith deterministic, against 13.6 for Ministral on the shared path). Assumption, not checked: register pressure of B input vectors over the large K of
  the 5120-wide dense layers.
- Kernel limits (`maxTotalThreadsPerThreadgroup` of the removed kernels at 128 threads per dispatch): 384 to 768, SIMD
  width 32, no threadgroup memory; none fell under the dispatch size.

## Quality

`tona-width-nll MODEL --env TONA_NLL_NOOP=1 -w 4 -p 2048 -n 2048 --ctx 4608 --seq` on `work/quality/code.txt` and
`shell.txt`, normal mode, per binary; A runs width 1, B width 4. Across binaries the per-token -log p of the same arm
is paired (KL and top-1 need both logits and are not available across binaries). `scripts/nll-compare.py`, rule of
[docs/backends/README.md](../../docs/backends/README.md#checks): upper end of the 95% interval below 0.01 nats.

| Comparison | code: mean delta -log p [95%] | shell: mean delta -log p [95%] | Verdict |
|---|---:|---:|---|
| generic against before, width 1 | -0.0001 [-0.0005, +0.0002] | -0.0001 [-0.0004, +0.0001] | pass |
| generic against before, width 4 | +0.0001 [-0.0002, +0.0005] | -0.0001 [-0.0004, +0.0001] | pass |
| generic, width 4 against width 1 | +0.0002 [-0.0001, +0.0007], KL 0.00003, top-1 99.85% | +0.0000 [-0.0002, +0.0003], KL 0.00002, top-1 99.85% | pass |

`test_ministral3_metal` (q4k, q6k, default and f16): "widths+stash: 0 bit-diffs" and "multi-slot: 0 bit-diffs" for
all four; the deterministic answers of the server A/B below are identical in both arms.

## Drop record: the Ministral decode kernels

- Built: 2026-12-03 to 2026-12-05 with the Metal backend for Ministral 3
  ([2026-12-05-metal-ministral3-decode-m1max.md](2026-12-05-metal-ministral3-decode-m1max.md)). Measured gain then:
  decode at a 64-token prompt 15.63 to 28.32 tok/s (+81%), at 4K +63%, at 8K +58%, against the shared kernels of
  that day (`db701aac`), M1 Max.
- Gone now: one day later the shared path received the same technique, the 8-lane Q4_K/Q6_K mat-vec (`01ff4736`,
  2026-12-06), and the half MMA kernel for passes of 3 tokens and more. Today the shared path is 4.8% faster at width 1
  and 1.2 to 3.7 times faster at widths 2 to 4.
- Newer Apple chips: not measured. The shared kernels are the ones every other model uses, so a chip that favored the
  old Ministral kernels would favor the shared ones as well; a check on M3 or later belongs to whoever has one.

## Server: decode and prefill at 4K and 16K

### Plan (written before the run)

- Scope: workload server (4000:256 16000:256 at --ctx 32768); A `<repo>/work/build/engine at `e2b8f744`` against B `<repo>/work/build/engine` with the generic path; rounds 3 to 3, alternating AB/BA, stop when the primary metrics (all) are decided (alpha 0.05, margin 0.5 %); one discarded warm-up start of A first; a discarded start of each arm before its measured one, every round. One discarded request of about 2K tokens after every start.
- Why this size: 4K and 16K prefill as asked; 256 decode tokens at both depths; 3 rounds as asked (decode tokens per prompt as in the targets, default 200)
- Duration: 41-41 min (3-3 rounds of 13.8 min, from round 1)
- Known noise: none for this workload (bench/noise.toml); at least 2 rounds.
- Expectation (B against A, source: tona-bench width 1 generic 36.6 against 38.4 ms (-4.7%) and the server A/B of V1 (+4.37%), work/tmp/m3n-ab.log; prefill uses the GEMM path in both arms):
  - decode: +2 to +7 %
  - prefill: -1 to +1 %
- Active tooling (TONA_*, HSA_*, HIP_*, OMP_*, ROCR_* of each server):
  - A: build commit v1.0.0-rc.8-386-ge2b8f7446e; ROCR_VISIBLE_DEVICES=0
  - B: build commit v1.0.0-rc.8-386-ge2b8f7446e-dirty; ROCR_VISIBLE_DEVICES=0

### Result

Finding against the plan, prefill at 16K: the B arm shows 124.6 tok/s in two rounds. The request lines show the cause:
every sixth server start computes the 16K prompt in 126.5 s instead of 120.4 s, in both arms (starts 5 B, 11 A and
17 B); two of these fell on measured B starts. The prefill runs the same code in both arms (the removed kernels served
only passes outside the prefill GEMM), so this is a stall of the machine and not of the change. Decode at 16K gained
more than expected (+8.9% against +2 to +7%); cause not looked into.

A: `<repo>/work/build/engine at `e2b8f744`` env -; B: `<repo>/work/build/engine` with the generic path env -. Alpha 0.05, margin 0.5 %, rounds 3 of at most 3, stop: 3 rounds (undecided metrics stay open). All rounds are listed; 1 discarded, below.

Discarded (repeated) rounds:

| Round | Order | prefill@4000 B vs A | decode@4000 B vs A | prefill@16000 B vs A | decode@16000 B vs A | Seconds |
|---|---|---|---|---|---|---|
| 1 | AB | -0.05 % | +6.77 % | +4.90 % | +8.94 % | 1343 |

- AB: a system backup ran

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@4000: Prefill tok/s after 4000 tokens of prompt | 173.4 / 173.5 / 173.5 | 173.7 / 173.5 / 173.6 | 173.5 (173.4-173.5) | 173.6 (173.5-173.7) | +0.06 % [-0.51, +0.64] | open (undecided at the last round) |
| decode@4000: Decode tok/s after 4000 tokens of prompt | 24.7 / 25.0 / 25.0 | 26.2 / 25.9 / 26.0 | 25.0 (24.7-25.0) | 26.0 (25.9-26.2) | +4.74 % [+3.52, +5.96] | **B faster** after round 3 |
| prefill@16000: Prefill tok/s after 16000 tokens of prompt | 130.9 / 130.0 / 130.9 | 124.6 / 130.9 / 124.6 | 130.9 (130.0-130.9) | 124.6 (124.6-130.9) | -2.96 % [-5.62, -0.30] | **B slower** after round 3 |
| decode@16000: Decode tok/s after 16000 tokens of prompt | 17.2 / 17.3 / 17.3 | 18.8 / 18.8 / 18.8 | 17.3 (17.2-17.3) | 18.8 (18.8-18.8) | +8.89 % [+8.28, +9.51] | **B faster** after round 3 |

| Round | Order | prefill@4000 B vs A | decode@4000 B vs A | prefill@16000 B vs A | decode@16000 B vs A | Seconds |
|---|---|---|---|---|---|---|
| 1 | AB | +0.14 % | +6.25 % | -4.83 % | +8.90 % | 832 |
| 2 | BA | +0.01 % | +3.87 % | +0.72 % | +9.15 % | 827 |
| 3 | AB | +0.05 % | +4.10 % | -4.77 % | +8.64 % | 831 |

Result against the plan:

| Metric | Measured B vs A | Expected | Verdict |
|---|---|---|---|
| prefill@4000 | +0.06 % | -1 to +1 % | within the expectation |
| decode@4000 | +4.74 % | +2 to +7 % | within the expectation |
| prefill@16000 | -2.96 % | -1 to +1 % | **OUTSIDE the expectation: finding** |
| decode@16000 | +8.89 % | +2 to +7 % | **OUTSIDE the expectation: finding** |

Expert cache per request (counts from /status, no statistics):

| Request | A hits / misses per round | B hits / misses per round | identical |
|---|---|---|---|
| 4000 | 0, 0 / 0, 0 / 0, 0 | 0, 0 / 0, 0 / 0, 0 | yes |
| 16000 | 0, 0 / 0, 0 / 0, 0 | 0, 0 / 0, 0 / 0, 0 | yes |

| Request | A tokens per pass (draft steps per pass) | B tokens per pass (draft steps per pass) |
|---|---|---|
| 4000 | 1.00 (0.00) / 1.00 (0.00) / 1.00 (0.00) | 1.00 (0.00) / 1.00 (0.00) / 1.00 (0.00) |
| 16000 | 1.00 (0.00) / 1.00 (0.00) / 1.00 (0.00) | 1.00 (0.00) / 1.00 (0.00) / 1.00 (0.00) |

Load per server start (percent of one core or of the GPU's time; ours = server and client):

| Start | Arm | CPU ours | CPU system | CPU other | GPU ours | GPU system | GPU other | page-ins MiB | swap-ins MiB | compressed MiB | memory level min | backup | thermal warning | CPU limit min | on battery | power mode | idle before s | to ready s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | 2.7 | 32.9 | 7.5 | 89.7 | 3.4 | 5.0 | 643.0 | 0.8 | 391.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | - | 2.0 |
| 2 | A | 2.1 | 56.6 | 10.5 | 90.7 | 3.4 | 4.5 | 759.0 | 11.8 | 305.6 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 3 | A | 2.1 | 38.1 | 7.5 | 90.7 | 3.4 | 4.6 | 200.5 | 0.8 | 0.0 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 4 | B | 2.1 | 29.6 | 7.4 | 90.0 | 3.5 | 5.1 | 86.9 | 1.4 | 0.0 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 5 | B | 2.1 | 30.4 | 9.1 | 88.6 | 4.3 | 5.7 | 136.2 | 0.2 | 0.0 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 6 | B | 2.1 | 49.0 | 7.3 | 90.5 | 3.4 | 4.7 | 767.8 | 4.8 | 266.1 | 47 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 7 | B | 2.0 | 27.4 | 7.4 | 90.6 | 3.4 | 4.6 | 126.7 | 0.2 | 74.8 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 8 | A | 2.0 | 25.2 | 7.3 | 90.8 | 3.4 | 4.5 | 60.0 | 0.5 | 1.4 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 9 | A | 2.0 | 27.4 | 7.3 | 90.3 | 3.4 | 5.0 | 109.8 | 0.3 | 19.2 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 10 | A | 2.0 | 28.2 | 7.4 | 90.7 | 3.4 | 4.6 | 107.4 | 0.4 | 12.9 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 11 | A | 2.0 | 28.0 | 7.2 | 90.7 | 3.5 | 4.5 | 66.2 | 0.1 | 1.6 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 12 | B | 2.0 | 35.6 | 7.5 | 90.8 | 3.4 | 4.4 | 118.4 | 0.8 | 0.0 | 48 | 0.29 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 13 | B | 2.1 | 31.4 | 7.3 | 90.2 | 3.8 | 4.6 | 959.9 | 0.2 | 1077.3 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 510.7 | 2.0 |
| 14 | A | 2.0 | 28.6 | 7.3 | 90.1 | 3.5 | 5.0 | 213.7 | 0.8 | 0.0 | 45 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 15 | A | 2.0 | 29.6 | 7.9 | 90.0 | 3.4 | 5.2 | 511.5 | 0.4 | 0.0 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 16 | B | 2.0 | 31.8 | 7.4 | 90.7 | 3.4 | 4.5 | 480.5 | 2.2 | 0.0 | 44 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 17 | B | 2.0 | 27.0 | 7.2 | 90.7 | 3.4 | 4.6 | 56.9 | 2.5 | 0.0 | 48 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |

| Request | SHA A | SHA B | A stable | B stable | A = B | Reference of main |
|---|---|---|---|---|---|---|
| 4000 | 21daf7f09fb586ad | 21daf7f09fb586ad | yes | yes | yes | - |
| 16000 | 0fe8ac6654b88592 | 0fe8ac6654b88592 | yes | yes | yes | - |

Runtime: 67.4 min for 3 rounds (13.8 min per round); a fixed 3 rounds would take 41.5 min (+0.0 min saved).

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads; GPU: Apple M1 Max, 32.0 GiB unified memory; RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64); no toolkit; no `TONA_*` variables set in the shell
- Battery 100%, on power
- Quiet check before the pass-time runs: warning (load average 12.9 after two builds); after: ok. Before the normal
  mode runs: warning, 9.9% of all CPU threads; after: ok. Before the server A/B: warning, 8.3%; after: warning,
  9.5%. The load of every server start is in the table above.
