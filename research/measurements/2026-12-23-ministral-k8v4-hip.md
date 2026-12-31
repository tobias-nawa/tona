# Ministral 3 on HIP: packed K8V4 rows against int8, needles and speed, 2026-12-23

Question: K8V4 (K 8 bit, V 4 bit) passed the quality gate on HIP this morning (NLL +0.0004 on code, +0.0018 on prose, both
intervals inside 0.01) and plans 71,680 against 92,160 bytes per position. Does it keep needles and decode speed, so that
it can be the default on HIP (#1636)?

## Plan

- Scope: Ministral 3 14B Instruct, HIP, RX 9060 XT (`gfx1200`, 15.9 GiB), one sequence, `TONA_LOOKBACK=off`. Needles:
  `bench/needle/run.py`, greedy, thinking off, 3 texts, 20 single and 20 block needles per text and arm, length 60,000
  tokens (int8 holds 65K positions while other programs hold 1.66 GiB), arms int8 (`k8v8`) and `k8v4`. Speed: `scripts/ab.py`,
  workload server, targets 2,000 / 16,000 / 32,000 prompt tokens with 300 decoded, context 36,000, 3 rounds alternating
  AB / BA, same binary, A int8, B `TONA_MINISTRAL_KV=k8v4`, no drafter.
- Expectation: needles within 2 points of int8; decode within -3% to +3%; prefill within -2% to +2%; context +28.6%
  (71,680 against 92,160 bytes per position).
- Tooling: `tools/hw_report.py` and `tools/quiet_check.py` before and after each stage; the quiet check warned (1.66 GiB of
  VRAM held by other programs), which limits the planned context of both arms equally.

## Needles (p5m)

| Arm | All | Single | Block | Texts |
|---|---|---|---|---|
| int8 (`k8v8`) | 120 of 120 [96.9, 100.0] | 60 of 60 | 60 of 60 | 3 |
| `k8v4` | 120 of 120 [96.9, 100.0] | 60 of 60 | 60 of 60 | 3 |

Paired over the same questions: 120 right in both, no difference (the interval is the Wilson 95% interval of 120 of 120; with
no error seen the loss of K8V4 is below 2.5 points at 95% confidence). By depth (0 to 10%, 25%, 50%, 75%, 90 to 100% of the
text) every cell is 24 of 24 in both arms. The origin arm (alternating 4-bit blocks) did not run: its script step failed on a
missing file, so K4V4 is -: not measured here.

## Speed (m3k, 3 rounds)

| Metric | int8 median | K8V4 median | K8V4 against int8 [95% interval] |
|---|---|---|---|
| prefill at 2,000 tokens (tok/s) | 2,011.9 | 2,126.9 | +5.11% [+2.74, +7.48] |
| decode at 2,000 tokens (tok/s) | 31.3 | 33.1 | +5.74% [+4.90, +6.59] |
| prefill at 16,000 tokens (tok/s) | 1,909.6 | 1,876.5 | -0.81% [-2.43, +0.82] |
| decode at 16,000 tokens (tok/s) | 26.5 | 26.7 | +0.46% [-0.54, +1.46] |
| prefill at 32,000 tokens (tok/s) | 1,314.5 | 1,339.3 | +1.18% [-0.67, +3.03] |
| decode at 32,000 tokens (tok/s) | 22.0 | 22.0 | -0.07% [-0.95, +0.81] |

Per round the decode change at 2,000 tokens was +5.65%, +5.76%, +5.81%; the faster short decode is outside the expected
-3% to +3% (a finding: half the bytes per position at the same dequantization work). No metric is slower than int8 beyond
its interval.

## Context

Planner at request 262,144, one start each: int8 65,081 positions, K8V4 83,676 positions (+28.6%), 14.00 GB of VRAM in both.
Rows: 92,160 and 71,680 bytes per position.

## Default start and mini check (merged tree of `cand/rc9-final` with this change)

- Server start with no variable set, request 262,144, nothing else on the card: `KV k8v4`, context 92,892 positions, VRAM
  14.66 GB. With `TONA_MINISTRAL_KV=int8`: `KV int8`, context 72,250 (+28.6%). Both loaded in 1.4 s.
- `tools/backend_mini_check.py --backend hip --only ministral` on the mini model, deterministic, default (k8v4) and int8:

| Format | Rows of the widths | Prefill minus decode nll, mean [95% interval] | Layer check | Top-1 equal with the CPU oracle (no verdict) |
|---|---|---|---|---|
| k8v4 (default) | bit-identical | -0.049 [-0.196, +0.117] | ok, 6 layers | 217 of 297 |
| int8 | bit-identical | +0.032 [-0.007, +0.086] | ok, 6 layers | 270 of 297 |

  The mini model has random weights and amplifies rounding (`2026-12-23-mini-check-bounds.md`); the oracle comparison has
  no verdict, and K8V4 rounds the values more coarsely than int8 as expected. The old gate of the branch before the
  interval rule (max nll difference 0.01) failed on both formats (13.4 and 6.9 nat), so only the merged tree's rule counts.
- A mini check of Inkling in the same runs fails its prefill-against-decode rule (limit 5.78 above 0.21 nat) with either
  Ministral format, so it does not depend on this change; it was not run on `cand/rc9-final` without this change.
- Why decode is faster at 2,000 tokens: finding, cause not tested (the bytes per position read at 2,000 positions are about
  2% of the bytes of the weights per token).

## Decision

K8V4 becomes the default of Ministral 3 on HIP (`kv_platform_default` in `engine/models/ministral3/kv_format.h`); `TONA_MINISTRAL_KV=int8`
keeps the old format. CUDA and Metal keep int8 until they have the same needle and speed proof.
