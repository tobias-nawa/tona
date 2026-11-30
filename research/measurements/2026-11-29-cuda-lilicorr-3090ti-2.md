# LiLiCorr DFlash on CUDA, second round: merged branch, where the cycle goes, cycle gate (RTX 3090 Ti, 2026-11-29)

The VM is a shared cloud host. Builds: `4a5ded15` (merged `feat/cuda`, step 1) and `d96a5bc3` (this branch, all speed
numbers; the VM tree was synced from the clean checkout of that commit).

## Plan

**Questions.** (1) Does the merge of W11's paired matvec and W12's drafter hold bit-identity? (2) Where do the ~30 ms of
a draft-and-verify cycle go at 2K and 16K, and which lever brings 2K code from +1 % to +15 %? (3) `TONA_CUDA_MOE_TC`
(default 1 on every architecture) on sm_86: quality and prefill speed.

**Decision per result.** Tokens differ from plain: fix before any number. A lever that leaves a cell below plain: not
shipped. Rule 3 bound of MoE-TC above 0.01 nats: default off on sm_86.

**Scope.** Bolt 74B-A9B, `tona-server`, `--ctx 20000`, `TONA_SEQS=1`, B=1, temperature 0, 256 decode tokens, W12's six
workloads, 3 requests per cell and server start, 2 starts per arm (opposite order): 6 runs per cell. Arms: plain
(`TONA_SPEC_OFF=1`), dflash without the gate (`TONA_DRAFT_GATE=0`), dflash with the gate. About 40 min. Correctness with
`TONA_DETERMINISTIC=1`. Width sweep: `TONA_DRAFT_WIDTH=k` (k = 1..7 drafts), 2 runs per cell on code 2K, prose 2K, code 16K.
Rule 3: Ornith Q4_K_M, 2048-token prompt of repository text, 6000 teacher-forced steps, `TONA_CUDA_MOE_TC=1` against `0`.

**Expectation.** Gain at 2K code +10 to +20 % if the width chooser uses the measured costs (source: 24 ms cycle at width 3
from the W12 file); gate: no loss at the cells where speculation is break-even. Tolerance +-5 points. MoE-TC: |delta| below
0.01 nats (4090 result), prefill faster.

**Active tooling.** `TONA_DRAFT_PROF=1` or `2` (drafter timing, only in the profiling runs), `TONA_DRAFT_LOG` (width sweep),
none in the speed runs. `hw_report` and `quiet_check` before and after (ok, ok).

## Test conditions

```text
- CPU: AMD Ryzen Threadripper 1920X, 12 cores / 24 threads; GPU: NVIDIA GeForce RTX 3090 Ti 24 GiB (sm_86)
- RAM: 125.7 GiB; Ubuntu 24.04.5, kernel 6.8.0-147; cuda 13.2, nvcc 13.2, driver 595.112.07; g++-14, -DTONA_PORTABLE_X86=ON
- TONA_* in the speed runs: TONA_BACKEND=cuda, TONA_SEQS=1; TONA_CUDA_PREFILL_MIN default (64)
- Quiet check before (13:50) and after (14:02) the speed matrix: ok
```

## 1. The merged branch (`4a5ded15`)

| Check | Result |
|---|---|
| `tona-check --widths 42 --ref 4`, `TONA_DETERMINISTIC=1`, Ornith | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| same, Bolt | top-1 equal 4 of 4, 105 rows, **0 not bit-identical** |
| Ornith plain vs MTP, SHA of 256 tokens (code, prose, 14.6K prompt) | equal (3 of 3) |
| Bolt plain vs dflash, SHA, 5 prompts (47 to 14,511 tokens) | equal (5 of 5) |

The merge broke nothing; no fix was needed. The same 5 SHAs hold on `d96a5bc3` for plain, dflash with the gate, and dflash
with `TONA_LILICORR_CHECK=1` (GPU scorer against the CPU scorer on every draft: 0 mismatch lines).

## 2. Where the cycle goes

Verify pass by width (server `TONA_DRAFT_LOG`, ms, mean of the passes of the 2K runs; plain 11.1): width 3: 16.0, 5: 20.0,
7: 25.4, 8: 29.0. The cost table for the width chooser used the 5060 Ti table scaled by bandwidth (10.9 / 15.7 / 19.4 / 21.8
ms): too low by 25 to 35 % at the wide end. Width 2 to 4 are interpolated (13.5, 18.5) in the new resident table.

Drafter, 8.3 ms per draft (wall, `TONA_DRAFT_PROF=1`), by stage (`TONA_DRAFT_PROF=2`, ungraphed, ms): 5 layers 4.35
(attention half 0.56 each, FFN half 0.31 each), head norm and LM head 0.85, anchor and candidate top-K 0.15, scorer feature
and combine 0.85, scorer 2 layers 0.83, scorer scores 0.42; the rest (injection, copies) about 0.9. The drafter weights are 1.1
GB (1.2 ms at 950 GB/s): the dense NVFP4 matvec at 8 rows (`k_matvec_q8<40,16,8>`, 70 to 85 us per call) is 3 to 4 times off the
bandwidth floor, as is the verify pass at width 8 (29 ms against 11 ms at width 1).

Fixed width k (drafts per cycle, no gate, calibration off, tok/s mean of 2 runs; plain 88.0 / 88.0 / 82.7):

| Workload | k=1 | 2 | 3 | 4 | 5 | 6 | 7 | adaptive |
|---|---|---|---|---|---|---|---|---|
| code 2K | 84.8 | 93.0 | 90.0 | 88.3 | 85.0 | 79.9 | 72.0 | 94.3 |
| prose 2K | 86.4 | 106.7 | 106.0 | 104.7 | 102.1 | 94.1 | 89.2 | 104.4 |
| code 16K | 78.5 | 85.1 | 86.5 | 83.0 | 78.5 | 72.3 | 66.0 | 83.4 |

Finding: at 2K the best fixed width gives +6 % (code) and +21 % (prose); the cycle at 2.2 to 2.5 tokens is 24 ms (8.3 drafter,
13.5 verify, ~2 other), where 11.1 ms per plain token needs 2.2 tokens just to break even. Acceptance does not carry the
drafter cost at low acceptance. With a drafter of 4 ms the same cycle would be +40 %: the lever for code 2K is the
drafter and wide-verify kernel speed, not the policy.

## 3. Cycle gate (`TONA_DRAFT_GATE`, default on) and measured cost table

`spec::CycleGate` measures the token rate of speculative and plain cycles (moving averages), drafts only while speculation
is faster (hysteresis 0.98 / 1.05), probes the other mode (one plain cycle every 48, a burst of 4 speculative cycles every
16). One conversation only. Output is unchanged (the verify pass decides every token). Unit test `test_cycle_gate`.

Decode tok/s, B=1, 6 runs per cell, mean (min-max):

| Workload (prompt tokens) | plain | dflash, no gate | dflash, gate | gain, gate | tokens per pass (no gate / gate) |
|---|---|---|---|---|---|
| code (47) | 90.5 (90.0-91.2) | 174.4 (166.2-179.2) | 174.1 (165.0-178.7) | +92 % | 5.53 / 5.27 |
| prose (48) | 89.7 (89.3-90.2) | 123.8 (117.0-129.6) | 121.4 (117.6-127.4) | +35 % | 3.51 / 3.33 |
| code 2K (1,948) | 88.0 (87.8-88.2) | 90.2 (83.7-99.3) | 90.4 (85.9-96.2) | +2.7 % | 2.64 / 1.64 |
| prose 2K (2,140) | 88.0 (87.7-88.2) | 105.3 (101.5-108.1) | 105.9 (102.1-108.2) | +20 % | 3.21 / 3.08 |
| code 16K (14,511) | 82.7 (82.2-83.3) | 93.3 (91.8-96.2) | 93.5 (86.7-98.9) | +13 % | 3.08 / 2.53 |
| prose 16K (15,190) | 82.5 (81.8-83.0) | 95.6 (88.2-104.6) | 92.4 (84.8-101.6) | +12 % | 3.18 / 2.79 |

"No gate" already has the measured cost table (it picks narrower blocks than before: W12 had 88.2 / 95.5 / 96.4 for code
2K, code 16K, prose 16K). Differences between the two dflash arms are within the spread of the cells. The gate makes the
low-acceptance cells fall back to plain cycles (tokens per pass 1.64 at code 2K) at the same speed, so it is a floor
and not a gain; no cell is below plain, in either arm.

**Target not met:** code 2K +2.7 % (target +15 %). Prose 2K +20 % meets it. Cause and lever: section 2.

## 4. Rule 3 on sm_86: `TONA_CUDA_MOE_TC` 1 against 0 (Ornith Q4_K_M, `4a5ded15`-based build)

`tona-bolt-bench --prompt 2048 --gen 6000 --nll-out`, prompt of repository text, prefill then 6000 teacher-forced single-token
steps: mean NLL 2.38943 (TC=1) and 2.39035 (TC=0); paired difference per step **-0.00092 nats** (standard error 0.00283, one-sided
95 % upper bound **+0.0037 nats**, mean |difference| 0.118), below 0.01. Prefill (2047 tokens, rounds 1 to 3): **TC=1 4,720 to
5,241 tok/s, TC=0 3,403 to 3,437 tok/s** (+50 %). Single run per setting (the 6000 steps are the sample).

## Open

- Backbone against `ref::DFlash::draft` op by op: not done. It needs the target's per-position feature taps on the host
  (no interface for it); proposal: a `Backend` accessor of the tap rows in host mode, injected into `ref::DFlash`, and the
  hidden rows of both compared. W12's indirect coverage stands (equal SHAs, equal acceptance under the CPU scorer).
- Drafter and wide-verify kernel speed (section 2) is the lever for code 2K; the nb = 8 NVFP4 matvec is bit-identity bound
  (one reduction order for all widths), so a faster kernel has to keep it.
- The resident cost table is measured on this card only; the 4090 and 5090 use it scaled by bandwidth, unchecked.
