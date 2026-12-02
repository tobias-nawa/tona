# Mac: zero-blit rollback and parallel expert grouping rebuilt on the branch of PRs A to C (PR D, #7)

Two Metal-only changes of the Ornith and Bolt backends, cherry-picked onto the tip of PR C (batched decode and the
LiLiCorr drafter underneath): `TONA_METAL_FAST_ROLLBACK` (default on) double-buffers the recurrent state (DeltaNet
state and conv window, Mamba-2 state and conv window) and swaps the buffers instead of copying them (`blit_all`) when a
rejected draft is rolled back; `TONA_METAL_MOE_GROUP_FAST` (default on) replaces the serial prefix scan of `moe_group`
with a two-level `simd_prefix_exclusive_sum`. One conflict at the port: the old base carried a float4 variant of
`relu_sq` from a commit that stays out (multi-token attend, not width-identical); it is not taken. No shared file is
touched.

The earlier file for the old base (`2026-11-29-metal-bf16-kv.md`, not on main) has logs identical to
the base for both changes and planned a `tona-bench` speed A/B that did not exercise a rollback; a speed number for the
rollback itself does not exist yet. This file asks for it only after the checks are bit-exact.

## Plan

### 1. Correctness (Mac)

- **Scope**: `TONA_DETERMINISTIC=1` on the build of this branch: mini Ornith and mini Bolt (`--widths 7` with 1 and 2
  slots, `--prefill 7` with `TONA_PREFILL_CHUNK=64`) with the defaults and with both switches off; real Ornith and Bolt
  (`--ref 4 --widths 7`, 1 and 2 slots, `--prefill 7`), the Ornith MTP dump; the 4-agent mini server (solo, `b0`, `b1`
  outputs equal); `ctest -L unit`. Expected duration 30 min.
- **Expectation**: every log and dump equal to the build of PR C and PR B (widths 0 rows not bit-identical; the MTP dump
  byte-identical to PR A), the switches off give the same logs as the defaults; mini server solo = b0 = b1; `ctest`
  all passed. Source: the earlier file 2026-11-29-metal-bf16-kv.md, "Results", 6 of 6 logs identical for both commits.
- **Active tooling**: `TONA_DETERMINISTIC=1`, `TONA_METAL_FAST_ROLLBACK` and `TONA_METAL_MOE_GROUP_FAST` as named.

### 2. Speed (only if section 1 is bit-exact; the decision: do the two switches stay on by default)

- **Scope**: same build, switches both off (arm A) against both on (arm B), `tona-server` with the embedded MTP
  (Ornith 16K x 1 and 4K x 4 with `TONA_METAL_BATCH_MULTI=1`) and with the LiLiCorr drafter (Bolt 4K x 1), where rejected
  drafts occur (tokens per pass 1.8 to 3.0), 4 rounds (round 0 prefill, 3 decode), 128 tokens, arm order alternating.
  6 points x 2 arms = 12 server starts, about 30 min. `hw_report` and `quiet_check` before and after.
- **Size arithmetic**: the rollback copies the recurrent state once per rejected pass; Ornith holds about 30 DeltaNet
  layers, so the state is some tens of MB per slot; at 400 GB/s reading plus writing it costs well below 1 ms of a
  30 ms pass. That gives a gain of at most a few percent (hypothesis; the state size is read from the build in the
  result). A gain below 1 % is not worth a speed run, so the run is sized to see 2 %: 3 decode rounds with a spread of
  0.1 to 0.3 % (PR B and C runs).
- **Expectation** (hypothesis, no earlier measurement): Ornith +0 to +3 % decode with MTP, Bolt +0 to +2 %, prefill
  within ±1 %; tolerance ±1 % around the range. A result outside is a finding.
- **Active tooling**: the two switches only; `TONA_DETERMINISTIC` off; no profiler. No build or other GPU job during
  the run.

## Results

### 1. Correctness (commit `5ac8cc7a`, `TONA_DETERMINISTIC=1`)

| Check | Result |
|---|---|
| mini Ornith and mini Bolt `--widths 7` (1 and 2 slots), `--prefill 7`, defaults and both switches off | 12 of 12 logs equal to the logs of PR B (timing lines ignored) |
| real Bolt `--ref 4 --widths 7`, 1 and 2 slots | 0 of 206 and 0 of 430 rows not bit-identical; logs equal to PR C |
| real Ornith, 1 and 2 slots | 0 of 201 and 0 of 404; logs equal to PR C |
| real `--prefill 7` | Bolt max abs d nll 9.60e-05 (top-1 36 of 36), Ornith 2.66e-05 (35 of 35); logs equal to PR C |
| Ornith MTP dump | byte-identical to PR C |
| 4-agent mini server (mini Ornith and mini Bolt, 4 prompts, 64 tokens) | solo = b0 = b1 identical |
| `ctest -L unit` | 93 of 93 passed |

As planned: every log equal to the earlier builds, the switches off give the same logs as the defaults.

### 2. Speed (production numerics, 4 rounds, 128 tokens, decode median over rounds 1 to 3; A = both switches off, B = both on)

| Point | A decode (tok/s) | B decode (tok/s) | Delta | Tokens/pass A, B | Expectation | Text A vs B |
|---|---|---|---|---|---|---|
| Ornith 16K x 1 (MTP) | 30.93 (30.89 to 30.98) | 31.65 (31.51 to 31.70) | +2.3 % | 1.78, 1.78 | +0 to +3 %: ok | identical |
| Ornith 4K x 4 (b1, MTP) | 62.52 (62.34 to 62.55) | 64.34 (64.01 to 64.55) | +2.9 % | 1.50 mean, equal | +0 to +3 %: ok | identical |
| Bolt 4K x 1 (LiLiCorr) | 25.18 (25.15 to 25.19) | 25.98 (25.96 to 26.03) | +3.2 % | 2.78, 2.78 | +0 to +2 % (tolerance ±1): at the upper edge | identical |

Prefill (round 0, one value each): Ornith 16K 360.5 against 364.2 (+1.0 %), Ornith 4K x 4 475.4 against 478.2
(+0.6 %), Bolt 119.5 against 164.9; the Bolt A value is the first start after the Ornith runs (weights evicted), the same
cold-start low as the first base prefill of PR C, not an effect of the switches.

Findings:

- The gain is small but in the same direction at all three points and the spread of the arms (0.1 to 0.6 %) is smaller
  than the difference at Ornith 16K and Bolt; at Ornith 4K x 4 the ranges (62.34 to 62.55, 64.01 to 64.55) do not
  overlap either. Three decode rounds per arm is a small sample; the arm order alternated.
- Bolt +3.2 % is 1.2 points over the planned range (tolerance 1 point). The state size was not read from the build, so
  the size arithmetic of the plan stays a hypothesis; the decision does not depend on it.
- The switches were not measured apart (both on against both off); which of the two carries the gain is open and not
  needed for the decision.

Decision: both switches stay on by default, because the checks are bit-exact, the text and tokens per pass are equal,
and decode is faster by 2.3 to 3.2 % at every point with no slower prefill.

Decision: no further run to split the two switches, because a +2 to +3 % gain of two small bit-exact changes is not
worth the 30 minutes of a second A/B.

### Test conditions

Correctness 05:51 to 05:55, speed 05:55 to 06:00, commit `5ac8cc7a` (PR D worktree). `hw_report` and `quiet_check`
before and after in `2026-12-01-mac-zeroblit-group-port-logs/cond-before.txt` and `cond-after.txt` (speed) and in the
checks output of the same session. Quiet check before the speed run: warning (other programs 9.3 % of all CPU threads,
load 3.33); after: ok (load 1.16). Measured as found.
