# Effect of feat/cuda on the hip-gfx1200 profile (#40)

## Question and decision

`git diff --name-only origin/main...HEAD` outside `engine/backend/cuda` touches shared code: `engine/cpu/experts_dispatch.cpp`,
`experts_internal.h`, `stall_guard.h` (every CPU expert call is timed; after a stall with host steal the expert threads drop to 5/8),
`engine/server/draft.cpp`, `generator.cpp/.h`, `verify.cpp` and `engine/spec/cycle_gate.h` (a per-cycle gate of the DFlash drafter),
`engine/backend/backend.h` and `runtime_env.h`. Does feat/cuda leave the hip-gfx1200 profile (RX 9060 XT) within the spread of the
unchanged main, in speed and in tokens?

Which models the changes reach, from the diff:

| Change | Reaches | Why |
|---|---|---|
| timing of every CPU expert call (`guard_stall`) | Coder (misses run on the CPU), Bolt | two clock reads and a window update per call, on the decode path |
| DFlash cycle gate, default `dflash_gate = true` in `backend.h` | Bolt with the LiLiCorr drafter (`--dflash`) on hip-gfx1200 | only the CUDA plans set it to false for some cases (`nh_plan.h`); the hip backend keeps the default, so the gate is **on** there |
| `forced_draft_width()` in `draft.cpp` | MTP and DFlash | one static read per cycle |
| alignment of `XMeta`, `vector::resize + 64` | CPU expert code, all models with CPU experts | scratch size only |

The MTP path of the Coder does not use the gate. A change of the hip default by shared code is not allowed unless it is measured as good
there: if the gate on is not better than the gate off beyond the spread, the default becomes false and only CUDA turns it on.

| Outcome | Decision |
|---|---|
| all metrics of B against A inside the expectation, tokens equal | feat/cuda leaves hip-gfx1200 unchanged; record it in the PR |
| gate on (B) differs from A in Bolt `--dflash` decode beyond the spread | cause check with `TONA_DRAFT_GATE=0` in arm B; if off is as fast as A: default false in `backend.h`, CUDA sets it, goldens again; if on is better beyond the spread: keep, record the gain |
| a number of Coder or Bolt base outside the expectation | finding; cause before the merge (rule 1) |

## Plan (written before the run)

Arms: A = `origin/main` `40236056` (clean build of a detached worktree), B = feat/cuda `4fa023d0` (build of that commit). One exclusive queue
job, queued at once and run when its turn came, quiet or not (the decision to measure with warnings came after the plan: the warnings and
resources are written under Results). `tools/quiet_check.py`
and `tools/hw_report.py` before and after every block. Shipped expert profiles, `TONA_DESKTOP_GUARD=off`, no profiler.

| Block | Command | Size (arithmetic) | Duration |
|---|---|---|---|
| 1 Coder + MTP | `ab.py --workload short,mid,long` | the three curves that reach CPU expert calls with 2K, 30K and 130K contexts; 4.46 min per round (`ab_plan`); 2 to 6 rounds | 9 to 27 min |
| 2 Bolt base | `ab.py --workload server --targets 2000:200,16000:200`, no drafter | Bolt decodes 40 tok/s with 1 token per pass; 2 starts of 20 s + 2K and 16K prefill (1.4 s and 10 s) + 2 x 5 s decode = about 1.5 min per round; 2 to 6 rounds | 3 to 9 min |
| 3 Bolt `--dflash` (LiLiCorr) | same targets, `ab.py` through a wrapper that replaces `--mtp` by `--dflash` (the tool passes only `--mtp`) | the gate acts only with the drafter; same size as block 2 | 3 to 9 min |
| 3b cause check | block 3 with `TONA_DRAFT_GATE=0` in arm B, only if block 3 differs from A | same | 3 to 9 min |

Total 15 to 45 min (60 with 3b). Expectation (B against A, source `bench/noise.toml`: decode 0.2 to 0.4 %, prefill 0.02 %; PR 45 R5 on the same
profile: all metrics inside +-1 % after 6 rounds): **decode** -2 to +2 %, **prefill** -2 to +2 %, answer SHA and expert counters equal. The 2K **prefill**
has two speeds (`2026-11-29-pr45-long-context.md`, open question 1) and is reported, not judged. Bolt `--dflash` with the gate on is a
behaviour change by design (it drafts less when the cycle is slower than plain); the expectation there is "not worse than A beyond the spread" and the
tokens equal (greedy, exact verification).

## Results

**Test conditions** (`tools/hw_report.py`, `tools/quiet_check.py` before and after each block, 2026-11-30; raw output kept with the job):
Ryzen 9 9950X (16 cores, 32 threads), RX 9060 XT gfx1200 15.9 GiB, 60.5 GiB RAM (54.2 GiB available), Fedora 44, kernel 7.3.4,
rocm 10.1.0. A = origin/main `40236056`, B = feat/cuda `4fa023d0`. Every quiet check warned: 2.16 GiB VRAM held by the desktop,
light swap (1 to 6 pages per second) after the first block; no other warning, CPU use by other programs 0.2 % in the first check.
Measured anyway (the check does not decide here). Runs: `scripts/ab.py`, rounds alternating AB and BA, `--expect decode:-2..+2%
--expect prefill:-2..+2%`.

**1. Coder with MTP** (workloads 2K, 2K:write, 30K, 130K; 6 rounds, 08:02 to 08:24)

| Metric | A median | B median | B against A (mean, CI) | Plan |
|---|---|---|---|---|
| decode 2K | 75.5 | 75.5 | +0.15 % [-0.41, +0.72] | within |
| decode 2K:write | 127.1 | 127.3 | +0.24 % [-0.53, +1.0] | within |
| decode 30K | 68.8 | 68.8 | -0.17 % [-0.94, +0.61] | within |
| decode 130K | 66.6 | 66.6 | -0.10 % [-0.65, +0.46] | within |
| prefill 30K | 1911.7 | 1931.8 | +0.73 % | within |
| prefill 130K | 1861.5 | 1863.2 | +0.21 % | within |
| prefill 2K | 1416.6 | 1427.5 | +1.79 % | within (outlier rounds) |
| prefill 2K:write | 1594.7 | 1647.2 | +6.51 % | **outside: finding** |

Finding: the two short-prompt prefills have outlier rounds of up to 43 % in both arms (A 1205 to 1653, B 1165 to 1748 tok/s;
the sign follows no arm and no order), while the long prefills of the same rounds agree within 1 %. The decode rates agree within
0.3 %. Reading: run-to-run noise of a 2K prefill that takes about 1.5 s, not a change in B (no code path of the prefill differs
for this model). Not re-run: the stall-guard timing is decode work and decode did not move.

**2. Bolt base** (no drafter, 2K and 16K): first try failed (the tool passed the default MTP head; Bolt takes only `--dflash`);
rerun in section 2b.

**3. Bolt with `--dflash`, gate on** (feat/cuda default at `4fa023d0`; 2 rounds, 08:24 to 08:26; the tool stopped after 2 rounds
because the decision at 2K was clear)

| Metric | A | B | B against A | Plan |
|---|---|---|---|---|
| decode 2K | 63.6 / 63.6 | 59.0 / 59.0 | **-7.15 % [-8.18, -6.11]** | **outside: finding** |
| decode 16K | 52.6 / 52.7 | 53.5 / 53.8 | +1.93 % [+0.85, +3.01] | within |
| prefill 2K | 1321.4 | 1318.7 | -0.21 % | within |
| prefill 16K | 1591.9 | 1596.0 | +0.26 % | within |

The expert-cache counters per request differ between A and B (other draft cycles), as expected when the gate changes the cycle.

**3b. Cause check, B with `TONA_DRAFT_GATE=0`** (6 rounds, 08:26 to 08:31)

| Metric | A median | B median | B against A | Plan |
|---|---|---|---|---|
| decode 2K | 63.4 | 63.5 | +0.08 % [-0.47, +0.64] | within |
| decode 16K | 52.5 | 52.6 | +0.22 % [-0.38, +0.83] | within |
| prefill 2K | 1320.6 | 1320.8 | +1.23 % (one outlier round, +7.6 %) | within |
| prefill 16K | 1593.2 | 1593.5 | -0.02 % | within |

**Decision.** The gate is the cause of the -7 % at 2K. Gate on is worse at 2K (-7.2 %) and better at 16K (+1.9 %): not better
beyond spread on this profile, so the default is off (`dflash_gate = false` in `engine/backend/backend.h`); the CUDA plans that
relied on the old default set it to true, so CUDA behaviour is unchanged. Commit `c29777b8`. With the gate off B equals A in
every metric above.

**2b. Bolt base rerun** (no drafter via `--drafter none`; B = `c29777b8`, the head with the gate commit; 6 rounds, 09:51 to 09:58;
the first two tries failed: the tool passed the default MTP head, then an option the wrapper left in). Quiet checks warned only for
1.2 to 1.5 GiB VRAM held by the desktop.

| Metric | A median | B median | B against A (mean, CI) | Plan |
|---|---|---|---|---|
| decode 2K | 41.0 | 41.0 | +0.03 % [-0.79, +0.84] | within |
| decode 16K | 39.6 | 39.6 | +0.27 % [-0.31, +0.86] | within |
| prefill 16K | 1626.8 | 1626.6 | -0.76 % [-2.93, +1.41] | within |
| prefill 2K | 1444.2 | 1444.4 | +7.08 % (one round of each arm is a cold outlier: A 1113, B 1581; the other five rounds are within 0.6 %) | **outside: finding, noise** |

Reading: the stall-guard timing and the other shared changes do not move Bolt decode or prefill on the profile.
