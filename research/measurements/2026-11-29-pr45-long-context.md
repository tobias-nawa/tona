# PR 45 (KvPool, TONA_PRIORITY, telemetry): long context (R7), allocation by `--ctx` (R5) and memory pressure (R8) (#32)

## Question and decision

`tools/select_checks.py --base origin/main --head fa071258 --build work/build/engine-pr45` names class C7 (long context:
`kv_pool.h`, `mega_kv_dyn.cpp`, `mega_seq.cpp`, `mega_seq.h`) and asks for R0, R1, R3, R4, R5, R7 and a long-context run.
Golden is done (status `gpu-golden` success on `fa071258`). Question: does the default `balanced` of the branch leave the
reference alone at 512K and 1M tokens and under `--ctx` changes, and how do the three policies behave under page-cache
pressure?

| Outcome | Decision |
|---|---|
| R7 and `ctx` of B inside the expectation and the answers equal | merge-clean for R7 |
| A number of B outside the margin against A | finding; cause before the merge (AGENTS.md rule 1) |
| A number outside the expectation for A and B alike | not caused by the branch; scale-run finding |

## Plan

### Scope

Arms: A = `origin/main` `eca4a0ea` (`work/build/engine-main-eca4a0ea`, built from a detached worktree of that commit),
B = final PR head `82e9dc10` (`feat/dynamic-kv-stage3`, build of exactly that commit; kernels identical to `fa071258`, which was the head when this plan was first written). Big model: Coder IQ1_M + MTP head, production mode, `TONA_DIAG=1`,
shipped expert profile. Every GPU step is an `exclusive` queue job.

1. **R7 speed:** `scripts/ab.py --workload huge` (512K and 1M prompts, 200 tokens, `--ctx 1048576`, `TONA_SEQS=1`),
   `--min-rounds 2 --max-rounds 6`: ab.py's own noise rule decides how many rounds run (at least two; undecided after six is reported). Duration is no criterion.
2. **R7 retrieval:** `bench/needle --hard`, text 0, one text per length, 512000 and 1000000 tokens, both arms (1,048,576 leaves no
   room for the question, `2026-11-15-pc-146-r7-r8.md`), server `--ctx 1048576` with `TONA_SEQS=1`,
   `TONA_PROMPT_RAM_GB=0`, `--require-cache`; per arm. About 40 min per arm.
3. **R5 `ctx`:** `scripts/ab.py --workload ctx` (2K prompts at `--ctx` 140000 and 262144): allocation depending on `--ctx`.
4. **R8** per policy (`balanced`, `work`, `speed`), plus a second run of every policy that misses its expectation; `quiet_check.py` and `hw_report.py` before and after every block (see "R8 plan" below).

### Expectation

| Number | Expectation | Source |
|---|---|---|
| B against A, **prefill** 512K and 1M | -3 to +3 % | default `balanced` keeps the reference reserves, device code identical (442/442 kernels) |
| B against A, **decode** 512K and 1M | -5 to +5 % | same; one run per arm has no known spread (`bench/noise.toml` has no `huge` row) |
| Absolute **prefill** 512K / 1M | 1,380 to 1,520 / 1,050 to 1,210 tok/s | `2026-11-15-pc-146-r7-r8.md` (Ryzen 5 9600X; this PC has a 9950X, so a band, not a point) |
| Absolute **decode** 512K / 1M | 57 to 66 / 42 to 56 tok/s | same |
| Answer SHA 512K / 1M, expert counters | equal between A and B | same code path; MTP drafting may differ, a difference is a finding |
| Needle hard hits, A | about 39 to 50 % of 40 | `bench/needle/README.md` |
| Needle hard, B against A | within 6 of 40 | README (spread between texts) |
| `ctx` B against A, **prefill** and **decode** | -2 to +2 % | `balanced` reserves identical; lazy and stepped KV are on in both arms if main has them |
| Expert slots per layer at start, B against A | equal (`TONA_VRAM_LOG`) | same reserve |

### R8 plan (policy values of `82e9dc10`, expectation from the source of `priority.h`, `kv_pool.h`, `mega_build_slots.cpp`)

| Policy (`TONA_PRIORITY`) | VRAM reserve | stash RAM reserve | parking |
|---|---|---|---|
| `balanced` | 1024 MiB | 8 GB | none |
| `work` | 2048 MiB | 10 GB | parks the least recently used slot no stream occupies under short VRAM pressure (`/status` `kv_pool.idle_parked`, `TONA_DIAG` log) |
| `speed` (alias `tona`) | 768 MiB | 6 GB | none |

Series: `scripts/r8_pressure.py` (10 pairs of 30K and 130K prompts, 200 tokens, every second pair under page-cache
pressure from the unused big model files, `TONA_DIAG=1`, `TONA_VRAM_LOG=1`), once per policy in the order `balanced`,
`work`, `speed`; a second run for every policy that misses its expectation. The reserve sets the expert slots at start:
one slot set of the Coder is 98.2 MB (`TONA_VRAM_LOG`), so against `balanced` `work` gets about -10 to -11 slots per layer
and `speed` +2 to +3 (desktop VRAM equal in all starts). R8 has one client, so the preempt quantum does not act; the
stash reserve acts only when a stash is taken (not expected in this series); parking needs short VRAM pressure, which
this series (RAM pressure only, no VRAM load) does not create, so `idle_parked` is expected to stay 0 for every policy.
Expected per policy: no aborted pass, no watchdog event, no NaN; at most 3 of 10 pressured requests slow (below 55 tok/s
**decode**), none below 50; evicted time below 5 s in total and no episode of 3 s or more (the criteria of
`r8_pressure.py`; zero events in 20 requests bound the rate below 15 %); **decode** `work` -1.5 to -2.5 % and `speed`
+0.5 % against `balanced` (below the series' spread, so only a gap beyond 5 % counts). `/status` shows
`kv_pool.priority` and the headroom of the policy (2048, 1024, 768 MiB). This is the first measurement of `work` and
`speed`; a result outside the expectation is a finding.

### Active tooling

`TONA_DIAG=1`, `TONA_VRAM_LOG=1` in the needle and R8 servers, no profilers, no `TONA_DETERMINISTIC`.
`tools/hw_report.py` and `tools/quiet_check.py` before and after every block. The machine is shared with other workers'
CPU jobs through the queue; the quiet check is recorded, and after 30 minutes of warnings the run goes on with the
remaining load noted.

## Test conditions

Machine: Ryzen 9 9950X (16 cores / 32 threads), RX 9060 XT (gfx1200, 15.9 GiB, 1.2 to 1.5 GiB held by others in every
block), 60.5 GiB RAM (42 to 54 GiB available before a block), Fedora Linux 44, kernel 7.3.4, hip 7.16, no `TONA_*` in the
shell, no cgroup limits on the shell; the servers ran in the `ab_server.py` scope (`MemoryMax` 54G for needle). The
`tools/hw_report.py` commit line (`669b62de`, dirty) names the checkout the scripts ran from, not an arm.

| Arm | Build | Note |
|---|---|---|
| A | `eca4a0ea` (`v0.1.0-25-geca4a0ea1a`) | clean build of a detached worktree |
| B | `v0.1.0-34-gfa07125804-dirty`, built from the working tree that became `82e9dc10` | binaries checked by sha256 before the night block (`tona-server`, `tona-gpu-gen`: OK). Not in this build: `2f378cc7` (one line in `engine.cpp`: `reserve` of the busy-slot list before a loop) and the merge of `main` (`bench/needle` only) |

Quiet check (`tools/quiet_check.py`) before and after each block. Several "before" checks were taken before the job waited in the
GPU queue, so they describe the moment of queueing:

| Block | Before | After |
|---|---|---|
| huge (R7 speed) | do not measure: other programs 96 % of all threads, load 42; 1.3 GiB VRAM held | warning: 1.5 GiB VRAM held, swapping 852 pages/s |
| needle A | do not measure: 4.3 GiB VRAM held by others | warning: 1.2 GiB VRAM held, swapping 2 pages/s |
| needle B | do not measure: other programs 45 % of all threads | warning: 1.2 GiB VRAM held |
| ctx (R5) | do not measure: other programs 79 % of all threads | warning: 1.2 GiB VRAM held, swapping 31 pages/s |
| R8 balanced | do not measure: other programs 46 % of all threads | warning: swapping 5,438 pages/s |
| R8 work | warning: 1.2 GiB VRAM held, swapping 2,558 pages/s | warning: swapping 5,151 pages/s |
| R8 speed | do not measure: 4.1 GiB VRAM held by others | warning: swapping 85,896 pages/s |

The swap in use was 5.1 to 6.3 GiB (other programs' memory) in every block. R7 and R5 alternate the arms per round, so a load
change hits both arms; the R8 policies ran one after the other and are exposed to it (see R8).

## Results

Raw files: one `ab.py` report with JSON, one needle JSONL per arm and length, one R8 JSONL and server log per policy.

### R7 speed (`ab.py --workload huge`, 6 rounds AB/BA, `--ctx 1048576`, `TONA_SEQS=1`)

Runtime 275.7 min (42.4 min per round; the plan said 85 to 256 min for 2 to 6 rounds). `ab.py` kept all 6 rounds because no
metric was decided at the 0.5 % margin: the confidence intervals are +-0.7 to +-2.0 %, they all contain 0.

| Metric (B against A) | A median (range) | B median (range) | B vs A, mean [95 % CI] | Expectation | Verdict |
|---|---|---|---|---|---|
| **prefill** 512K, tok/s | 1513.0 (1461.8 to 1528.7) | 1512.4 (1465.1 to 1536.1) | +0.36 % [-0.40, +1.12] | -3 to +3 % | inside |
| **decode** 512K, tok/s | 60.2 (58.4 to 60.3) | 60.3 (60.0 to 60.5) | +0.64 % [-0.70, +1.98] | -5 to +5 % | inside |
| **prefill** 1M, tok/s | 1094.8 (1064.9 to 1155.8) | 1093.5 (1068.1 to 1155.7) | +0.14 % [-0.47, +0.75] | -3 to +3 % | inside |
| **decode** 1M, tok/s | 56.4 (55.8 to 57.1) | 56.6 (55.9 to 56.8) | +0.16 % [-0.72, +1.03] | -5 to +5 % | inside |

Absolute values against the plan's bands (1,380 to 1,520 / 1,050 to 1,210 **prefill**, 57 to 66 / 42 to 56 **decode**): all
inside, **decode** 1M at the top edge (A 56.4, B 56.6). Per-round spread of the B-vs-A difference: **prefill** -0.3 to +1.4 %,
**decode** -0.6 to +2.7 %; no order effect. Answer SHA equal between A and B and stable across rounds (512K `32e65dd9`, 1M
`dc6c12a5`); tokens per pass and expert hits/misses per request equal between A and B in every round (the report's column
"identical" compares across rounds, which differ by the prompt cache state, so its "NO" is not an A/B difference). The first
check was taken under load (see conditions); the six rounds show no sign of it (rounds 1 and 2 and the last two agree within
the spread of the arms).

### R7 retrieval (`bench/needle --hard`, text 0, `--require-cache`, scored with `bench/needle/report.py`)

| Length | Arm | hits (all) | single | multi | prefill tok/s of the document |
|---|---|---|---|---|---|
| 512000 | A | 17/40 (42.5 %) | 12/20 | 5/20 | 1536 |
| 512000 | B | 17/40 (42.5 %) | 12/20 | 5/20 | 1538 |
| 1000000 | A | 13/40 (32.5 %) | 9/20 | 4/20 | 1129 |
| 1000000 | B | 13/40 (32.5 %) | 9/20 | 4/20 | 1130 |

`report.py compare`: both right 17 / 13, only A 0, only B 0, McNemar p = 1.0 at both lengths. All 80 answers of A and B are
identical, byte for byte. Expectation: B within 6 of 40 of A (met: 0), A about 39 to 50 % (512K inside; **1M 32.5 % is below the
band**, which was taken from 120 needles over 3 texts, 1 text of 40 spreads by up to 6 of 40 per README; A and B are equal, so it
is not caused by the branch; no action).

### R5 `--ctx` (`ab.py --workload ctx`, 6 rounds, 2K prompts, `--ctx 140000` and `262144`)

Prompt kinds: `2000` (text) and `2000:write` (write-heavy, drafting accepts 7.8 tokens per pass). Answer SHA, tokens per pass and
expert hits/misses equal between A and B in every round.

| Metric | B vs A, mean [95 % CI] | Expectation -2 to +2 % | Verdict |
|---|---|---|---|
| **prefill** text, ctx 140000 | -1.62 % [-4.28, +1.05] | | inside |
| **decode** text, ctx 140000 | -0.17 % [-2.03, +1.69] | | inside |
| **prefill** write, ctx 140000 | +1.97 % [-13.90, +17.84] | | inside, CI wide |
| **decode** write, ctx 140000 | -0.71 % [-2.77, +1.35] | | inside |
| **prefill** text, ctx 262144 | +1.98 % [-16.04, +20.00] | | inside, CI wide |
| **decode** text, ctx 262144 | -1.17 % [-3.22, +0.88] | | inside |
| **prefill** write, ctx 262144 | **+8.88 %** [-15.12, +32.89] | | **outside: finding** |
| **decode** write, ctx 262144 | +0.17 % [-0.82, +1.16] | | inside |

Finding: **prefill** of the 2K prompts is not stable in either arm. A alone spans 1141 to 1772 tok/s in `write` at 262144 and
1120 to 1485 in text at 262144; per round the B-vs-A difference swings from -25 % to +38 % with both signs in both orders. The
interval of the +8.88 % contains 0 by -15 to +33 points, and all 8 decode metrics are inside +-1.2 %. The 2K prefill is a 1.3 to
1.8 s step; the bimodal values (about 1,150 and about 1,750) appear in A and B and in both `--ctx`. Not caused by the branch
(rule of the decision table: outside the expectation for A and B alike: scale-run finding). Open: why a 2K **prefill** has two
modes of +-25 % (not examined here; it needs its own measurement, not a rerun of this block). The `ab.py` margin of 0.5 % could
not decide any of the 8 metrics at 6 rounds.

### R8 pressure (`scripts/r8_pressure.py`, 10 pairs of 30K and 130K, 5 pairs pressured, `--ctx 140000`, one series per policy)

Expert slots per layer at start (`TONA_VRAM_LOG`, free VRAM per sysfs 10.36 GB in all three): balanced 80, work 69 (-11), speed
82 (+2): as planned (-10 to -11 and +2 to +3). VRAM in use: 13.40, 12.32, 13.60 GB. No failed request, no pass failure, no
watchdog event, no parking event in any log (`TONA_DIAG`; `/status` was not read in these series, so `idle_parked` is
inferred from the absent log lines).

| Policy | **decode** pressured, mean (min) | **decode** free, mean | slow (below 55) of 10 | evicted, pressured, total | longest episode | verdict |
|---|---|---|---|---|---|---|
| balanced | 62.8 (58.4) | 69.8 | 0 | 1.39 s | 0.12 s | all four points met |
| work | 59.3 (52.0) | 68.2 | 1 | **5.89 s** | 0.83 s | **evicted time over 5 s: finding** |
| speed | 62.3 (50.7) | 69.6 | 1 | 3.16 s | 0.65 s | all four points met |

Against the plan: **decode** free `work` -2.3 % against balanced (planned -1.5 to -2.5 %: inside), `speed` -0.3 % (planned
+0.5 %, below the spread); pressured `work` -5.6 % and `speed` -0.8 %. The `work` pressured gap is at the 5 % line the plan sets
for a count; it comes from the 130K requests (see below). The lowest decodes (52.0 `work`, 50.7 `speed`) are above the 50 that
the plan allows. Evicted time of the 10 free requests: 2.24 s, 2.51 s, 2.12 s: the same background in all three.

#### R8 `work`: evicted time 5.9 s against the 5 s limit

Per request (pressured 130K, pair 1, 3, 5, 7, 9), evicted ms: balanced 64, 0, 197, 427, 362; work 0, 421, 1492, 1679, 2107;
speed 499, 1741, 189, 95, 179. In `work` 5,699 of the 5,885 ms are in the five pressured 130K requests; the five pressured 30K
requests have 0 to 86 ms. In `work` the 130K values rise with the pair index in a row (0, 421, 1492, 1679, 2107 ms; 22 to 69
episodes per request against 3 to 18 in balanced), the longest single episode is 0.83 s (limit 3 s). Pressured 130K **decode**:
work 62.7, 52.0, 59.0, 59.8, 58.8; balanced 64.5, 63.9, 59.3, 63.9, 64.4.

What the logs show and do not show:

- Not the policy's VRAM or parking path: `work` had 1.1 GB more VRAM free than balanced, no parking line, no stash refused or
  dropped (every request stashed 2.3 GB in 0.4 to 1.3 s in all three policies, as in balanced).
- Not the free requests: 2.5 s in `work` against 2.2 s in balanced.
- The page migration of the kernel in the pressured 130K requests was 7.0 to 9.8 million pages in `work` and 5.6 to 10.6 million
  in `speed`, against 2.5 to 4.3 million in balanced, which ran first. Eviction does not follow it one to one (the first
  pressured 130K request of `work` migrated 8.3 million pages and lost 0 ms), so the migration volume is a context, not the
  cause.
- The sampler sums the eviction time of all processes of the GPU driver (`r8_pressure.py`, `KFD_EVICTED` glob), not of the
  server alone. The server's own counter is named in its log, but the series does not separate it from the other
  processes that hold the GPU (1.2 GiB VRAM held by others; swapping in every block, 5.1 to 6.3 GiB swap in use).
- The series are not independent of their order (balanced, work, speed, each 15 to 16 min, one after the other, with swapping
  growing from 2.6 k to 86 k pages/s in the after-checks).
- The limit of 5 s total is stricter than the reference itself: the base arm of `2026-11-15-pc-146-r7-r8.md` (5 pressured
  requests, `--ctx 262144`) had a mean of 0.76 s and a maximum of 1.31 s per request, i.e. about 7.6 s per 10 pressured requests;
  `work` has 0.59 s per request.

Verdict: one series per policy cannot tell the policy from the order and from the other GPU processes. The code path that
differs between `work` and balanced (11 fewer expert slots, 10 against 8 GB stash reserve, 2 s quantum, 60 s elastic wait,
parking) has no connection to the evicted time in the logs; the limit is tighter than what the unchanged reference produced
on 2026-11-15. This is a finding, not a pass: the plan asked for a second run of every policy that misses.

Follow-up (decision before the merge): rerun `work` and balanced in the reverse order (work first, balanced last), 10 pairs
each, with the server's own evicted time logged separately from the other processes (a change of `scripts/r8_pressure.py`).
Outcomes: both below 5 s, or balanced above 5 s in the second place: order and background, the limit moves to a per-request
mean with the 2026-11-15 reference band (mean below 2.5 s, maximum below 5 s); `work` above 5 s in the first place and
balanced below in the last place: policy effect, then measure the expert-miss count of 69 slots against 80 under the same
pressure before changing code.

### Status of the arms

The PR was squash-merged as `14c49d81` after these runs were queued; the merged tree is the branch head `fdcc7d80`. Arm B of R7,
R5 and the first R8 series was built before `2f378cc7`, which adds one line in host code (`reserve` of the busy-slot list in
`engine.cpp`, no kernel, no change to the token path). Its results stay valid for that line; the `gpu-golden` status on the final
head covers the tokens. The R8 rerun below uses a build of `origin/main` (`17ce76bf`).

## R8 rerun: `work` against `balanced` in reverse order

### Plan (written before the run)

**Decision.** Is the evicted time of `work` (5.9 s against the 5 s limit) an effect of the policy, or of the order of the series
and of the other processes of the GPU driver?

| Outcome | Decision |
|---|---|
| `work` below 5 s in the first place, or `balanced` above 5 s in the last place | order and background; the limit becomes a mean per pressured request (below 2.5 s, maximum below 5 s: the band of `2026-11-15-pc-146-r7-r8.md`) |
| `work` above 5 s in the first place and `balanced` below 5 s in the last place | policy effect; next measure the expert misses of 69 against 80 slots under the same pressure before any code change |
| the server's own evicted time (new column) is small in all four series | the sum is mostly other processes; the criterion counts the server only |

**Size.** Smallest size that answers it: the size of the first series (10 pairs, 5 pressured 130K requests, which hold 5.7 of the 5.9 s),
so that the criteria and the first numbers stay comparable; two series (`work`, then `balanced`), about 16 min each with the server
start (10 s) = about 32 min. No `speed` series (all criteria met in the first run). Fewer pairs would leave fewer than 5 pressured
130K requests, where the effect sits; one series alone cannot separate the policy from the order.

**Scope.** One exclusive queue job: `r8_pressure.py` once with `TONA_PRIORITY=work`, then once with `TONA_PRIORITY=balanced`, same
build, `--ctx 140000`, same pressure files and corpus; `tools/quiet_check.py` and `tools/hw_report.py` run inside the job right
before and after each series. One job, not two, so no foreign job runs between the two series.

**Expectation.** `balanced` 1.4 s (first run) and `work` 5.9 s are the numbers to compare; if the first result was noise, `work`
lands between 1 and 4 s, as `speed` did (3.2 s). The 11-15 reference had 0.76 s per pressured request (about 7.6 s per 10). Decode as
in the first run (pressured `balanced` 62.8, `work` 59.3 tok/s mean). Expert slots per layer 80 (`balanced`) and 69 (`work`).

**Active tooling.** `TONA_DIAG=1`, `TONA_VRAM_LOG=1`, `TONA_PRIORITY` per series; the series records `own_evicted_ms` (the server's
own counter, from the path in its log) next to the sum of all processes.

**Queue.** Checked with `gpu_queue.py --status` before queueing: no other measurement is planned in this slot by this worker; the
queue held two exclusive jobs of other workers (a speed and a determinism run) and some CPU jobs ahead. Build of `origin/main`
`17ce76bf` as CPU job (ticket position 7), the series job exclusive behind it (position 8). The jobs run after the two exclusive
jobs ahead; no job of this plan is started on a busy GPU.

### R8 rerun: results

Build: `v0.1.0-33-g507f0699`, clean tree: `17ce76bf` plus this file's own documentation commits (no change under `engine/`, so the
engine is `17ce76bf`); `tona-server` and `tona-gpu-gen` checksums recorded. Same `r8_pressure.py` call as the first series, `work` first (16.5 min), `balanced` second (16 min), one queue job;
`quiet_check.py` and `hw_report.py` ran inside the job before and after each series: warnings only (1.9 GiB of 15.9 GiB VRAM held
by others, 0.4 to 1.4 % other CPU, swapping 1 to 3 pages/s, 5.2 to 6.0 GiB swap in use, 52.9 to 53.9 GiB RAM available). Expert slots
per layer: `work` 61, `balanced` 72 (-11 as before; both lower than in the first run because 0.7 GiB more VRAM was held by others).

| Series (order) | evicted, pressured, total | of it the server itself | other GPU processes | longest episode | **decode** pressured, mean (min) | slow (below 55) of 10 | **decode** free, mean | evicted, free requests |
|---|---|---|---|---|---|---|---|---|
| first run, `balanced` (1st) | 1.39 s | not recorded | not recorded | 0.12 s | 62.8 (58.4) | 0 | 69.8 | 2.24 s |
| first run, `work` (2nd) | 5.89 s | not recorded | not recorded | 0.83 s | 59.3 (52.0) | 1 | 68.2 | 2.51 s |
| rerun, `work` (1st) | **9.89 s** | 5.30 s | 4.59 s | 0.42 s | 56.3 (51.6) | 3 | 67.2 | 4.72 s (own 2.53 s) |
| rerun, `balanced` (2nd) | **5.03 s** | 2.64 s | 2.39 s | 0.46 s | 60.9 (53.5) | 1 | 68.7 | 1.50 s (own 0.82 s) |

Both rerun series miss the 5 s limit (`work` 9.9 s, `balanced` 5.03 s); no failed request, no pass failure, longest episode below
0.5 s (limit 3 s). The pressured 130K requests hold most of it again: `work` 1403, 3247, 459, 1326, 2510 ms; `balanced` 584, 278,
1043, 2110, 374 ms (page migration 6.9 to 10.8 million pages for `work`, 4.4 to 12.9 for `balanced`: no relation to the eviction).

Reading against the plan's outcomes:

- `balanced` in the last place is above 5 s (5.03 s; 1.39 s in the first run): the limit of 5 s is not stable for the unchanged
  default, so it is not a criterion that separates policies. Per pressured request the means are 0.50 s (`balanced`) and 0.99 s
  (`work`); the 2026-11-15 reference had 0.76 s, and both are below the 2.5 s mean band of that file.
- The share of the server itself is the same in both policies (54 % in `work`, 53 % in `balanced`): the other processes of the GPU
  driver are evicted together with the server, so these are events of the memory manager, not of one process. The sum of all
  processes is therefore a fair measure of the event rate.
- The order does not explain `work` against `balanced`: `work` is higher in both orders (5.9 against 1.4 s with `balanced`
  first, 9.9 against 5.0 s with `work` first), by factor 4.2 and 2.0, and its pressured 130K **decode** is lower by 5.6 % and
  7.6 % (59.3 against 62.8, 56.3 against 60.9 tok/s) against -2.3 % and -2.2 % in the free requests. Two series per policy;
  the spread of `balanced` alone (1.4 to 5.0 s) is as large as the gap, so the gap is a finding of direction, not of size.
- Verdict: probable policy effect of `work` under page-cache pressure (more evicted time and about 5 to 8 % lower **decode** in
  the pressured 130K requests), size not established. Not yet known: the cause. The cause is not in the logs: no parking event,
  no refused stash, 11 fewer expert slots, 1 GB more free VRAM. The expert misses of 61 against 72 slots under pressure are the
  next measurement (counters of `/status` per request, not recorded by `r8_pressure.py`).

### R8 criterion and the interleaved `work` series (plan, written before the run)

**Criterion changed.** `r8_pressure.py` judged the evicted time as a sum below 5 s over the 10 pressured requests. The unchanged
default `balanced` gave 1.39 s and 5.03 s in two series, so the sum did not decide anything. It now judges the mean per pressured
request below 2.5 s and the maximum below 5 s (the band of `2026-11-15-pc-146-r7-r8.md`); the slow-decode and episode limits are
unchanged. This repairs a flaky criterion; no limit that a result depended on was loosened to pass it (the series above are
re-read with both: `work` 0.59 s and 0.99 s mean, `balanced` 0.14 s and 0.50 s mean, all inside; maxima 0.4 to 3.2 s).

**Decision.** Is the cost of `work` under pressure (about twice the evicted time, -5 to -8 % pressured **decode**) the 11 fewer expert
slots (by design), or something else to fix?

| Outcome (pressured requests, per policy, interleaved) | Decision |
|---|---|
| evicted time equal within 1.5x and the **decode** gap follows the expert misses (misses per request higher in `work` by a share that accounts for the gap) | by design: the cost of the slots; write it down in the policy documentation as a measured cost |
| evicted time of `work` at least 1.5x `balanced` with equal or similar expert misses | something else: examine the KV and pinned memory path of `work` (stash reserve, parking, GTT growth) with a variant before any code change |
| no difference between the policies | the first two series were order and background; close the finding |

**Size.** `r8_pressure.py --pairs 20 --priority-pattern work,balanced,balanced,work`: a new server per pair, so every policy has 10 pairs
and 5 pressured pairs (the size of one earlier series), in turn, and the pressure parity (odd pairs) does not coincide with a policy.
Per pair about 12 s server start + 18 s (30K) + 75 s (130K) + stop = about 110 s; 20 pairs = about 37 min, one exclusive job with
`quiet_check` and `hw_report` before and after. Fewer pairs would leave fewer than 5 pressured 130K requests per policy, where
the effect sits. The per-pair restart is a different protocol from the earlier series (a cold server for each pair), equal for both policies.

**Expectation.** If the policy effect is real, the ratio of the evicted time `work` / `balanced` stays near 2 to 4 (first two series: 4.2 and
2.0) and pressured **decode** lower by 5 to 8 %; expert misses higher in `work` (61 against 72 slots).

### R8 interleaved series: `work` and `balanced` in turn (results)

Build `v0.1.0-33-g507f0699` (engine of `17ce76bf`), `r8_pressure.py --pairs 20 --priority-pattern work,balanced,balanced,work` at the commit of
the criterion change, a new server per pair, 36 min in one queue job. Quiet check before and after inside the job: warnings only
(1.9 GiB of 15.9 GiB VRAM held by others, swapping 1 and 11 pages/s, 0.8 to 1.0 % other CPU, 5.6 and 6.2 GiB swap in use). Slots per layer
61 (`work`) and 72 (`balanced`) in every start. No failed request, no pass failure; both policies meet the five points of the new criterion.

| Policy | pressured: evicted mean / max / total | of it the server | longest episode | **decode** pressured mean (min) | **decode** free mean | expert misses per request, share |
|---|---|---|---|---|---|---|
| `work` | 0.95 s / 2.54 s / 9.52 s | 5.14 s | 0.7 s | 59.6 (55.9) | 69.1 | 12,512 (16.1 %) |
| `balanced` | 0.76 s / 2.10 s / 7.56 s | 4.10 s | 0.7 s | 60.1 (52.4) | 69.3 | 10,005 (12.3 %) |

By request type (mean of 5): pressured 30K **decode** 59.7 against 61.7 (-3.2 %), pressured 130K 59.5 against 58.6 (+1.5 %), free 30K 70.7 against
72.1 (-2.0 %), free 130K 67.5 against 66.5 (+1.5 %); evicted time pressured 130K 1476 against 1069 ms.

Reading against the plan:

- The ratio of the evicted time `work` / `balanced` is 1.26, below the 1.5 of the plan and below the 2.0 and 4.2 of the two sequential series. The
  pressured **decode** gap is -0.8 % (the sequential series had -5.6 % and -7.6 %). The free 130K requests of both policies also show evicted time
  (574 and 879 ms mean): a background of the memory manager, not of the pressure.
- Expert misses are higher in `work` by 25 % (12,512 against 10,005 per request; 16.1 against 12.3 %), as 61 against 72 slots predict. This costs
  0.3 % **decode** in the free requests and 0.8 % in the pressured ones: the cost of the slots is small and by design.
- Verdict (outcome 1 of the plan, with the gap of the first two series not reproduced): `work` is higher in eviction by 25 % and lower in **decode**
  by 0.3 to 0.8 %; the gap of 2 to 4 times and -5 to -8 % of the sequential series came with the order and the state of the machine. The
  finding is closed: cost of `work` under page-cache pressure = about +25 % evicted time (inside the spread of `balanced` alone, 1.4 to 5.0 s per
  10 requests) and -0.3 to -0.8 % **decode**, from 11 fewer expert slots.

Per request (evicted ms in brackets: of the server itself):

| Pair | Policy | Pressure | Prompt | **decode** tok/s | evicted ms (server) | expert hits | expert misses | misses % |
|---|---|---|---|---|---|---|---|---|
| 0 | work | no | 30K | 69.4 | 0 (0) | 64864 | 13191 | 16.9 |
| 0 | work | no | 130K | 70.3 | 531 (279) | 63395 | 11296 | 15.1 |
| 1 | balanced | yes | 30K | 60.4 | 879 (473) | 71784 | 11225 | 13.5 |
| 1 | balanced | yes | 130K | 55.0 | 977 (523) | 79832 | 9683 | 10.8 |
| 2 | balanced | no | 30K | 72.6 | 0 (0) | 67310 | 10664 | 13.7 |
| 2 | balanced | no | 130K | 71.7 | 589 (321) | 65077 | 8846 | 12.0 |
| 3 | work | yes | 30K | 60.1 | 747 (408) | 62515 | 13171 | 17.4 |
| 3 | work | yes | 130K | 59.1 | 1199 (636) | 69387 | 12527 | 15.3 |
| 4 | work | no | 30K | 70.1 | 0 (0) | 64746 | 13102 | 16.8 |
| 4 | work | no | 130K | 64.7 | 41 (22) | 68032 | 12519 | 15.5 |
| 5 | balanced | yes | 30K | 64.6 | 35 (19) | 67187 | 10577 | 13.6 |
| 5 | balanced | yes | 130K | 52.4 | 306 (167) | 81372 | 9480 | 10.4 |
| 6 | balanced | no | 30K | 70.1 | 0 (0) | 69092 | 10386 | 13.1 |
| 6 | balanced | no | 130K | 68.8 | 1023 (563) | 67880 | 9311 | 12.1 |
| 7 | work | yes | 30K | 58.8 | 357 (194) | 64103 | 14254 | 18.2 |
| 7 | work | yes | 130K | 60.6 | 1411 (769) | 66272 | 11381 | 14.7 |
| 8 | work | no | 30K | 68.3 | 0 (0) | 65503 | 14183 | 17.8 |
| 8 | work | no | 130K | 65.4 | 1091 (594) | 68779 | 11392 | 14.2 |
| 9 | balanced | yes | 30K | 60.7 | 276 (150) | 69376 | 10249 | 12.9 |
| 9 | balanced | yes | 130K | 57.4 | 641 (351) | 75169 | 9237 | 10.9 |
| 10 | balanced | no | 30K | 72.3 | 0 (0) | 65859 | 10663 | 13.9 |
| 10 | balanced | no | 130K | 67.0 | 770 (421) | 70402 | 9562 | 12.0 |
| 11 | work | yes | 30K | 55.9 | 234 (127) | 69131 | 13286 | 16.1 |
| 11 | work | yes | 130K | 59.8 | 1078 (582) | 62366 | 11347 | 15.4 |
| 12 | work | no | 30K | 74.9 | 0 (0) | 60522 | 12362 | 17.0 |
| 12 | work | no | 130K | 68.6 | 897 (485) | 63914 | 12183 | 16.0 |
| 13 | balanced | yes | 30K | 62.9 | 318 (173) | 65942 | 10107 | 13.3 |
| 13 | balanced | yes | 130K | 62.8 | 1317 (693) | 69315 | 9772 | 12.4 |
| 14 | balanced | no | 30K | 72.2 | 0 (0) | 66061 | 11450 | 14.8 |
| 14 | balanced | no | 130K | 60.7 | 969 (529) | 77970 | 10130 | 11.5 |
| 15 | work | yes | 30K | 61.0 | 225 (122) | 61575 | 12653 | 17.0 |
| 15 | work | yes | 130K | 60.9 | 1149 (633) | 66397 | 11519 | 14.8 |
| 16 | work | no | 30K | 70.7 | 0 (0) | 64152 | 12749 | 16.6 |
| 16 | work | no | 130K | 68.5 | 310 (168) | 63932 | 11679 | 15.4 |
| 17 | balanced | yes | 30K | 60.0 | 706 (386) | 69291 | 10358 | 13.0 |
| 17 | balanced | yes | 130K | 65.3 | 2105 (1160) | 64853 | 9361 | 12.6 |
| 18 | balanced | no | 30K | 73.5 | 0 (0) | 64980 | 9924 | 13.2 |
| 18 | balanced | no | 130K | 64.5 | 1046 (567) | 70530 | 10097 | 12.5 |
| 19 | work | yes | 30K | 62.6 | 573 (311) | 61117 | 12618 | 17.1 |
| 19 | work | yes | 130K | 56.9 | 2545 (1362) | 68119 | 12365 | 15.4 |

## R4 and R5 on the merged tree (plan, written before the run)

Arms: A = `eca4a0ea` (main before PR 45), B = `17ce76bf` (main with PR 45 and the YaRN table fix of #71, a no-op with YaRN off).
One exclusive queue job after the R8 rerun, with `tools/quiet_check.py` and `tools/hw_report.py` inside the job before and after
each block. Active tooling: `TONA_DESKTOP_GUARD=off`; R4 sets `TONA_DETERMINISTIC=1` on both arms; no profiler, no `TONA_DIAG`.

| Block | Command | Size | Duration |
|---|---|---|---|
| R4 bit-exact | `ab.py --workload mid,long --env TONA_DETERMINISTIC=1 --fixed-rounds --max-rounds 2 --min-rounds 2` | 2 rounds is the least `ab.py` allows; 30K and 130K requests in one server start per arm | about 8 min (4.0 min per round by `ab_plan`) |
| R5 | `ab.py --workload short,mid,long`, 2 to 6 rounds, `ab.py` stops when decided | `short` (2K, 400 tokens, text and write), `mid` (30K), `long` (130K): the set the rules name for a change of KV and the memory path | 9 to 27 min (4.5 min per round) |
| R5 `set` | `ab.py --workload set` | the bench set at `--ctx 32768` | 15 to 44 min (7.3 min per round, 2 to 6 rounds): sized apart, not in this job |

Decisions. R4: both arms give the same text per request and equal to `bench/sha.toml` (`"30000"` and `"130000"`), else the change is
not bit-exact and the cause is found before anything else (the prompt cache and stash code changed in PR 45). R5: B against A
inside the margin below, else a finding. Expectation: **prefill** and **decode** -2 to +2 % (the default `balanced` keeps the reference reserves, device code identical);
source: the R5 `ctx` result above (7 of 8 metrics inside) and `bench/noise.toml` (decode at 2K 0.23 %, 30K 0.28 %, 130K 0.42 %,
**prefill** at 130K 0.02 % standard deviation of the paired difference). `ab.py` decides on **decode** at 2K, 30K and 130K and on
**prefill** at 30K and 130K (`--primary`). The **prefill** at 2K has no A/A noise record and was bimodal (+-25 % per round) in the
`ctx` run, so it is reported and not judged.

### R4 and R5 on the merged tree: results

A = `eca4a0ea`, B = engine of `17ce76bf` (build `v0.1.0-33-g507f0699`, no change under `engine/` against `17ce76bf`). Same machine
state in all three blocks (quiet check before and after inside the job: warnings only, 1.9 GiB of 15.9 GiB VRAM held by others,
swapping 0 to 117 pages/s, 0.6 to 1.1 % other CPU, 5.6 to 5.8 GiB swap in use, 53.8 GiB RAM available).

**R4 (`TONA_DETERMINISTIC=1`, `mid` and `long`, 2 rounds, 8.5 min): pass.** Output SHA equal between A and B, stable in both rounds,
and equal to `bench/sha.toml`: 30000 `ee58880d3f5b558f`, 130000 `7d2996546076d1b0`. Expert hits and misses and tokens per pass equal in
both arms. Speed (not judged in this block, band -10 to +10 %): **prefill** 30K +4.11 % [+4.00, +4.22] (both rounds, AB and BA: +4.20 and
+4.01 %), **decode** 30K +0.43 %, **prefill** 130K -0.09 %, **decode** 130K +0.55 %. The 30K **prefill** gain appears only in this
deterministic block: the default-mode R5 below has +0.06 % at 30K. Two rounds cannot say whether it is real; not examined further.

**R5 `short`, `mid`, `long` (6 rounds, 21 min; undecided at the 0.5 % margin for every metric, `ab.py` ran all 6): pass.** Answer SHA and
expert counters equal between A and B in every round.

| Metric (B against A) | A median | B median | B vs A, mean [95 % CI] | Verdict (-2 to +2 %) |
|---|---|---|---|---|
| **decode** 2K text | 76.1 | 76.0 | -0.26 % [-1.06, +0.55] | inside |
| **decode** 2K write | 128.7 | 128.6 | -0.07 % [-0.77, +0.62] | inside |
| **decode** 30K | 69.0 | 68.9 | -0.49 % [-1.29, +0.30] | inside |
| **decode** 130K | 66.7 | 66.7 | +0.13 % [-0.61, +0.86] | inside |
| **prefill** 30K | 1947.7 | 1955.7 | +0.06 % [-1.33, +1.44] | inside |
| **prefill** 130K | 1876.9 | 1876.8 | -0.03 % [-0.32, +0.27] | inside |
| **prefill** 2K text (reported, not judged) | 1454.1 | 1452.6 | -0.18 % [-0.59, +0.23] | inside |
| **prefill** 2K write (reported, not judged) | 1709.1 | 1702.4 | +4.22 % [-8.37, +16.80] | outside by one round |

The 2K write **prefill** has one low round of A (1332.9 tok/s, round 1, +27 % for B); the other five rounds of B against A are -2.4 to
+0.5 %. This is the bimodal 2K prefill of the `ctx` block above, in the arm that happened to be A.

**R5 `set` (bench set at `--ctx 32768`, 6 rounds, 13.7 min): pass.** **decode** code 93.2 (A) and 93.6 (B) tok/s, +0.35 % [-1.13, +1.83];
**decode** text 67.7 and 67.8 tok/s, +0.33 % [-1.31, +1.97]; both inside -2 to +2 %, undecided at the 0.5 % margin (per-round
differences -1.9 to +1.9 %, no order effect).

## Open questions

**1. The 2K prefill has two speeds.** Both arms, both `--ctx`, both prompt kinds: the 2K-token prompt prefills at about 1,700 to 1,770
tok/s (write) or 1,480 to 1,490 tok/s (text) in most rounds and at 1,120 to 1,460 tok/s in some. Numbers per arm and round:

| Block | Prompt | A rounds (tok/s) | B rounds (tok/s) |
|---|---|---|---|
| `ctx` 140000 | write | 1726, 1379, 1458, 1765, 1689, 1772 | 1487, 1687, 1685, 1683, 1730, 1595 |
| `ctx` 262144 | write | 1430, 1756, 1766, 1219, 1141, 1240 | 1750, 1308, 1698, 1678, 1257, 1394 |
| `ctx` 262144 | text | 1402, 1431, 1120, 1481, 1482, 1485 | 1413, 1448, 1465, 1181, 1478, 1481 |
| R5 (`short`) | write | 1333, 1701, 1737, 1722, 1709, 1709 | 1699, 1696, 1742, 1730, 1667, 1706 |
| R5 (`short`) | text | 1447, 1442, 1464, 1452, 1456, 1456 | 1439, 1435, 1465, 1456, 1449, 1458 |

The B-against-A difference per round swings from -25 % to +38 % in `ctx` and is within -2.4 to +0.5 % in R5 except one low A round (+27 %).
The `ctx` block ran after a long queue of other jobs, R5 on a machine with 0.6 to 1.1 % other CPU; the spread is larger in the first. The
cause is not known (candidates not examined: the CPU frequency or the other jobs on the host between the starts, the first request after a
start, page-cache state of the model). It matters because it hides a 2 % effect on the 2K **prefill** in every A/B run; `ab.py` has no A/A noise
record for it (`bench/noise.toml` has none), so the 2K **prefill** is reported and not judged. A series of A/A rounds (one build, both arms) of
the `short` workload would give the record.

**2. The 30K **prefill** in deterministic mode (checked, closed as a state of the R4 run; one new open point).** In R4 B was +4.11 % [+4.00, +4.22]
faster than A at 30K (rounds +4.20 and +4.01 %). Check: `ab.py --workload server --targets 30000:8`, one build against itself, arm A with
`TONA_DETERMINISTIC=1`, arm B default, 6 rounds each (52 s per round, 5.6 min per build; quiet check before and after inside the job: warnings only,
1.9 GiB VRAM held by others):

| Build | **prefill** 30K det (median, tok/s) | default | default vs det |
|---|---|---|---|
| B (engine of `17ce76bf`) | 2017.4 (2011.2 to 2024.0) | 2016.1 (2009.8 to 2022.9) | -0.06 % [-0.55, +0.44], equal |
| A (`eca4a0ea`) | 2023.2 (2021.4 to 2024.1) | 2022.0 (2014.0 to 2024.0) | -0.12 % [-0.66, +0.42] |

Deterministic mode does not change the 30K **prefill** in either build, and A and B prefill alike (2023 and 2017 tok/s, -0.3 %). The A arm of R4
(1937 tok/s, rounds 1930.6 and 1943.5) was 4 % lower than A here and in R5 (1948 to 1963), in both rounds: the +4.1 % is a slow state of the
A arm during that block, not a change of B. The change list was not bisected (step 2 of the check was not needed). Cause of the slow A state: not known.

Open point from the same runs: the **decode** over 8 tokens (not a decode measurement; reported because it differs between builds). B default 56.1
(55.5 to 59.7), B det 64.5 (59.0 to 65.6): -9.4 % [-16.9, -2.0], B slower in 5 of 6 rounds. A default 64.7 (58.5 to 65.6) and A det 64.6: equal.
The 200-token **decode** at 30K of R5 shows -0.49 % [-1.29, +0.30] and the R4 det run +0.43 %, so the 200-token rates do not carry this; the 8-token rate
includes the draft start of a fresh sequence, in default mode with up to 7 drafts (3 in deterministic mode). Not examined; a run of the same
check with 32 and 64 tokens would show whether the first tokens of B in default mode are slower.

## Early decode after a 2K and a 30K prompt (A = `eca4a0ea`, B = engine of `17ce76bf`, default mode)

Plan: `ab.py --workload server --targets 2000,30000 --decode-tokens N` for N = 8, 32, 64 (one run each, so the metric names do not collide),
2 to 6 rounds, `--primary decode`, expectation **decode** -5 to +5 %, **prefill** -2 to +2 %; 1.3 min per round, 8 to 23 min for the three. Source:
the 8-token **decode** of the deterministic-mode check (open question 2), where B in default mode was 13 % slower than A. Quiet check before and after
inside the job: warnings only (1.9 GiB VRAM held by others, swapping 0 to 5 pages/s). `ab.py` ran all 6 rounds for every N (undecided at the 0.5 % margin).

| Decoded tokens | Prompt | A median (tok/s) | B median | B vs A, mean [95 % CI] | Verdict (-5 to +5 %) |
|---|---|---|---|---|---|
| 8 | 2K | 52.3 | 51.7 | -1.63 % [-3.76, +0.50] | inside |
| 8 | 30K | 52.3 | 53.0 | +1.61 % [-0.66, +3.89] | inside |
| 32 | 2K | 68.1 | 68.5 | +0.49 % [-1.45, +2.42] | inside |
| 32 | 30K | 50.1 | 50.2 | +0.98 % [-1.90, +3.87] | inside |
| 64 | 2K | 71.0 | 71.0 | -0.02 % [-0.60, +0.56] | inside |
| 64 | 30K | 64.7 | 64.7 | -0.01 % [-0.59, +0.58] | inside |

**Prefill** at 2K and 30K: -0.8 to +1.8 %, all inside; the 2K **prefill** has the low round again (A 1227 tok/s in round 1 of N = 8). Per-round
differences of **decode** reach -3.9 % (2K, N = 8, rounds 5 and 6) and +6.0 % (30K, N = 32, round 5), without a sign that holds across rounds.

B is not slower in the first tokens: the -13 % of the deterministic-mode check does not appear here. The two protocols differ: the check had
the 30K prompt as the **first** request of each server start and no 2K request before it; here a 2K request precedes the 30K one. In the
check, A in default mode was as fast as A in deterministic mode (64.7 against 64.6), while B in default mode was slower than B in deterministic mode (56.1 against 64.5),
so the difference sits in one build and one mode. Not yet separated: the 30K prompt as the first request of a server, B default against A default. That was run
next (`--targets 30000:8`, 6 rounds, 52 s each, quiet check before and after inside the job: warnings only):

| Metric (30K as the first request after a start, 8 tokens) | A median | B median | B vs A, mean [95 % CI] | Verdict |
|---|---|---|---|---|
| **prefill** | 2023.6 | 2023.4 | -0.00 % [-0.50, +0.50] | equal |
| **decode** | 65.5 (62.7 to 65.6) | 65.5 (61.5 to 65.6) | -0.28 % [-3.97, +3.41] | inside -5 to +5 % |

B is not slower after a start either. The 8-token **decode** has two modes in both builds: about 65.5 tok/s in most rounds and 56 to 62.7 tok/s in some
(A: 62.7 here, 58.7 and 58.5 in the early-decode block, 59.9 and 59.0 in the deterministic-mode check; B: 61.5 here, 55.5 to 59.7 in that check).
In the deterministic-mode check B was in the low mode in five of six rounds, which made the -13 %; the low mode is not a property of B. Cause of the low mode: not known
(open; the 2K **prefill** has a low mode as well, open question 1).

## Against the plan

| Check | Result |
|---|---|
| R7 speed, 4 metrics | inside (+0.14 to +0.64 %) |
| R7 answers and expert counters | equal between A and B |
| R7 needle | 80 of 80 answers identical, McNemar p = 1.0; A at 1M below its band (not the branch) |
| R5 `ctx`, 8 metrics | 7 inside; 2K `write` **prefill** at 262144 outside (+8.88 %, CI -15 to +33): the bimodal 2K **prefill** of both arms (open question 1) |
| R4 bit-exact (merged tree) | SHA equal A = B = `bench/sha.toml`; the +4.1 % 30K **prefill** was a slow A arm in that block (open question 2) |
| R5 `short`, `mid`, `long`, `set` (merged tree) | inside -2 to +2 % (2K `write` **prefill** reported, not judged) |
| R8 `balanced`, `speed` (first run) | met the original criteria |
| R8 `work`: 5.9 s evicted against the 5 s sum | the sum criterion was flaky (`balanced` 1.4 to 5.0 s); replaced by mean below 2.5 s and maximum below 5 s per request; interleaved series: `work` +25 % evicted time, -0.3 to -0.8 % **decode**, 25 % more expert misses from 11 fewer slots: by design, closed |

> Note (#1637): `bench/needle` was changed after this was measured (neutral wording, one independent request per question, larger token limits, outcomes counted apart). Needle hit rates in this file are not comparable with runs of the changed test; the numbers above are unchanged.
