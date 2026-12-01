# Coder prefill after a 2K prompt: the two states (#153)

## Question

Prefill@2000 of the Coder (IQ1_M, MTP drafter, ctx 262144, `ab.py` workload `server`) sits at 1,083 to 1,212 tok/s
in most starts and at 1,435 to 1,490 tok/s in some (about +25 %), in both arms and in A/A. Decode in the same
starts is stable. What is the fast state, and can the engine stay in it?

## Evidence so far (read-only, R5 runs of 2026-11-30/12-01)

Per-start server logs of `r5-server` (13 starts), `r5s` (9), `r5k` (17) under `work/ab/` of the Coder vision work:

- The start configuration is identical in fast and slow starts: 81 or 83 expert slots per layer, 3.6 GB of the pinned
  experts registered as userptr, 25.1 GB pinned, VRAM 13.50 or 13.69 GB, 8.25 GB of page cache released. So slot count
  and pinned memory (the fast mode of 2026-11-12 had 83 slots and 0.7 GB userptr, see
  `2026-11-12-prefill-bimodal.md`) do not separate the states here.
- The share of the userptr memory on huge pages differs from start to start (1.5 to 3.5 of 3.6 GB) but does not
  separate them either: fast starts have 2.2 to 2.3 GB in `r5-server` and 3.5 GB in `r5s`.
- The server's own timing is 1.3 s (fast) against 1.6 to 1.8 s (slow) for the same 1,934 tokens: the prompt computes
  0.4 s faster, there is no difference in the lines the server writes.
- The deterministic expert counters of the 2K request are equal in all starts (hits 133,631, misses 19,218 over the
  request), so the expert cache and the profile are not the difference (as in 2026-11-12).
- Fast starts come in runs (`r5-server`: starts 2, 9, 10, 12, 13 of 13; `r5s`: start 2 of 9; `r5k`: starts 3 and 5), and in
  four of the six fast starts the decode rate of the same start is lower (68.2 to 72.0 against 75.6 to 76.8 tok/s).
- 2026-11-12 found (result 2) that the first prefill after 0.5 s of idle runs about 550 ms at 1.8 GHz and 80 W
  before the clock is at 3.1 GHz: about 190 ms, 0.19 s of the 0.4 s here. Result 3 found that the number of HIP queues
  moves the prefill by 7 to 9 %; the engine now creates two spacer streams by default (`TONA_QUEUE_SPACERS=2`).

## Hypotheses

- H1, clock: in fast starts the GPU clock is already high when the prefill begins (or ramps earlier), because something
  else (the desktop, the previous server's shutdown, the page-cache release) kept the GPU busy until just before the
  request. Prediction: the clock trace of the 1 s before the request differs between fast and slow starts (high at
  the request start in fast starts), and the whole difference of 0.4 s is in the first 0.5 to 1 s.
- H2, queues: the firmware assigns the HW queues differently per start (result 3). Prediction: the clock traces are
  equal in fast and slow starts; the difference is a constant factor over the whole prefill.

## Plan (written before the run)

- Scope: `ab.py --workload server --targets 2000:200 --ctx 262144`, build `work/build/engine` of the Coder vision work
  as both arms (A/A), 12 rounds fixed, so 24 starts, exclusive, through the queue. A sampler (outside the engine,
  20 ms) writes GPU clock, power, busy percentage, VRAM and GTT use to a CSV with the epoch time; the request time of
  each start is the `Request:` line of its server log minus decode and prefill seconds.
- Size: one start is about 11 s load, 1.5 s prefill, 200 decode tokens at about 70 tok/s (3 s), stop about 5 s: 25 s;
  24 starts plus the discarded warm-up start: about 11 minutes. 22 % of 36 earlier starts were fast (8 of 36); with
  24 starts P(no fast start) = 0.78^24 = 0.3 %, and the expected number is 5 (a trace for each state; no
  significance claim, the question is which of H1 and H2 the traces fit).
- Expectation: prefill@2000 1,100 to 1,200 tok/s in slow and 1,430 to 1,490 in fast starts, fast share 10 to 35 % of
  the starts, decode 70 to 77 tok/s, expert counters equal in every start. A start outside those numbers is a finding.
- Decision: H1 holds if the clock at request start separates fast from slow starts: next step is a test of
  `TONA_CLOCK_HOLD` on the first request (the hold exists, `server/hold_controller.h`). H2 holds if the traces are
  equal: next step is `rocprofv3` of a fast and a slow start (kernel time and gaps), then the queue assignment. Neither:
  the cause is outside GPU clock and queues (CPU expert path: thread placement, page cache), and the next run logs those.
- Active tooling: `TONA_EXPERT_PROFILE` and `ROCR_VISIBLE_DEVICES=0` as `ab.py` sets them; no other `TONA_*`; the sampler
  reads sysfs only.

## Result of run 1 (A/A, 24 starts and the discarded warm-up, 7.8 min)

Test conditions: `tools/hw_report.py` and `tools/quiet_check.py` before and after were taken by the job (outputs next to
the run files, not copied here). Build of the Coder vision work as both arms, `ab.py` workload server 2000:200, ctx 262144.

- Fast starts appeared: prefill@2000 1,429 (round 9), 1,279 (round 10) and 1,258 tok/s (round 8) against 1,049 to 1,191
  (median about 1,110) in the other 21 starts. So 3 of 24 starts are fast (12.5 %, plan: 10 to 35 %) and the rates are
  lower than planned for the slow state (plan 1,100 to 1,200: met) and for the fast state (plan 1,430 to 1,490: only
  1 of 3, the other two are intermediate). Decode 69.5 to 72.6 tok/s in all starts (plan 70 to 77: met), no difference
  between fast and slow starts (the lower decode of the fast R5 starts did not show up).
- The sampler (20 ms) separates the states: the prefill starts where the power rises above 70 W; the clock then stays at
  1.8 GHz for the whole prefill in the slow starts and is at about 3.1 GHz from 0.9 s on in the fast ones.

| Start group | prefill (server) | time to first sample >= 2.9 GHz | mean GPU busy during the prefill | mean power |
|---|---:|---:|---:|---:|
| fast (starts 18, 21, 22) | 1.4 to 1.5 s | 0.87 to 0.95 s | 91 to 99 % | 101 to 109 W |
| warm-up start 1 | 1.6 s | 0.87 s | 99 % | 114 W |
| start 11 (intermediate) | 1.7 s | 1.26 s | 95 % | 96 W |
| the other 19 starts | 1.6 to 1.8 s | 1.57 s or later (2 starts: never inside the prefill) | 84 to 91 % | 76 to 83 W |

- The clock at the request start does not separate the states: in the first 0.5 s of the prefill every start runs at
  1.81 GHz (idle clock before: 1.85 GHz in 21 starts, 1.07 to 1.44 GHz in 4 starts, fast and slow among them). So the
  first part of H1 (clock high at the request start) is wrong. What separates them is the ramp **during** the prefill:
  the firmware raises the clock to 3.1 GHz after about 0.9 s of work in the fast starts and only after about 1.6 s (or
  not within the prefill) in the slow ones, and the slow starts show the GPU busy 84 to 91 % of the time against 91 to
  99 %. Reading (not yet shown): the firmware ramps from the busy fraction (2026-11-16-clock-ramp.md); a prefill whose
  GPU stalls a little more often (12 % idle gaps) does not cross the ramp threshold in time and runs the whole 1.7 s at
  1.8 GHz. H2 (queue assignment) is not needed to explain it: the kernel work per second is the same, the clock differs.
- 0.4 s of 1.7 s is 25 %: the same as the observed jump, with the clock at 3.1 GHz for only the last 0.5 to 0.8 s in the
  fast starts. A prefill that ran at 3.1 GHz throughout would be much faster than the fast state (older runs on this PC,
  second request of a start after 0.5 s idle: +18 %).

## Decision and next run

H1 in its first form is rejected, H2 is not needed; the open question is why the slow starts have 12 % GPU idle in the
prefill (H3: the CPU expert path or the host-side steps wait on something that varies from start to start). Run 2 asks it
with the engine's own timers instead of a guess:

- Plan: the same 12 A/A rounds (24 starts, about 8 minutes, exclusive) with `TONA_PF_DEBUG=1` and `TONA_DECODE_DIAG=1` on both
  arms (they only log), and the same sampler. Size: the fast share is 12.5 %, so with 24 starts P(no fast start) =
  0.875^24 = 4 %, expected 3; if fewer than 2 fast starts appear, the run is repeated once (a second 8 minutes) before
  any conclusion.
- Expectation: the phase times of the prefill (per layer group, wait for the CPU experts, host steps) of the fast starts
  are shorter by about 0.4 s in total, spread over the whole prefill if the cause is the clock and concentrated in a phase
  if the cause is a stall; the idle share of the fast starts is under 9 %, of the slow starts 9 to 16 %.
- Active tooling: `TONA_PF_DEBUG=1`, `TONA_DECODE_DIAG=1`, the sampler (sysfs only), `TONA_EXPERT_PROFILE` and
  `ROCR_VISIBLE_DEVICES=0` as `ab.py` sets them.
- Decision: a phase that is slower in the slow starts by about 0.4 s names the stall and the fix is in that phase; if the
  time is spread evenly, only the clock ramp explains it and the next test is a hold or a pre-ramp that starts with the
  first request of a session (`server/hold_controller.h` starts only after pauses were seen).

## Result of run 2 (A/A with `TONA_PF_DEBUG=1`, `TONA_DECODE_DIAG=1`, 24 starts, 8.0 min)

- Exit code 3 of the job is the exit code of its last command, `tools/quiet_check.py --compare`: the load changed
  between before and after (after: load average 8.35, 1.4 GiB VRAM held by others), verdict "DISTURBED, repeat or mark
  the run". `ab.py` itself ended cleanly: 12 rounds, the output SHAs of both arms equal in every round (`c84123c5356cbe1b`).
  The run is marked as disturbed: rounds 1 and 3 have a decode rate of 63 to 65 tok/s (other rounds 70 to 72), so the decode
  figures of those rounds are not comparable; the prefill states below do not depend on them.
- Fast starts: 6 of 24 start in a prefill of 1,279 to 1,354 ms (engine's own timer, 1,933 tokens: 1,430 to 1,510
  tok/s), two more are intermediate (1,514 and 1,527 ms), 16 take 1,610 to 1,755 ms (1,100 to 1,200 tok/s). With run 1:
  9 of 48 starts are fast (19 %, plan: 10 to 35 %).
- The engine counters are the same in all starts: hits 68,986, misses 11,234, CPU experts 7,531 to 7,573 (0.5 %
  spread), fills, the CPU time (494 to 518 ms) and the wait of the passes. 334 extra slots are given up in every start.
  The prefill phases printed by the debug lines are therefore equal; no phase is slower in the slow starts. The
  expectation "a phase that is slower by 0.4 s" is not met: the difference is not a stall the engine counts.
- The clock trace again separates the states (the prefill start is the power rise above 70 W): the 6 fast starts have the
  GPU 99 to 100 % busy, reach 2.9 GHz after 0.85 to 0.88 s (mean 2.4 GHz); the slow starts are 82 to 94 % busy, reach
  2.9 GHz after 1.41 to 1.62 s (one never) and have a mean of 1.73 to 2.10 GHz. Start 2 (1,514 ms; 1.29 s) and 11 (1,527 ms;
  1.51 s) lie between them. The prefill time follows the time of the clock ramp.
- Reading: with equal engine work the prefill is 0.3 to 0.4 s shorter when the firmware raises the clock after 0.9 s
  instead of after 1.5 s or later. What is **not shown**: why the ramp comes at one time or the other. The GPU busy figure
  is higher in the fast starts, but it is the firmware's own metric (the same one it ramps on), so it can be the
  reason or the result. The engine does not control the ramp: a spin kernel started with the prefill did not move it
  (2026-11-12-prefill-bimodal.md, result 2), and the session hold (`server/hold_controller.h`) starts only after pauses
  were seen, so it does not exist at the first request of a server start.

## Decision (corrected)

H3 (a stall in the engine's CPU path) is rejected for the prefill: counters and phases are equal. The state is the
firmware's clock ramp (0.9 s or 1.5 s and later). The earlier decision "not worth engine code" is withdrawn: 81 % of
the starts are slow by about 0.35 s on a prefill of about 1.6 s, so a start that is always fast is about +20 % on the
prefill of a 2K prompt and on the time to first token of every short agent turn, far above the 2 % bar, and a measured
gain is not dropped at the first try. Next: step 1 (does the existing hold, which exists after pauses were seen, make the
prefill after a pause fast), step 2 (a ramp that works at the first request of a server: at arrival, before the prompt is
tokenized), step 3 (the power cost of each, W and J per request, next to the gain). Warm-holding between requests is a
user setting (off by default, #161); a ramp at the arrival of a request is not idle power.

## Step 1: plan (written before the run)

- Question: after a pause of 8 s (the clock is down again), is the prefill@2000 of a server with `TONA_CLOCK_HOLD=1` fast in
  (nearly) every start, against unset where 19 % are fast? The hold needs 4 observed pauses (`hold_policy.h`, kMinGaps), and
  the pause before request k is counted when request k arrives, so the rule has its 4 pauses at the end of the fifth
  request: each start sends **five** short warm-up requests (300-token prompt, 8 tokens, 8 s pause before each) and,
  after a last pause of 8 s, the measured 2,000-token request (20 tokens). The coordinator's "four" is five here for that
  reason.
- Scope: one-time driver (not in the repository; it uses `scripts/ab_server.py` of the Coder vision work: same build,
  model, drafter and expert profile as the earlier runs, ctx 262144, port 18675) and the sampler of run 1. 10 rounds of
  two starts (off, hold; order alternating) = 20 starts, exclusive, through the queue.
- Size: one start is about 12 s load, 5 x (8 s pause + 0.8 s request) + 8 s + 3 s measured request + 6 s stop = about 75 s;
  20 starts = 25 minutes. Why 10 rounds: the unset arm is fast in about 19 % of the starts (9 of 48), so about 2 of 10;
  if the hold makes all 10 fast, Fisher's exact test gives p = 0.0003, and a result of 6 against 2 (p = 0.17) would mean
  a repeat with more rounds, not a conclusion.
- Expectation: unset: prefill 1,100 to 1,200 tok/s in about 8 of 10 starts and 1,430 to 1,500 in about 2; hold: 1,430 to
  1,500 tok/s in all 10 (source: the prefill time of the fast starts in runs 1 and 2: 1.28 to 1.35 s for 1,933 tokens). The
  hold's cost: 27 W for the length of the hold (about 9.6 s per pause, `hold_policy.h`), about 260 J per request; the sampler
  gives the measured value (energy of the 8 s pauses and of the prefill from the power column).
- Active tooling: `TONA_CLOCK_HOLD=1` in arm hold only; sampler (sysfs only); no debug flags.
- Decision: hold fast in at least 9 of 10 and unset at most 3 of 10: the hold works after pauses; step 2 then asks the same for
  the first request of a start. Otherwise the ramp is not controlled by a spin kernel on a spacer stream and step 2 tests a
  kernel with more blocks (a short burst that fills the GPU).

## Step 2: plan (written before the run): a ramp at the arrival of the first request

- Change (branch `perf/clock-ramp-at-arrival`, `TONA_CLOCK_RAMP=1`, off by default): the hold's spin kernel (one wave
  that sleeps between polls, on a spacer stream, so the queue count stays as it is) starts when a request arrives
  (`Engine::submit`, before the prompt is tokenized) and runs until the server is idle again. It is the first request of
  a server where the hold has no pauses to go on. Unit test `test_hold_controller` (fake clock).
- Question: does the spin during the first prefill bring the clock to 2.9 GHz after about 0.9 s (the fast state) in
  (nearly) every start? 2026-11-12 found that a spin started with the prefill did not move the ramp (`ClockWarm`, one
  block, stream of its own, condition clock below 2.4 GHz); this run tests it again on the Coder, where 81 % of the starts
  ramp late, and keeps the spin running until the request ends.
- Scope: `ab.py --workload server --targets 2000:200 --ctx 262144`, both arms the build of the branch, A without
  and B with `TONA_CLOCK_RAMP=1`, 12 rounds fixed (24 starts, 12 per arm), exclusive, same sampler as run 1. About 8 min.
- Size: the control arm is fast in about 19 % of the starts (9 of 48), so about 2 of 12; if the ramp makes at least
  11 of 12 fast, Fisher's exact test gives p < 0.0001; 7 against 2 (p = 0.1) would be a repeat with more rounds, not a
  conclusion.
- Expectation: control: 1,100 to 1,200 tok/s in about 10 starts, 1,430 to 1,500 in about 2; ramp: 1,430 to 1,500
  tok/s in 11 or 12 starts, time to 2.9 GHz 0.85 to 0.9 s; decode unchanged (70 to 72 tok/s, tolerance 1 %, source: run 1).
  Power: the spin adds about 27 W for the length of the request (about 1.5 s of prefill and 3 s of decode: 120 J); the
  sampler measures the energy of each request (power column over the request) in both arms.
- Active tooling: `TONA_CLOCK_RAMP=1` in arm B only; sampler (sysfs only); no debug flags.
- Decision: ramp fast in at least 11 of 12 and control at most 4 of 12, decode and the output SHA equal: the ramp goes
  forward (default or user setting by its power cost, the energy of the spin is not idle power: it runs only during
  requests). If the clock does not move, the spin kernel is too light for the firmware: next a burst of a kernel
  with one block per compute unit for the first 0.5 s (cost: GPU time of the prefill).

## Step 1: result (hold A/B, 20 starts, exit 0)

Setup as planned (five warm-ups of 353 tokens with 8 s pauses, then the measured request after another 8 s; the prompt was
1,987 tokens, not 2,000). The output SHA of the measured request is equal in all 20 starts (`64eefdb392021006`). The
decode rate of the 20-token request was 60.7 to 65.4 tok/s (lower than in run 1: the machine was not quiet, see below).

| Arm | Prefill after the pause (tok/s) | Starts |
|---|---|---|
| off (`TONA_CLOCK_HOLD` unset) | 1,469 to 1,503 in 7 of 10; 1,327, 1,376, 1,425 in the other 3 | 10 |
| hold (`TONA_CLOCK_HOLD=1`) | 1,754 to 1,799 in 6 of 10; 1,696 in 1; 1,325, 1,374, 1,523 in the other 3 | 10 |

(Lists: off 1,327, 1,469, 1,496, 1,477, 1,494, 1,425, 1,503, 1,376, 1,487, 1,503; hold 1,523, 1,799, 1,754, 1,798, 1,782, 1,325, 1,784, 1,795, 1,374, 1,696.) Medians: off 1,482, hold 1,768 tok/s: **+19.3 % prefill** with the hold, as in 2026-11-12 (+18 %).

- **The slow state of run 1 is not here.** After five requests and a pause of 8 s the control arm prefill is already at
  about 1,490 tok/s, the fast state of the first requests (1,430 to 1,500), in 7 of 10 starts, although the clock was
  idle (0.06 GHz) in the pause. So the slow state of 1,100 to 1,200 tok/s is a property of the **first request of a
  server start**, not of a request after a pause: a late firmware ramp is not what an agent session sees after the first
  turn. The hold adds the +18 % of the ramp that a request after a pause pays.
- Hold, energy (sampler, power column): the clock stays at 3.37 GHz and 49.5 W in the pause against 22.2 W idle (+27.3 W
  as planned); the measured request takes 232 J (162 W for 1.4 s) against 187 J (113 W) without the hold. Per request
  with a pause of 8 s: hold 232 + 8 x 49.5 = 628 J, off 187 + 8 x 22.2 = 365 J: **+263 J per request (+72 %) for +19.3 %
  prefill** (about 0.2 s of a 1.4 s prefill).
- Four hold starts (1, 10, 17, 18) run the measured request at 110 to 153 W and 1,325 to 1,696 tok/s although the
  pause clock was held at 3.37 GHz: the hold stops when the request arrives (`arrival()` stops the spin before the job is
  queued), the GPU then idles for the start of the request, and the clock fell back in these starts. A spin that keeps
  running through the request (`TONA_CLOCK_RAMP`, step 2) has no such gap.
- Quiet check: before and after were taken by the job (`quiet-before.json`, `quiet-after.txt` next to the run files).
  The decode rate of 61 to 65 tok/s, against 70 to 72 in runs 1 and 2, shows that the machine was loaded by other
  programs; the prefill comparison of the arms ran interleaved (off, hold alternating), so the load hits both.

Decision of step 1: the hold works (+19.3 % prefill, +263 J per request after an 8 s pause), but the figure it removes
(the ramp after a pause) is not the 25 % jump of #153: that one is at the first request of a start. Step 2 targets that
request; the energy of the hold stays a user setting (#161).

## Step 2b: plan (written before the run): a warm-up request after the load

Observation to test: the slow state belongs to the first request of a start; after five short requests the same prompt
is fast in 7 of 10 starts without any hold. If the penalty is a one-time init (code objects, page tables, firmware state), one
short request through the full path right after the load removes it for every user and for every `ab.py` start,
at no power cost after the start.

- Scope: the one-time driver of step 1 (5 warm-ups replaced by 0 or 1): arm `cold` (no warm-up, 2 s after ready, then the
  1,987-token request) against arm `warm1` (1 s after ready one request of 353 tokens, 8 tokens, then 2 s, then the same
  measured request). 12 rounds of two starts, alternating order, exclusive, sampler as before. About 35 s per start,
  24 starts: 14 minutes. Why 12 rounds: `cold` is slow in about 81 % of the starts (run 1 and 2: 39 of 48), so about 10 of 12;
  if `warm1` makes at least 11 of 12 fast, Fisher's exact test gives p < 0.0001; 7 against 10 slow would be a repeat.
- Expectation: cold 1,100 to 1,200 tok/s (about 10 starts), 1,430 to 1,500 (about 2); warm1 1,430 to 1,500 in 11 or
  12 starts (source: step 1, off arm after the warm-ups: 1,469 to 1,503). Decode unchanged.
- Decision: warm1 fast in at least 11 of 12 and cold slow in at least 8 of 12: the first-request penalty is a one-time init
  and the engine does a warm-up after the load (the existing API warm-up job with `max_tokens` 0 shows the path); if the ramp
  (step 2) is fast too, the two are compared by power (the warm-up is a one-time cost).
- Note on the records: `ab.py` measures the first request after the start of every server (and its prefill@2000 rates in
  `BENCHMARKS.md` since the rows began), so those 2K prefill rates carry the state of that request: 19 % of the starts
  fast. A change of the state shifts them; rows before and after the change are not comparable without that note.

## Step 2: result (ramp A/B, 24 starts, 22.7 min): the spin through the request is harmful

Job exit 3 is again the exit code of `quiet_check.py --compare` (after the run 1.4 GiB of VRAM were held by others, not
before: "DISTURBED"); `ab.py` ended with 12 rounds. Both arms the build of `perf/clock-ramp-at-arrival`, B with `TONA_CLOCK_RAMP=1`.

| | A (control) | B (`TONA_CLOCK_RAMP=1`) |
|---|---|---|
| prefill@2000 (tok/s, 12 rounds) | 1,135 to 1,212, one 1,392 | 929 to 1,084, one 1,266 (median 953) |
| decode@2000 (tok/s) | 69.4 to 72.6 | **2.6 to 2.7** |
| the whole 200-token request | 2.8 s | **75.4 s** (60 passes, 1.26 s per pass instead of 0.047 s) |

- **The ramp makes it worse, and much worse in decode**: prefill -17.6 % (median 953 against 1,191), decode -96 %. The output
  SHA is equal (the tokens are right, they come slowly). So the plan's expectation (B fast in 11 of 12 starts) is not met, and
  the decision of the plan applies: the one-wave spin is not the way, and in this form it is harmful.
- The sampler shows the spin does not help the clock either: in B the clock reaches 2.9 GHz after 1.53 to 1.58 s (as in
  the slow A starts: 1.55 to 1.59 s), at lower power (74 to 78 W against 82 to 90 W), because the prefill itself runs
  slower (2.0 s against 1.6 s). Three B starts (15, 23, 24) have the fast pattern (0.81 to 1.26 s to 2.9 GHz, 97 to
  105 W) and a prefill of 1.5 to 1.8 s: those are the fast starts of the normal 19 %, not an effect of the spin.
- Why the spin slows the work: not measured. What the data say: every decode pass takes about 1.26 s, about five of the
  250 ms chunks of the spin kernel (`clock_hold_chunk_ticks`); the persistent kernel of a pass and the spin share the GPU,
  and a pass seems to wait for the end of a chunk. That is the reason the hold has always stopped the spin before a request is admitted
  ("Nothing here runs while a request does", `gpu/clock_hold.h`). ungeprueft (unchecked): whether the wait is for CUs
  (the persistent kernel needs all its blocks resident), for the queue, or for the power budget; a test would run the same
  request with the spin chunk at 10 ms (`clock_hold_chunk_ticks`) and look at the pass time.
- Consequence for #153: a spin that runs during the request cannot be the fix. What remains: (a) a spin that stops before the
  prefill kernels start (the hold, +19 %, but only after pauses and only at +263 J per request), (b) a one-time warm-up
  after the load (step 2b, queued), (c) a spin before the first request, started at the end of the load and stopped at the
  arrival (an idle clock hold at the start, a user-visible energy cost for the time the server waits).

### Drop record: `TONA_CLOCK_RAMP` (branch `perf/clock-ramp-at-arrival`, not merged)

Measured: prefill -17.6 %, decode -96 % (a spin through the request). Cause: a pass waits for the 250 ms chunk of the spin
(mechanism not isolated). Cost attacked: not tried with a shorter chunk, because the hold already stops the spin before
a request for this reason (`gpu/clock_hold.h`). Searched again: the 2026-11-12 `ClockWarm` (one block, with the prefill) did not
move the ramp either, and the hold between requests works (step 1). Dropped for #153; the branch stays as the record.

## Step 2b: result (warm-up arm, 24 starts, exit 0): the first-request penalty is a one-time init

Both arms the same build (Coder vision work), output SHA equal in all 24 starts (`64eefdb392021006`); quiet check before and
after: warning -> warning, unchanged (1.4 GiB VRAM held by others in both).

| Arm | prefill of the 1,987-token request (tok/s), sorted | median |
|---|---|---:|
| cold (no warm-up, 2 s after ready) | 1,169 1,177 1,189 1,192 1,200 1,205 1,206 1,215 1,223 1,223 1,225 **1,365** | 1,205 |
| warm1 (one 353-token request 1 s after ready, then 2 s) | 1,345 1,392 1,412 1,416 1,418 1,425 1,431 1,437 1,457 1,462 1,484 1,494 | 1,428 |

- warm1 is in the fast range (1,345 to 1,494) in 12 of 12 starts, cold in the slow range in 11 of 12 (the one at 1,365
  is the usual fast start of about 19 %); the median gain of the first request is **+18.5 %** (1,205 to 1,428). Fisher's exact
  test of 12 of 12 fast against 1 of 12: p < 0.0001. Plan met (warm1 at least 11 of 12 fast, cold at least 8 of 12 slow).
- Reading: a single short request through the full path removes the penalty of the first request; the cause is a one-time
  initialisation (code objects, page tables, firmware state), not the clock hold and not the pause. The warm-up costs
  load time only and no power afterwards.
- Decision: the engine runs a short warm-up (one prefill and one decode step through the full path, not visible to a
  request) after the load and before the server reports ready; the cost in load time is measured next.

## Step 4: plan (written before the runs): the warm-up after the load as the default

Change (branch `perf/warmup-after-load`): after the Generator is built and before the engine thread and the ready flag,
`warm_up()` (`server/warm_up.cpp`) prefills a fixed code-like text (about 350 tokens, no special token) and decodes 8 tokens
through the full path; the conversation stays as an ordinary one that the next request stashes. On by default for the HIP
backends (the only measured), `TONA_WARMUP=0` off, `TONA_WARMUP=1` on for another backend. Unit test of the text and the switch.

- Run A (speed, rule 2): `ab.py --workload server --targets 2000:200 --ctx 262144`, both arms the build of the branch, A with
  `TONA_WARMUP=0`, B default, 12 rounds fixed, exclusive, sampler. About 8 minutes. Size: A is slow in about 81 % of the
  starts and B should be fast in all, so 12 rounds (12 starts per arm) give p < 0.0001 for 11 of 12; the load time of both
  arms is in the server logs ("loaded in"; the warm-up is inside it, and a line "warmup_s" in `/status`).
- Expectation: prefill@2000 A 1,100 to 1,200 (about 10 of 12), B 1,350 to 1,500 in 11 or 12 of 12 (source: step 2b: warm1
  1,345 to 1,494); decode equal (70 to 72 tok/s, tolerance 1 %); load time of B longer by 0.5 to 1.5 s (source: a
  353-token prefill plus 8 tokens in step 1: 0.6 s per short request, plus first-use costs).
- Run B (identity): `ab.py` with `TONA_DETERMINISTIC=1` in both arms, A `TONA_WARMUP=0`, B default, 3 rounds, same targets:
  the output SHA of the first request of every start must be equal in A and B and in every round (a warm-up must not change
  the first request's tokens).
- Active tooling: `TONA_WARMUP=0` in arm A only; `TONA_DETERMINISTIC=1` in run B (both arms); sampler (sysfs only).
- Decision: B fast in at least 11 of 12 starts, decode within 1 %, load time added at most 2 s and SHAs equal: the warm-up
  stays the default for the HIP backends and goes into the pull request; otherwise the cost or the identity is the
  finding.

Addition to the plan of step 4 (before the runs): the warm-up conversation is **discarded** after the 8 tokens
(`Generator::discard_running()`: drafter fed, position back to 0, as the prefill of a new conversation does), so it takes no
stash or prefix slot and nothing a real prompt could continue. Check: the server log of every start of arm B has the line
`warm-up: <s> s, stashed conversations 0`, `/status` reports `warmup_stashed` 0, and the first request's log line says
`new conversation (stashing 0 ms)` as on a server without the warm-up; with `TONA_DETERMINISTIC=1` the output SHA of the
first request is equal in A and B.

## Step 4: result (the warm-up after the load as the default)

Build of `perf/warmup-after-load` in both arms, A `TONA_WARMUP=0`, B default (`ab.py` workload server 2000:200, ctx 262144).
Test conditions: `tools/hw_report.py` and `tools/quiet_check.py` before and after were taken by the job (files next to the
run). Run A (speed) ended with exit 3 = the exit code of `quiet_check.py --compare`: warning -> warning, DISTURBED (after the
run the system swapped 3 pages in 1 s, 1.4 GiB VRAM held by others); the arms alternated (AB, BA), so the disturbance
hits both. Run B (identity, `TONA_DETERMINISTIC=1`) ended with exit 0.

| prefill@2000 (tok/s), 12 rounds | A (`TONA_WARMUP=0`) | B (warm-up) |
|---|---|---|
| per round | 1,018 to 1,150 (median 1,121) | 1,260 to 1,478 (median 1,376) |
| change | | **+22.7 % (median)**; every B round above every A round |

- Plan: B 1,350 to 1,500 tok/s in 11 or 12 of 12 starts. Met in 9 of 12; the other three are 1,260, 1,270 and 1,310 (below
  the planned range, but all above the best A round, 1,150). A is in the slow state in 12 of 12 starts (plan: about 10).
- Decode equal: A 70.4 to 72.4, B 71.3 to 73.0 tok/s (plan 70 to 72, 1 %); every round's output SHA equal in A and B
  (`c84123c5356cbe1b`).
- Load time (server log "loaded in", median over the starts): A 13.5 s, B 14.6 s: **+1.1 s**; the warm-up itself takes 1.25
  to 1.45 s (the log line `warm-up: <s> s`). The plan said +0.5 to 1.5 s: met.
- Stash: every start of arm B logs `warm-up: ... stashed conversations 0`, and the first real request reports
  `new conversation (stashing 0 ms)`, as on a server without the warm-up.
- Identity (run B, deterministic, 3 rounds): the output SHA of the first request is `c04902fcad9c6b14` in A and in B in all
  3 rounds; prefill A 1,072 to 1,132, B 1,408 to 1,431 tok/s (+27 %).
- Decision: the warm-up after the load stays the default for the HIP backends (cost: 1.1 s of load time, no power afterwards);
  the 2K prefill rates in `BENCHMARKS.md` before this row are those of the first request in the slow state.
