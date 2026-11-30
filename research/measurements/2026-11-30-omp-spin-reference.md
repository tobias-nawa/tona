# Bounded OpenMP spin against the passive policy on the reference (#45)

## Question and decision

`2026-11-30-cpu-expert-call-floor-4090.md` (VM) measured a floor of about 250 us per CPU expert call at 26 threads under the engine's
passive OpenMP policy and about 6 us with `GOMP_SPINCOUNT=100000`. On the reference (RX 9060 XT, 16 team threads) a CPU expert call is
up to 0.16 ms at 16 threads, at most 40 calls per pass, so up to 6 ms of a pass of about 45 ms (3 tokens per pass at 66 tok/s). Does a
bounded spin speed up reference decode without hurting it when other work runs?

| Outcome | Decision |
|---|---|
| decode gain of 2 % or more without load, and no loss beyond 2 % at 8, 20 and 32 foreign busy threads | propose the bounded spin as the default (own ticket; repeat the 2026-11-01 reproduction on that state) |
| gain, but a drop under load | a smaller spin value (20000), measured under load |
| no gain | close |

Where the policy is set: `engine/backend/runtime_env.h` (`set_defaults`, first statement of `main`, restart through `execv`) sets
`OMP_WAIT_POLICY=passive` only if neither `OMP_WAIT_POLICY` nor `GOMP_SPINCOUNT` is set, so `GOMP_SPINCOUNT=100000` in the server environment
selects the spin (libgomp default policy, bounded by the count). The passive policy was chosen in `2026-11-01-slow-decode.md`: with a spinning
default, 8 foreign busy threads on 12 hardware threads (6 team threads) cut the decode from 67 to 38 tok/s.

## Plan (written before the run)

One exclusive queue job, `ab.py` with A = the main build (passive, as shipped), B = the same build with `GOMP_SPINCOUNT=100000`
(`--b-env`). Block 1 without load: `short` and `mid`, 2 to 6 rounds, 1.8 min per round (3.6 to 11 min). Block 2 with a foreign load: `mid`,
2 to 4 rounds, 1.3 min per round, with 8, 20 and 32 busy processes (a small script, each process `while True: pass`, started in an own
`systemd-run --user --scope` with `RuntimeMaxSec`, ended after each block): 16 team threads on 32 hardware threads are not oversubscribed at 8
(24 busy) and are at 20 (36) and 32 (48). Expectation: decode +1 to +10 % without load (source: the VM floor times the calls per pass above),
**prefill** -2 to +2 %; at 8 busy threads no change; the 2026-11-01 measurement predicts a collapse of a spinning team once the machine is
oversubscribed. Active tooling: `GOMP_SPINCOUNT` in arm B, no profiler, `TONA_DESKTOP_GUARD=off`. Quiet check and hardware report inside the
job before and after every block; with the load the check warns on purpose.

## Results

Build: engine of `17ce76bf` (clean). Quiet check before the unloaded block: warnings only (1.9 GiB of 15.9 GiB VRAM held by others, swapping
1 page/s). Under load the load average reached 10.6 (8 busy, after the first load block) and 36.3 (after 32 busy).
Answer SHA and the expert hits and misses per request equal between A and B in the unloaded block (30K: 67,822 hits and 10,547 misses in
both arms; one round of the 2K request differs by 423 hits/misses in B, a count, not a text).

**Without load (6 rounds, `short` and `mid`):**

| Metric (B against A) | A median | B median | B vs A, mean [95 % CI] | Expectation |
|---|---|---|---|---|
| **decode** 2K text | 76.0 | 76.4 | +0.41 % [-0.35, +1.17] | +1 to +10 %: outside (below) |
| **decode** 2K write | 128.7 | 128.4 | -0.35 % [-1.13, +0.42] | outside (below) |
| **decode** 30K | 68.9 | 69.2 | +0.24 % [-0.42, +0.90] | outside (below) |
| **prefill** 2K text | 1473.8 | 1471.1 | -0.29 % [-0.78, +0.20] | inside |
| **prefill** 2K write | 1681.8 | 1693.6 | -0.71 % [-12.96, +11.54] | inside (bimodal, not judged) |
| **prefill** 30K | 1969.8 | 1934.6 | -1.45 % [-2.49, -0.40] | inside, `ab.py`: B slower |

**With foreign load (`mid`, 4 rounds each, 30K):**

| Busy foreign processes | A **decode** | B **decode** | B vs A, mean [95 % CI] | **prefill** B vs A |
|---|---|---|---|---|
| 8 (24 of 32 hardware threads busy) | 73.9 | 74.1 | +0.79 % [-0.41, +2.00] | +0.49 % |
| 20 (36 busy on 32) | 70.4 | 48.6 | **-31.08 %** [-33.20, -28.95] | -0.18 % |
| 32 (48 busy on 32) | 41.1 | 31.7 | **-21.88 %** [-26.93, -16.83] | +0.06 % |

(The decode at 8 busy is higher than the unloaded 69 tok/s in both arms: the load changes the machine state; both arms see it.)

## Verdict

Outcome 3: **no gain, closed.** The bounded spin gives +0.24 to +0.41 % **decode** (confidence intervals contain 0) where +1 to +10 % was expected, a
-1.45 % lower 30K **prefill**, and it costs 22 to 31 % **decode** as soon as the machine is oversubscribed (20 and 32 busy threads), where the
passive policy loses 0 % at 20 and 42 % at 32 (A: 70.4 and 41.1 tok/s). The passive policy stays. The follow-up with a smaller spin count
is not started: it needs a gain without load to pay for it, and none is there.

## Why the gain is so small: the CPU experts overlap the GPU (measured)

`TONA_DECODE_DIAG=1` (existing counters of the server log: CPU experts per pass, CPU time, wait time of the host thread) with the same A (passive) and B (`GOMP_SPINCOUNT=100000`)
arms, `short` and `mid`, 2 fixed rounds (3.4 min, engine of `17ce76bf`, quiet check inside the job: warnings only, 1.9 GiB VRAM held by others). There is no counter of
calls; `cpu_experts` counts experts, and one call is made per layer with CPU misses, so the calls per pass are at most the number of layers with CPU experts and
fewer than the experts. Per pass (mean of the two rounds; the two A rounds and the two B rounds agree within 0.1 ms):

| Request | CPU experts per pass | CPU time per pass, passive | CPU time per pass, spin | host wait per pass, passive | host wait per pass, spin | pass time, passive | pass time, spin |
|---|---|---|---|---|---|---|---|
| 2K text, 400 tokens | 144 | 9.4 ms | 6.5 ms | 28.6 ms | 31.2 ms | 47.2 ms | 46.3 ms |
| 2K write, 400 tokens | 330 | 20.3 ms | 15.2 ms | 34.4 ms | 40.0 ms | 60.6 ms | 60.6 ms |
| 30K text, 200 tokens | 113 | 7.5 ms | 5.1 ms | 29.0 ms | 31.2 ms | 45.2 ms | 44.5 ms |

The spin does shorten the CPU work of a pass by 2.4 to 5.2 ms (a third), as the VM floor says. The pass time falls by 0 to 0.9 ms only, because the host wait grows by
2.2 to 5.6 ms, as much as the CPU time falls: the CPU experts run beside the GPU work, which is the limit (the planner puts the misses on the CPU only
where they hide behind the GPU). A faster CPU call moves time from "cpu" to "wait", not out of the pass. This is why the bounded spin gives +0.2 to +0.4 % and not the
2 to 13 % that the floor times the calls suggested.

## Open questions

- The passive policy itself loses 40 % decode at 32 busy foreign processes (A: 41.1 tok/s against about 70 without load; 20 busy processes: 70.4, no loss; 8: 73.9). This is the case of
  running Tona beside other work that fills the machine. The 2026-11-01 fix (passive plus a planner that follows a slow CPU) was measured on the 9600X (12 hardware threads) up to 12 busy loops;
  on this CPU (32 hardware threads) the range above 20 busy processes is not measured further (24, 28, 32 busy; with `IE_PLAN=gpu`-like behaviour of the planner as a comparison).
- `cpu_experts` of the request logs is the only counter; a count of calls per pass (`experts_ffn_fix` entries) was not taken.
