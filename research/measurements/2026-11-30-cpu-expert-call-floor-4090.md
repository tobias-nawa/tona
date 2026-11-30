# Floor of a CPU expert call: fork, barriers, join (RTX 4090 VM, 2026-11-30)

Micro-benchmark outside the engine (libgomp, g++ -O2; the region has the shape of `experts_ffn_fix`: one parallel
region with three `omp for` phases, so fork, two inner barriers, join). 1500 calls per row after 200 warm-up calls,
300 us (or 1000 us) idle between calls, work per item 0 (empty) or about 20 us. Same VM as the other 2026-11-30 files
(26 vCPUs, KVM, steal present); not measured on the PC. No `quiet_check` taken.

Plan: split the 0.19 to 0.27 ms floor of `measure_share` into wake, barriers and join; try a spin before sleeping.
Expectation: the floor comes from the passive wait policy that the engine sets at start (futex wake per barrier).

## Results (call time, median, empty work)

| Policy | 26 threads | 16 threads | 8 threads |
|---|---|---|---|
| passive (the engine's default) | 247 us | 157 us | 55 us |
| active (libgomp spin) | 5.8 us | 4.7 us | 3.0 us |

- Passive at 26 threads, split by per-thread timestamps: last thread enters 40 us after the fork, the join tail after the
  first thread left is 83 us, the rest (about 120 us) is the two inner barriers.
- `GOMP_SPINCOUNT` with the policy unset, empty call, 26 / 16 threads: 0: 220 / 167 us (1 ms gap: 238 / 164); 2000: 41 / 26
  us (1 ms gap: 362 / 26); 20000: 21 / 16 us (1 ms gap: 41 / 26); 100000: 5.8 / 4.7 us (1 ms gap: 6.3 / 4.7); 300000: 6 / 5 us.
- A persistent pool with a futex sleep and no spin: 45 / 30 / 17 us; with a 300 us spin: 9.6 / 5.4 / 1.7 us (own spin
  barrier, only a sketch).
- With work (20 us per item): passive 275 / 156 / 94 us against active 83 / 75 / 54 us, so the floor is paid on top of the work.

## What a fix saves

About 0.24 ms (26 threads), 0.15 ms (16) or 0.05 ms (8) per CPU expert call, at most 40 calls per pass: up to 9.6, 6.1 and
2.0 ms per pass when every layer has CPU misses. A bounded spin (`GOMP_SPINCOUNT` about 100000 with the policy unset)
removes it in this benchmark with no change in the dispatch code.

Risk, not measured here: the passive policy was chosen because spinning team members take the time slices that a
pre-empted member needs (decode 67 to 38 tok/s with 8 competing busy threads,
`2026-11-01-slow-decode.md`), and the stall guard exists for steal with a spinning barrier. A bounded spin has to be
re-checked against both before it replaces passive. Open: reference measurement on the PC.
