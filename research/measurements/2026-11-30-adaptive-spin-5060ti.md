# Adaptive wait for the CPU expert threads on the RTX 5060 Ti host (#100)

Build: branch `feat/adaptive-spin` (`engine/cpu/team_pool.*`, `wait_budget.h`, `wait_class.*`), host CPU AMD EPYC 7742 (Zen 2, 64 cores, 128 threads),
`-DTONA_MARCH=x86-64-v3`. Test overrides on this branch only: `TONA_CPU_WAIT=passive|spin|adaptive`, `TONA_CPU_WAIT_CAP` (us); they go before the merge.

## Plan (microbench, written first)

Scope: `bench_team_pool GAP CALLS`: 3000 timed calls (500 warm-up) of the empty expert call (fork, work-sharing loop dynamic 2, static loop, join:
three barriers) with 8, 16 and 26 threads and a busy gap of GAP microseconds between the calls (the stand-in for a GPU layer), on the pool and on an
OpenMP region doing the same. Rows: pool parked (budget 0), pool spinning with cap 100, 300, 1000, 3000 us at gaps 100, 300, 1000 us, OpenMP passive
(`OMP_WAIT_POLICY=passive`), OpenMP with `GOMP_SPINCOUNT=100000`, and `std::atomic::wait` against a raw futex for the park. Expectation: spin 5 to 11 us
at 8 to 26 threads (source: the 4090 VM floor file, libgomp spin 5.8 / 4.7 / 3.0 us at 26 / 16 / 8 threads), passive 55 to 250 us. No load, no profiler.
One run per cell (3000 calls each), no repetition: this is a floor measurement, the spread is in the order of 1 us; the server runs below repeat.

## Results (microseconds per call, mean of 3000)

Spin budget against the gap (pool in `spin` mode, threads 8 / 16 / 26):

| gap | cap 100 | cap 300 | cap 1000 | cap 3000 | OpenMP spin (`GOMP_SPINCOUNT=100000`) | OpenMP passive |
|---|---|---|---|---|---|---|
| 100 us | 51 at 26 | 5.6 / 9.3 / 10.8 | 5.8 / 10.2 / 10.7 | 5.3 / 9.2 / 11.0 | 5.9 / 9.2 / 11.0 | 52.6 / 81.6 / 134.9 |
| 300 us | 32.7 / 52.3 / 75.9 | 10.5 / 24.0 / 52.6 | 5.6 / 9.4 / 10.7 | 5.7 / 8.9 / 10.4 | 5.7 / 9.1 / 11.1 | 57.5 / 91.6 / 135.8 |
| 1000 us | 33.3 / 60.4 / 80.9 | 33.3 / 52.2 / 76.9 | 11.0 / 31.1 / 52.1 | 5.6 / 9.2 / 10.3 | 5.9 / 9.7 / 10.4 | 86.9 / 100.9 / 152.2 |

Reading: a spinning pool equals libgomp's spin (5.3 to 11 us) as long as the budget exceeds the gap plus the call; when the gap is longer than the budget the
workers have parked and the call costs the wake-up (33 to 81 us). The budget cap has to cover the gap between two expert calls (a GPU layer: 0.2 to 0.55 ms
for Ornith, 0.5 to 1.9 ms for Coder on the 5060 Ti by the pass times 8 to 91 ms over 40 and 48 layers): default cap 2000 us.

Parked pool (budget 0, gap 300 us, threads 8 / 16 / 26): 33.8 / 59.9 / 103.2 us with `std::atomic::wait`, 33.8 / 66.3 / 100.7 us with the raw futex
(the same within the noise: the standard wait adds nothing, no futex branch is kept), OpenMP passive 57.5 / 91.6 / 135.8 us. The parked pool is 25 to 40 % faster than
libgomp's passive wait because the three barriers of a call spin for 30 us before they park (inside a call all threads run and arrive within microseconds); a first
version without that spin cost 75 / 122 / 176 us.

Correctness of the pool path (GPU 1, det=1, passive and adaptive): check-widths (2,3,4,8) 0 positions differ for Coder and Ornith; `--repeat 2` hashes equal the
OpenMP build (Ornith `83e584249555e930` / `5ab8ef49f0470b76`, Coder `342018eabbdc922b` / `ce45b245fd7d8fe2`); unit tests `cpu_wait_budget`, `cpu_wait_class`, `cpu_team_pool`,
`cpu_experts_avx2` pass.

## Plan (server runs, written before the run)

Builds from the same source state (`origin/feat/cuda` plus `origin/feat/cuda-w60`, the share model with `cheap_cpu_call`): base = the OpenMP experts,
adaptive = the pool of this branch (class table decides; the host CPU is the measured Zen 2 row). Arms: P = base, passive (the engine default),
S = base with `GOMP_SPINCOUNT=100000`, A = pool, adaptive. Code workload, det=0, MTP, 1 cold + 5 warm requests per server, Ornith and Coder (`--mtp`).
Block 1 without load: 3 rounds, order rotated per round (P S A, A P S, S A P), 18 servers, about 45 min; 15 warm samples per cell. Block 2 with foreign load
(busy shell loops in `timeout` scopes with explicit cleanup): 68 loops (hardware threads 128 minus the 64 OpenMP threads plus 4) and 128 loops (= hardware
threads), 2 rounds, Ornith all arms, Coder at 128 loops only; about 2 h. Block 3: load starts 30 s into a run (switch time), Ornith, arms P S A.
Expectation (sources: 2026-11-29-cuda-5060ti-promote-ornith-coder.md): A equals S without load (Ornith +4 % over P, Coder 0 %) within 1 %; with load
A equals P within spread (Ornith 82.8 at 64 loops and 22.4 at 128 for P; S 64.6 and 13.7); the switch to parked takes some ms after the load starts.
Active tooling: none besides the test overrides (unset: the class table decides); quiet check before and after each block.

## Note on the controller version

The server runs of blocks 1 to 3 on this host (builds `cd72d445`) measure the first controller: calm in park mode meant a wake-up latency of at most 100 us. A
parked team of 26 threads on the 4090 host wakes in about 250 us, so there the pool never opened on a quiet machine (Coder MTP, no load: passive 204.6, spin
213.6, adaptive 204.8). The next commit makes the calm and loaded limits follow the lowest wake-up latency seen (calm up to twice that plus 50 us, load above
six times it) and adds `TeamPool::force_mode(Spin|Passive|Adaptive)` and `spinning()` for the calibration of the share model. This host did open the pool
(Ornith adaptive 178.1 against spin 180.7), the 64 threads of the EPYC wake faster than the limit; the runs of the new controller follow.
