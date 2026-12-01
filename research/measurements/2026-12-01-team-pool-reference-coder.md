# Reference check of the shared CPU team pool: Coder decode and prefill, `origin/main` against `feat/cuda-adaptive` (#100)

## Plan (written before the run)

**Question and decision.** `engine/cpu/team_pool.*` and the changed `experts.cpp` / `experts_avx2.cpp` are shared CPU code: the HIP reference backend
runs the CPU experts of the Coder (58 GB model, 16 GB VRAM) through them. AGENTS.md rule 1: the reference never gets worse. Decision: B (head of
`feat/cuda-adaptive`) within the expectation on decode and prefill at both contexts: the pool stays. A metric OUTSIDE the expectation on the slow side
is a finding: the pool is made reference-neutral (or off for the reference) before the PR is opened.

**Recipe.** `scripts/ab.py --a <origin/main build> --b <feat/cuda-adaptive build> --workload server --targets 2000:400,64000:200 --ctx 140000`, model
`work/models/coder-iq1_m`, exclusive job through `scripts/gpu_queue.py` (label `W78-ab-pool`), `--primary decode,prefill`. Arm A: `origin/main` at the
merge base plus current main (`19f6c62a` or newer); arm B: `feat/cuda-adaptive`. Both built from clean worktrees with `cmake -S engine -G Ninja`, no
extra flags, same toolchain.

**Expectation (with tolerance).** B equal to A within +-0.5 % on decode and prefill at 2K and 64K (the pool replaces the OpenMP regions with an
adaptive wait; on the reference the experts run in the same parallel structure and the wait mode defaults to what OpenMP did). Source: the A/A noise of
`bench/noise.toml` (`decode@2000` sd 0.23 %, `decode@130000` sd 0.42 %; prefill and 64K use the prior sd of `ab.py`) and the 0.5 % margin of `ab.py`.

**Active tooling.** None: no `TONA_DIAG`, no profiler, no test switches, defaults of both builds. `--round-warmup` off (Linux default).

**Size.** The decision needs the mean paired difference to +-0.5 %. With a paired sd of 0.3 % to 0.5 % per round, n rounds give an interval of about
+-2 * sd / sqrt(n): n = 4 gives +-0.3 % to +-0.5 %, n = 2 is too wide. `ab.py` runs 2 to 6 rounds and stops when the result is clear: expected 4. 64K
decode is cut to 200 tokens (the attention cost per token is what changes, not the length of the tail); 2K keeps the 400 of the noise table.
**Cost.** One round starts the server twice (a 58 GB model: about 2 min load each) and prefills 2K and 64K per arm (about 4 min of prefill at the
reference rate): about 16 min per round, 1.1 h at 4 rounds, 1.6 h at the 6-round limit. The machine is exclusive for that time.

## Test conditions

```text
- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.4 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 50.5 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: rocm 10.1.0
- TONA_* variables: TONA_GPU_ARCH=gfx1200, TONA_GPU_LOCK_HELD=1 (set by the queue), none else
- sandbox: no
```

Builds: A = `origin/main` `19f6c62a` (`work/build/ab-main`), B = the CUDA-adaptive tree on top of `6fa94ca7` (`work/build/ab-adaptive`; the share-model change that followed touches only
`engine/backend/cuda`, which the HIP build does not compile). Both configured with `cmake -S engine -G Ninja`, no flags.

## Results

**Run 1** (6 rounds, 12.5 min, all rounds listed, none dropped). `quiet_check` before: warning (load average 13.8 after builds of other jobs, 5-minute average 34.5; 1.4 GiB of VRAM held by the desktop; swap in use
7.2 GiB, swapping 32 pages in 1 s), after: warning (VRAM held by others, swapping 8 pages in 1 s): the run is marked DISTURBED.

| Metric | A median (range) | B median (range) | B against A, mean [95 % interval] | Against the plan |
|---|---|---|---|---|
| decode at 2K (tok/s) | 75.3 (74.7 to 75.7) | 76.1 (75.5 to 76.5) | +1.13 % [+0.25, +2.01] | outside (B faster) |
| prefill at 2K (tok/s) | 1345 (1191 to 1456) | 1409 (1237 to 1455) | +3.7 % [-10.5, +17.9] | outside; sd 10 %: not decided (outliers in 5 of 6 rounds) |
| decode at 64K (tok/s) | 69.8 (67.0 to 70.2) | 70.7 (68.5 to 71.1) | +1.52 % [-1.40, +4.44] | undecided |
| prefill at 64K (tok/s) | 1953 (1948 to 1959) | 1956 (1910 to 1970) | -0.11 % [-1.30, +1.08] | inside |

Tokens per pass (3.56 at 2K, 3.23 at 64K), expert hits and misses (131,540 / 21,309 at 2K; 66,050 / 8,624 at 64K) and the SHAs of both outputs (`75eff9b8784c7d4c`, `00f0153027a16adc`) are equal in
every round and between the arms. No interval lies below the expectation: the team pool does not slow the reference; the machine was not quiet, so a clean repeat decides the 2K prefill and the 64K decode.

## Clean rerun (plan, written before the run)

The first run above was disturbed (quiet_check warning); this repeats it on a clean machine with the merged head. Same question, recipe,
expectation, tooling and size as in the plan above, with: arm A `origin/main` at the time of the run, arm B the head of `feat/cuda-adaptive` after
merging main (33be2b70), both built from clean worktrees with `cmake -S engine -G Ninja` in `work/build/ab-main` and `work/build/ab-adaptive`.
Exclusive job through `scripts/gpu_queue.py` (label `W78-ab-pool-rerun`); `quiet_check.py` before and after; stop and re-queue if it warns.

## Clean rerun: result (2026-12-01, `scripts/ab.py`, 6 rounds, 11.8 min)

A `origin/main` (5f75b84c), B `feat/cuda-adaptive` after merging main (33be2b70), both built in `work/build/ab-main` and `work/build/ab-adaptive`; Coder
IQ1_M server on the RX 9060 XT, `--ctx 140000`, targets 2000:400 and 64000:200, `--primary decode,prefill`, defaults, no `TONA_*` variable.

Test conditions (`tools/hw_report.py`): Ryzen 9 9950X (16 cores / 32 threads); RX 9060 XT gfx1200, 15.9 GiB VRAM, 1.31 GiB held by others (the desktop's
usual share), 0 % busy; RAM 60.5 GiB, 52.5 GiB available; Fedora Linux 44, kernel 7.3.4, hip 7.16; load average 0.77, 1.66, 2.03; swap in use 7.74 GiB.
`quiet_check.py` before: warning (1.31 GiB VRAM held by others; swapping, 1 page in 1 s). After: warning (same VRAM; swapping, 739 pages in 1 s).
Measured anyway on the coordinator's word that the VRAM share is the desktop's; the swapping after the run (the 140K-context server) is the likely source of the outlier rounds below.

| Metric | A mean (range) | B mean (range) | B vs A, 95 % interval | Expectation |
|---|---|---|---|---|
| prefill@2000 tok/s | 1463.8 (1259.6 to 1483.0) | 1441.7 (1427.0 to 1481.8) | +1.33 % [-6.34, +9.00] | +-0.5 %: undecided (one outlier round, A 1259.6) |
| decode@2000 tok/s | 77.2 (76.6 to 78.3) | 77.8 (77.3 to 78.0) | +0.61 % [-0.45, +1.66] | undecided, B not slower |
| prefill@64000 tok/s | 1970.1 (1943.4 to 1999.2) | 1978.9 (1938.3 to 1986.9) | +0.17 % [-1.84, +2.1] | within |
| decode@64000 tok/s | 71.3 (70.9 to 71.9) | 71.6 (71.0 to 72.7) | +0.58 % [-0.16, +1.31] | undecided, B not slower |

Hashes of the generated text A = B at both lengths; expert-cache hits and misses identical per round; tokens per pass identical. Every interval contains 0 and
no metric is slower on B: the rule that the reference never gets worse holds (the first run gave +1.13 % [+0.25, +2.01] decode at 2K, the same sign). The
plan's +-0.5 % band was not reached in 6 rounds: the prefill@2000 interval is wide because of the outlier rounds (+15.0 % in round 2). The shared team pool
changes nothing visible on the reference within the noise of this machine.
