# Bolt offloaded on a fast CPU with PCIe 4.0 x16: copy or compute the expert misses (RTX 4090, 2026-11-30)

Shared cloud VM (RTX 4090 24 GB, PCIe 4.0 x16, i7-14700KF 8P + 12E cores without AVX-512 (`-DTONA_PORTABLE_X86=ON`), 49 GiB
RAM, quiet, load 0.2). Build `67928d0c`. Raw data `work/results/rtx4090vm/2026-11-30-persistent/offload*.txt`
(ignored folder). The case the PCIe 4.0 x8 and EPYC hosts of `2026-11-29-cuda-5060ti-bolt-dflash.md` could not test.

## Plan

**Question.** `TONA_CUDA_CPU_KEEP` (misses per layer left on the CPU, the rest promoted by a PCIe copy; -1 never
promotes, 0 promotes all) defaults to 0 when the experts are pinned, from the 5060 Ti / EPYC measurement (copy 0.1 ms,
CPU compute 0.3 ms per expert). Is that the faster setting on this host? The startup choice from measured CPU time
against copy time that the ticket mentions is not in this tree (`nh_seq.cu` only has the static rule); the default is
what "auto" means here. The Qwen offload path (`offload.cu`) has no such setting and always computes misses on the CPU.

**Scope.** Bolt with `TONA_VRAM_GB=14` (about 85 % expert hits, 52 to 65 misses per token over all layers),
`tona-bolt-bench --prompt 512 --ctx 2048 --gen 64 --widths 1,4,8`; CPU_KEEP -1, 0, 2, 4 (3 rounds), then 0, 3, 4, 6, 8 (3
rounds, one process per run); `--check-widths 2,4,8` with keep 4, `TONA_DETERMINISTIC=1`. Expectation: with a CPU 2 to 3
times faster per core than the EPYC and a link twice as wide, compute and copy both get faster; the setting that wins
is open, tolerance 5 %.

## Result (ms per pass; three rounds in order; default = keep 0)

| keep | width 1 | width 4 | width 8 |
|---:|---|---|---|
| 0 (default) | 11.53, 11.53, 11.53 | 19.04, 19.01, 19.04 | 29.41, 29.35, 29.37 |
| 4 | 10.62, 10.69, 10.50 | 17.42, 17.15, 17.12 | 26.46, 26.31, 26.20 |
| 8 | 10.73, 10.73, 10.91 | 19.55, 16.47, 16.33 | 24.06, 24.30, 24.50 |
| -1 (all misses on the CPU) | 10.95, 10.86, (402) | (98), 16.54, (105) | (591), 24.83, 25.06 |
| 3 | (39), 10.67, 10.51 | (524), 17.77, 17.63 | (585), 27.72, 27.65 |
| 6 | 10.73, 10.74, 10.76 | (390), 16.62, (534) | (591), 25.27, (135) |

Numbers in brackets are outliers: single runs, mostly the first run after another setting, 40 to 590 ms per pass
(hundreds of milliseconds at 40 layers means a CPU thread stalled in every layer). Bits: `--check-widths 2,4,8` with keep
4: 0 differ (placement-invariant combine).

**Finding.** The default (keep 0, copy every miss) is the slowest stable setting on this host: keep 8 or -1 are
-7 % at width 1, -14 % at width 4 and -17 % at width 8 (10.7, 16.4, 24.3 ms against 11.53, 19.04, 29.4). The CPU computes a
miss faster than the PCIe 4.0 x16 copy here, the opposite of the 5060 Ti / EPYC finding. The static rule is therefore
wrong on this host. Settings that compute on the CPU show outliers (cause not isolated: a shared VM with CPU steal is
one candidate, a cold start of the CPU path another; nothing measured), the copy path never did (9 of 9 runs equal to
0.05 ms). A startup rule that measures the CPU expert time against the copy time must also look at that variance.

**Open for the maintainers.** Implement the measured startup choice (CPU time per expert and copy time per expert, both
timed in the first passes) with a fallback to the copy path when a pass exceeds, say, 3 times the median; Coder (55 GB)
and Ornith offloaded were not run (Ornith fits resident; its offload path has no keep setting).

## Outliers on the CPU path: cause, thread count, auto split (second part)

Plan: 10 runs with `/usr/bin/time -v` and `/proc/stat` (steal, user) at 26 threads, then 6 rounds of 26/16/12/8 threads and
7 rounds of 26 / `OMP_WAIT_POLICY=passive` / `GOMP_SPINCOUNT=1000` / 16 threads (`TONA_VRAM_GB=14`, keep -1, widths 1/4/8).
Expectation: outliers come with steal; fewer threads than vCPUs removes them. Raw: `work/results/rtx4090vm/2026-11-30-persistent/{threads,auto,keep_sweep}.txt`.

Cause, host side: the guest has 26 vCPUs (flat topology, SMT off), the engine starts 26 OpenMP threads, and every layer ends in a barrier.
Normal runs: user 12 %, steal 0.0 %, about 240 voluntary and 250 to 440 involuntary context switches. Outlier runs (pass 122/536/588 ms,
11/513/285 ms, 11/535/590 ms, 11/358/25 ms): user 40 to 65 %, steal 2.7 to 5.0 %, 550 to 1800 voluntary context switches. One thread
descheduled by the host stalls the team while the others spin. Minor page faults (4.7 million) are the same in every run, major faults 0:
not the cause. All 26 vCPUs run a single-thread loop equally fast (0.284 to 0.337 s): no E-core effect.

| threads | runs | outliers | median pass ms, widths 1 / 4 / 8 |
|---|---|---|---|
| 26 (default) | 13 | 4 (31 %) | 10.86 / 16.86 / 24.73 |
| 16 | 13 | 0 | 10.92 / 16.72 / 25.01 |
| 12 | 6 | 0 | 10.91 / 16.92 / 25.57 |
| 8 | 6 | 0 | 11.33 / 17.50 / 26.81 |
| 26, passive wait | 7 | 7 slow | 15.5 / 23.3 / 34 (300k context switches) |
| 26, spin count 1000 | 7 | 1 | 12.3 / 19.8 / 30.2 (without outlier) |

Cost of the fix without an outlier: 16 threads are within 0 to 1.1 % of 26 (median); 12 is 0.5 to 3 % slower at width 8; 16 is the faster
of the two that remove the outliers. Passive waiting and short spinning do not fix it, they cost 40 to 60 %.

Fix (`backend/runtime_env.h`, `vm_threads`): the hypervisor flag of `/proc/cpuinfo` (the CPUID hypervisor bit); in a VM with at least 8 cores
the expert threads are 5/8 of the cores (26 gives 16). Bare metal keeps the count of today. 5/8 comes from the 16-of-26 measurement
above; it is a rule of thumb from one host, not a measured value per machine. A count measured at start (like the auto split) would be
more general but needs a run under steal to see anything; steal is rare (30 % of runs here), so a start-up measurement would mostly miss it.

Auto split (c51684bb merged), `TONA_VRAM_GB=14`, 3 rounds, pass ms per width 1 / 4 / 8 (round 1, 2, 3):

| setting | w1 | w4 | w8 |
|---|---|---|---|
| auto | 10.43 10.52 11.13 | 15.21 16.18 16.95 | 20.85 22.54 25.49 |
| -1 (CPU all) | 11.41 10.97 10.97 | 17.93 16.95 16.93 | 27.15 25.49 25.46 |
| 0 (promote all) | 11.53 11.54 11.52 | 19.02 19.00 19.02 | 29.36 29.43 29.34 |
| 8 | 10.91 11.33 11.40 | 16.62 17.35 17.43 | 24.51 25.62 25.73 |
| auto, 26 threads | 10.54 10.82 10.93 | 15.29 16.58 16.82 | 20.71 24.79 25.31 |

Auto picked keep 1 of 1, 3 to 4 of 4, 6 to 8 of 8 (calibration varies per start: copy 0.051 to 0.059 ms, CPU 0.026 to 0.029 ms per expert).
It is at or below the best fixed setting at every width and 8 to 15 % faster than the old default 0. All CPU-side numbers drift up from
round 1 to 3 (also for -1 and 8), so the first-round advantage of auto at width 8 (20.9 vs 24.5 to 27.2) is partly position; rounds 2 and 3
give auto a 0 to 11 % lead over the best fixed. No outlier in the 15 auto runs.

## Thread reduction on a measured stall (replaces the VM-flag rule)

The hypervisor flag is also set on WSL2 and on Windows hosts with VBS, so a flag rule would cut threads without any steal. The count
now stays the full core count and drops to `vm_threads` (5/8, 26 gives 16) only after `cpu/stall_guard.h` sees both: one call of the
experts more than 6x the running median and above 5 ms, and steal ticks in `/proc/stat` since the last look (read on a candidate only).
One stderr line, then the rest of the process runs with the reduced count. No `/proc/stat` (not Linux), bare metal and WSL2: no steal, no switch.

Plan: 26 runs at the default 26 threads (`OMP_NUM_THREADS` unset, keep -1, widths 1/4/8, `TONA_VRAM_GB=14`). Expectation: about 30 % of the
runs see a stall (earlier: 4 of 13); after the switch none of the passes is slow. Raw: `work/results/rtx4090vm/2026-11-30-persistent/guard_floor{1ms,5ms}.txt`.

Result with the 5 ms floor: 9 of 26 runs switched (at a stall of 13 to 17 ms per call, median call 0.04 to 0.07 ms). Slow passes (over 40 ms): 1,
the stalled run 7, whose width-1 pass averaged 240 ms (steal 4.4 % of the run) before the switch; widths 4 and 8 of that run were normal
(18.1, 24.8 ms) after it. No slow pass in any run after its switch. Median pass at widths 1/4/8: runs without a switch 10.84 / 16.54 / 24.64 ms,
runs with a switch 10.85 / 17.86 / 25.06 ms (the switched runs include the stalled call and the 16-thread part). Cost of the guard itself:
two clock reads per expert call. With the first floor (1 ms) 11 of 20 runs switched on 1 to 2.5 ms calls that were noise; 5 ms removed those.
Run 22 shows one mild w8 stall (31.4 ms) in the pass that triggered; a stall before the first steal tick is seen is not caught (the steal
counter ticks at 100 Hz), which is the cost of the steal condition.

### Checks of the guard and its cost on the shared path

`engine/cpu/experts_dispatch.cpp` is shared with the reference CPU-expert path. The guard adds two `steady_clock` reads per `experts_ffn_fix`
call: 39 ns per pair on the VM (20 million pairs), against a median call of 40 to 70 us on the reference CPU, i.e. 0.06 to 0.1 % per call.
`/proc/stat` is read only on a stall candidate. The reference check with `scripts/ab.py` on the PC is still to be run for the pull request to main.

Checks on the VM at this commit: `tona-check --widths 42 --ref 4` with `TONA_DETERMINISTIC=1`: top-1 equal in 4 of 4, 0 of 18 rows not
bit-identical. Unit suite (`ctest -L unit`): 75 of 92 pass, among them `cpu_experts_avx2`, the expert tests, `stall_guard` and `runtime_env`.
The 17 that do not run here are not related to the change: `offer` (the VM's Python 3.10 has no `tomllib`, so `offer_data.cpp` cannot be generated;
that blocks the client, tona and update tests that link it), `preempt` (g++-14 `-Werror=stringop-overflow` in `backend/backend.h:95`), and
`update_install`, `update_updater`, `update_script_service` (installer tests that fail on this host).
