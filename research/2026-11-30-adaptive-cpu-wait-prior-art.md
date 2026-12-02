# Adaptive wait for the CPU expert threads: prior art (#100)

Question: how do thread pools and parallel runtimes wait for work, and which of it follows foreign CPU load? Our measurement: a spinning
wait gives +4 to +17 % decode without load and loses 12 to 94 % under load; the OpenMP policy is fixed at process start.
Checked means a search result was read; the rest is from memory and must be checked before it is cited in a pull request.

| Source | What it does | Use for us | Status |
|---|---|---|---|
| libgomp `GOMP_SPINCOUNT`, `OMP_WAIT_POLICY` ([manual](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html)) | passive 0 spins, unset 300000, active very large; read once when the library loads; older manuals reduce the count when threads exceed CPUs (static, no load measurement) | explains why the policy cannot follow load and why foreign processes are not covered | checked (throttle in current source unverified) |
| GCC PR 109062 | default spin count wrong with the policy unset in GCC 13, fixed in 13.x | compiler version matters when numbers are compared | checked |
| llama.cpp / ggml threadpool (`--poll 0..100`, PRs #8672, #9461) | spin rounds proportional to poll level, then condvar; unused threads skip polling | baseline for spin-then-condvar; the level is static | checked |
| rseq `sched_state` adaptive spinlocks (LPC 2023, LKML RFC) | the kernel publishes whether the lock owner runs; waiters spin only while it does | right model (spin only while the awaited thread runs), not upstream, Linux only | checked |
| ONNX Runtime `session.intra_op.allow_spinning`, `spin_duration_us` | spin on or off; newer commits add a time-bounded spin with backoff | the budget unit in microseconds, not iterations | checked (the newer commit only seen in a diff) |
| LLVM libomp `KMP_BLOCKTIME`, `KMP_LIBRARY`, runtime `kmp_set_blocktime` | spin time before sleep (default 200 ms), settable while running | shows the runtime knob libgomp lacks; shipping libomp is a toolchain change | from memory |
| oneTBB, Rayon, Go scheduler, glibc `PTHREAD_MUTEX_ADAPTIVE_NP`, Folly/Abseil | bounded spin then sleep; Rayon counter-based sleep protocol; Go caps spinning Ms by busy Ps; glibc adapts its spin count to past outcomes | pool-wide cap of concurrent spinners; adapting the budget to outcomes | from memory |
| Load signals: Linux `getrusage(RUSAGE_THREAD)` `ru_nivcsw`, `/proc/<pid>/task/*/schedstat` run_delay, `/proc/pressure/cpu`; macOS `host_statistics`, `thread_info`; Windows `GetSystemTimes`, `QueryThreadCycleTime` | involuntary switches and run delay of the pool threads measure what foreign load takes from us; PSI and system tick counters measure the machine | Linux refinement; no per-thread preemption counter on macOS and Windows | from memory |
| Gap in the own spin loop | a spin loop that reads the clock every few dozen iterations sees a gap above about 50 us when its thread was descheduled | portable primary signal, no syscall | idea, not from a source |

Project sources: `engine/cpu/stall_guard.h` (window of at least 250 ms, steal above 1 % with at least 3 calls above 5 ms, no major faults; handles steal
under a spinning barrier by fewer threads), `research/measurements/2026-11-30-cpu-expert-call-floor-4090.md` (empty call 247 / 157 / 55 us passive and
5.8 / 4.7 / 3.0 us spinning at 26 / 16 / 8 threads; own pool with a futex sleep 45 / 30 / 17 us, with a 300 us spin 9.6 / 5.4 / 1.7 us),
`research/measurements/2026-11-01-slow-decode.md` (passive chosen because spinning members took the slices of a pre-empted member: 67 to 38 tok/s with 8
competing busy threads), `research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md` (spin against passive on the 5060 Ti: Ornith +4.1 %,
Coder 0 %; with 64 busy loops Ornith -22 %, Coder -41 %).

Conclusion: no runtime found follows foreign load with feedback; ORT and ggml fix the budget, libgomp and libomp throttle only on thread count against
CPU count. The design takes a time budget (microseconds), halves it on a preemption signal, grows it after a quiet window, parks on a futex-class wait.
