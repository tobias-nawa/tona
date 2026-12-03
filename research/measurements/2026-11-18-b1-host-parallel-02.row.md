date: 2026-11-18
question: What do the OpenMP pragmas of HIP-language sources do once they run (they never ran before, #163)?
setup: `scripts/ab.py` A `w163r` (pragmas dead, system libgomp) against B `w163o` (`-fopenmp` per source, toolchain libomp), workloads short, set, mid, 6 rounds, Ryzen 9 9950X
result: B vs A, **decode**: 2K +0.20 %, 2K write +0.88 %, 30K +0.12 %, code +0.64 %, text +0.27 %; **prefill**: 2K +0.37 %, 2K write +0.28 %, 30K +0.15 %; output SHAs and expert-cache counts identical; the runtime alone (same binary, toolchain libgomp via `LD_LIBRARY_PATH`) moves decode and prefill by -0.23 to +0.16 %, so the gain is from the pragmas
file: research/measurements/2026-11-18-b1-host-parallel.md
