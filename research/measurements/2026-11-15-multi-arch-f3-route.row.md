date: 2026-11-15
question: Does the sigmoid-with-bias routing policy (F3, #143) match the reference on CPU and GPU, and leave the Coder untouched?
setup: unit tests, program dumps, goldens (gpu and cpu plan), pass curve widths 1, 4, 8 with hash, 3 interleaved runs per arm, base against branch
result: all equal; pass time differences -0.02, +0.02, +0.01 ms (tolerance 0.15), hashes equal
file: research/measurements/2026-11-15-multi-arch-f3-route.md
