date: 2026-11-15
question: Does moving k_mega into its own translation unit with a kernel profile and the launch functions behind a KernelSet (multi-architecture refactor, R5, #142) leave the Coder's machine code, tokens and pass time unchanged?
setup: `scripts/isa-diff.py` (6 renamed instantiations, 217 functions), golden gpu, batch bench W = 1, 4, 8 with hash, 3 runs x 2 repeats per arm interleaved against the R0 base build
result: machine code identical, golden identical, logits hashes equal; **pass time** (ms per pass, median of 6): W1 23.70 / 23.66, W4 37.92 / 37.91, W8 57.67 / 57.65 (base / R5), differences -0.02 to -0.04 ms
file: research/measurements/2026-11-15-multi-arch-r5-kernel-profile.md
