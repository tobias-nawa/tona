date: 2026-11-30
question: Spinning OpenMP wait (`GOMP_SPINCOUNT=100000`) against passive, with and without foreign load, RTX 5060 Ti 16 GB (`sm_120`, #100)
setup: `tona-server` code workload MTP, 3 rounds interleaved (load arms: one round), 15 samples per cell
result: Ornith 173.5 -> 180.6 tok/s (+4.1 %), Coder 79.1 -> 79.1; with 64 busy loops Ornith 82.8 -> 64.6, Coder 38.3 -> 22.7; Coder all-CPU misses 79.2 -> 76.9; token SHA equal
file: research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md
