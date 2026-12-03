date: 2026-11-29
question: Ornith and Coder expert misses over PCIe, adaptive CPU share chosen at startup, RTX 5060 Ti 16 GB (`sm_120`, #40)
setup: `tona-server` plain and MTP, `tona-bolt-bench` widths 1,2,4,8, same binary with `TONA_CUDA_CPU_KEEP` -1 against 0 against auto; 3 rounds interleaved
result: Coder server decode plain code / prose / 16K 29.9 / 20.1 / 18.9 -> 41.0 / 31.9 / 27.3 tok/s, MTP 49.8 / 25.2 / 25.1 -> 69.5 / 39.6 / 35.5; Ornith plain +2 to +5 %, MTP -2.4 to -4.7 %, so auto keeps the CPU for Ornith (copy 0.147 ms against 0.022 ms per expert); tokens bit-identical
file: research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md
