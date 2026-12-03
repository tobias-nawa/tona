date: 2026-11-30
question: `TONA_CUDA_SPLIT_HITS` (hit experts before the promoted copies) on RTX 5060 Ti 16 GB (`sm_120`, #40)
setup: `tona-server` code workload plain and MTP, on against off, 3 rounds interleaved, 15 samples per cell
result: Coder MTP 69.5 -> 78.7 tok/s (+13.2 %), plain 41.0 -> 42.8 (+4.4 %); Ornith MTP 167.3 -> 170.8 (+2.1 %), plain 123.2 -> 123.8 (+0.5 %); token SHA equal
file: research/measurements/2026-11-29-cuda-5060ti-promote-ornith-coder.md
