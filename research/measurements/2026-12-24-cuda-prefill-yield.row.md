date: 2026-12-24
question: How long does the answer of one agent stall while a second agent reads a 10.5K-token prompt on an NVIDIA 16 GB card when the prefill gives way between layers, and what does that cost the second agent?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Ornith 1.5 35B A3B Q4_K_M, TONA_SEQS=2, deterministic, `56058447` against `4a0aaf5d`, quiet farm
result: longest gap of the streaming agent 1.05 s old against 0.31 to 0.35 s new (regular gap 0.75 to 0.78 s against 0.28 to 0.30 s), tokens identical; the reading agent takes 11.3% to 12.8% longer (limit 10%), all of it the other agent's work (3% overhead), accepted
file: research/measurements/2026-12-24-cuda-prefill-yield.md
