date: 2026-12-04
question: Metal superblock matvec (8-lane Q4_K, 16-lane Q5_K/Q6_K, fused scale/min & branchless IQ sign decode) on M1 Max
setup: mac-m1max-metal
result: Ministral 3 14B Q4_K_M decode 15.11 -> 24.19 tok/s @ 512p (+60.1 %) and 12.59 -> 20.09 tok/s @ 4096p (+59.6 %); Ornith 1.5 35B-A3B 42.52 -> 54.36 tok/s @ 512p (+27.8 %); Inkling 2 Mini IQ3_S 21.95 -> 23.41 tok/s @ 512p (+6.7 %)
file: [2026-12-04-metal-matvec-superblock.md](research/measurements/2026-12-04-metal-matvec-superblock.md)
