date: 2026-11-11
question: Mac (M1 Max, #108 M0): how long do the Coder's expert mat-vecs take on the M1 Max GPU at 1 to 4 tokens?
setup: `bench/mac/expertk` (first-cut Metal kernels for IQ2_S / IQ3_XXS / IQ3_S / IQ4_XS gate+up and IQ4_NL / Q2_0 down, synthetic blocks checked against `quant.cpp`; 48 layers × 10 experts with the Coder's type mix; r1 = one row, r4 = four rows per simdgroup), 3 runs per set; AC power, load 2 to 3 (provisional)
result: experts per token **B = 1: 10.2 ms (r4, 96 GB/s, 29 % of the bound)**, 12.3 to 12.9 ms (r1); B = 4: 24.1 ms (r4), 34.5 ms (r1); latency/ALU-bound (IQ2_S slowest per byte); all 288 checks within 2.4e-7
file: research/measurements/2026-11-11-mac-expertk.md
