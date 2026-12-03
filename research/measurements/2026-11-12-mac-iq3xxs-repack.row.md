date: 2026-11-12
question: Mac (M1 Max, #108): does the repacked IQ3_XXS layout (TONA_IQ3_XXS_R, bit-identical) speed up the server?
setup: `scripts/ab.py --workload set`, same build, A DM / B DM-R, 6 rounds AB BA; load 2.4 before, 4.0 after
result: decode code **+0.3 % [−4.1, +4.6]**, text **+1.8 % [−3.7, +7.2]**: no effect measurable; order effect of ±5 % per round
file: research/measurements/2026-11-12-mac-iq3xxs-repack.md
