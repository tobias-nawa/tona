date: 2026-11-27
question: Mac (M1 Max 32 GB, #75): is Bolt on Metal correct, and does its prefill keep the quality of the exact decode path?
setup: `tona-check` against `cpu/ref_nemotron_h.cpp` (real and mini model), widths with 1 and 2 slots, prefill cuts, prefill against decode over 88 and 2,385 tokens, Ornith on the same test as a yardstick; the MMA width check does not apply (Bolt never takes that path)
result: real 45 of 45 top-1, worst relative deviation 3.20e-07; mini 213 of 213; widths bit-identical (253 and 510 rows); cuts byte-equal; prefill against decode mean −log p 1.42324 / 1.42362, 198 tokens over 0.01 (Ornith 326)
file: research/measurements/2026-11-27-mac-bolt-quality.md
