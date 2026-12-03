date: 2026-11-12
question: Do three bit-exact variants of the expert integer kernels (two rows per lane sharing x reads; one-ahead raw pipeline for IQ2_S/IQ3_S/IQ3_XXS; scalar prefetch) lower the verify pass at W = 2..8 (#128)?
setup: batch bench W = 1..8 (2 rounds, logits hash) against main 126e0c7 in the same session; probe `--exps`; `TONA_BAR_PROF` at W = 1, 4, 8
result: no kept change: verify pass **+0.4..1.4 ms** (two rows per lane), **no change** within 0.15 ms (pipeline), no effect in the probe (prefetch); hashes equal; barrier latency about 1 ms per pass, imbalance 2.1 / 3.4 / 6.0 ms at W = 1 / 4 / 8
file: research/measurements/2026-11-12-expert-kernels.md
