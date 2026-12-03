date: 2026-11-04
question: Does the rename to Tona (namespace, `TONA_*`, targets, files) change speed or tokens (#43)?
setup: `scripts/ab.py` mid + long (30K, 130K, 200 decode tokens), 6 rounds, `TONA_DETERMINISTIC=1`, `TONA_DIAG=1`; A = main 0612252 through an `IE_*` wrapper, B = `43-rename-tona` 19011b9
result: **decode** +0.17 % (30K), +0.30 % (130K); **prefill** +0.94 % (30K, round 1 alone, rounds 2-6 +0.17 %), +0.03 % (130K); all CIs contain 0. SHAs equal to `bench/sha.toml`, expert cache counts identical
file: research/measurements/2026-11-04-rename-check.md
