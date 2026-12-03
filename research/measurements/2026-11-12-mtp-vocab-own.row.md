date: 2026-11-12
question: Does the MTP draft vocabulary from own corpora only (41,500 ids, no third-party list) keep tokens per verify pass and the text bit-identical on the Coder shard 1 of 2026-10-19 (#124)?
setup: build bdef57f; `bench-set` 3 runs per arm (A old list, B new) + `ab.py` short,set deterministic, 6 rounds
result: tokens per pass code A 3.379 / B 3.368 (spread 0.000), text 2.561 / 2.529; SHAs identical; decode code -0.21 %, text -0.87 %; verdict fits
file: research/measurements/2026-11-12-mtp-vocab-own.md
