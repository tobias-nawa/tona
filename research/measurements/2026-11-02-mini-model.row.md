date: 2026-11-02
question: Does a mini model (random weights, 12 layers, 64 experts, d 256, #91) run on the unchanged engine, and how long do the golden checks take with it?
setup: `tools/make_mini_model.py`, `work/build/engine`, `GOLDEN_MODEL=mini`, 1 recording + 3 compares
result: loads in 0.1 s (183 MB); `--check` top-1 4 of 4; golden gpu 2.6 s, cpu 3 s, prefill 24 s, server 18 s (about 48 s together against 601 s for the same four on the big model, median of 2026-11-02-select-checks); no rate is a speed result
file: research/measurements/2026-11-02-mini-model.md
