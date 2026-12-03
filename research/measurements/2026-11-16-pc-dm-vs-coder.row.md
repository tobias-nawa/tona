date: 2026-11-15
question: Is DM (Coder cut to 164 of 256 experts) the model for PCs with less RAM, and good enough for agents (#145)?
setup: `bench/run` short-code and long-decode per RAM class (installer budgets 10 / 26 / 58 GB via MemoryMax and `TONA_RAM_GB`), needle-30k at 26 GB, 1 run per model and class; BFCL multi-turn 52 cases and 17 SWE-bench Verified tasks, both models on Tona 4caacd0 (MTP), paired
result: long-decode **decode** DM / Coder: 58 GB 67.9 / 77.3, 26 GB **80.5 / 41.6**, 10 GB **52.9 / 13.7** tok/s; needle-30k at 26 GB **prefill** about 1,970 / 720; BFCL **3/52 vs 17/52** (gap 14, threshold 5); SWE **9/17 vs 12/17** (gap 3, threshold 2); DM about 2x faster at 16 and 32 GB but too weak on tool use: no recommendation change; one run per speed case on a shared machine, spread unknown
file: research/measurements/2026-11-16-pc-dm-vs-coder.md
