date: 2026-12-24
question: Does the MTP head's cache in the trunk's int8 rows (1,152 instead of 2,048 bytes per cell) keep tokens per pass within 1% on CUDA (#1646)?
setup: CUDA farm card; Ornith and Qwen 4, 2K and 20K code prompts, 400 decoded tokens, `TONA_DETERMINISTIC=1`, one start per cell; A = 28f34a45 (int8 trunk, F16 head), B = 394cb4d1 (int8 head)
result: tokens per pass A against B: Ornith 2K 2.46 against 2.48, Ornith 20K 2.31 against 2.36, Qwen 4 2K 2.22 against 2.22, Qwen 4 20K 2.31 against 2.33, answers equal in all four (single runs, no spread); bytes per cell 2,048 to 1,152 (layout arithmetic); the MTP switch check passes on a card for Ornith and the Coder on CUDA (d751bed6) and HIP (0a83a59e), and a restart from the SSD gives the same text on both; stash bytes are not measured
file: research/measurements/2026-12-24-cuda-head-int8.md
