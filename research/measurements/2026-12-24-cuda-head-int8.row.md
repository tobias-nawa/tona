date: 2026-12-24
question: Does the MTP head's cache in the trunk's int8 rows (1,152 instead of 2,048 bytes per cell) keep tokens per pass within 1% on CUDA (#1646)?
setup: to be filled (card, build A int8 trunk with F16 head, build B int8 head, 2K and 20K code prompts, 3 paired rounds)
result: bytes per cell 2,048 to 1,152 (layout arithmetic); tokens per pass, stash bytes and the switch run to be measured
file: research/measurements/2026-12-24-cuda-head-int8.md
