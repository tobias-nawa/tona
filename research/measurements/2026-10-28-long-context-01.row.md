date: 2026-10-28
question: How fast at long context (8K to 250K tokens)?
setup: server, MTP, `--ctx 262144`, engine sources as prompt, 1 run per point
result: prefill 1,459 / 1,457 / 1,499 / 1,382 / 808 / 545 tok/s at 8K / 16K / 32K / 64K / 128K / 250K (250K: 7:38 min); decode after it 66.6 / 64.4 / 58.7 / 57.9 / 57.1 / 44.6 tok/s
file: 2026-10-28-long-context
