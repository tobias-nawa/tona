date: 2026-12-01
question: Mac (M1 Max 32 GB, #165): does the equal share of the batched verify budget cost tokens per pass or decode (Ornith 4K x 2 and x 4, copy prompt, `TONA_METAL_BATCH_MULTI` 0 against 1)?
setup: 4 server starts, 4 rounds of 192 tokens, per-slot tokens per pass and passes from the history from the server log
result: tokens per pass -7 % (2 slots) and -14 % (4 slots) for `=1`, combined decode +14.6 % and +49.9 %; history passes 0 to 7 %, so the equal share of fixed blocks does not occur; no generator change; the cost table of the batched pass is the next candidate
file: research/measurements/2026-12-01-mac-draft-budget.md
