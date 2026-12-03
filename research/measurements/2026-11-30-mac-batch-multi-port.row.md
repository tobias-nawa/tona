date: 2026-12-01
question: Mac (M1 Max 32 GB, #5, PR B): does batched multi-sequence decode stay faster than serial multi-slot on the rebuilt branch (Ornith, Bolt, Coder)?
setup: `TONA_METAL_BATCH_MULTI` 0 against 1, same build, 3 rounds (2 decode), Ornith 16K x1/x2 and 4K x4, Bolt 4K x2/x4, Coder 16K x1/x2/x4, production numerics
result: combined decode b1 against b0: Ornith +19.9 % and +50.0 %, Bolt +41.6 % and +60.6 %, Coder +2.3 % and +12.4 %, controls -0.3 % and +1.7 %; Ornith text differs under production numerics, equal under `TONA_DETERMINISTIC=1`
file: research/measurements/2026-11-30-mac-batch-multi-port.md
