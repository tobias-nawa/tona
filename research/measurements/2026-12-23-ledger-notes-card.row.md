date: 2026-12-23
question: Does a Lookback decision that sits beyond what the head shows reach the model, in the event question and in a later question, and does the model give a changed decision's old value (#1637)?
setup: RTX 5060 Ti, Inkling 2 Mini IQ3_S; 200 decisions in six languages, windows 8K, 32K and 128K; arms old, block by request, notes; 373 answers
result: later questions: 29 of 30 right with notes against 0 of 20 for the other two arms; event questions beyond the head 15 of 15 with notes or block at 8K against 0 of 15 for old; the old value was given as the answer in 0 of 373 answers; 3 of 200 items were lost to a duplicate rule that was fixed afterwards (numbers are from before the fix)
file: research/measurements/2026-12-23-ledger-notes-card.md
