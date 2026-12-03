date: 2026-11-15
question: Does Tona's tool-call path cost BFCL cases of the Coder (#147)?
setup: BFCL multi-turn, the same 52 cases, Coder on Tona with the parser fix (Python `True`/`False`/`None` in tool-call parameters), one pass, MTP, ctx 131072, temperature 0.001
result: BFCL **25/52** against 17/52 before the fix (base 9, miss_func 4, miss_param 4, long_context 8); bug in Tona, not the model; one pass, spread unknown; DM re-run open
file: research/measurements/2026-11-15-pc-bfcl-tool-path.md
