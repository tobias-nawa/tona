date: 2026-11-02
question: Is the verify pass of width 4 bit-identical to single steps over the 13K golden prompt, and how long does the golden prefill take with the prompt in passes of 4 (#96)?
setup: `--batch-check 13328` (1 run), golden prefill old (single steps) and new (`--prompt-nb 4`) against the same reference, 1 run each, big model, `IE_DETERMINISTIC=1`
result: 13,328 of 13,328 positions bit-equal (also the mixed widths, deviation 0); golden prefill 356 -> 156 s (prompt 337 s -> 137 s prefill pass time; 64 tokens at 37 tok/s decode), output identical to the reference
file: research/measurements/2026-11-02-golden-prefill-nb.md
