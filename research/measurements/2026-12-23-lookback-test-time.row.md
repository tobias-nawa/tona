date: 2026-12-23
question: How much work is a Lookback compaction and the Lookback tests, and are the prompts the same after speeding them up (#1637)?
setup: Ryzen 9 9950X (normal build), shared rented 122-thread machine (Debug and AddressSanitizer); 46 replay sessions, 4,304 requests, one run per cell; machine not quiet (other programs 29% of the CPU threads)
result: compaction work over the replay 49.3 to 14.7 s; one fresh compaction about a third of 24 to 80 ms; shape test 51.2 to 7.3 s (full grid 22.5 s); ladder 7.4 to 0.61 s; memory store 1.35 to 0.36 s; sanitized CPU time shape 59 s, ladder 17 s, memory store 27 s; all 4,304 prompts byte equal
file: research/measurements/2026-12-23-lookback-test-time.md
