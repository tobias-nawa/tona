date: 2026-11-18
question: Does the change raise the evicted time under page-cache pressure (R8 series: 10 pairs 30K/130K, 200 tokens, odd pairs pressured, RAM only, server `MemoryMax=54G`) (#163)?
setup: `scripts/r8_pressure.py`, `w163o` then `w163r`, one series each
result: evicted time in the 10 pressured requests: `w163o` 14.0 s, `w163r` 8.1 s (bound 5 s missed by both); `w163o` higher in 8 of 10 positions (sign test p = 0.055); no failed request, no slow decode; one order only, not separable from the spread; **not merged, swapped-order pair open**
file: research/measurements/2026-11-18-b1-host-parallel.md
