date: 2026-12-05
question: Metal `MTLDispatchTypeConcurrent` compute encoding rollout across `qwen35moe`, `inkling2`, and `ministral3` on Apple M1 Max (`nemotron_h` tested and reverted)
setup: Apple M1 Max 32 GB (24-core GPU), 3-round interleaved A/B (`tona-bench --backend metal -d 64`) at 512p and 4096p vs `origin/main` (`db701aac`) + `TONA_DETERMINISTIC=1` bit-identity + 8/8 Metal `ctest`
result: 100% bit-identical (`TONA_DETERMINISTIC=1`), 0% range overlap; Ornith 1.5 decode 42.77 -> **48.57** (+13.6%) / 39.28 -> **43.93** (+11.8%) tok/s, prefill +3.4% / +1.2%; Inkling 2 Mini decode 22.08 -> **24.70** (+11.9%) / 20.67 -> **22.91** (+10.8%) tok/s; Ministral 3 14B decode 15.32 -> **16.14** (+5.4%) / 13.69 -> **14.23** (+3.9%) tok/s; Bolt 74B reverted (-0.3% / -1.3% decode)
file: research/measurements/2026-12-05-metal-concurrent-dispatch-m1max.md
