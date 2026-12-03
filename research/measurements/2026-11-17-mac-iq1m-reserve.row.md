date: 2026-11-17
question: Mac (M1 Max, #108): Coder IQ1_M default arena, reserve 5.0 GB against 3.5 GB (without `TIERED_CACHE_MIN_GB`)
setup: one server per arm, 60 s of 200-token requests, compressions sampled every 50 ms; 3 rotated rounds, swap and disk guard
result: decode median **16.7** / **19.6** tok/s (+17 %), other programs compressed during requests 0 / 397 MB (28 to 525) per minute; the floor stays
file: research/measurements/2026-11-17-mac-iq1m-reserve.md
