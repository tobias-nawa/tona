date: 2026-12-24
question: What does the sampler change (#1639: penalties, min_p, logit_bias) cost a request that sets none of the new fields?
setup: host code only, no card; the added code of the plain path (one `TentativeTokens` and 8 `shaped_row` calls per verify pass) compiled with the engine flags (`-O2 -std=gnu++23`), 20 million passes, 3 runs, `perf stat -e instructions:u`; Ryzen 9 9950X, Fedora 44, machine not quiet
result: host cost 9.0 ns per verify pass (9.04, 8.87, 9.10) and 164 instructions per pass against about 24 ms per Ornith verify pass: 4e-7 of a pass (0.00004%); no tok/s measured (a card pair of main against the 76-commit branch was dropped)
file: research/measurements/2026-12-24-sampling-plain-path-speed.md
