date: 2026-12-04
question: Inkling 2 Mini + DSpark Metal optimization (DSpark Split-K attention, fused BF16 markov_w2 online-softmax pick, fused short_conv+commit, fast::exp2, M1 Max pass_costs)
setup: Apple M1 Max 32 GB, Metal (`--ctx 8192`), 3-round `tona-bench` plain and `tona-server` DSpark (`TONA_DETERMINISTIC=1`)
result: plain decode 21.95 -> 23.71 tok/s (+8.0 %) @ 512p and 20.85 -> 21.99 tok/s (+5.5 %) @ 4096p (prefill 158.17 -> 182.39 tok/s, +15.3 %); DSpark 24.96 -> 29.80 tok/s (+19.4 %) @ ~648p and 19.59 -> 24.20 tok/s (+23.5 %) @ ~4652p
file: 2026-12-04-metal-inkling-dspark-opt.md
