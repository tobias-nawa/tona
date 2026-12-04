date: 2026-12-03
question: Ministral 3 14B Instruct (Q4_K_M) Metal backend verification and Apple M1 Max benchmarks
setup: Apple M1 Max 32 GB, Metal (`--ctx 8192`, FP16 KV), `TONA_DETERMINISTIC=1 tona-check` + 3-round `tona-bench` at 512p and 4096p
result: `ctest` 2/2 pass, `tona-check` 6/6 CPU oracle top-1 (1.52e-4 rel), 0 width diffs, byte-equal cuts; median decode 15.11 / 12.59 tok/s, prefill 146.40 / 124.27 tok/s
file: 2026-12-03-ministral3-metal.md
