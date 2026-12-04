date: 2026-12-03
question: Ministral 3 14B Instruct (Q4_K_M) CUDA backend verification and RTX 4090 benchmarks
setup: RTX 4090 (`cuda-sm89`), `TONA_DETERMINISTIC=1 tona-check` + 3 fresh rounds at 561p and 4462p
result: `tona-check` 6/6 & 37/37 CPU oracle top-1, 0/27 width diffs, 6.52e-3 nats wide prefill; median decode 100.75 tok/s (561p) / 67.88 tok/s (4462p), prefill 2,868.2 / 2,650.8 tok/s
file: 2026-12-03-ministral3-cuda-rtx4090.md
