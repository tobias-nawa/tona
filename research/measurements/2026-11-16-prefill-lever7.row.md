date: 2026-11-16
question: How much faster is the prefill with a 128-token tile in the expert GEMM for segments of 96 or more tokens on average (lever 7, #159)?
setup: `ab.py` mid + long, same binary, A `TONA_GEMMQ_T128_MIN` 0 against B default, `TONA_DETERMINISTIC=1`, 1 round each (early stopping); machine not quiet-checked before and after (gap noted in the file)
result: **prefill** 30K 1,933.5 -> 1,945.5 tok/s (**+0.62 % [+0.50, +0.75]**), 130K 1,856.3 -> 1,864.6 tok/s (**+0.45 % [+0.39, +0.51]**); **decode** equal within noise; SHAs equal to bench/sha.toml, goldens identical; bit-exact (`tona-hip-gemm-q-bench` hashes equal)
file: research/measurements/2026-11-16-prefill-lever7.md
