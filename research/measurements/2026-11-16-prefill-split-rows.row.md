date: 2026-11-16
question: How much faster is the prefill when the row-wise kernels `k_combine`, `k_combine_norm16`, `k_moe_sum`, `k_norm16` run in pieces of at most 2048 rows, so that none runs 1 ms or longer (a kernel of 1 ms and longer is followed by a stall of about 280 us) (#159)?
setup: host code only (`isa-diff`: all kernels identical); `ab.py` mid + long, same binary, A `TONA_PF_SPLIT_ROWS=0` against B default, `TONA_DETERMINISTIC=1`, 1 round each (early stopping); `hw_report` and `quiet_check` before and after each run (warning: 1.5 GiB VRAM held by the desktop)
result: **prefill** 30K 1,942.6 -> 1,963.9 tok/s (**+1.10 % [+0.97, +1.22]**), 130K 1,866.3 -> 1,885.8 tok/s (**+1.04 % [+0.99, +1.10]**); **decode** equal within noise; SHAs equal to bench/sha.toml, goldens identical
file: research/measurements/2026-11-16-prefill-split-rows.md
