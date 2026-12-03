date: 2026-11-11
question: Mac (M1 Max 32 GB, #107): how much memory bandwidth do the GPU and the CPU reach, and how much memory may the GPU use?
setup: `bench/mac/gpubw` (Metal compute read/write/copy and blit, shared and private, 1 GiB), 5 runs; `bench/mac/cpubw` (NEON, 1 to 10 threads, 1 GiB), 3 runs plus 3 of a second read kernel; AC power, load 7 to 9 (provisional)
result: **GPU read 334 GB/s** (328 to 335, 82 % of 409.6), blit copy ~370; shared = private; **CPU read 58 GB/s (1 thread), 112 to 120 (8 to 10 threads)**, below the expected 180 to 260 (cause open); `recommendedMaxWorkingSetSize` 26.8 GB
file: research/measurements/2026-11-11-mac-bandwidth.md
