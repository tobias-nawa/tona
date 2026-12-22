date: 2026-12-22
question: Why does the expert prefetch copy finish on Windows HIP only when the Mega kernel yields, and does prefetching pay there (#1316)?
setup: Radeon PRO V710 (`gfx1101`, 12.7 GiB), Windows 11, driver 32.0.31019.6049, ROCm 7.2.1; spin-kernel and copy probe plus `tona-hip-bench`, Ornith Q4_K_M, 511-token prompt, `TONA_DETERMINISTIC=1`
result: no work of the process starts while a kernel runs, in 20 probe variants (queues, SDMA, polling, flush, copy kernel on idle CUs); prefetch on: decode 1.4 / 1.5 tok/s, 9.7 / 10.7 with a 10 ms yield, prefill 266 tok/s; off (default, kept): decode 27.8 / 38.1, prefill 302; same output; the device clock is exact (100005 kHz measured against 100000 reported); a probe kernel of 550 ms or more with a copy pending behind it is killed by the driver
file: research/measurements/2026-12-22-windows-prefetch-copy.md
