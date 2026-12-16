date: 2026-12-16
question: Why does Windows HIP decode run at 1 to 6 tok/s on main, and which change fixes it without losing the pinned prefill (#1309)?
setup: Radeon PRO V710 (`gfx1101`, 12.7 GiB VRAM), EPYC 9V64 6C/12T, 64 GiB RAM, Windows 11, ROCm 7.2.1; `tona-hip-bench` Ornith 1.5 Q4_K_M, 511-token prompt, 128-token decode, `--ctx 2048`, `TONA_DETERMINISTIC=1`; bisect `ee45c282..7f620127`, then `7f620127` without pins and without expert prefetch
result: first bad commit `fec8e4cc` (pins experts on Windows); each prefetch wait stalls about 200 ms (two kernel yields); stalled: prefill 264, decode 1.35 / 1.55 tok/s; without pins: prefill 49, decode 17.09 / 37.01; without prefetch (fix): prefill 294 to 302, decode 27.77 to 27.99 / 37.30 to 37.52 tok/s over 4 runs, same generated ids hash
file: research/measurements/2026-12-16-windows-pin-stall.md
