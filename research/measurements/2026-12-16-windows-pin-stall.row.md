date: 2026-12-16
question: Why does Windows HIP decode run at 1 to 6 tok/s on main, and does turning off the pinned host experts on Windows fix it (#1309)?
setup: Radeon PRO V710 (`gfx1101`, 12.7 GiB VRAM), EPYC 9V64 6C/12T, 64 GiB RAM, Windows 11, ROCm 7.2.1; `tona-hip-bench` Ornith 1.5 Q4_K_M, 511-token prompt, 128-token decode, `--ctx 2048`, `TONA_DETERMINISTIC=1`; bisect `ee45c282..7f620127`, then `7f620127` with and without the fix
result: first bad commit `fec8e4cc` (pin budget non-zero on Windows); with pinned experts decode 1.35 / 1.55 tok/s and prefill 264 tok/s; with the fix decode 17.09 / 37.01 tok/s (19.13 / 36.93 with `TONA_RAM_GB=40`) and prefill 49 tok/s, same generated ids hash; `TONA_PIN_GB=8` still stalls (1.13 / 3.11)
file: research/measurements/2026-12-16-windows-pin-stall.md
