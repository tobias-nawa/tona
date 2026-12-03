date: 2026-11-30
question: Does making M-RoPE a compile-time property of the vision profile (#46) keep Ornith text decode and the vision output? (`ffa37048` against `4e4d597e`, old head `8274b5ec`)
setup: `scripts/ab.py` workload `server`, Ornith Q4_K_M, 2K and 64K, ctx 262144, 10 rounds AB/BA (4-round first run), exclusive; `TONA_DETERMINISTIC=1` identity run; 5 image questions old against new head, deterministic; desktop VRAM 1.9 GiB
result: **decode** 2K -0.30 % (118.0 to 117.8 tok/s, one outlier start), 64K +0.15 % (66.0 to 65.8), **prefill** 2K -0.09 %, 64K -0.01 % (all equal, inside -0.5 .. +0.5 %), tokens per pass equal, output SHAs equal (also deterministic); vision answers, prompt tokens and image tokens identical for 5 questions (1 to 3 images, 266 to 1,224 image tokens)
file: research/measurements/2026-11-30-vision-mrope-compile-time.md
