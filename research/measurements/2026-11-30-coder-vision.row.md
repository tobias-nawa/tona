date: 2026-11-30
question: Coder image input (#121): text speed against `origin/main` after moving the M-RoPE prep op into its own kernel instantiation (first version -4.5 % decode at 64K)
setup: `ab.py` server 2K and 64K (4 and 8 rounds), `huge` 512K and 1M (2 rounds), needle `--hard` 128K, 20 images
result: decode 64K -0.47 %, 2K +0.22 %, 512K +0.27 %, 1M -0.38 %; prefill 64K +0.16 %; needle 120 of 120 pairs equal; SHAs equal; 20 of 20 images
file: research/measurements/2026-11-30-coder-vision.md
