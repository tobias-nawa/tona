date: 2026-12-21
question: What does planning the expert offload for a usable context cost Inkling 2 Mini on a tight 16 GB card (#1630)?
setup: RX 9060 XT (`gfx1200`, 15.9 GiB), Ryzen 9 9950X, 60 GiB RAM, Fedora 44, ROCm 10.1; `scripts/ab.py` short workload, Inkling 2 Mini IQ3_S, no drafter, `--ctx 140000`, `TONA_VRAM_GB=13`; A `origin/main`, B `fix/rc8-batch`
result: context about 7300 (all experts in VRAM) to 74461 (95 of 128 per layer, 2.2 GB in host RAM); decode 59.4 to 53.6 tok/s (-9.9%), prefill 1656 to 1576 tok/s (-4.8%), same output
file: research/measurements/2026-12-21-inkling-16gb-context.md
