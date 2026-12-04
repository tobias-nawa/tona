date: 2026-12-03
question: Inkling-2-Mini (IQ3_S) CUDA zero-copy MoE host-RAM offload bit-identity and speed across 24 / 12 / 8 GB VRAM caps
setup: RTX 4090 (`cuda-sm89`), `TONA_DETERMINISTIC=1`, `TONA_VRAM_GB` 24 / 12 / 8 GB at 512p and 4096p
result: 100 % bit-identical across all tiers; decode 512/4K: 141.74/137.59 tok/s (24 GB, 3,495.8 prefill), 56.20/54.85 tok/s (12 GB, 323.7 prefill), 15.26/15.23 tok/s (8 GB, 84.8 prefill)
file: 2026-12-03-inkling-offload-cuda.md
