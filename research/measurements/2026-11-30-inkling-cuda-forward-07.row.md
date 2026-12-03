date: 2026-11-30
question: How does the final-head prefill of Inkling-2-Mini IQ3_S on CUDA compare with llama.cpp at the same prompt lengths (#49)?
setup: `tona-ik-dump --prefill` (chunk 512 for 512 tokens, else 2,048) against `llama-bench` b12828, same RTX 5060 Ti VM and GPU, 3 runs each
result: ours / llama.cpp: 1,410 / 1,899.7 (512 tokens, 0.74), 1,804 / 1,698.9 (4K, 1.06), 1,674 / 1,488.0 (16K, 1.13), 1,542 / 1,285.8 tok/s (32K, 1.20); dropped: 128-row tiles, 128-column dense tile, shared-memory IQ2_XXS grid; quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
