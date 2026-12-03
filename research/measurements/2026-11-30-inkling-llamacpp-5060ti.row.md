date: 2026-11-30
question: What does llama.cpp reach on Inkling-2-Mini IQ3_S on the 16 GB CUDA class (yardstick for #49)?
setup: `llama-bench` b12828 (2881150), RTX 5060 Ti 16 GB (`sm_120`), all layers on the GPU, 3 repetitions, no drafter
result: prefill 1929.8 +- 14.3 (512 tokens) and 1773.4 +- 6.5 (2048 tokens) tok/s; decode 77.46 +- 0.18 tok/s; load average 5.9 at the start (build just finished)
file: research/measurements/2026-11-30-inkling-llamacpp-5060ti.md
