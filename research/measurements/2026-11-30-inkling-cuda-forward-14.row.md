date: 2026-12-01
question: What does a single-buffered weight tile (five blocks per SM instead of four) gain in the 32-row expert GEMM of the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, binary of 257d2d16 against the working tree, AB/BA over 4 rounds, one arm at a time on GPU 0 under the timing lock, chunk 512 and 2,048
result: 1,586.8 to 1,622.5 tok/s (512 tokens, +2.2 %); 4K control 1,990.9 to 1,999.2 (+0.4 %); wide logits hash identical (bit-exact); grouped GEMM microbenchmark 2.531 to 2.449 ms (IQ2_XXS); dropped in the same note: 128 weight rows per block (-5.5 %); quiet check says do not measure (another job holds VRAM on GPU 1)
file: research/measurements/2026-11-30-inkling-cuda-forward.md
