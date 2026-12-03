date: 2026-12-01
question: What does a single-buffered weight tile gain in the 64-row expert GEMM (BM 64, 2,048-token chunks) of the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, e98d239e against the working tree, AB/BA over 4 rounds, one arm at a time on GPU 0 under the timing lock
result: 4,096 tokens: 2,004 to 2,154 tok/s (+7.5 %); 512-token control 1,627 to 1,640 (+0.8 %); wide logits hash identical (bit-exact); quiet check not clean (another job holds VRAM on GPU 1)
file: research/measurements/2026-11-30-inkling-cuda-forward.md
