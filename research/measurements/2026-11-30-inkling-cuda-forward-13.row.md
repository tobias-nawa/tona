date: 2026-12-01
question: What do the split-K and tensor-core row GEMMs gain together in the Inkling-2-Mini IQ3_S prefill on CUDA, with the partial sums per stream (#49)?
setup: `tona-ik-dump --prefill`, binary of 8ca3c8c7 against the working tree, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048 (512 for the short prompt)
result: 1,445.6 to 1,585.3 tok/s (512 tokens, +9.7 %), 1,912.4 to 2,001.1 (4K, +4.6 %), 1,833.8 to 1,913.7 (16K, +4.4 %), 1,747.8 to 1,819.2 (32K, +4.1 %); one arm at a time on GPU 0 under the timing lock; rule 3 pass (upper ends +0.0052 and +0.0032 nats); replaces the two rows below on split-K and tensor-core row GEMMs (they measured a shared scratch buffer that raced between streams); quiet check says do not measure (another job holds VRAM on GPU 1)
file: research/measurements/2026-11-30-inkling-cuda-forward.md
