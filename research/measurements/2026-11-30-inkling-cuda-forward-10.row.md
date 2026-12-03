date: 2026-12-01
question: What does fusing gain, forget and the blend of the controllers into one kernel gain in the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, 42fc5070 against the working tree, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048 (512 for the short prompt)
result: 1,423 to 1,441 (512 tokens, +1.2 %), 1,862 to 1,891 (4K, +1.5 %), 1,703 to 1,728 tok/s (32K, +1.5 %); wide logits hash identical at 4K (bit-exact); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
