date: 2026-12-01
question: What does loading 4 keys ahead per warp in the split-K decode attention gain on Inkling-2-Mini IQ3_S decode on CUDA (#49)?
setup: `tona-ik-dump --time 128 --prefill 2048`, 42fc5070 against the working tree, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, depths 512, 4,096 and 32,768
result: decode 73.76 to 74.18 (512, +0.6 %), 70.48 to 71.48 (4K, +1.4 %), 57.13 to 60.36 tok/s (32K, +5.7 %); logits at 4K byte-identical; quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
