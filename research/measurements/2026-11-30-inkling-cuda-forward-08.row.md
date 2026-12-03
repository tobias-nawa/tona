date: 2026-12-01
question: What do 3 query heads per KV head in one block and asynchronous K/V tiles gain in the wide attention of Inkling-2-Mini IQ3_S on CUDA (#49)?
setup: `tona-ik-dump --prefill`, 5177fdb7 against the working tree, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048
result: 1,415 to 1,423 (512 tokens, +0.6 %), 1,814 to 1,863 (4K, +2.7 %), 1,686 to 1,788 (16K, +6.0 %), 1,553 to 1,703 tok/s (32K, +9.6 %); output identical to before (rule-3 numbers unchanged); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
