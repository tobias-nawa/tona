date: 2026-11-30
question: What do float GEMMs for the router, the small BF16 projections and the controllers, and float sums in the clips gain on the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, c325a0b9 against the working tree, AB/BA over 4 rounds with both GPUs of the RTX 5060 Ti VM running one arm each, chunk 2,048
result: 1,440 to 1,813 (4K, +25.9 %), 1,357 to 1,687 (16K, +24.3 %), 1,268 to 1,555 tok/s (32K, +22.6 %), 512 tokens 1,223 to 1,408 (+15.1 %); rule 3 at chunk 2,048 pass (upper ends +0.0010 and +0.0008 nats); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
