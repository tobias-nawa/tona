date: 2026-11-30
question: What do a wider prefill chunk and the expert tile rule gain on Inkling-2-Mini IQ3_S on CUDA (#49)?
setup: `tona-ik-dump --prefill`, chunk 512 with the old tile rule against chunk 2,048 with 32/64-row tiles, AB/BA, 3 runs of 3 rounds, RTX 5060 Ti 16 GB, prompts of 512, 4,096, 16,384 and 32,768 tokens
result: prefill 1,106 to 1,213 (512 tokens, +9.7 %), 1,086 to 1,310 (4K, +20.7 %), 1,035 to 1,243 (16K, +20.1 %), 979 to 1,169 tok/s (32K, +19.4 %); rule 3 at chunk 2,048 pass (upper ends +0.0018 and +0.0025 nats); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
