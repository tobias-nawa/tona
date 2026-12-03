date: 2026-11-30
question: Does tensor-core attention speed up the wide pass of Inkling-2-Mini IQ3_S on CUDA (#49)?
setup: `tona-ik-dump --prefill 512`, SIMT against tensor-core attention, AB/BA, 3 runs of 3 rounds, RTX 5060 Ti 16 GB
result: prefill 974 to 1,112 tok/s at 512 tokens (+14 %), 763 to 1,096 tok/s at a 2,048-token prompt (+44 %); attention 74 to 8.8 ms per chunk; rule 3 pass (upper ends -0.0001 and +0.0014 nats); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
