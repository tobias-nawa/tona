date: 2026-11-30
question: What do the F16 decode trick, 128-row expert blocks and the 64-row tile from 768 tokens gain on the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, commit 9097fcc9 against the working tree, AB/BA, 3 runs of 3 rounds, RTX 5060 Ti 16 GB, chunk 2,048
result: 1,310 to 1,447 (4K, +10.5 %), 1,244 to 1,366 (16K, +9.8 %), 1,170 to 1,278 tok/s (32K, +9.2 %), 512 tokens +0.8 % (within the spread); rule 3 at chunk 2,048 pass (upper ends +0.0015 and +0.0030 nats); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
