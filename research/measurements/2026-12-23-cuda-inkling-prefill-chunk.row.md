date: 2026-12-23
question: Is the prefill of a 20.9K-token prompt faster with a pass width of 1,024 than with 512 on an NVIDIA 16 GB card with host experts and the drafter, and what does it cost?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S with DSpark Q8_0, `TONA_KV_FORMAT=int8`, 4 GiB held, `--ctx 262144`, `1181de9a`; one request of 20,905 tokens per start, A B B A, farm stopped
result: prefill time 20.2 s (chunk 512) to 15.4 s (chunk 1,024), 1,035 to 1,357 prompt tok/s, same reply; cost 82,206 to 78,622 context, 83 to 79 expert slots per layer; decode 41.79 to 38.10 tok/s (8.79% lower [4.56, 12.83], 8 prompts), 4.01 s saved against 2.32 s lost (3.52 s at the upper end) per 17,000 prompt and 1,000 answer tokens
file: research/measurements/2026-12-23-cuda-inkling-prefill-chunk.md
