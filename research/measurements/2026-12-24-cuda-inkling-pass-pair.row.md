date: 2026-12-24
question: What does a pass width of 1,024 instead of 512 cost in decode and bring in prefill on an NVIDIA 16 GB card with host experts and the drafter (#1636)?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S, `d6ae0af8`, int8 KV, DSpark drafter, 4 GiB held, `--ctx 80000`, 8 prompts of 100 tokens plus one cold 17,600-token prompt per start, A B B A (512, 1,024, 1,024, 512)
result: decode 41.79 tok/s (512) to 38.10 tok/s (1,024), 8.79% lost [4.56%, 12.83%]; prefill 1,107 to 1,498 tok/s, 4.01 s saved on a 17,000-token prompt; 1,024 pays for a request of 17,000 prompt and 1,000 answer tokens by 1.69 s, break-even at about 1,730 answer tokens; context 79,786 to 78,250, expert slots per layer 79 to 73
file: research/measurements/2026-12-24-cuda-inkling-pass-pair.md
