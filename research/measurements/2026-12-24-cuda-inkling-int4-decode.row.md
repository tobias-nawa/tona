date: 2026-12-24
question: Does the packed 4-bit KV (int4) cost decode speed against int8 with the DSpark drafter and host rows on an NVIDIA 16 GB card?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S, `d6ae0af8`, DSpark drafter, host rows staged, 4 GiB held, 8 prompts of 100 tokens, one start per arm, order int8 int4 int4 int8, stop after the first pair if the interval lies on one side of -2.9%
result: decode (drafter on) 39.33 tok/s (int8) against 39.76 tok/s (int4), +1.1% [-2.1%, +4.3%]; ms per pass 53.3 and 55.2 with 2.10 and 2.20 tokens per pass; context 89,886 (int8) against 142,265 (int4); the interval lies above the -2.9% limit
file: research/measurements/2026-12-24-cuda-inkling-int4-decode.md
