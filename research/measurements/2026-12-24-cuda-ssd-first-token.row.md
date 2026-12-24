date: 2026-12-24
question: How fast is the first token of the second request of an agent (same system part) when its checkpoint comes from the SSD, against a cold prompt on an NVIDIA 16 GB card?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S, `d6ae0af8` with drafter (27,024 tokens) and Ornith 1.5 35B A3B (35,045 tokens), normal mode (no `TONA_DETERMINISTIC`), `--ctx 65536`, one run per model
result: time to first token of request 2: 2.03 s against 17.13 s cold (Inkling, 27,013 of 27,024 tokens reused) and 1.74 s against 38.49 s cold (Ornith, 35,025 of 35,045 reused); answers equal to the cold run
file: research/measurements/2026-12-24-cuda-ssd-first-token.md
