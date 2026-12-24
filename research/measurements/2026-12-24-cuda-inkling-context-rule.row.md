date: 2026-12-24
question: Does the context the plan chooses with host rows on (116,069 tokens) cost decode speed against a context of 65,536 on an NVIDIA 16 GB card?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S, `d6ae0af8`, int8 KV, DSpark drafter, idle card (15,848 MiB free), 8 prompts of 100 tokens, one start per arm, order A B B A, farm stopped
result: decode (drafter on) 78.96 tok/s at 65,536 against 81.89 tok/s at 116,069; the larger context is 3.79% faster [1.07%, 6.58%], rule (loss at most 2.9%) holds; both starts keep 128 expert slots per layer
file: research/measurements/2026-12-24-cuda-inkling-context-rule.md
