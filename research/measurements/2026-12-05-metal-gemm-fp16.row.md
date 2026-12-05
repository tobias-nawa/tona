date: 2026-12-05
question: How much does a 4-simdgroup FP16-tile prefill GEMM with coalesced 16-weight loaders speed up Metal prefill on M1 Max?
setup: Apple M1 Max (32 GB, Metal), Ministral 3 14B Q4_K_M (2K/4K), Ornith 1.5 (2K), Inkling 2 Mini IQ3_S (2K), 3 rounds
result: Prefill +16.1 % Ministral 3 14B 2K (138.52->160.84 tok/s) & +16.2 % 4K (126.86->147.36 tok/s), +12.4 % Ornith 1.5 2K (522.34->587.21 tok/s), +1.3 % Inkling 2 Mini 2K (178.82->181.12 tok/s)
file: 2026-12-05-metal-gemm-fp16.md
