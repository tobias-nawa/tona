date: 2026-12-01
question: What does a tensor-core row GEMM (BF16 mma, inputs split in three BF16 parts) gain in the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, same binary with the switch off against on, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048 (512 for the short prompt)
result: 1,492.3 to 1,567.9 tok/s (512 tokens, +5.1 %), 1,892.2 to 1,976.4 (4K, +4.4 %), 1,814.7 to 1,892.9 (16K, +4.3 %), 1,729.6 to 1,800.3 (32K, +4.1 %); rule 3 pass (upper ends +0.0058 and +0.0038 nats); the per-head BF16 matrices on tensor cores fail rule 3 (+0.19 nats) and stay SIMT; quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
