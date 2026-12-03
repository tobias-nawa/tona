date: 2026-12-01
question: What does cutting k of the float row GEMMs over several blocks gain in the Inkling-2-Mini IQ3_S prefill on CUDA (#49)?
setup: `tona-ik-dump --prefill`, binary of 8ca3c8c7 against the working tree, AB/BA over 4 rounds with one arm per GPU of the RTX 5060 Ti VM, chunk 2,048 (512 for the short prompt)
result: 1,431.5 to 1,493.2 tok/s (512 tokens, +4.3 %); 4K, 16K and 32K unchanged (0.0 %, 0.0 %, -0.1 %); rule 3 pass (upper ends +0.0003 and +0.0012 nats); quiet check ok
file: research/measurements/2026-11-30-inkling-cuda-forward.md
