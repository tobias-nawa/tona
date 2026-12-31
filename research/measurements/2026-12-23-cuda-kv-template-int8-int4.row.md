date: 2026-12-23
question: CUDA (RTX 5060 Ti 16 GB): what does the KV row format as a template argument bring for Inkling 2 Mini, and can int4 become the default there?
setup: RTX 5060 Ti 16 GB, driver 580.196.07, CUDA 13.5.37; Inkling 2 Mini IQ3_S, one sequence, ctx 90,000, 16K and 80K prompts with 300 generated tokens; base `95ce1e3b`, template `b35a41b6`; 3 rounds in rotating arm order, host load below 3.1
result: decode 80K: base int8 42.0, template int8 45.1 (+7.4%), template int4 41.3 tok/s (-8.4% against template int8); decode 16K: 65.3, 67.0, 65.3 tok/s; prefill 80K: 1612, 1648, 1638 tok/s; bits equal to the base; int8 stays the default on CUDA
file: research/measurements/2026-12-23-cuda-kv-template-int8-int4.md
