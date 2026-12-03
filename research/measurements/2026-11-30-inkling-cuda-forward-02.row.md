date: 2026-11-30
question: How fast is the batched prefill of Inkling-2-Mini IQ3_S on CUDA against llama.cpp (#49)?
setup: `tona-ik-dump --prefill 512` (F16 tensor-core GEMMs, grouped experts, graph per 512-token chunk), RTX 5060 Ti 16 GB, interleaved with `llama-bench` b12828, 3 rounds
result: prefill 976.3 tok/s (975.3 to 977.6; llama.cpp 1911.8, ratio 0.51); decode 77.1 tok/s; prefill vs oracle mean abs dNLL 5.8e-3, widths bit-identical; load average 4.0
file: research/measurements/2026-11-30-inkling-cuda-forward.md
