date: 2026-11-30
question: How fast is the CUDA forward of Inkling-2-Mini IQ3_S after the graph and the fused kernels, against llama.cpp (#49)?
setup: `tona-ik-dump` (graph, sequential prompt, greedy decode), RTX 5060 Ti 16 GB, interleaved with `llama-bench` b12828, 3 rounds, 512-token prompt, 128 decode
result: decode 73.7 tok/s (llama.cpp 77.3, ratio 0.95); prompt pass 76.7 tok/s sequential, no batched prefill (llama.cpp 1906 prefill); top-1 100 %, KL 6.5e-4 against the oracle on 40 tokens; load average 1.8
file: research/measurements/2026-11-30-inkling-cuda-forward.md
