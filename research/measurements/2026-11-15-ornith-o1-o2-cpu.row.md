date: 2026-11-15
question: Does Ornith load, run on the CPU oracle with finite logits, and do the Q4_K and Q6_K CPU expert kernels match the GPU bit for bit near the RAM bound (O1, O2, #143)?
setup: `tona-model`, `tona-ref --teacher` 64 steps x2, `test_cpu_experts`, `tona-hip-expert-check`, 1 run each (deterministic checks)
result: all shapes checked, 0 non-finite logits, bit-exact, 44 to 69 GB/s effective (CPU experts, 6 threads) against 58 GB/s
file: research/measurements/2026-11-15-ornith-o1-o2-cpu.md
