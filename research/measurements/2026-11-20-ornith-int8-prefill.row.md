date: 2026-11-20
question: Is an int8 WMMA expert GEMM (Q4_K/Q6_K unpacked to int8 in LDS, int8 activations per 32 values) faster than the f16 expert kernel for Ornith prefill (#175)?
setup: Kernel microbench on Ornith Q4_K_M, 32 experts per call, T = 64/100/200/320 tokens, 10 repetitions after warm-up
result: Slower at every shape: gate/up Q4_K 0.75 to 0.84x, down Q4_K 0.90 to 0.97x, down Q6_K 0.61 to 0.76x of f16 speed (the per-32 scale epilogue costs more VALU than the halved WMMA saves); not wired, no ab.py or quality run, code not merged. The 8 to 11 % estimate assumed a free epilogue.
file: research/measurements/2026-11-20-ornith-int8-prefill.md
