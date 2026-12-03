date: 2026-11-29
question: Do the CUDA decode phase-2 kernels (`21a686cc`) keep quality and deliver the claimed savings on the **DGX Spark GB10** (`sm_121`)?
setup: Ornith 35B Q4_K_M and Coder 58 GB IQ1_M + MTP, `432523b1` against `cc6ec11c`, `tona-hip-bench` (3 alternating rounds) and `tona-server` (3 warm requests), quiet machine ok -> ok
result: Numbers change (dense Q4_K and Q6_K sum order); paired Δ-NLL upper 95 % bound +0.0029 (Ornith, 16000 steps) and +0.0029 (Coder, 6000 steps), widths 0/119 diffs, plain = MTP SHA in 12/12. Decode B=1 Ornith 73.9 -> 88.6 tok/s (-2.24 ms/step), Coder 25.9 -> 35.6 tok/s (-10.6 ms/step). MTP server decode Ornith code 106.5 -> 122.1, prose 97.5 -> 98.6, 16K 86.6 -> 94.8 tok/s; Coder code 43.2 -> 65.8, prose 36.6 -> 51.8, 16K 36.2 -> 51.8 tok/s. Prefill within ±1 % warm.
file: research/measurements/2026-11-29-cuda-spark-phase2.md
