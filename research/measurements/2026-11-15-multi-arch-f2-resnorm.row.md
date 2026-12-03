date: 2026-11-15
question: Is the plain residual step (F2, #143) correct at the widths and sizes of Ornith and Bolt?
setup: `test_gpu_resnorm`, decode steps in k_mega and the prefill kernel against float64; no speed claim
result: all cases correct, bit-equal across grid sizes and token batching
file: research/measurements/2026-11-15-multi-arch-f2-resnorm.md
