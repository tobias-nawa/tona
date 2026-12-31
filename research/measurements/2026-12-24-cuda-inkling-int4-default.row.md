date: 2026-12-24
question: May Inkling 2 Mini start with the packed 4-bit KV rows (int4) on an NVIDIA 16 GB card, holding more context without losing short-chat speed or quality?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S with the DSpark drafter, auto context request 262,144, one start per arm, A B B A, build `1fce5974`
result: context 230,118 against 145,793 (+57.8%) at the same 124 slots; short-chat decode 68.8 against 69.4 tok/s (-0.7%, inside the spread); fill of an 84K prompt +0.9%; decode at 84K depth -7.4%; likelihood of int4 against int8 up to 147K tokens at most +0.0054 nats per token per block (line +0.010), no growth with position
file: research/measurements/2026-12-24-cuda-inkling-int4-default.md
