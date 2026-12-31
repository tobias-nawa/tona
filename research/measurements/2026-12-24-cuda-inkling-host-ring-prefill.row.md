date: 2026-12-24
question: How much faster is the prefill of a 20.9K-token prompt with the host expert ring on than off on an NVIDIA 16 GB card?
setup: RTX 5060 Ti 16 GB (sm_120, PCIe 4.0 x8), EPYC 7B13, 396 GB RAM, Ubuntu 22.04, driver 580.196.07, CUDA 13.5; Inkling 2 Mini IQ3_S, `d6ae0af8`, int8 KV, no drafter, 4 GiB held, `--ctx 262144` (lowered by the engine), one request of 20,905 tokens with one answer token per start, A B B A (ring 1, 0, 0, 1)
result: prefill time 15.6 s and 15.8 s with the ring against 40.7 s and 41.1 s without (1,331 against 511 prompt tok/s); same reply hash; cost 117,367 against 118,163 context, 83 against 84 expert slots, 3.0 against 2.9 GB pinned
file: research/measurements/2026-12-24-cuda-inkling-host-ring-prefill.md
