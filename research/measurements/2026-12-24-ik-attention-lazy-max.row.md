date: 2026-12-24
question: CUDA: how much of the narrow Inkling attention time per global visit goes when the scale is read once per query head and the rescale factor 1 skips its exponential, without changing a bit of the result?
setup: RTX 5060 Ti 16 GiB on PCIe 4.0 x8 (shared rented machine, not quiet), cuda 13.5 nvcc -O2; bench_cuda_ik_attn, one global visit, best of 40 launches, 2 runs per variant
result: 82,391 positions int8 1.096 to 0.999 ms (-8.6%), int4 1.376 to 1.261 ms (-8.6%); 16,384 positions about -9%; output fingerprints equal to the unchanged kernel in 12 of 12 cases (the version without explicit fmaf differs in 12 of 12)
file: research/measurements/2026-12-24-ik-attention-lazy-max.md
