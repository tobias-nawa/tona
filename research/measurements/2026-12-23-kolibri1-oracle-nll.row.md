date: 2026-12-23
question: Does Bienenelfe 1.1 (Kolibri, IQ2_XS) on HIP and CUDA stay within 0.01 nat of the CPU oracle in mean decode NLL (#1638)?
setup: RX 9060 XT (gfx1200, Ryzen 9 9950X) and RTX 5060 Ti (sm_120, rented EPYC 7B13 machine); plain decode in passes of 1 token, TONA_DETERMINISTIC=1, same 2,399 token ids and one f32 CPU oracle file for both backends; blocks of 64 tokens, 95% interval
result: mean NLL difference to the oracle: AMD -0.0001 nat [-0.0084, +0.0082], NVIDIA +0.0003 nat [-0.0081, +0.0087]; both upper ends below 0.01
file: research/measurements/2026-12-23-kolibri1-oracle-nll.md
