date: 2026-12-05
question: HIP Roofline Wave B (4 KB LDS IQ2_XS/IQ1_S/IQ1_M LUTs, Kolibri IQ2_XS GPU-direct autonomous bypass + 2-hit async DMA promotion, vectorized Kolibri prefill) on RX 9060 XT
setup: RX 9060 XT (gfx1200, 16 GB VRAM, 64 GB RAM), ROCm 10.1, 3 interleaved rounds via tona-server
result: Kolibri IQ2_XS decode 65.3/73.1/73.9 -> 69.9/75.7/77.4 tok/s (+7.1/+3.5/+4.8%, bit-exact 0.0000e+00, 4K NLL -0.0096 PASS); Kolibri Q4_K_M NLL +0.0001 PASS (Q8_0 router dropped at +0.0145 CI); Ornith Rule 1 counter-check +0.8% pf / +3.3% dec
file: research/measurements/2026-12-05-hip-roofline-wave-b-9060xt.md
