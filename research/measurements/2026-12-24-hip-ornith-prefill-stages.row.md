date: 2026-12-24
question: Where does a long Ornith prefill spend its time on the RX 9060 XT (HIP), and does the compute stream wait for expert copies?
setup: Ornith 1.5 35B A3B Q4_K_M, cold requests of 32K and 128K tokens, stage events on the compute stream, two runs per length, quiet-window repeat; attention kernel ablations and expert GEMM rates at the prefill shapes (`bench/micro`)
result: **prefill** has no copy hole on HIP; the expert GEMMs run at 36 to 47 TFLOPS against about 80 for a sustained GEMM; the attention kernel changes (V^T prefetch, strides, stores) gained nothing and are dropped with a record; the SwiGLU fusion estimate was corrected to 2.1% at 32K and 1.2% at 128K
file: research/measurements/2026-12-24-hip-ornith-prefill-stages.md
