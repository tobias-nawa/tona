date: 2026-12-24
question: Does the SwiGLU in the gate and up GEMM of the experts (Ornith Q4_K_M, RX 9060 XT) keep the bits and shorten the **prefill**?
setup: cold request of 32K and 128K prompt tokens, arm A separate stages against arm B fused in the same binary, fresh server per run, `TONA_DETERMINISTIC=1`, ABBA at 32K, one pair at 128K
result: residual hashes equal after every layer (80 at 3,747 and 280 at 32,529 tokens), answers equal; **prefill** 7,833 and 7,832 ms against 8,039 and 8,044 ms at 32K (-2.6%), 53,114 against 54,326 ms at 128K (-2.2%, one pair); `G` and `U` (21.3% of the MoE phase) leave the workspace
file: research/measurements/2026-12-24-hip-ornith-swiglu-fusion.md
