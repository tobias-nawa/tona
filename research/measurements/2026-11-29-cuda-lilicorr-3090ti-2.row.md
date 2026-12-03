date: 2026-11-29
question: Round 2 of CUDA LiLiCorr DFlash on Bolt 74B-A9B (RTX 3090 Ti, `sm_86`): does the merged CUDA branch stay bit-identical, where do the cycle's ms go at 2K/16K, what does a per-cycle gate bring, and is `TONA_CUDA_MOE_TC` safe on sm_86?
setup: `tona-server` B=1, 256 decode tokens, 6 runs per cell, `d96a5bc3`; `tona-check --widths`; `tona-hip-bench --nll-out` 6000 steps
result: decode against plain: code (47 tokens) +92 %, prose +35 %, code 2K +3 %, prose 2K +20 %, code 16K +13 %, prose 16K +12 %, no cell below plain; widths 0 not bit-identical, SHA equal plain (5 prompts); verify pass 16 ms (width 3) to 29 ms (width 8) against 11.1, drafter 8.3 ms; MoE-TC Rule 3 delta -0.0009 nats (upper 95 % bound 0.0037), prefill +50 %
file: research/measurements/2026-11-29-cuda-lilicorr-3090ti-2.md
