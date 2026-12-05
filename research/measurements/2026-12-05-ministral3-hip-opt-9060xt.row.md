date: 2026-12-05
question: Ministral 3 14B (Q4_K_M) HIP decode (HIP Graph, fused norm/SwiGLU, contiguous QKV/gate+up, 4x prefetched GQA-4 FlashDecoding) and WMMA FlashAttention-2 prefill on RX 9060 XT
setup: RX 9060 XT 16 GB (`hip-gfx1200`), `tona-server --ctx 16384`, 3 fresh rounds at `p~645`, `p~5196`, `p~9583` (`TONA_M3_NO_GRAPH=1` vs full HIP Graph) against `origin/main` baseline (`2026-12-03-ministral3-hip.md`)
result: `p~645` prefill **1,450 tok/s** (1.81x) / decode **34.39 tok/s** (+10.1 %); `p~5196` prefill **1,577 tok/s** (**10.58x** vs ~149) / decode **31.62 tok/s** (**+52.4 %** vs 20.75); `p~9583` prefill **1,504 tok/s** / decode **29.56 tok/s** (89.6–91.0 % of 320 GB/s HBM peak); `tona-check` 6/6 oracle top-1, 0/20 width diffs
file: 2026-12-05-ministral3-hip-opt-9060xt.md
