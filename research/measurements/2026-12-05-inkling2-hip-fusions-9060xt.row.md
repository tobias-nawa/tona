date: 2026-12-05
question: Inkling 2 Mini + DSpark HIP-graph fusions vs persistent megakernel on RX 9060 XT (`gfx1200`)
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), `tona-server --ctx 32768`, 3-round A/B (`scripts/bench-openai.py`: `csv`, `rust`, `explain`, `long` 14.9K) + `tona-hip-bench --widths 1..8` + `test_gpu_inkling_forward` + `tona-check`
result: persistent megakernel dropped (`192 VGPRs / 512 waves` vs `47–82 VGPRs / 1,024 waves`, `+7.3 ms`); HIP-graph fusions cut `verify(4)` `29.5 -> 23.40 ms` (-20.7 %) and `verify(8)` `46.3 -> 33.06 ms` (-28.6 %); Plain decode **70.0–72.5 tok/s** (+4.8–8.7 %); DSpark decode **77.5–102.7 tok/s** (+4.3–31.3 %, `rust` median **102.7 tok/s**)
file: 2026-12-05-inkling2-hip-fusions-9060xt.md
