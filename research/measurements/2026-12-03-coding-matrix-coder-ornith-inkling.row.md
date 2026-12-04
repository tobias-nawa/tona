date: 2026-12-03
question: Symmetric 3-model coding and tool-call matrix on Tona: Coder vs Ornith 1.5 vs Inkling-2-Mini (78 tasks + 32 tools, #49, #165)
setup: RX 9060 XT 16 GB + Ryzen 9 9950X 64 GB, `tona-server --backend hip-gfx1200`, 6 languages (78 Exercism tasks) + 32 tool-call prompts
result: Tool calls 32/32 all 3 models; coding pass rate Inkling-2-Mini 64/78 (82.1 %, 67.8 tok/s median), Coder 47/78 (60.3 %, 86.4 tok/s), Ornith 1.5 35/78 (44.9 %, 147.2 tok/s)
file: 2026-12-03-coding-matrix-coder-ornith-inkling.md
