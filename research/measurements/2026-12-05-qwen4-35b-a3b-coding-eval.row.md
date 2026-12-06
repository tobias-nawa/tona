date: 2026-12-05
question: Symmetric 110-task coding and tool-call evaluation of Qwen4-35B-A3B (Q4_K_M + MTP, thinking off) vs Coder, Ornith 1.5, and Inkling-2-Mini
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), `tona-server --mtp --ctx 65536` with `Qwen4Format` and `toolchain/profiles/qwen4-35b-a3b.bin`, 6 languages (78 Exercism tasks) + 32 tool-call prompts
result: Tool calls **32/32** (100.0 %); coding **42/78 (53.8 %)** (Py 7/18, JS 7/20, TS 8/10, Rust 6/10, Go 5/10, C# 9/10; 0/247 truncated), +7 over Ornith 1.5 (35/78); median decode **107.6 tok/s** (74.4–189.4, `n=279`)
file: 2026-12-05-qwen4-35b-a3b-coding-eval.md
