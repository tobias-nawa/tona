date: 2026-12-08
question: Symmetric 110-task coding and tool-call evaluation of Qwen4-35B-A3B and Ornith 1.5 35B-A3B with --thinking on vs Inkling 2 Mini, Coder, and thinking-off baselines
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), `tona-server --ctx 65536 --thinking on` with MTP drafters and `toolchain/profiles/`, 6 languages (78 Exercism tasks) + 32 tool-call prompts
result: Qwen4 **59/78 (75.6%)** (+17 vs off, JS 15/20, C# 10/10, TS 8/10, Rust 8/10, Py 12/18, Go 6/10, 32/32 tools, 90.5 tok/s); Ornith 1.5 **58/78 (74.4%)** (+23 vs off, pass@1 32/78, C# 10/10, Py 12/18, JS 13/20, TS 8/10, Rust 8/10, Go 7/10, 32/32 tools, 110.8 tok/s)
file: 2026-12-08-thinking-coding-eval-qwen4-ornith.md
