date: 2026-12-03
question: Inkling-2-Mini (IQ3_S + DSpark) coding and tool-call quality evaluation on Tona (#49)
setup: RX 9060 XT 16 GB, `tona-server --backend hip-gfx1200`, 32 tool-call prompts + 78 Exercism tasks across 6 languages (4 attempts)
result: 32/32 (100.0 %) tool calls (110.0 tok/s median decode), 64/78 (82.1 %) coding tasks passed (25/78 first-try, 67.8 tok/s median decode, 0 infra errors)
file: 2026-12-03-inkling-coding-eval.md
