date: 2026-11-19
question: Does Ornith-1.5-35B-A3B (or Bolt) write clearly better Rust or Go than the Coder (rule: net +5 and exact McNemar p < 0.05; #165)?
setup: polyglot Rust (22) and Go (39), 4 attempts with test feedback, thinking off, 16K max tokens, 64K context; Coder on Tona (main 1db5a2d, shard 10-19, MTP), Ornith Q4_K_M on llama.cpp-hip (`-t 16`, `--cpu-moe`, min_p 0.05 server default); parser fallback for header-less single-file replies; gpu queue, one pass
result: **pass in 4 attempts** Coder Rust 2/22, Go 7/39; Ornith Rust 8/22 (paired 6:0, p = 0.031, rule met, to confirm on Tona with equal sampling), Ornith Go incomplete (7/9 on the first 9, paired 5:0, p = 0.0625, no verdict); Bolt not run; no wall-cap hit; Ornith decode about 45 tok/s on llama.cpp (side note)
file: research/measurements/2026-11-19-rust-go-ornith-bolt.md
