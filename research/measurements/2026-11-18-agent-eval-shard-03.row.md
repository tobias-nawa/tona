date: 2026-11-18
question: Is the old shard's Rust 0/10 and Go 3/17 on our engine a model property or an engine fault (#165)?
setup: the same exercises and prompts on llama.cpp (HIP build, `-t 16`, thinking off), old shard 09-29, 4 attempts, sampled (seed 1165) and greedy; quality check, no timing claim (llama.cpp decode about 22 tokens/s)
result: Rust 0/10 sampled, 1/10 greedy; Go 4/17 sampled, greedy stopped after 1 exercise (looped to the token limit); prompt token counts identical in all 27 exercises; failure types alike: model property, no engine bug
file: research/measurements/2026-11-18-agent-eval-shard.md
