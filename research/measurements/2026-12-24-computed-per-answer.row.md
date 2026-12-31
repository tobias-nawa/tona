date: 2026-12-24
question: How many prompt tokens does an agent session compute per answer token, the ratio the pass choice 512 against 1,024 is priced with?
setup: server logs of the Claude Code and pi agent runs and Lookback harness runs with Inkling 2 Mini (68 sessions, 967 requests; all models 70 sessions, 1,066 requests), CPU only
result: median 21.2 computed prompt tokens per answer token per session (quartiles 9.4 and 32.6); the median gives the same pass as the old 17 in every cell of cards 8 to 24 GiB with 0 to 10 GiB held; below a ratio of about 17 the narrow pass wins on some 10, 12 and 16 GiB cells
file: research/measurements/2026-12-24-computed-per-answer.md
