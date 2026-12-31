date: 2026-12-23
question: Which part of the difference between a mini model on a card and the CPU oracle is rounding that every decode kernel applies, and which bound follows for the mini checks?
setup: Ryzen 9 9950X, RX 9060 XT (gfx1200, 15.9 GiB) and a rented NVIDIA card; accuracy counts only, no timing; first prompt of mini_token_check.PROMPTS, 297 steps, greedy on the exact oracle; machine not quiet
result: every card value is of the size of the rounded oracle against the exact oracle (worst relative: Ministral 5.4e-2 on HIP against 4.0e-2 for the rounded oracle, Coder 1.3e-1 against 8.4e-2, Qwen4 1.2e-1 against 1.5e-1); the fixed bound of 1e-3 does not describe these models and is replaced by the recorded residual of a healthy build times two
file: research/measurements/2026-12-23-mini-check-bounds.md
