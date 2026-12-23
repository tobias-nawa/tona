date: 2026-12-23
question: How long does the next request wait after a client leaves in the middle of a long prompt (#1638)?
setup: tona-server per model, client leaves during the prompt, next small request timed; NVIDIA RTX 5060 Ti in normal mode (59,585-token prompt, client leaves after 5 s); AMD RX 9060 XT (`gfx1200`, 15.9 GiB; normal and deterministic mode) and Mac M1 Max with `TONA_DETERMINISTIC=1` (about 30,000 tokens); one run each, shared machines
result: wait of the next request before and after the abort: NVIDIA normal mode Inkling 2 Mini 40.2 s to 0.66 s, Ornith 1.24 s after; AMD normal mode Inkling 2 Mini 14.55 s to 2.12 s (fresh 1.71 s); deterministic mode (not a user mode) AMD Inkling 553.6 s to 3.5 s (1.9 s with the connection probe), Ornith 5.95 s to 3.3 s (0.28 s), Mac Inkling 343.2 s to 7.1 s, Ornith 87.2 s to 2.3 s; every answer equal to the fresh server (waits, not rates; not quiet machines)
file: research/measurements/2026-12-23-prefill-abort.md
