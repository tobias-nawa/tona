date: 2026-12-23
question: How long does the next request wait after a client leaves in the middle of a 30,000-token prompt (#1638)?
setup: Radeon RX 9060 XT (`gfx1200`, 15.9 GiB), ROCm, `tona-server` per model, prompt about 30,000 tokens, client leaves after 2 s, `TONA_DETERMINISTIC=1`, one run each, shared machine
result: wait of the next small request before, after the abort, and with the connection probe: Inkling 2 Mini 553.6 s, 3.5 s, 1.9 s (with 200 answer tokens; fresh server 2.1 s); Ornith 5.95 s, 3.3 s, 0.28 s (fresh 0.37 s); Ministral 3 17.7 s, 3.7 s; Qwen3.8 Flash Next 12.2 s, 3.3 s; every answer equal to the fresh server (waits, not rates; not a quiet machine)
file: research/measurements/2026-12-23-prefill-abort.md
