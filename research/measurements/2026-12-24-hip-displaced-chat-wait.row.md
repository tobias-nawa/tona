date: 2026-12-24
question: Does a stream in the other slot wait for the SSD write of a displaced chat on HIP, and what does writing it in pieces gain (#1644)?
setup: RX 9060 XT 16 GB (`gfx1200`), Ryzen 9 9950X, 60 GiB RAM; Ornith 1.5 Q4_K_M without drafter, `TONA_SEQS=2`, `--ctx 73728`, RAM stash refused; chat A 57K tokens, a second stream S decoding, new chat C; `4777002a` against `6c3e5856`; one probe (new binary), earlier series disturbed and not used
result: no displacement write occurred, old or new: A was already covered by a checkpoint (`written to the SSD in pieces`, or `not saved: writing it costs more than computing the 36 tokens`); C first token 0.13 s in both; the server writes a checkpoint from 256 open tokens, a write pays from about 450 to 1,000, so the ranges do not overlap; no AMD number for #1644; only HIP Mega models without a drafter run two sequences by default
file: research/measurements/2026-12-24-hip-displaced-chat-wait.md
