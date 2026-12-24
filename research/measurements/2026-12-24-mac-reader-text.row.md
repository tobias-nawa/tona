date: 2026-12-24
question: Mac (M1 Max 32 GB): does the page reader's text model on Metal give the CPU path's text, and what does it take?
setup: Apple M1 Max, 32 GiB, macOS 27; MinerU 2.5 Pro (Q8_0 text, F16 tower on the CPU); tona-reader-metal on a 900x300 crop, 377 prompt tokens, 99 new; 3 rounds
result: texts equal in 3 of 3; text model on the GPU 0.80 to 0.81 s for 100 calls (**decode** about 6.5 ms per token); request 7.07 to 7.16 s against 8.62 to 8.76 s on the CPU path (the tower on the CPU takes about 6.2 s of both)
file: research/measurements/2026-12-24-mac-reader-text.md
