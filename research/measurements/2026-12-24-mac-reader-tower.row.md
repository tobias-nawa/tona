date: 2026-12-24
question: Mac (M1 Max 32 GB): does the page reader's tower on Metal give the CPU path's text, and what does a page take?
setup: Apple M1 Max, 32 GiB, macOS 27; MinerU 2.5 Pro (F16 tower and Q8_0 text on the GPU, resident); tona-reader-metal on a 900x300 crop (1,408 patches) and the whole 1700x760 page (6,588 patches); 3 rounds each
result: texts equal in 6 of 6; crop request 1.42 s (tower 0.60 s) against 8.75 to 8.81 s on the CPU path; page request 9.94 to 9.96 s (tower 4.88 s, text 5.0 s for 240 calls) against 67.8 to 68.3 s
file: research/measurements/2026-12-24-mac-reader-tower.md
