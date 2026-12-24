date: 2026-12-24
question: Mac (M1 Max 32 GB): what do attention tiles of 48 keys give the page reader's tower on Metal?
setup: Apple M1 Max, 32 GiB, macOS 27; MinerU 2.5 Pro on the GPU; tona-reader-metal on a 900x300 crop and the 1700x760 page; 3 rounds each
result: texts equal in 6 of 6; page tower 4.47 s against 4.88 s with 32-key tiles, page request 9.55 s (CPU path 68 s); crop request 1.37 to 1.39 s; tower rows relative L2 6.8e-4 against the oracle
file: research/measurements/2026-12-24-mac-reader-tower-k48.md
