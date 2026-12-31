date: 2026-12-24
question: Mac (M1 Max 32 GB): does Ministral 3 stop a prompt inside a chunk on Metal, with the slot put back to the last whole chunk, and at what prefill price?
setup: Apple M1 Max, 32 GiB, macOS 27; Ministral 3 14B Q4_K_M; test_ministral3_stop on the mini model; client leaves 5 s into a 33,263-token prompt, 3 rounds; ab.py server 8,000:32, 3 pairs, base 0b762b21 against the branch
result: next answer 1.36 / 1.16 / 1.29 s after the client left (before 7.31 / 7.32 / 7.32 s; its own time about 1.2 s, so waiting fell from about 6.1 s to 0.0 to 0.1 s), answers equal to the fresh one; 18 stop questions, 0 wrong; prefill -0.36% [-0.95, +0.23], decode +0.94% [+0.22, +1.67] (older base, not counted), texts byte-identical
file: research/measurements/2026-12-24-mac-ministral-prefill-stop.md
