date: 2026-12-24
question: Mac (M1 Max 32 GB): does Bolt stop a prompt inside a chunk on Metal, with its recurrent state put back to the last whole chunk, and at what prefill price?
setup: Apple M1 Max, 32 GiB, macOS 27; Nemotron 3.5 Bolt 74B-A9B 24GB, no drafter in the price run; test_bolt_stop on the mini Bolt; client leaves 5 s into a 33,276-token prompt, 3 rounds; ab.py server 8,000:32, 6 pairs, base bd7dfe54 against the branch
result: next answer 1.05 / 1.14 / 1.18 s after the client left (before 10.85 / 10.72 / 10.72 s; its own time about 1.2 s, so waiting fell from about 9.5 s to 0), answers equal to the fresh one; 42 stop questions, 0 wrong, 36 wrong without the copy back; prefill -0.50% [-1.01, +0.00], decode +0.07% [-1.23, +1.38]
file: research/measurements/2026-12-24-mac-bolt-prefill-stop.md
