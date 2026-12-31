date: 2026-12-24
question: Mac (M1 Max 32 GB): does Inkling 2 Mini stop a prompt inside a chunk on Metal, with the slot put back to the last whole chunk, and at what prefill price?
setup: Apple M1 Max, 32 GiB, macOS 27; Inkling 2 Mini IQ3_S with DSpark Q8_0, int4 KV; test_inkling2_stop on the mini model; client leaves 5 s into a 29,934-token prompt, 3 runs; ab.py server 16,000:64, 3 pairs, base 0b762b21 against the branch
result: next answer 2.74 / 2.59 / 2.71 s after the client left (before 7.58 / 7.53 / 7.48 s; its own time about 2.5 s, so waiting fell from about 5.0 s to 0.1 to 0.2 s), answers equal to the fresh one; prefill +0.00% [-0.57, +0.58], decode +0.19% [-0.42, +0.81], texts byte-identical
file: research/measurements/2026-12-24-mac-inkling-prefill-stop.md
