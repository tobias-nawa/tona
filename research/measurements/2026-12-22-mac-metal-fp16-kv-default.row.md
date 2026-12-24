date: 2026-12-22
question: Mac (M1 Max 32 GB): can FP16 K and V become the Metal default for Ornith, Bolt and Qwen4 (with Qwen4's raw indexer keys in a ring) without a quality loss?
setup: Apple M1 Max, 32 GiB, macOS 27; Ornith 35B, Bolt 74B, Qwen4 35B-A3B; deterministic tona-check (oracle, widths with 1 and 2 slots, prefill cuts); tona-width-nll 10K prefill and 2,048-token decode on code and shell, TONA_METAL_KV_FP16=0 against =1, block bootstrap; Qwen4 =0 against origin/main 42479e27 byte for byte
result: 0 width and prefill-cut mismatches on all three models in both formats; Qwen4 =0 identical to main (the ring changes no bit); all six 10K prefills and all six 2,048-token decodes pass (upper end below 0.005 nats); KV per position halves (Ornith 40.96 to 20.48 KB, Qwen4 47.4 to 21.8 KB, Bolt 24.58 to 12.29 KB); no speed number in this file
file: research/measurements/2026-12-22-mac-metal-fp16-kv-default.md
