date: 2026-12-02
question: What do the decode levers of the small Inkling kernels (loads issued together, shared launch of the loop message and the attention mix, a warp per state in the depth mix) gain on the clean branch (#49)?
setup: `tona-ik-dump --time 128 --prefill W`, binary before the port against the port, AB/BA over 3 rounds with one arm per GPU of the RTX 5060 Ti VM
result: Decode 74.25 to 82.07 tok/s (512 tokens, +10.5 %), 71.64 to 78.90 (4K, +10.1 %), 60.44 to 65.57 (32K, +8.5 %); logits hash at 4K and 32K and wide hash at 512 and 2K equal (bit-exact); quiet check ok
file: research/measurements/2026-12-02-inkling-cuda-port-ab.md
