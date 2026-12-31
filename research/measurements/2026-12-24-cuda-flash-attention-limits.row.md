date: 2026-12-24
question: What limits the prefill flash attention kernel (64% of Ornith's 128K prefill) on the RTX 5060 Ti 16 GB?
setup: RTX 5060 Ti 15.9 GiB on a rented machine, kernel alone over one layer (16 heads, 2 KV heads, head dim 256, 2,048-token passes), int8 KV cache, variants that leave parts out, median of 2 to 3 runs
result: full kernel 15.8 TFLOP/s at 128K (8.93 s per layer, matches the server's 15.6) and 19.9 at 32K; staging of K/V is 66% of the kernel at 128K (misses of L1 and L2 32%, unoverlapped load and store path 23%, dequantization 12%), softmax 6%; products only reach 48.9 TFLOP/s, 52% of the measured peak of 93.2
file: research/measurements/2026-12-24-cuda-flash-attention-limits.md
