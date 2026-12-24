date: 2026-12-24
question: Does cp.async staging of F16 K/V tiles speed up the 128-wide prefill flash attention (Ministral 3 14B) on the RTX 5060 Ti 16 GB, and what is the load latency behind one tile ahead?
setup: RTX 5060 Ti 15.9 GiB on a rented machine, kernel alone over one layer (32 Q / 8 KV heads, head dim 128, F16 cache, 3 runs), pointer chase for L1, L2 and DRAM latency, then Ministral 3 14B Q4_K_M prefill with TONA_DETERMINISTIC=1, before and after
result: kernel 30.9 to 44.5 TFLOP/s at 32K (output bit-identical); load latency L1 44, L2 331, DRAM 628 to 771 cycles; server prefill 26.1 to 22.9 s at 32K (ABBA, 1,255 to 1,431 tok/s) and 128.8 to 103.9 s at 90K (699 to 866 tok/s), answer tokens identical at 4K, 32K and 90K
file: research/measurements/2026-12-24-cuda-ministral-cpasync.md
