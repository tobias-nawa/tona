date: 2026-12-24
question: Does cp.async staging of raw int8 K/V tiles, one tile ahead, hide the K/V staging of the prefill flash attention on the RTX 5060 Ti 16 GB?
setup: RTX 5060 Ti 15.9 GiB on a rented machine, kernel alone over one layer (int8 KV, 2,048-token passes, 3 runs), then Ornith 1.5 35B A3B Q4_K_M prefill with TONA_DETERMINISTIC=1, before and after
result: kernel 19.96 to 39.46 TFLOP/s at 32K and 15.8 to 39.4 at 128K, output bit-identical; server prefill 17.7 to 15.0 s at 32K (ABBA, +18% tok/s) and 140.7 to 86.2 s at 128K (932 to 1,521 tok/s), answer tokens identical at 4K, 32K and 128K
file: research/measurements/2026-12-24-cuda-flash-attention-cpasync.md
