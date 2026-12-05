date: 2026-12-05
question: How much do fused QKV/SwiGLU/RoPE+KV kernels, 8-lane/superblock `0x6400h` Q4K/Q6K matvecs, float4 add_rms_rows, and 4-cell attend_bk4 prefetch speed up Ministral 3 14B Metal decode on M1 Max?
setup: Apple M1 Max 32 GiB, Ministral 3 14B Q4_K_M (p=64/4096/8192, d=16) and Ornith 1.5 Q4_K_M (p=512, d=16 counter-check), 3 interleaved rounds
result: Ministral 3 decode 15.63->28.32 tok/s (+81.19% @ p=64), 13.52->22.04 tok/s (+63.02% @ p=4096), 12.91->20.44 tok/s (+58.33% @ p=8192); Ornith 1.5 42.48->43.14 tok/s (+1.55%); 65/65 top-1 (1.66e-04) and 3/3 byte-equal cuts
file: 2026-12-05-metal-ministral3-decode-m1max.md
