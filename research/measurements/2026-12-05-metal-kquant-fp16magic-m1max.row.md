date: 2026-12-05
question: How much does IEEE-754 0x6400h FP16-magic dequant + float4 FMA speed up shared Metal Q4_K/Q5_K/Q6_K decode on M1 Max?
setup: Apple M1 Max 32 GiB, Ministral 3 14B Q4_K_M (p=64, d=16) and Ornith 1.5 Q4_K_M (p=512, d=16), 3 interleaved rounds vs PR #414
result: Ministral 3 decode 24.78->26.85 tok/s (+8.35%), Ornith 1.5 decode 53.10->53.51 tok/s (+0.77%); 17/17 Ornith top-1 (8.24e-05), 24/24 Ministral 3 top-1, 0 width bit-diffs
file: 2026-12-05-metal-kquant-fp16magic-m1max.md
