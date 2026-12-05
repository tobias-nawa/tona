date: 2026-12-05
question: Does 2D-parallel dn_conv_prefill, 4-head/TG float4 dn_l2/dn_out, and 8-token TG-staged dn_step speed up Metal DeltaNet prefill?
setup: Apple M1 Max 32 GiB, Ornith 1.5 Q4_K_M (p=2048/4096) and Ministral 3 14B Q4_K_M (p=2048 counter-check), 3 interleaved rounds
result: Ornith 1.5 prefill 522.59->538.11 tok/s (+2.97% at p=2048) and 491.92->505.99 tok/s (+2.86% at p=4096); dn_conv+dn_l2 -64.2%, dn_step -21.1%; Ministral 3 +0.00%; 100% bit-exact cuts
file: 2026-12-05-metal-deltanet-opt.md
