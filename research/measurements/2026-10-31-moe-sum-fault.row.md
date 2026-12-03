date: 2026-10-31
question: Diagnostics for the `k_moe_sum` memory fault (#72): do `IE_ALLOC_TRACE` / `IE_PF_CHECK` (off) change speed or tokens, and does the fault reproduce under VRAM / RAM pressure?
setup: server, MTP, `work/build/w72` against `work/build/merged`, 3 rounds alternating; 240 layer-by-layer prefills in 42 starts for the fault
result: **prefill** 64K 1787 and 128K 1709 tok/s on both; **decode** bench-set code 88.1 against 88.2-88.3, text 63.9 against 64.0 tok/s; SHA identical at 30K / 130K; fault not reproduced
file: research/measurements/2026-10-31-moe-sum-fault.md
