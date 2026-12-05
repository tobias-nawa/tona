date: 2026-12-05
question: How much do Metal multi-token verify, native FP16 MMA Q8_0, and measured pass costs speed up Qwen4-35B-A3B MTP on M1 Max?
setup: Apple M1 Max (32 GB, Metal), Qwen4-35B-A3B-Q4_K_M + mtp-Qwen4-35B-A3B-Q8_0, --ctx 8192, 3 quiet rounds
result: Verify pass -12.1 to -15.8 % (b=2: 39.16->34.00 ms, b=4: 55.75->48.47 ms, b=8: 88.20->74.30 ms); real MTP server decode 43.1->51.3 tok/s (+19.0 %) code, 40.6->47.4 tok/s (+16.7 %) prose
file: 2026-12-05-metal-qwen4-mtp-opt.md
