date: 2026-12-22
question: Why does prefill on a Windows Radeon PRO V710 run at a fifth of the Linux rate, what do the five models reach there (#1316)?
setup: Radeon PRO V710 (`gfx1101`, 12.7 GiB, PCIe slice of 13 GB/s), Windows 11, ROCm 7.2.1; `tona-hip-bench` Ornith 4K, 4 rounds, and `tona-server` warm, one request per size, `TONA_DETERMINISTIC=1`
result: the second-generation f16 GEMM spilled 541 and 163 VGPRs on gfx1101 with the Windows compiler (63% of a 4K prefill at 4.6 to 7.9 TFLOPS); with the K steps not unrolled on gfx11 it runs 22 to 26 TFLOPS, identical output, Ornith 4K prefill 927 to 1,470 tok/s (4 rounds, spread under 1%); server prefill 4K: Ornith 1,630 to 1,780, Bienenelfe 1,270, Inkling 860, Bolt 670, Qwen4 620 to 740 (file in the cache); decode with drafter 28 to 52 tok/s; link share of plain decode at most 20%
file: research/measurements/2026-12-22-windows-v710-prefill.md
