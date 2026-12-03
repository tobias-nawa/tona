date: 2026-11-29
question: Bolt 74B on RTX 5060 Ti 16 GB (`sm_120`, #40): why the LiLiCorr drafter gave no gain (every expert miss computed on the CPU, verify pass of width 4 78 ms against 31 ms) and the fix (misses copied over PCIe); prefill after all pass widths (VRAM reserve)
setup: `tona-server --dflash`, `tona-bolt-bench --widths`, `tona-check --prefill 42 --widths 42`; 3 rounds A/B interleaved
result: server decode plain 36.1 / 28.2 / 31.6 -> 59.2 / 56.9 / 55.4 tok/s (code / prose / 16K), dflash 38.0 / 21.3 / 23.8 -> 128.7 / 85.3 / 62.0 tok/s; bench pass width 1 / 4 / 8 33.7 / 58.7 / 81.1 -> 19.4 / 30.7 / 41.0 ms; tokens bit-identical (SHA equal); reserve 768 MiB costs 0.7 to 1.0 % decode on Ornith and Coder
file: research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md
