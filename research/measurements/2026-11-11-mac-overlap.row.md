date: 2026-11-11
question: Mac (M1 Max, #108 M0): do SSD reads slow the GPU's memory reads, and does the GPU lose clock while it idles?
setup: `bench/mac/overlap` (GPU reads 1 GiB per 13 ms command buffer alone / during 16-thread `F_NOCACHE` reads of 2.046 MB / after; ALU probe after idle gaps of 0 to 100 ms; 40 probes after 0.1 and 1 s idle), 3 runs each; AC power, load 3 to 11 (provisional)
result: GPU read **336 → 285 to 299 GB/s (−11 to −15 %)** during SSD reads at 12.7 to 13.2 GB/s; SSD rate unchanged under GPU load (runs 2, 3); **after ≥ 30 ms idle the probe takes 3.3× as long (903 against 271 µs)** and full speed returns after 14 to 21 ms of GPU work; gaps up to 10 ms cost nothing
file: research/measurements/2026-11-11-mac-overlap.md
