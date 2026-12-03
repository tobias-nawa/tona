date: 2026-11-16
question: Where does the prefill time go at 30K and 130K on the reference PC, per kernel family against its ceiling (#159)?
setup: production server (MTP, ctx 140000) under `rocprofv3 --kernel-trace --memory-copy-trace`, requests 2K (cold), 30K, 130K (warm), repeat of 30K with the HIP API trace; machine not quiet (quiet check: do not measure, other CPU load 67 to 76 %), kernel times only
result: **prefill** 1,881 (30K, repeat 1,889) and 1,780 tok/s (130K), profiled = unprofiled; expert GEMM 23 % at 36 TFLOPS (82 % tile fill), DeltaNet 12.5 %, element-wise 31 % (near byte ceilings), attention + indexer 15 % at 130K, idle 7.8 %; ranked levers in the file
file: research/measurements/2026-11-16-prefill-breakdown.md
