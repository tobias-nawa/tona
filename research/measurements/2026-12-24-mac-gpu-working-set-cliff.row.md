date: 2026-12-24
question: Mac (M1 Max 32 GB): where does a model get slow below the GPU working set, and which margin keeps every Metal model's plan below it?
setup: Apple M1 Max, 32 GiB, macOS 27; Ornith at 65,536 to 180,224 and Ministral 3 at 65,536 to 183,801 context, one start each, 160 answer tokens; device bytes from currentAllocatedSize, GPU memory of all programs from IOAccelerator PerformanceStatistics; residency pins at 180,224
result: Ornith decodes 53 to 55 tok/s while ours plus the others' 0.49 GB stay below the 26.80 GB working set, 21.8 tok/s at 0.11 GB over and 6.0 at 0.44 GB over, with 26 GB of RAM free; pinning fails (out of memory) or does not bring decode back (8.6 tok/s); Ministral decode holds; new room = pool - max(others, 0.49 GB) - floor/4: Ornith 143,360 decodes 56.9 to 58.3 tok/s, Inkling leaves the 18 GB Mac
file: research/measurements/2026-12-24-mac-gpu-working-set-cliff.md
