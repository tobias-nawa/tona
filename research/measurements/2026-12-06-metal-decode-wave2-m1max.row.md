date: 2026-12-06
question: Metal Decode Wave 2 (8-lane `Q4_K`/`Q6_K` matvec, fused `mve_swiglu_q4k` routed experts, `Q8_0`/`F32`/`IQ3_S` fast dot paths) on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, AC power), 3-round interleaved A/B (`tona-bench --backend metal -d 64 -r 1`) across all 5 resident models (`512p`/`4096p`) + 9/9 Metal `ctest` + `tona-check --widths 42 --prefill 42` + `TONA_DETERMINISTIC=1` token equality
result: 9/9 `ctest`, `tona-check` pass, 3/3 `TONA_DETERMINISTIC=1` identical; decode wins: Ornith 1.5 **+5.03%** (512p, 0% overlap) / **+3.69%** (4K), Inkling 2 **+1.15%** (4K) / -0.30% (512p), Kolibri 1.1 **+0.62%** (512p, 0% overlap) / **+0.38%** (4K); Ministral 3 +0.00%, Bolt 74B -1.03%
file: research/measurements/2026-12-06-metal-decode-wave2-m1max.md
