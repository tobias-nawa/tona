date: 2026-12-07
question: Metal Prefill Wave 9 — Bolt 74B FP32 chunked Mamba-2 SSD (`m2_ssd_prefill`, `Q = 16`, pure `simdgroup_float8x8 S[16]`, arXiv:2405.21060) & DeltaNet prefill profile on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, AC power), 3-round interleaved A/B (`tona-bench`, `512p` & `4096p`, `--ctx 8192`, `d=16`) on Bolt 74B IQ2_XXS + 9/9 Metal `ctest` + `tona-check` + Rule 3 NLL (`n=2048`)
result: 9/9 `ctest`, `tona-check` PASS, Rule 3 NLL PASS (`+0.000930 [-0.001181, +0.002988]`); Bolt 74B **+9.11%** (`512p`, `167.68 -> 182.95 tok/s`, 0% overlap) and **+10.84%** (`4096p`, `190.05 -> 210.66 tok/s`, 0% overlap), 0% `b=1` decode regression; Qwen4 `dn_scan` profiled at 4.5% (< 5% threshold, Split-WY skipped)
file: research/measurements/2026-12-07-metal-prefill-wave9-m1max.md
