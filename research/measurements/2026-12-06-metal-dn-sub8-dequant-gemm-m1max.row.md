date: 2026-12-06
question: Metal 8-lane sub-warp Gated DeltaNet (`dn_step_sub8`, llama.cpp #33645) and L2-bounded Dequant-then-Dense-GEMM (`dequant_f16` + `gemm_F16`, mlx #5057) on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, battery power), 3-round interleaved A/B (`tona-bench --backend metal -d 64 -r 1`) across all 5 resident models (`512p`, `4096p`, `16384p`) + `TONA_DETERMINISTIC=1` bit-identity + `tona-check --widths 42 --prefill 42` + 8/8 Metal `ctest`
result: 8/8 `ctest`, bit-identical `dequant_f16`, `tona-check` pass; 0% overlap prefill wins: Kolibri 1.1 **+12.95%** (512p) / **+3.63%** (4K), Ornith 1.5 **+3.10%** (4K) / **+2.40%** (16K), Bolt 74B **+1.23%** (512p) / **+1.50%** (4K); Inkling 2 +0.18%, Ministral 3 -0.81%
file: research/measurements/2026-12-06-metal-dn-sub8-dequant-gemm-m1max.md
