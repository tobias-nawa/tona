date: 2026-11-02
question: Do 8-bit WMMA GEMMs speed up the prefill, and what does the expert GEMM gain bit-exactly (#100)?
setup: rocprofv3 at 13K, `ie-gemm-q-bench` / `ie-gemm-check` micro tests, server MTP `ab.py` 6 rounds at 2K / 13K / 30K, `IE_DIAG=1`, deterministic SHAs
result: int8 experts do not pay (unpack + scales, kept on a branch); skipping the WMMAs of empty token halves: **prefill** +1.35 / +1.12 / +0.91 %, **decode** equal, SHAs equal; fp8 dense (`IE_PREFILL_FP8`, off): kernels 1.35-1.78x, **prefill** +1.64 / +2.96 / +3.18 %, not bit-exact, quality check open
file: research/measurements/2026-11-02-prefill-int8.md
