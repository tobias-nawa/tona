date: 2026-12-06
question: Metal Wave 4 — Qwen4-35B-A3B `pending_combine_` residual fusion, `moe_group_fast`, `swiglu_v4`/`copy_f32_v4`, and end-to-end MTP server benchmark on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, battery power), 3-round interleaved A/B (`tona-bench --mtp`, `512p` `b=1/2/4`, `4096p` `b=1`) + `tona-server` Qwen4+MTP E2E (`code`/`prose`, 256 tok) + 9/9 Metal `ctest` + `TONA_DETERMINISTIC=1`
result: 9/9 `ctest`, 100% bit-identical (`145/145`); Qwen4+MTP `512p` decode **+2.21%** (`b=1`, 0% overlap), **+4.20%** (`b=2`, 0% overlap), **+6.69%** (`b=4`), prefill +0.24%..+0.69%; E2E `tona-server` Qwen4+MTP **49.31 tok/s** (`code`) / **48.18 tok/s** (`prose`); `MTLDispatchTypeConcurrent` on `qwen4exp` dropped (-1.08%..-2.83% from ~800 cache-flushing barriers/tok)
file: research/measurements/2026-12-06-metal-wave4-m1max.md
