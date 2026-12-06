date: 2026-12-05
question: Metal `IQ*` vectorized matvec (`decode_dot_iq.metal`), FP16-staged `IQ*` expert GEMM (`gemm_body16_h`/`gemmxg`), and `MTLDispatchTypeConcurrent` Kolibri dispatch on Apple M1 Max
setup: Apple M1 Max 24-core / 32 GiB (`metal-apple-m1-max`), `Kolibri-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf`, 3-round interleaved A/B vs PR #440 at `p=512` (`--ctx 4096`) and `p=4096` (`--ctx 8192`) + `TONA_DETERMINISTIC=1 tona-check` + `test_kolibri1_metal`
result: `tona-check` 17/17 top-1 (`step 0 rel 6.57e-05`), `kolibri1_metal` 0 width bit-diffs & byte-equal cuts; decode 32.48 -> **35.67 tok/s** (+9.82%) @ 512p and 31.53 -> **34.69 tok/s** (+10.02%) @ 4096p; prefill 315.26 -> **328.02 tok/s** (+4.05%) @ 512p and 261.29 -> **272.61 tok/s** (+4.33%) @ 4096p
file: 2026-12-05-metal-iq-matvec-gemm-m1max.md
