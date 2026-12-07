date: 2026-12-06
question: Metal Qwen4-35B-A3B fused `mve_swiglu_q4k` (`pass_layers.mm`) and Kolibri 1.1 `scores_` 32 MiB scratch cap (`kolibri_score_batch`) on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, battery power), 3-round interleaved A/B (`tona-bench --backend metal -d 64 -r 1`) on Qwen4-35B-A3B and Kolibri 1.1 (`512p`/`4096p`) + 9/9 Metal `ctest` (`kolibri_score_batch_cap`) + `TONA_DETERMINISTIC=1` bit-identity
result: 9/9 `ctest`, 2/2 bit-identical (`qwen4` 145/145, `kolibri11` 151/151); Qwen4-35B-A3B decode **+1.15%** (512p) / **+0.57%** (4K, 0% overlap); Kolibri 1.1 neutral (+0.12% / -0.33%) while capping 256K-ctx `scores_` from 2 GiB to <= 32 MiB; single-loop `mve_situ` dropped (-1.69%..-2.24% on Inkling 2)
file: research/measurements/2026-12-06-metal-qwen4-and-safety-m1max.md
