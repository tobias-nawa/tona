date: 2026-12-06
question: Metal adaptive GPU command-buffer-time prefill attention slice sizing (`AttnSliceSizer`, #179) vs fixed `ATTN_SLICE=512` on Apple M1 Max
setup: Apple M1 Max 32 GB (24-core GPU, battery power), interleaved A/B on Ministral 3 14B (`4096p` 3-round, `16384p` 1-round) + `TONA_DETERMINISTIC=1` bit-identity across `ministral3`/`qwen35moe`/`nemotron_h` + 8/8 Metal `ctest` (`attn_slice_sizer`)
result: 8/8 `ctest`, 3/3 bit-identical (`~2500p` prefill + 16 decode); throughput neutral (Ministral 3 `4096p` +0.04%, `16384p` +0.05%) while enforcing the 0.40 s GPU watchdog safety bound across all 4 Metal attention runners
file: research/measurements/2026-12-06-metal-attn-slice-time-m1max.md
