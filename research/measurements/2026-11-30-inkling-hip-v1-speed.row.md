date: 2026-11-30
question: What are the decode and prefill rates of the version 1 Inkling-2-Mini forward pass (host loop, F32, #49)? (A/A of `c483dd03`, IQ3_S file, no drafter, `--ctx 8192`, 4 rounds)
setup: `scripts/ab.py` workload `server`, targets 512:200 and 4096:200
result: decode 26.8 tok/s at 512 prompt tokens and 21.9 at 4096 (spread 0.4 %); prefill 335 tok/s at 512 and 161 at 4096 (spread 0.2 %, two outlier starts at 512); the decode runs at 25 % of the 109 passes/s ceiling
file: research/measurements/2026-11-30-inkling-hip-v1-speed.md
