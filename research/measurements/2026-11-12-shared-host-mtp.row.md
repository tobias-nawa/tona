date: 2026-11-12
question: Does moving the MTP vocabulary map, the MTP bookkeeping and the scorer cache into `engine/core/` (#127 step 2) leave tokens, goldens and speed of the reference unchanged?
setup: A main 126e0c7 (`tona127b-base`), B branch 127-shared-host-2; unit replay old/new, all goldens (gpu, cpu, prefill, server 36 cases), `ab.py` `mid,long` deterministic, `short` deterministic and twice in production mode (6 rounds each, decode and prefill named per row)
result: unit and goldens identical; SHAs of 30K and 130K equal and equal to `bench/sha.toml`; decode@30000 -0.01 %, @130000 -0.42 %, prefill -0.15 / -0.13 %; production decode@2000 -0.71 % [-1.32, -0.10] in run 1, +0.21 % [-0.21, +0.64] in run 2 (noise); `mtp_dyn` and `mtp_stale` equal
file: research/measurements/2026-11-12-shared-host-mtp.md
