date: 2026-12-07
question: Final authoritative 6-model Apple M1 Max 32 GB benchmark sweep combining `origin/main` (`#473` `dequant_f16` + `dn_step_sub8`, `#495`, `#470`) with Metal Waves 2–9 (`ce5e7e74`)
setup: Apple M1 Max 32 GB (24-core GPU, 400 GB/s unified memory, AC Power, 80% battery, post-run quiet check ok), 3-round `tona-bench` (`512p`/`4096p`/`16384p`) + 3-prompt E2E `tona-server` with default drafters + 9/9 Metal `ctest` + `tona-check`
result: 9/9 `ctest`, 5/5 `tona-check` PASS; 4096p prefill / raw b=1 decode / E2E: Ornith 1.5 **617.31** / **62.70** / **58.01** (16K: 501.78), Qwen4-35B-A3B **422.32** / **42.94** / **49.58**, Bolt 74B **214.29** / **24.11** / **32.09** (16K: 202.44), Kolibri 1.1 **299.79** / **40.47** / **42.07** (512p: 367.38, 16K: 270.30), Inkling 2 Mini **305.25** / **26.50** / **25.67** (16K: 279.48), Ministral 3 14B **175.50** / **27.83** / **27.32** (16K: 132.82)
file: research/measurements/2026-12-07-final-sweep-m1max.md
