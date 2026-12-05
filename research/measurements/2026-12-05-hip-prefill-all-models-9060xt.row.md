date: 2026-12-05
question: Cross-model HIP prefill optimization (Ministral 3, Kolibri 1.1, Inkling 2 Mini, Bolt 74B, Coder IQ1_M) plus native IQ1_M/IQ2_XS Kolibri 1.1 HIP support on RX 9060 XT (#350)
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), 3-round interleaved A/B (`1b772963` vs optimized) across all 6 launch models at 4K + Ornith 1.5 13.3K Rule 1 counter-check, Rule 3 4K NLL on all 5 models + Kolibri IQ2_XS vs Q4_K_M, and 8/8 GPU unit test suites
result: 8/8 GPU unit tests & 5/5 Rule 3 NLL pass; 4K prefill: Ministral 3 185 -> **2,915 tok/s** (15.8x), Kolibri Q4_K_M 345 -> **2,871 tok/s** warm (8.32x), Kolibri IQ2_XS **3,843 tok/s** & **74.5 tok/s** decode (+0.0357 nats vs Q4_K_M), Inkling 1,212 -> **2,088 tok/s** (+72.3 %), Bolt 1,693 -> **1,929 tok/s** (+13.9 %), Coder 2,350 -> **2,428 tok/s** (+3.3 % warm / +8.8 % cold), Ornith 1.5 5,133 -> **5,126 tok/s** (13.3K, zero reg.) & **5,311 tok/s** (4K)
file: 2026-12-05-hip-prefill-all-models-9060xt.md
