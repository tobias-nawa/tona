date: 2026-10-30
question: Pilot of the threshold benchmark (#76): do task flips follow `IE_IDX_SHARE`, and how many tasks does the curve need?
setup: 2 foreign repos (pydash MIT, boltons BSD-3), 64K shared context, 300 retrieval questions (A) + 60 code tasks with the repo's tests in a sandbox (B), greedy, MTP, thinking off, `work/build/w76`, one run per setup
result: reference A 95.7 %, B 41.7 %; f0 (`IE_DRAFT_N=1`) A 0.000, B 0.133; 8 full layers A 0.0 pp, B -6.7 pp [-19, +6] (f 0.013 / 0.267); layer 0 only A -4.3 pp [-7.6, -1.4], B -20 pp [-33, -6] (f 0.07 / 0.33); n for 3 pp (A) 114 to 610, for 5 pp (B) 840 to 1,050; prompt cache restores the 63K prefix in 0.4 to 0.7 s (first prefill 37 s); time per task A 0.8 s, B 7.7 s
file: research/measurements/2026-10-30-threshold-pilot.md
