date: 2026-11-14
question: Mac (M1 Max, #108): where the GPU waits between decode command buffers (`TONA_GPU_GAPS`)
setup: server `scripts/ab.py --workload set` A/A, DM-T + MTP-164, both arms `TONA_GPU_GAPS=500`, 2 fixed rounds, `--load-log on`; ok before, ok after
result: per decode cycle GPU busy 94.9 ms, idle 4.0 ms (3.5 to 4.9 %): wake 0.50, backend 1.06, outside (shared code) 0.65, inputs 1.25, submit 0.62 ms; no part ≥ 2 ms; any overlap gains at most about 4 % decode
file: [2026-11-14-mac-gpu-gaps.md](2026-11-14-mac-gpu-gaps.md), [A/A](2026-11-14-mac-gpu-gaps-server-aa.md)
