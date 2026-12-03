date: 2026-11-15
question: Mac (M1 Max, #108): the target pass committed in two halves (`TONA_METAL_EARLY_COMMIT`), k = 2 by default
setup: server `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, DM-T + MTP-164, `TONA_GPU_GAPS=500`, `--load-log on`: A one command buffer, B k = 2, 6 rounds; sweep k = 1 vs 4 and 8 vs 2, 2 rounds each; ok before, after: GPU busy at 60 s, ok at 80 s
result: decode text +1.25 % [+0.33, +2.18] (decided), code +0.26 % [−0.75, +1.27], @8000 +0.50 % [−0.27, +1.26], prefill@8000 +0.90 % (open); answers identical; encoding target 0.83 → 0.11 ms, idle 3.36 → 2.81 ms per target pass; GPU idle between the halves 0.04 to 0.54 ms by workload, the same at every k
file: [2026-11-15-mac-early-commit.md](2026-11-15-mac-early-commit.md), [A/B](2026-11-15-mac-early-commit-server-ab.md), [k 1 vs 4](2026-11-15-mac-early-commit-k14-server-ab.md), [k 8 vs 2](2026-11-15-mac-early-commit-k82-server-ab.md)
