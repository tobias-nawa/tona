date: 2026-11-12
question: Mac (M1 Max, #108): does the half-precision simdgroup MMA mat-vec for 4-token chunks (`TONA_METAL_MMA`, lossy) keep quality and speed up the server?
setup: quality: `tona-width-nll` DM, f32 W1 against MMA W4, code/shell/text 10,000 tokens each, block bootstrap; passes: `tona-bench -b 4..8` ABBA; server: `scripts/ab.py --workload set`, same build, A f32 / B MMA, 2 rounds AB BA (decided), DM + MTP-164; AC power, quiet before, run's own GPU tail after
result: Δ(−log p) **+0.0010 to +0.0018 nats**, all intervals contain 0 (upper ends ≤ 0.0038), KL 0.004 to 0.005, top-1 96.7 to 98.0 %; pass W4 92.4 -> 85.3 ms, W8 171.6 -> 159.9; server decode code **31.8 -> 34.1 tok/s (+7.4 % [+6.1, +8.7])**, text **24.6 -> 25.8 (+4.9 % [+3.0, +6.8])**; default on
file: [2026-11-12-mac-mma-server-ab.md](2026-11-12-mac-mma-server-ab.md), [quality](2026-11-12-mac-mma-quality.md), [pass costs](2026-11-12-mac-mma-pass-costs.md)
