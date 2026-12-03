date: 2026-11-14
question: Mac (M1 Max, #108): order effect of the server A/B
setup: `scripts/ab.py --workload set` A/A (same build and environment), DM-T + MTP-164, 6 fixed rounds, with a load sampler (page-ins, compressions, memory level, CPU and GPU use, sums only); warning (5.7 % other CPU) before, ok after
result: no order effect (code +1.0 % [−1.2, +3.3], text −0.6 %, signs mixed); two speed states 6 % apart in blocks of minutes: slow starts paged in 0.9 to 6 GB, fast ones at most 0.3 GB, memory level 3 to 9 %; the mapped weights are dropped and paged in again under memory pressure; ab.py now logs the load per server start (`--load-log`)
file: [2026-11-14-mac-ab-order.md](2026-11-14-mac-ab-order.md), [A/A](2026-11-14-mac-ab-order-aa.md)
