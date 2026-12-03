date: 2026-11-16
question: Mac (M1 Max, #108): DM-T with the arena, profile and governor; B sleeps half of each arena stop's expected wait (`TONA_METAL_STOP_SLEEP=0.5`) before spinning
setup: `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, 6 rounds (4 more repeated: system backups); load log on, nothing closed
result: our CPU **78 → 44 % of a core**; decode-code -0.39 % [-4.96, +4.18], decode-text +0.05 %, decode@8000 -0.70 %, prefill@8000 +0.15 %, but rounds 2 to 5 **-1.3 to -4.2 % decode** (round 6's A start disturbed); switch stays off
file: research/measurements/2026-11-16-mac-arena-stop-cpu.md
