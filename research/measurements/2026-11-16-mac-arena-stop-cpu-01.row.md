date: 2026-11-16
question: Mac (M1 Max, #108): DM-T with the arena, profile and governor; B sleeps a quarter of each arena stop's expected wait (`TONA_METAL_STOP_SLEEP=0.25`, build with the at-or-past flag test)
setup: `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, 6 rounds (3 more repeated: system backups); load log on, nothing closed
result: our CPU **77 → 58 % of a core**; decode-code +2.13 % [-1.85, +6.12], decode-text +1.60 %, decode@8000 +0.91 %, prefill@8000 -0.28 %, all undecided; no decode loss, answers identical
file: research/measurements/2026-11-16-mac-arena-stop-cpu.md
