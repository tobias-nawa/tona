date: 2026-11-16
question: Mac (M1 Max, #108): DM-T, arena planned to the working set; B makes the arena purgeable (`TONA_METAL_ARENA_PURGEABLE=1`, 180 s window)
setup: `scripts/ab.py --workload set,server --targets 8000:100 --ctx 32768`, 6 rounds (3 more repeated: system backups); load log on, nothing closed
result: decode equal in the 4 calm rounds (medians 34.8/34.7, 23.4/23.4, 19.6/19.6); **prefill@8000 -1.6 to -5.4 % in 3 of 4** (finding); rounds 5 and 6 under 21 to 28 GB of compression per start, not comparable; answers identical
file: research/53-mac-purgeable-arena.md
