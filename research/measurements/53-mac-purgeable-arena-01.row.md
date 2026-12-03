date: 2026-11-16
question: Mac (M1 Max, #108): DM-T, purgeable arena v2 against the arena of today (both planned to the working set)
setup: `scripts/ab.py --workload server --targets 8000:16 --ctx 32768 --primary prefill@8000`, 2 rounds each (early stop), twice
result: **prefill@8000 -2.50 % [-4.11, -0.89] and -1.68 % [-2.97, -0.39]**, decode@8000 -2.31 % in the second; cause: macOS purges blocks volatile for a few passes during the prefill (145 per 500 stops); answers identical
file: research/53-mac-purgeable-arena.md
