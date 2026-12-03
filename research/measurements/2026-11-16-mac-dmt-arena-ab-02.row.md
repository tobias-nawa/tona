date: 2026-11-16
question: Mac (M1 Max, #108): DM-T with the expert arena (`TONA_METAL_ARENA_GB=auto`, no profile) against DM-T without; memory displaced per start
setup: same workload, 2 rounds AB BA (2 repeated: system backup); load log on, nothing closed
result: B vs A: **decode-code -57.3 %** [-58.8, -55.8], decode-text -47.4 %, decode@8000 -47.2 % (outside the plan), prefill@8000 -4.3 %; compressed per measured start **53 to 1,848 MiB with the arena against 10 to 16 GB without**
file: research/measurements/2026-11-16-mac-dmt-arena-ab.md
