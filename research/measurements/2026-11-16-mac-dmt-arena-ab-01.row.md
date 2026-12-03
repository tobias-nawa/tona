date: 2026-11-16
question: Mac (M1 Max, #108): DM-T with the expert arena and its own counted profile (`TONA_EXPERT_PROFILE`, 12 prompts) against DM-T without
setup: same workload, 4 rounds AB BA AB BA (2 more repeated: system backup); load log on, nothing closed
result: B vs A: **decode-code -14.3 %** [-17.4, -11.3], decode-text -18.1 %, decode@8000 -17.3 %, prefill@8000 -2.8 % (all within the plan; without the profile -47 to -57 %); compressed per start after the fill 0 to 4.2 GB with the arena against 11 to 27 GB without; our CPU 75 % of one core against 6 %
file: research/measurements/2026-11-16-mac-dmt-arena-ab.md
