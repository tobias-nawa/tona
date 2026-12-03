date: 2026-11-16
question: Mac (M1 Max, #108): DM-T without arena, with the default arena (13.65 GB), with the arena planned to the working set (17.05 GB): other programs' compression while passes run
setup: one server per arm, 60 s idle and 60 s of 200-token requests, compressions sampled every 50 ms; one run each, quiet machine
result: compressed during requests 123 / **0** / 5399 MB, wired 28.7 / 26.2 / 29.5 GB, decode **34.4** / 29.6 / 30.5 tok/s; idle 0 MB in all; the arena stays off for models that fit
file: research/measurements/2026-11-16-mac-arena-default-wired.md
