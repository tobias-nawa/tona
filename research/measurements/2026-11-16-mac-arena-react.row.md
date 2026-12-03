date: 2026-11-17
question: Mac (M1 Max, #108): DM-T arena without a reserve, giving back what other programs lose (`TONA_METAL_ARENA_REACT`), against no arena and the default budget
setup: one server per arm, 60 s of 200-token requests, compressions sampled every 50 ms; 3 rotated rounds
result: compressed during requests (median) A 156 MB, B **0**, R 4861 MB; decode A **34.1**, B 29.7, R 30.5 tok/s; R regrows to 16.7 of 17.05 GB; the reserve stays
file: research/measurements/2026-11-16-mac-arena-react.md
