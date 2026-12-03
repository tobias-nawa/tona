date: 2026-10-30
question: IndexCache decode gain on main after #74: 12 / 6 / 4 full indexer layers
setup: server, MTP, `--ctx 262144`, KV in pinned RAM, 79 expert slots, 3 rounds alternating, desktop on the GPU
result: decode pass 250K: 46.4 / 44.3 / 44.2 ms (-4.5 % with 6), 128K: 43.9 / 42.7 / 44.9 ms (-2.7 % with 6); prefill unchanged (1,292 / 1,393 tok/s at 250K / 128K)
file: 2026-10-30-indexcache-main
