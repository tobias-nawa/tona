date: 2026-11-20
question: Where do the Coder's QSA selections read the KV (position histogram at 64K and 128K), and would a hot head by position beat its slot cost (#175)?
setup: `scripts/ab.py` 2 rounds, same diagnostic build in both arms (temporary atomic histogram in `op_topk`, not committed), Coder `server` 64000:100 and 128000:100, ctx 262144
result: Histograms identical in all 4 starts. Share of selected cells in the first 16,384 cells: 24 % (64K), 38 % (128K); first 4,096 cells: 5.8 % (64K), 24 % (128K); the last 4,096 cells before the position 6.7 % / 4.1 %. At 64K the selection is spread evenly. Bound from block 4 of the earlier note (+7.1 % decode@64K for all KV in VRAM) times these shares against the slot cost (-2.2 % decode@2K, -6.3 % prefill@64K for 0.8 GB): no position placement pays, nothing built, the Coder is unchanged
file: research/measurements/2026-11-20-coder-kv-hot-head.md
