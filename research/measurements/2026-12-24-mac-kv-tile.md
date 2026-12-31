# One dequantized KV tile per threadgroup for Ministral and Inkling on the Mac (2026-12-24)

Plan: the int8 decode attention of Ornith and Bolt converts a tile of 8 cells once per threadgroup
(2026-12-24-mac-ornith-kv8.md). The same piece (`kernels/kv_tile.metal`: the tile, one stage loop, a read per format)
now serves Ministral's int8 rows (`m3_attend_gpart_kv8`) and Inkling's int8 and int4 rows of the global visits
(`inkling_attend_part_q`). Ministral 3 14B has 32 Q heads on 8 KV heads and Inkling 2 Mini 24 on 8, so each cell was
converted 4 and 3 times. Expectation: the same bits as before (both kernels keep the cell order and every value);
attention time down by the share of the conversion; decode at 64K up by attention's share of the token. Inkling has
only 4 global visits in 24 layers, so its gain is the smallest. Drop rule (coordinator): under 2% on a model's
decode, the model keeps its old kernel and gets a drop record here. Checks, in this order: the microbenchmark of 10
layers alone (outside the repository, random rows, median of 10 passes), ctest -L gpu, then tona-bench -d 128,
build `30862a9dc` (old) against the tile (new), alternating: Ministral and Inkling at 4K (3 rounds, both orders) and
64K (1 round, both orders), Inkling without its drafter, so the rate is the target's alone. Expected duration 40
min (it took 85 min: a 64K prefill of Ministral alone takes 13 min). Active tooling: none for the speed runs.

## Microbenchmark (10 layers, one token, ms per pass, two runs each)

| Kernel | 4K cells | 64K cells |
|---|---|---|
| Ministral int8, per simdgroup | 1.242, 1.451 | 18.903, 18.905 |
| Ministral int8, tile | 0.917, 0.941 | 13.700, 13.702 |
| Inkling int4, per simdgroup | 2.528, 2.538 | 39.475, 39.564 |
| Inkling int4, tile | 1.863, 1.960 | 28.706, 28.824 |
| Inkling int8, per simdgroup | 2.388, 2.412 | 37.642, 37.720 |
| Inkling int8, tile | 1.841, 1.846 | 28.384, 28.688 |

Every output equal to the per-simdgroup kernel's bit for bit. Ornith on the shared piece: 11.25 ms at 64K as before.

## tona-bench, old (`30862a9dc`) against the tile

`tona-bench MODEL -p N -d 128 --ctx N+2048`, the same weights and sandbox home for both builds. Medians in tok/s; at
4K 3 rounds each (range in brackets), at 64K one round each. The 4K pairs ran in both orders (old, new, new, old); the
64K pairs ran new then old for Ministral, and new then old for Inkling.

| Run | Prefill old | Prefill new | Decode old | Decode new | Decode change |
|---|---|---|---|---|---|
| Ministral 3 14B, 4K, pair 1 | 174.62 [171.49, 175.53] | 176.38 [171.38, 176.51] | 25.75 [25.62, 25.77] | 26.74 [26.64, 26.81] | +3.8% |
| Ministral 3 14B, 4K, pair 2 | 171.29 [171.27, 171.35] | 171.38 [171.36, 171.49] | 25.61 [25.60, 25.76] | 26.55 [26.54, 26.63] | +3.7% |
| Ministral 3 14B, 64K | 84.19 | 84.22 | 8.88 | 10.94 | +23.2% |
| Inkling 2 Mini, 4K | 305.46 [305.43, 305.53] | 305.50 [305.31, 305.53] | 24.37 [24.31, 24.47] | 25.02 [24.95, 25.07] | +2.7% |
| Inkling 2 Mini, 64K | 212.90 | 212.51 | 13.70 | 15.72 | +14.7% |

Read against the plan: the same bits (ctest -L gpu 18 of 18, test_kv_q8 equal); prefill unchanged within 0.2% (the
prefill attention is another kernel); decode up on both models, more with depth as expected. The 4K gains are 3.7%
and 2.7%, both above the 2% drop rule, so both models keep the tile. At 64K Ministral's decode gains 23%, close to
the share the microbenchmark predicts (5.2 ms of 10 layers saved, 40 layers: about 21 ms of a 113 ms token). Inkling's
4 global visits give 15% at 64K, more than the plan expected: its visits each read the whole 64K window, so attention
is a larger share of the token than the layer count suggests. Only the 64K pairs are single rounds; their gains are
far outside the 4K spread (under 1%).

Conditions: the quiet check at the start warned (load average 3.95, the build of the old binary had just ended);
the 4K Ministral pair 1 ran at load 2.97 and 2.13, every later run under 2.0. Quiet check at the end: ok. On AC power,
battery 100%. The run was cut after the Ministral 64K new run and the rest restarted with one pair per depth for
Inkling (the planned 64K reverse order did not fit the time).

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 4.19, 9.8, 7.02
- CPU use by other programs over 0.5 s: 13.3 % of all threads
- sandbox: no
- Commit: `30862a9dc` (dirty tree)
