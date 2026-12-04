date: 2026-12-03
question: Inkling 2 Mini Metal width bit-identity fix and Split-K attention speedup on Apple M1 Max 32 GB (#49)
setup: Apple M1 Max 32 GB, Metal (`--ctx 8192`), 3-round `tona-bench` and `tona-server` Plain vs DSpark (`TONA_DETERMINISTIC=1`)
result: `tona-check` 6/6 top-1, 0/40 1-slot & 0 2-slot width bit-diffs; `tona-bench` plain decode 21.95 tok/s (+271 %, 3.71x) at 512p and 20.85 tok/s (+696 %, 7.96x) at 4096p; prefill 237.25 / 158.17 tok/s
file: 2026-12-03-metal-m1max-inkling-opt.md
