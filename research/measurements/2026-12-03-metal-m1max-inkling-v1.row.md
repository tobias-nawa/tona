date: 2026-12-03
question: Apple M1 Max 32 GB Inkling 2 Mini (+ DSpark) Metal bring-up, Stepped Dynamic KV re-check, and macOS v1.0 smoke tests
setup: Apple M1 Max 32 GB, Metal (`--ctx 8192`), `TONA_DETERMINISTIC=1 tona-check` + 3-round `tona-bench` & `tona-server` Plain vs DSpark
result: `tona-check` 6/6 CPU oracle top-1, byte-equal prefill cuts; initial plain decode 5.91 / 2.62 tok/s (512 / 4K), DSpark 8.50 / 3.49 tok/s (+50.7 % / +32.2 %); Stepped Dynamic KV on Ornith reduced initial KV by 78.9 % (0.198 vs 0.936 GB)
file: 2026-12-03-metal-m1max-inkling-v1.md
