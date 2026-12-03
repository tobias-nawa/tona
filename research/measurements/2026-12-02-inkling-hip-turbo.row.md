date: 2026-12-02
question: How much faster do fused decode ops, grouped-head split-K decode attention, FP16 KV cache, 1024-token prefill chunks, 2D short-conv, and WMMA BF16 controller/router GEMMs make Inkling-2-Mini IQ3_S on HIP (#49)?
setup: `scripts/ab.py` (`tona-server`), `origin/main` (`13d1d7ec`) against `perf/inkling-hip-turbo`, `512:200,4096:200` at `--ctx 8192`, 2 rounds AB/BA, RX 9060 XT (`exclusive` queue)
result: Decode 47.9 to 61.1 tok/s at 512 (+27.4 %), 40.0 to 56.4 at 4096 (+40.8 %); prefill 616.1 to 1,066.3 at 512 (+73.1 %), 630.7 to 1,245.5 at 4096 (+97.5 %); rule 3 pass (prefill +0.0024 [-0.0001, +0.0058], decode +0.0037 [-0.0023, +0.0097] nat); quiet check warning (desktop VRAM only before run)
file: research/measurements/2026-12-02-inkling-hip-turbo.md
