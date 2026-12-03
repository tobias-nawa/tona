date: 2026-12-02
question: How much faster does DSpark speculative decoding (`dspark-Inkling-2-Mini-Q8_0.gguf`, 3-layer Q8_0 + BF16 Markov RNN head, HIP-graphed verify with GPU expert deduplication and GQA split-K) make Inkling-2-Mini IQ3_S decode on HIP (#49)?
setup: `scripts/ab.py` (`tona-server`), plain against `--dflash dspark-Inkling-2-Mini-Q8_0.gguf` (default settings), `512:200,4096:200` at `--ctx 8192`, 3 rounds AB/BA, RX 9060 XT (`exclusive` queue)
result: Decode 62.0 to 66.9 tok/s at 512 (+6.9 %, +7.9 % warm, 2.41 tok/pass), 60.2 to 69.7 at 4096 (+15.8 %, 2.74 tok/pass, SHA equal); prefill 907.3 to 884.6 at 512 (-2.4 % warm, -7.5 % incl. cold r1) and 1,253.3 to 1,239.1 at 4096 (-1.1 %); quiet check warning (desktop VRAM only)
file: research/measurements/2026-12-02-inkling-dspark-hip.md
