date: 2026-12-24
question: CUDA (RTX 5060 Ti 16 GB), MinerU 2.5 Pro (text Q8_0, tower F16): does the page reader on the card read a real page with the CPU reader's text, in memory lent by the chat model?
setup: one page of 1000x1300 pixels, 256 tokens, CPU reader with 8 threads against `TONA_READER_GPU=1`; tower, text and loan tests on the card
result: texts equal; request 4.58 s on the card against 172.09 s on the CPU (one run each); tower rows against the oracle relative L2 2.03e-03; real tower 1.93e-03; text worst top-8 logit difference 0.647 against 0.571 for the CPU reader; Ministral cache loan 0 of 109 rows not bit-identical in all scenarios
file: research/measurements/2026-12-24-cuda-page-reader.md
