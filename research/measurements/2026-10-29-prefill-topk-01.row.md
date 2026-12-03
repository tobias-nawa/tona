date: 2026-10-29
question: Does a radix `k_topk` with identical selection speed up long-context prefill (#71)?
setup: server, MTP, `--ctx 262144`, engine sources as prompt, 3 interleaved rounds against main; bench-set + lang (decode)
result: prefill 16K / 64K / 128K / 250K: 1,591 / 1,393 / 1,066 / 635 -> 1,651 / 1,507 / 1,397 / 1,286 tok/s (250K: 194 s instead of 417 s); `k_topk` at 128K 30.5 -> 1.3 s; output bit-identical (golden, 130K tokens); decode code 88.2 vs 88.3, text 64.3 vs 64.3
file: 2026-10-29-prefill-topk
