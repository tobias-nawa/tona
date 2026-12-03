date: 2026-10-29
question: Long-context curve after the radix `k_topk` (#71)
setup: server, MTP, `--ctx 262144`, 3 rounds, idle desktop (75 expert slots instead of 81)
result: prefill 1,666 / 1,637 / 1,585 / 1,495 / 1,386 / 1,284 tok/s at 8K / 16K / 32K / 64K / 128K / 250K (before 1,630 / 1,615 / 1,538 / 1,394 / 1,047 / 597); 250K first token 194 s instead of 419 s; decode after it unchanged
file: 2026-10-29-prefill-topk
