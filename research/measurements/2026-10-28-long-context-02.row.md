date: 2026-10-29
question: Long context again, idle desktop; where does the 128K prefill time go?
setup: server, MTP, `--ctx 262144`, 3 rounds; rocprofv3 kernel trace at 128K
result: prefill 1,630 / 1,615 / 1,538 / 1,394 / 1,047 / 597 tok/s at 8K / 16K / 32K / 64K / 128K / 250K (spread ≤ 0.3 %), decode after 68 / 67 / 65 / 56 / 55 / 45; at 128K `k_topk` 30.5 s and attention 24.0 s of 121.9 s GPU time
file: 2026-10-28-long-context
