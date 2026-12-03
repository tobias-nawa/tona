date: 2026-10-30
question: What limits the prefill attention kernel at long context, and does a pipelined gather help (#78)?
setup: server, MTP, rocprofv3 kernel trace at 130K tokens (3 rounds against main), micro-benchmark of the kernel, KV in VRAM and in pinned RAM; bench-set + 13K prefill (3 rounds)
result: `k_attn_wmma` is limited by PCIe bandwidth and L2 sharing with KV in RAM (random selections 42 us per token-layer = 56 GB/s), not by latency; pipelined gather (bit-identical) only for KV in VRAM: kernel 6.19 -> 5.76 s at 128K (-7 %), whole prefill unchanged beyond noise; RAM path unchanged (24.05 vs 24.06 s). Prefill 16K / 32K / 64K with KV in VRAM against RAM: 1,738-1,760 / 1,758 / 1,738 vs 1,702 / 1,600 / 1,507 tok/s (+15 % at 64K despite 22 fewer expert slots; 128K +2 % with half the slots). Decode code 88.0 vs 88.2, text 64.0 vs 64.0; 13K prefill 1,797 -> 1,822 tok/s
file: 2026-10-30-prefill-attn
