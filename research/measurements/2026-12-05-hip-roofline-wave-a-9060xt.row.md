date: 2026-12-05
question: HIP Roofline Wave A (Ministral 3 GQA Split-K + hipGraph + chunk 2048; Bolt layered ungated + FP8 out) on RX 9060 XT
setup: RX 9060 XT (gfx1200, 16 GB VRAM, 64 GB RAM), ROCm 10.1, 3 interleaved rounds via tona-server
result: Ministral 3 decode 459/3.5K/4.8K/6.9K ctx 31.9/23.2/20.7/17.7 -> 34.6/32.8/32.0/31.2 tok/s (+8.5/+41.3/+54.4/+75.7%, ~92% DRAM roofline), prefill +11.4..15.8%; Bolt 4K prefill 2111 -> 2310 tok/s (+9.4%, NLL +0.0010 PASS)
file: research/measurements/2026-12-05-hip-roofline-wave-a-9060xt.md
