date: 2026-11-18
question: Desktop submission latency next to Tona (#168): headless Vulkan canary (a fill every 20 ms, 16.7 ms frame budget) while Tona idles, decodes and prefills; arms default, `TONA_FREE_CUS` 4 and 8, `TONA_MEGA_YIELD_MS` 10 and 2, canary priority HIGH
setup: `tools/desktop_latency.py`, 12 exclusive queue jobs (2 per arm, forward and reverse)
result: decode phase frame hit rate: default 40.7 %, 4 CUs free 98.3 % (**decode** -4.4 %, **prefill** -6.0 %), 8 CUs free 100 % (decode -13.3 %, prefill -13.6 %); canary p50 in decode 18.8 / 0.27 / 0.24 ms; yield 10 and 2: no effect; HIGH priority refused to an unprivileged client
file: research/measurements/2026-11-18-desktop-latency.md
