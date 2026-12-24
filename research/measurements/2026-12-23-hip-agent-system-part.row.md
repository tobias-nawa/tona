date: 2026-12-23
question: Does the second request of an agent with the same 8.4K-token system part reuse it from the SSD when no whole copy fits in RAM (#1644)?
setup: RX 9060 XT (`gfx1200`), Inkling 2 Mini IQ3_S int4 KV with DSpark, context 12,288; request 1 and 2 on one server with the free RAM forced, then a cold start with an empty cache; 3 timed pairs in alternating order without the deterministic mode (build `6565d749`), plus the earlier deterministic runs; quiet_check warnings only; `TONA_MEM_PRESSURE=0`
result: first token of request 2 with 8,413 of 8,424 tokens reused from the SSD 0.36 to 0.37 s against 4.29 to 4.37 s cold, 3 pairs in alternating order, answers equal; server prompt time of request 2 0.3 s; an earlier run with a forced low RAM (idle model unload and reload) took 1.7 s and does not count; the deterministic mode takes 140 s for the cold prompt and its times are not speeds
file: research/measurements/2026-12-23-hip-agent-system-part.md
