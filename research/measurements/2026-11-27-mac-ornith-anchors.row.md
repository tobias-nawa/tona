date: 2026-11-27
question: Mac (M1 Max 32 GB, #75): Ornith 1.5 35B-A3B (Q4_K_M) on the new Metal module, decode and prefill at 16K, 32K and 64K with 1, 2 and 4 agents
setup: `scripts/bench-anchors.py` (one server start per point, `TONA_SEQS` = agents, prompts just under the context, round 0 prefill, rounds 1 to 4 decode at depth), 16K×1 3 starts, the rest 2, 4 rounds each; no drafter; quiet check warning before (load of the smoke test), ok after
result: **decode** 16K 26.4 (1 agent), 13.2 per agent / 26.1 together (2), 6.6 / 26.2 (4); 32K 18.4; 64K 11.4 (spread at most 1.3 %); 4K smoke 39.5. **prefill** 281 (16K), 184 (32K), 107 (64K), 429 (4K). Below the plan from 16K on: the decode attention reads its f32 KV at about 40 GB/s (12 % of the bandwidth, 1.0 to 1.1 ms per 1,000 positions); agents together equal one agent (control for #82)
file: research/measurements/2026-11-27-mac-ornith-anchors.md
