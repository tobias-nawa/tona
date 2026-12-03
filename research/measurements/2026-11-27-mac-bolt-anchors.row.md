date: 2026-11-27
question: Mac (M1 Max 32 GB, #75): Bolt 74B-A9B (nemotron_h_moe, 22.0 GB) on the new Metal module, decode and prefill at 16K, 64K and 128K with 1, 2 and 4 agents
setup: `scripts/bench-anchors.py` (one server start per point, `TONA_SEQS` = agents, prompts just under the context, round 0 prefill, rounds 1 to 4 decode at depth), 16K×1 3 starts, 16K×2/×4 and 64K×1 2, 64K×2 and 128K×1 1; no drafter; quiet check "do not measure" before (quieted once, measured anyway, load as sums in the file), ok after
result: **decode** 16K 17.3 (1 agent), 8.7 per agent / 17.4 together (2), 4.26 / 17.0 (4); 64K 10.0 (1), 5.09 / 10.2 (2) (spread at most 1.0 %); 4K smoke 20.9. **prefill** 116.5 (16K), 57.3 (64K), 112 (4K). 128K×1 failed: the prefill (about 34 tok/s by the measured slope) outlasted the client's 1 h deadline. Decode attention reads its f32 KV at about 19 GB/s (16 Q heads per KV head re-read it); weights about 107 GB/s
file: research/measurements/2026-11-27-mac-bolt-anchors.md
