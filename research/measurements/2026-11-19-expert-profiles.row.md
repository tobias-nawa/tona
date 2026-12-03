date: 2026-11-19
question: Expert usage profiles for Bolt and Ornith (mixed code and prose slice, disjoint from the A/B prompts), not only the Coder (#175)
setup: `scripts/ab.py` AB/BA, same build in both arms (A = `TONA_EXPERT_PROFILE=none`), Bolt `prose` and `server` 2K/16K code (4 rounds), Ornith `server` 2K/16K (6 rounds), Coder A/A `short` (2 rounds); queue exclusive
result: **prefill** Bolt +5.1 % at 2K prose (1357 to 1427 tok/s), +5.0 % at 2K code, equal at 16K; Ornith +20.2 % at 2K (2291 to 2753), equal at 16K. **Decode** Bolt +4.1 % (prose) and +3.9 % (code) at 16K, -1.2 % / -0.4 % at 2K; Ornith +1.9 % at 2K, -0.6 % at 16K. Output SHA equal; Coder A/A flat (within 0.3 %)
file: research/measurements/2026-11-19-expert-profiles.md
