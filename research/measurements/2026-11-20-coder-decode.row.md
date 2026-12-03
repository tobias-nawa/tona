date: 2026-11-20
question: Where does the Coder decode pass go at 2K/16K/64K, how much of it are PCIe-read experts, and do the prefetch cap (4/6/8/12/16), static slot reallocation or the paper levers (KVBuffer, DraftExpert) help (#175)?
setup: `scripts/ab.py` 2 to 3 rounds, Coder `server` 2000:300,16000:100, ctx 262144, MTP, A/A for the profile, `TONA_PREFETCH` in B
result: Pass 38 to 43 ms at width 3.4 to 4.6, flat over context (qsa.attn 2.0 to 2.3 ms). Experts: 24.7 per layer and pass, 2.7 of them over PCIe = 5.1 ms (39 us each, 12 % of the pass), the other experts at 86 % of the bandwidth roofline. Decode (MTP) 70.6 / 67.8 / 74.1 tok/s at 2K / 16K / 64K, prefill 1,460 to 1,870 tok/s. `TONA_PREFETCH` 4/6/8/12/16: decode@2000 -1.2 / -0.2 / 0 / -1.4 / -4.5 %, the default 8 is the optimum; static slot reallocation 0.3 % less miss mass; KVBuffer and DraftExpert not worth building. No speed change.
file: research/measurements/2026-11-20-coder-decode.md
