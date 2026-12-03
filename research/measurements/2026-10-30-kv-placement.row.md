date: 2026-10-30
question: KV placement (#80): what do the expert slots cost against the KV place, and does staging the KV of the running layer in the borrowed slots speed up the prefill?
setup: server, MTP, 3 rounds alternating against main, desktop on the GPU; `--ctx 262144` (KV 3.62 GB in pinned RAM, 78 slots), `--ctx 70000` and `--ctx 140000` for the slots
result: **prefill** cold 8K / 16K / 32K / 64K / 128K / 250K: 1,677 / 1,644 / 1,576 / 1,502 / 1,395 / 1,289 tok/s on main, 1,724 / 1,750 / 1,778 / 1,773 / 1,728 / 1,622 with staging (+2.8 / +6.4 / +12.8 / +18.0 / +23.9 / +25.8 %); follow-up of 6-30K new tokens on 67K old +26 %; **decode** 43-45 ms per pass on both, bench-set code 88.0 / 87.9 and text 64.0 / 63.9 tok/s; tokens bit-identical; 42 instead of 82 slots cost 15 % prefill at 128K and 3-4 ms per decode pass
file: research/measurements/2026-10-30-kv-placement.md
