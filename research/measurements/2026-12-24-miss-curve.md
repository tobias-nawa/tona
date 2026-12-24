# Expert miss curves and the cache placement of the rule, 2026-12-24

Question: how many of a decode pass's expert picks miss the slots of their layer at each slot count, and does the
choice between "cache whole" and "split" (cache rule, #1646) change with the curve or with a 15% higher price per miss?

## Plan (written before the runs)

- PROOF: the Ornith curve comes from the engine's own counters (backend bench, decode only, 12 to 139 slots, 3 repeats);
  the Coder curve from one routing trace replayed with an LRU cache (`tools/cache_sim/curve.py`). Large enough: five
  slot counts spanning the 8 GB case (12 and 40 slots) up to the 16 GB case (139 slots).
- NOT BIGGER: one start per model, 4 cold prompts of about 3,950 tokens, 128 new tokens each for the trace; the bench
  runs 3 repeats in one start. No second model, no prefill replay (prefill passes are dropped from the replay).
- STOP: the trace start ends after the 4th prompt (checked every minute); the replay runs on the host in about 1 s.
- Expectation: predicted step time within 15% of the measured one at every slot count.
- Tooling active: bench and trace starts only; the farm was building during the bench (load 29 to 48), so its tokens per
  second are low-biased and its counters are not affected.

## Test conditions

Ornith: farm card (RTX 5060 Ti, 16 GB), no MTP, one sequence, int8 KV, deterministic, output hash equal at every slot
count and repeat. Coder: AMD Radeon RX 9060 XT (gfx1200, 15.9 GiB), IQ1_M, MTP head, 69 slots at the start used
`TONA_ROUTE_TRACE_P`; the replay is host code. Machine state at the Coder trace (hw_report, quiet check at 15:34):
Ryzen 9 9950X, 60.5 GiB RAM, load 6.6, other programs 40% of the threads (a measurement of ours ran beside it), which
does not change the routing; no speed is taken from that start.

## Results

Misses per pick (share of the picks that miss; Ornith 40 layers x 8 experts, Coder 48 layers x 10 experts).

| Slots per layer | Ornith steady | Ornith cold | Ornith decode tok/s (steady) | Coder replay (LRU) |
|---:|---:|---:|---:|---:|
| 12 | 0.485 | - | 28.8 | 0.537 |
| 40 | 0.275 | - | 43.7 | 0.215 |
| 69 or 70 | 0.157 | - | 63.8 | 0.114 |
| 99 | 0.102 | 0.114 | 75.9 | 0.063 |
| 139 | 0.028 | 0.080 | 99.3 | 0.027 |
| 200 | - | - | - | 0.005 |

Step time of the price against the measured decode (Ornith, farm loaded): 8.6 ms with every expert resident plus 0.13 to
0.19 ms per missed expert, which is the expert size over the pinned copy rate (14 GB/s). The price takes the copy rate
for a miss (was: half the mapped read rate). Predicted against measured: -15, -12, -4, -4, -5 % at 12, 40, 70, 99, 139
slots (the model is too fast at 12 and 40 slots).

Placement at 7,700 MiB (8 GB class), 11,700, 15,850 and 24,000 MiB free, 1 and 2 agents, asked 65,536 and 262,144
positions, with the steady curve against the cold curve and the price per miss x1.00 against x1.15
(`ornith_place`): every cell of the 4 x 2 x 2 grid gives the same hot head and the same slot count under all four
variants. 8 GB, one agent: 68 slots at 65,536 and 38 slots at 262,144 (cache whole). 8 GB, two agents, 262,144: cache
in host memory (hot 0), 75 slots, 74 ms against 251 ms for a chat that fills it. Only the predicted step time moves
(up to 20% between steady and cold at 16 GB, 6 to 8% for the price). The choice of the curve and of the price does
not change a decision on 8, 12, 16 and 24 GB.

Kolibri: no code (always the full 262,144 positions). Expert slots with 65,536 against 262,144 positions, one agent,
free VRAM 7,700 / 11,700 / 15,850 MiB: IQ2_XS 100 vs 91 (-9.0%), 184 vs 174 (-5.4%), 270 vs 261 (-3.3%); Q4_K_M 46 vs
42 (-8.7%), 83 vs 79 (-4.8%), 121 vs 117 (-3.3%).

Estimated tokens per second of Ornith under the 10% rule (decode without MTP, from the price and the curve above, no card
run; the two-agent rows are before the shared budget: a lone chat loses 13.6% and 12.8% of the one-agent base-context rate
there, so context and second chat together exceed 10% until that step is written):

| Card (free) | Agents | Lone chat: context per agent, slots per layer, tok/s | Base-context chat: slots, tok/s |
|---|---|---|---|
| 12 GB (11,700 MiB) | 1 | 262,144, 93, 73 | 123, 81 |
| 12 GB | 2 (before the shared budget) | 154,624, 83, 70 | 110, 78 |
| 16 GB (15,850 MiB) | 1 | 262,144, 150, 87 | 180, 94 |
| 16 GB | 2 (before the shared budget) | 194,304, 128, 82 | 167, 91 |

Replay against the engine's counters (the first Coder and Bolt curves were wrong by the method): the text traces of the
farm carry the engine's own hit or miss mark per expert. On the Ornith trace (139 slots) the engine missed 0.0333; the
LRU replay that starts with empty slots gave 0.052 (1.56 times), with slots seeded by the most picked experts of the trace
(the engine starts from the profile) 0.0384 (1.15 times). On the Bolt trace the engine's slot count grew from 144 to 299
during the run; weighted over those, the engine missed 0.0527, the empty replay 0.117 (2.2 times), the seeded replay 0.066
(1.25 times). Cause: the start of the cache, not the policy. `tools/cache_sim/curve.py` now seeds and counts every pass;
the Coder and Bolt curves in the code come from it.

Decision grid of the Coder (real file, 8 to 24 GB, 1 and 2 agents, asked 65,536 and 262,144) with the curve times 1, 0.87
and 0.8 (the replay is up to 1.25 times the engine): every one-agent cell is the same; the two-agent cells move the
context by 4 to 10% (12 GB: 160,768, 167,168, 168,704; 16 GB: 186,624, 199,424, 205,824; the two-agent rows wait for the
shared budget). Times 0.5 changes one one-agent cell (16 GB, asked 262,144: the hot head 83,712 positions with 101 slots
becomes the whole cache with 75 slots), so a replay twice too high would matter; measured, it is not. Bolt (real file, 12
to 24 GB, same variants): no cell changes, the full context is kept everywhere.

Ornith routing trace (139 slots, MTP, 4 cold prompts of 7.8K tokens, 220 decode passes) replayed with LRU: 0.052 misses per
union at 139 slots against 0.0439 that the engine recorded in that start (replay 18% above). The replay counts per union
of the tokens of one pass, the bench per pick, so the other slot counts do not compare one to one.

Not measured: an engine count of the Coder start, the Ornith 122B (file not on the farm or the PC: no curve yet), speed of any placement against another on
a card.

Sources: backend bench counters of the farm, `tools/cache_sim/curve.py`, `engine/models/{qwen35moe,qwen4exp}/miss_curve_data.h`.
