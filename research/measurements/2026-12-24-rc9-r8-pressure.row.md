date: 2026-12-24
question: Does a decode stall, abort or run slow when the page cache is busy, on the 1.0.0-rc.9 batch (R8, Coder, RX 9060 XT)?
setup: R8 (10 pairs 30K/130K, 5 under page-cache pressure, context 140,000, 200 tokens greedy), build f95a945f, a CPU build ran beside it, one run
result: 0 failed requests; **decode** pressured 59.7 (30K) and 53.3 (130K) tok/s against 68.9 and 62.8 unpressured, 3 of 10 pressured requests below 55 tok/s (the limit); evicted time per pressured request mean 0.69 s, maximum 1.96 s; longest episode 0.6 s; against rc.8 on the quiet machine (4 pairs, 130K) **decode** under pressure 60.5 against 61.1 tok/s, -1.1% [-5.0, +2.9], so the 53.3 does not come from the batch: pass
file: research/measurements/2026-12-24-rc9-r8-pressure.md
