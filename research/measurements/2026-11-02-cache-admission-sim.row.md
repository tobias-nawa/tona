date: 2026-11-02
question: Do CRF admission (llama.cpp #31286) and ClassLRU (#31233) beat our LRU with preloading in simulation (#97)?
setup: CPU simulation `tools/cache_sim/`, two `IE_ROUTE_TRACE_P` traces of 2026-10-25 (610 / 682 passes), 90 slots, hits over the unions from 20 % of the run, preloading as in the server; no GPU, deterministic (spread = the two traces)
result: Reproduced LRU with preloading **91.87 / 90.12 %** (LRFU 92.38 / 91.08 at H = 10); ClassLRU 4 classes, half-life 128 tokens (tuned on one trace, read on the other, same choice both ways) **92.63 / 91.24 %** (+0.76 / +1.12 points); CRF admission -0.3 to +0.09 points on LRU, 0.3 below ClassLRU alone; at 70 slots ClassLRU +1.8 / +1.55, at 110 +0.30 / +0.69; below the +1 point bar on trp1, not above LRFU, no server work; plan for a 1M route trace written, nothing run
file: research/measurements/2026-11-02-cache-admission-sim.md
