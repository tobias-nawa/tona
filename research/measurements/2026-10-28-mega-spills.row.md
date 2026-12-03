date: 2026-10-28
question: Does fewer register spills in k_mega bring the decode loss of #63 back? (v5: flags from P and noinline `step_end`; v6a: empty asm against hoisted address sums)
setup: bench-set + lang (server, MTP), bench-decode (DFlash2), 2 series of 3 interleaved rounds against main and a control build
result: both slower: server decode code 88.2 (v6a) / 87.4 (v5) vs 88.6, text 63.3 / 62.5 vs 64.6, prefill 1,760 equal; v2 alone code 88.1 vs 89.1, text 64.5 vs 64.9; control build of unchanged main = main; DFlash2 with 1 run per round scatters 89 to 92 even between identical builds, so it decides nothing. Code unchanged; wave limit 6 rejected (needs 16 resident blocks)
file: 2026-10-28-mega-spills
