date: 2026-11-01
question: Does `IE_DIAG=1` (allocation trace per PID, GPU dump pattern, core limit) cost speed (#72)?
setup: server MTP, one build, 3 rounds alternating `IE_DIAG=0` / `1`: ctx 140000 with 30K and 130K prompts, 200 tokens; bench-set at ctx 32768
result: Prefill 30K 1800 / 1796 tok/s, 130K 1709 / 1707 tok/s (diag 0 / 1); decode 30K 73.1 / 73.6, 130K 63.3 / 63.6 tok/s; bench-set decode code 85.7 / 86.6, text 62.5 / 63.0 tok/s: all differences inside the spread; deterministic run with `IE_DIAG=1`: SHA `065922c2ff602991` (30K), `439aad472c59ae6f` (130K)
file: research/measurements/2026-11-01-diag-always.md
