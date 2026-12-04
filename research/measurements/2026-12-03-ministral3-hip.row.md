date: 2026-12-03
question: Ministral 3 14B Instruct (Q4_K_M) HIP bring-up, oracle verification, and RX 9060 XT baseline
setup: RX 9060 XT 16 GB (`hip-gfx1200`), `TONA_DETERMINISTIC=1 tona-check` + 3 fresh rounds at 561p and 4462p
result: `tona-check` 6/6 CPU oracle top-1, 0/27 width diffs, byte-equal cuts; median decode 31.23 tok/s (561p) / 20.75 tok/s (4462p), prefill ~801 / ~149 tok/s; fluent FR/ES chat
file: 2026-12-03-ministral3-hip.md
