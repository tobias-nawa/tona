date: 2026-12-05
question: Inkling 2 Mini + DSpark HIP kernel and drafter optimization on RX 9060 XT (`gfx1200`)
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), `tona-server --ctx 32768`, 3 fresh rounds at 703p and 5,378p (Plain & DSpark `Q8_0`) + `TONA_DETERMINISTIC=1 tona-check` + `gpu_inkling_ops`
result: `tona-check` 12/12 top-1; verify pass `45.5 -> 28.44 ms` (-37.5 %); Plain decode **68.1 tok/s** @ 703p / **66.1 tok/s** @ 5.4K; DSpark decode `69 ->` **76.4 tok/s** median (peak 78.6) @ 703p and **80.1 tok/s** median (peak **85.2**) @ 5.4K
file: 2026-12-05-inkling2-hip-opt-9060xt.md
