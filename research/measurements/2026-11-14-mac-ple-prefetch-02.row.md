date: 2026-11-14
question: Mac (M1 Max, #108): read-ahead of a pass's n-gram rows (`TONA_PLE_PREFETCH`, `madvise(MADV_WILLNEED)`)
setup: micro probe of 35 cold 16 KB pages per pass (serial, `madvise`, `F_RDADVISE`, 4 and 8 threads); bit identity `tona-check`, widths and prefill cut with `TONA_DETERMINISTIC=1`; server `scripts/ab.py --workload set`, DM-T + MTP-164, A `TONA_PLE_STATS=1`, B plus `TONA_PLE_PREFETCH=1`, 2 rounds (decided), `--load-log on`; ok before, ok after
result: micro: 0.37 against 3.2 to 5.1 ms per pass; bit-identical; **server decode code +4.20 % [+2.77, +5.62], text +5.92 % [+4.89, +6.95]** with every A start cold; copy per decode pass 0.9 to 1.1 ms cold (A 4.8 to 5.6), prefill copy 7 to 11 ms per request (A 61 to 110); pass period measured 104 to 106 ms (A) and 99 to 101 ms (B)
file: [2026-11-14-mac-ple-prefetch.md](2026-11-14-mac-ple-prefetch.md), [server](2026-11-14-mac-ple-prefetch-server-ab.md)
