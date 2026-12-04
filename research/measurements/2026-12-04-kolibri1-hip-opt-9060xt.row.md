date: 2026-12-04
question: Kolibri 1.1 (Q4_K_M) HIP decode optimization (WMMA Split-K, bitwise NVFP4, parallel sparse/radix, F16 router, profile) and >521 prefill ring fix on RX 9060 XT
setup: RX 9060 XT 16 GB / 64 GB RAM (`hip-gfx1200`), `tona-server --ctx 36864` with `toolchain/profiles/kolibri-1.1-q4_k_m.bin`, 3 fresh rounds at 464p and 6,026p (needle verified) + `TONA_DETERMINISTIC=1 tona-check`
result: `tona-check` 12/12 top-1, 0/22 width diffs, byte-equal cuts, 6/6 6K needle retrieval; decode 32.9 -> **71.9 tok/s** @ ~512 (+119%, 2.19x) and 15.2 -> **65.3 tok/s** @ ~6K (+330%, 4.30x) with `TONA_RAM_GB=52` (59.1 / 65.6 tok/s default 28.4 GB pin)
file: 2026-12-04-kolibri1-hip-opt-9060xt.md
