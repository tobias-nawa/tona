date: 2026-11-13
question: Mac (M1 Max, #108): why does the second 4-token MMA chunk of W8 save less, and what does one MMA dispatch for up to 8 tokens bring?
setup: `TONA_METAL_PROFILE` W4/W8 MMA off/on; `tona-width-nll -w 8` bit-equality; `tona-bench -b 5..8` ABBA DM and DM-T; server `scripts/ab.py --workload set`, DM-T + MTP-164, A 4-token chunks / B `TONA_METAL_MMA_WIDE=1`, 2 rounds AB BA (decided); quiet or warning (5 to 8 % other CPU)
result: second chunk: both kernels cheaper on the second dispatch, nothing to fix; 8-token dispatch bit-equal at W8; pass **W5 to W8 −12.9 to −21.2 ms**; server decode code **34.7 -> 35.6 tok/s (+2.6 % [+1.3, +3.9])**, text 25.6 -> 25.9 (+1.2 % [+0.2, +2.2]); tokens per pass 2.82 -> 3.07; default on; the rest of the W5 step is the 4-token limit of expert, head and narrow mat-vecs
file: [2026-11-13-mac-mma-wide-server-ab.md](2026-11-13-mac-mma-wide-server-ab.md), [pass costs](2026-11-13-mac-mma-wide-pass-costs.md), [W8](2026-11-12-mac-w8-mma.md)
