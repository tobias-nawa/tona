date: 2026-11-12
question: Mac (M1 Max, #108): what does decoding each routed expert once for all tokens of a pass that share it bring?
setup: `tona-bench DM -p 512 -d 48 -r 3 -b 1,2,3,4,8`, A (`e7c99bb`) B A B per width; server bench-set A, B (DM + MTP-164); AC power, quiet before and after (second set: load 4.2 before)
result: pass **W=4 107.5 -> 94.2 ms, W=8 203.4 -> 173.1** (-12 to -15 %), W=1 45.5 -> 44.5; server code **26.2 -> 28.4 tok/s decode**, text 19.6 -> 20.3; ~16 ms per extra token (was ~21)
file: research/measurements/2026-11-12-mac-moe-grouped.md
