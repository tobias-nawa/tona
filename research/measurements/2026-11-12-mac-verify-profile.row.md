date: 2026-11-12
question: Mac (M1 Max, #108): what does a pass of width 1 to 8 and a step of the MTP head cost on Metal, and what does the server gain with these costs in its width choice?
setup: `tona-bench DM --mtp mtp-164 -k 3 -p 512 -d 48 -r 3 -b 1..8`; `TONA_METAL_PROFILE=1` at widths 1 and 4; server as M3 with `pass_costs()`, 2 rounds; AC power, quiet before, run's own GPU tail after
result: pass **45.4 ms (W=1) to 108.0 (W=4) to 202.5 (W=8): ~21 ms per extra token** (reference ~6); dense mat-vecs 2 to 3x the time at W=4; MTP step 2.13 ms, fill 2.8 to 7.2; server with Metal's costs: code **26.2 to 26.9 tok/s decode** (M3 23.3), text 19.6 to 19.9 (17.4)
file: research/measurements/2026-11-12-mac-verify-profile.md
