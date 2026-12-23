date: 2026-12-23
question: Mac (M1 Max 32 GB): does the stepped KV of Inkling 2 Mini on Metal cost decode or prefill speed, and how much memory does it leave free?
setup: Apple M1 Max, 32 GiB, macOS 27; `scripts/ab.py` server workload, A `f35716a7` (KV of the whole context at the load) against B `3e3401ca` (KV in steps from 16,384 positions), DSpark drafter, ctx 262,144, 16000:256, 3 alternating pairs; one 86K request per arm; quiet check warning (other programs 5% to 13%)
result: prefill 16K 272.4 against 273.2 tok/s (+0.29%, interval -0.29 to +0.86); decode 16K 18.1 against 18.3 tok/s (+1.33%, interval -0.23 to +2.88); the 16K requests stay in the first step; 86K request (one run each): prefill 190.4 against 192.7 tok/s, one growth to 131,072 positions in 114 ms, peak wired memory 23.26 against 20.54 GB; VRAM at the load 17.36 against 13.83 GB
file: research/measurements/2026-12-23-mac-inkling-kvstep-16k-ab.md
