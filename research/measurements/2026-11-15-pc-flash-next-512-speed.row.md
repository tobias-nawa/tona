date: 2026-11-15
question: Is the 512-expert Flash-Next (ISTA GSQ-RCO Q2_0, dense types repacked) as fast as the Coder on this PC at the 64 GB class?
setup: `bench/run` short-code, long-decode, needle-30k, 3 rounds ABABAB, 1 run per case and round after a warm-up, MTP on both arms, build `f512`, `TONA_RAM_GB=58`
result: **decode** (median of 3) 512 file / Coder: short-code 99.6 / 112.1 tok/s, long-decode 80.5 / 79.1, needle-30k 87.3 / 64.5 (different texts); **prefill** at 30.9K tokens 1,969 / 1,932 tok/s; expert hit rate 88.8 % / 89.2 %; swap 2.2 to 2.4 GiB in use at every start
file: research/measurements/2026-11-15-pc-flash-next-512-speed.md
