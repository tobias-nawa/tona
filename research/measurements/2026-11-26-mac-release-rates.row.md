date: 2026-11-26
question: Mac (M1 Max): decode and prefill of exactly the release start (`start-server.sh` of `tona-install` 723b7b1e: Coder IQ1_M, `mtp-q8_0` head, `--ctx 32768`, `OMP_NUM_THREADS=6`, `TONA_RAM_GB=19`, balanced)
setup: `ab.py` A/A of one build, workload server 2000:200 and 16000:100, code corpus, 3 rounds fixed, 6 measured starts; no prompt cache; quiet check before: do not measure, after: warning
result: decode **17.9 tok/s** at 2K (17.4 to 17.9) and **17.9** at 16K (16.6 to 18.0), prefill **158 tok/s** at 2K (156 to 161) and **136** at 16K (126 to 137); every start within ±8 % of its median; arena budget at the RAM limit (13.53 GB) in every measured start; no 64K (does not fit `--ctx 32768`); a cold first start decoded 10.6 tok/s
file: research/measurements/2026-11-26-mac-release-rates.md
