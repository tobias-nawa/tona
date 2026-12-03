date: 2026-11-26
question: Mac (M1 Max): does the full `mtp-q8_0` head (512 experts) cost the release start decode against the 256 cut?
setup: `ab.py` A/B in the release start (723b7b1e, `TONA_RAM_GB=19`, balanced, `--ctx 32768`), A `mtp-q8_0`, B the 256 cut, server 2000:200 and 16000:100, 3 rounds; quiet check: warning before and after
result: decode B against A **+1.9 %** at 2K (undecided) and **-2.0 %** at 16K, prefill +2.0 / +1.0 %; B accepts 7 % / 20 % fewer tokens per pass; SHAs equal: the head is not the cause, `mtp-q8_0` stays
file: research/measurements/2026-11-26-mac-mtp-head-check.md
