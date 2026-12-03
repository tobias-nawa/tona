date: 2026-11-26
question: Mac (M1 Max): `TONA_PRIORITY` as built, Coder IQ1_M default arena; developer start balanced / tona, installer start (`TONA_RAM_GB` 15 / 24) work / tona
setup: one server per arm, 60 s of 200-token requests, one round each on a loaded machine (quiet check: do not measure)
result: reserve 5.0 / 3.5 / 3.0 / 1.5 GB, budget 10.77 / 12.29 / **9.53** (the RAM limit binds) / 13.54 GB, decode median 21.5 / 25.7 / 17.9 / 28.7 tok/s; the installer tona arm swapped 742 MB, so tona gives nothing when `TONA_RAM_GB` is set
file: research/measurements/2026-11-25-mac-priority-check.md
