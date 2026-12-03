date: 2026-11-14
question: Mac (M1 Max, #108): host copy of the n-gram rows per pass (`TONA_PLE_STATS`)
setup: server `scripts/ab.py --workload set` A/A, DM-T + MTP-164, both arms `TONA_PLE_STATS=1`, 6 fixed rounds, `--load-log on`; ok before, ok after
result: A/A code −0.93 % [−2.14, +0.28], text +0.12 %; slow starts copy 5.4 to 5.7 ms per decode pass (35 major faults: rows read from the SSD one by one) and decode code at 36.6 to 37.1 tok/s, fast starts 0.1 to 0.3 ms and 38.1 to 38.3 (−3.7 %); copy time against decode rate r = −0.96 (code), −0.80 (text); cold prefill 62 to 87 ms copy per 55-token request; the slow state of the order A/A and the pin A/B is the n-gram table read from disk
file: [2026-11-14-mac-ple-copy.md](2026-11-14-mac-ple-copy.md), [A/A](2026-11-14-mac-ple-copy-server-aa.md)
