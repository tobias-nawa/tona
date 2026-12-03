date: 2026-11-13
question: Why is prefill@2000 bimodal per server start (1507 or 1350 tok/s), and can the engine always reach the fast state (#129)?
setup: build 85c93b4 + `TONA_QUEUE_SPACERS`; about 75 starts (repro: counters, clock and power at 10 ms, `rocprofv3`, queue variants), `ab.py` `short,set` production mode, 6 rounds, A `TONA_QUEUE_SPACERS=0` against B default 2; goldens
result: bimodality not reproduced today (1291 to 1371 **prefill**, also A/A); the first request after 0.5 s idle is cold: GPU clock plateau 1.8 GHz for 550 ms, kernel time +195 ms (1234 against 1039 ms), firmware, not fixable without root; found: 2 idle HIP streams at load give **prefill** +6.89 % [+6.69, +7.10] (sum 1362 -> 1456 tok/s) and +8.13 % [+7.92, +8.35] (write 1608 -> 1739), **decode** equal in all four metrics, tokens and counters identical, all goldens identical; mechanism unknown
file: research/measurements/2026-11-12-prefill-bimodal.md
