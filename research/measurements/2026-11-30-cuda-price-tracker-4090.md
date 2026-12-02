# Run-time CPU price tracking on the 4090 VM, Coder MTP (#100)

Plan: the share model calibrates the CPU expert price once at start. With other programs on the cores the real price rises by 100x and every miss still goes to the CPU. `PriceTracker` (`engine/backend/cuda/price_track.h`) scales the CPU prices by measured / calibrated call time and probes the CPU while the copies carry the misses. Question: does it keep the decode rate under load, and does it cost anything idle? Setup: RTX 4090 VM, 26 vCPUs, Coder IQ1_M with MTP, `TONA_CPU_WAIT=adaptive`, `TONA_SEQS=1`, server decode tok/s (256 tokens, SHA `ee8b0efdbb740a89`), 100 requests per run, 26 busy shell loops from t = 30 s for 40 s. Arms in interleaved rounds. Expectation: under load at least 20 tok/s above the old build, idle and recovery equal. Test conditions: `tools/hw_report.py` and `tools/quiet_check.py` were not run on the VM; the VM had no other load than the test's own.

| Window | old (no tracker) | new, S1 (3 rounds) | new, S5 (3 rounds, log) | burst probes, S7 (3 rounds) |
|---|---|---|---|---|
| before the load | 199.6 (sd 0.6) | 200.6 (sd 2.3) | 199.9 | 200.5 |
| load, 10 to 40 s | 99.5 (sd 2.9) | 159.1 (sd 20.1) | 172.0 (sd 6.9) | 162.8 (sd 9.5) |
| after the load, from 10 s | 203.1 (sd 0.7) | 203.6 (sd 0.5) | 204.0 | 204.9 |

Without load (A2, Coder, 3 rounds, requests 2 and 3): old 201.5 to 202.1, new 204.1 to 205.6, gate off 203.6 to 205.4, prefetch off 189.0 to 191.7.

Finding: with the tracker the load costs 15 to 20 % instead of 50 %. The scale does not follow the load alone: idle it sits at 0.38 (all misses on the CPU, streamed calls) or 2.2 (copies carry the misses, probe calls), because the call price model is off by up to 6x between the two call states. Both states decode at 199 to 201 tok/s idle.

## Dropped: burst probes (ef58f93f, reverted in f57821c4)

Hypothesis: while the copies carry the misses the CPU team sleeps between probes, so the first call of a probe pays the wake-up and measures slower than the calibrated hot price; a burst of 4 calls, of which the last 3 decide, would remove the bias and let the scale fall back to 1 at idle.

Result (S7): load 10 to 40 s 167.8, 152.1, 168.6 (mean 162.8, sd 9.5) against 172.0 (sd 6.9) without the burst; the idle scale still sat at 2.2 for tens of seconds. The log (`PRICETRACK`, `TONA_ROUTE_WAIT=1`) shows probe calls at 0.43 to 1.2 ms against 0.27 to 0.34 ms calibrated, 1.5 to 2.4x also when they come hot in a row. The cause is the price model for a single call, not the wake-up. Not retried; the next candidate is a separate reference for streamed and probe calls.
