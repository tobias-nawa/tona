# Adaptive CPU wait on the 4090 VM, Coder MTP (#100)

Plan: compare the wait policy of the CPU expert threads, server decode tok/s (256 tokens, temperature 0, one SHA `ee8b0efdbb740a89` in every arm, 26 OpenMP or pool threads, 26 hardware threads): passive (build before the pool), spin (the same build with `GOMP_SPINCOUNT=100000`), adaptive (team pool of `feat/adaptive-spin` 4736d06f with `TONA_CPU_WAIT=adaptive`, class table bypassed). The calibration of the CUDA backend measures the CPU call price twice (`TeamPool::force_mode` Spin and Passive, a 300 us gap before every timed call) and the plan of every layer takes the price of the pool's current mode (`spinning()`). Expectation: adaptive equals spin without load (about 213) and passive under load (about 206 at 4 busy loops, 100 to 166 at 26).

Check: `tona-check --widths 42 --ref 4` with the merge: 0 rows not bit-identical.

Without load, 3 interleaved rounds, 2 warm requests per round (n = 6): passive 205.0 (204.8 to 205.4), spin 213 (206 to 218; one outlier 125 in one round), adaptive 209.9 (186.7 to 220.2). The first request after the start (prefill 34 tokens) decodes at 65 to 76 tok/s with adaptive against about 104 to 120 passive.

Load (busy shell loops started before the server, 2 rounds, n = 4 per cell, tok/s per request):

| Busy loops | passive | spin | adaptive |
|---|---|---|---|
| 4 | 207 206 206 206 | 186 187 195 194 | 206 206 206 207 |
| 26 | 166 156 95 115 | 144 149 92 81 | 43 57 122 147 |

Mid-run load (adaptive, 45 requests, 26 busy loops from t = 30 s for 60 s): requests 1 to 6 at about 180 tok/s, from request 7 (t = 14 s) 205 to 219; the load starts at t = 30 s: first request under load 60, then 36 to 41 tok/s until the load ends (60 s); the first request after the end 78, then 207 to 215 at once. The pool opens within 14 s of a quiet start and reopens at once when the load ends, but it does not find the parked rate under a full load (passive 95 to 166 at 26 busy loops).

Verdict: adaptive keeps the passive rate at 4 busy loops and reaches spin without load after a start ramp of about 14 s, but at 26 busy loops (every hardware thread busy) it is 3 times slower than passive and does not recover during a 60 s load. Findings for the pool: the ramp (first request 65 to 76 tok/s), and the full-load case.
