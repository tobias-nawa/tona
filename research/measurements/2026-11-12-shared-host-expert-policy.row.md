date: 2026-11-12
question: Does moving the expert policy (ranking, OEA, union, CPU split, slot order, profile file) into `engine/core/` (#127 step 3, decode hot path) leave tokens, goldens and speed of the reference unchanged?
setup: A main 915fbaf, B branch 127-shared-host-3; unit replay old/new, all goldens, `ab.py` `short,set` in production mode (6 rounds, `TONA_DECODE_DIAG=1`), `mid,long` deterministic (2 rounds)
result: goldens and SHAs identical; hits/misses identical; decode@2000 +0.06 %, decode@2000:write +0.06 %, bench-set decode code -0.17 % / text -0.14 % (CIs about +-1.4 %), decode@30000 +0.00 %, @130000 +0.19 %; select time per request equal
file: research/measurements/2026-11-12-shared-host-expert-policy.md
