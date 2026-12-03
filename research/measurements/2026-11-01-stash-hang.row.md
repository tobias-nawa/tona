date: 2026-11-01
question: Time limit for the stash and restore copies (#84): speed of stash and unstash through the pinned bounce buffers, where the time goes, bit-exactness, the hang with the fix
setup: server, MTP, `work/build/w84` against `work/build/merged`, 3 rounds alternating, texts of 30K and 130K tokens, two slots, `MemoryMax=54G`; the hang: 3 texts of 520K, `IE_TEST_STASH_RESERVE_GB=0`
result: **stash / unstash** (median of 3) 30K 59 / 98 ms against 100 / 122 ms, 130K 360 / 460 ms against 398 / 498 ms (first version of the fix: 141 / 188 and 428 / 532 ms); SHA identical at 30K / 130K; the hang (more than 13 min) ends: copy stalled 8.6 s / 19.4 s, then the request goes on
file: research/measurements/2026-11-01-stash-hang.md
