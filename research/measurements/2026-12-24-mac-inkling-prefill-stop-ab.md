## Plan (written before the run)

- Scope: workload server (16000:64 at --ctx 131072); A `../inkbase/work/build/engine` against B `work/build/engine`; rounds 3 to 3, alternating AB/BA, stop when the primary metrics (prefill) are decided (alpha 0.05, margin 0.5 %); one discarded warm-up start of A first; a discarded start of each arm before its measured one, every round. One discarded request of about 2K tokens after every start.
- Why this size: 16K: 8 chunks, the common agent prompt, as the coordinator's bound; 3 pairs resolve 1% at the 0.5% spread of earlier 16K prefill pairs (decode tokens per prompt as in the targets, default 200)
- Duration: 16-16 min (3-3 rounds of 5.3 min, from round 1)
- Known noise: none for this workload (bench/noise.toml); at least 2 rounds.
- Expectation (B against A, source: the stop adds one blit of 183 MB per 2,048-token chunk (about 1 ms) and a CPU wake-up between 48 buffers instead of 8 (0.1 to 0.3 ms each): 0.02% + 0.1 to 0.2% of a 7 s chunk; decode runs no prefill path):
  - prefill: -1 to +0.5 %
  - decode: -1 to +1 %
- Active tooling (TONA_*, HSA_*, HIP_*, OMP_*, ROCR_* of each server):
  - A: build commit v1.0.0-rc.8-698-g0b762b213b; OMP_WAIT_POLICY=passive, ROCR_VISIBLE_DEVICES=0, TONA_IDLE_UNLOAD_S=300, TONA_OEA_K0=0, TONA_PROMPT_CACHE_GB=4, TONA_SEQS=1
  - B: build commit v1.0.0-rc.8-698-g0b762b213b-dirty; OMP_WAIT_POLICY=passive, ROCR_VISIBLE_DEVICES=0, TONA_IDLE_UNLOAD_S=300, TONA_OEA_K0=0, TONA_PROMPT_CACHE_GB=4, TONA_SEQS=1

## Result

A: `../inkbase/work/build/engine` env {'OMP_WAIT_POLICY': 'passive', 'KMP_BLOCKTIME': '0', 'TONA_SEQS': '1', 'TONA_OEA_K0': '0', 'TONA_PROMPT_CACHE_GB': '4', 'TONA_IDLE_UNLOAD_S': '300'}; B: `work/build/engine` env {'OMP_WAIT_POLICY': 'passive', 'KMP_BLOCKTIME': '0', 'TONA_SEQS': '1', 'TONA_OEA_K0': '0', 'TONA_PROMPT_CACHE_GB': '4', 'TONA_IDLE_UNLOAD_S': '300'}. Alpha 0.05, margin 0.5 %, rounds 3 of at most 3, stop: all metrics decided after round 3. All rounds are listed; none was dropped.

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@16000: Prefill tok/s after 16000 tokens of prompt | 273.0 / 273.0 / 273.1 | 273.1 / 273.0 / 273.1 | 273.0 (273.0-273.1) | 273.1 (273.0-273.1) | +0.00 % [-0.57, +0.58] | **equal** after round 3 |
| decode@16000: Decode tok/s after 16000 tokens of prompt | 18.8 / 18.8 / 18.8 | 18.8 / 18.8 / 18.8 | 18.8 (18.8-18.8) | 18.8 (18.8-18.8) | +0.19 % [-0.42, +0.81] | open (undecided at the last round) |

| Round | Order | prefill@16000 B vs A | decode@16000 B vs A | Seconds |
|---|---|---|---|---|
| 1 | AB | +0.01 % | -0.08 % | 317 |
| 2 | BA | -0.00 % | +0.25 % | 317 |
| 3 | AB | +0.00 % | +0.41 % | 317 |

Result against the plan:

| Metric | Measured B vs A | Expected | Verdict |
|---|---|---|---|
| prefill@16000 | +0.00 % | -1 to +0.5 % | within the expectation |
| decode@16000 | +0.19 % | -1 to +1 % | within the expectation |

Expert cache per request (counts from /status, no statistics):

| Request | A hits / misses per round | B hits / misses per round | identical |
|---|---|---|---|
| 16000 | 0, 0 / 0, 0 / 0, 0 | 0, 0 / 0, 0 / 0, 0 | yes |

| Request | A tokens per pass (draft steps per pass) | B tokens per pass (draft steps per pass) |
|---|---|---|
| 16000 | 2.03 (0.00) / 2.03 (0.00) / 2.03 (0.00) | 2.03 (0.00) / 2.03 (0.00) / 2.03 (0.00) |

Load per server start (percent of one core or of the GPU's time; ours = server and client):

| Start | Arm | CPU ours | CPU system | CPU other | GPU ours | GPU system | GPU other | page-ins MiB | swap-ins MiB | compressed MiB | memory level min | backup | thermal warning | CPU limit min | on battery | power mode | idle before s | to ready s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | 3.5 | 162.3 | 7.1 | 86.6 | 2.6 | 1.7 | 11479.4 | 5.8 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | - | 2.0 |
| 2 | A | 2.1 | 114.2 | 7.3 | 92.0 | 2.7 | 2.1 | 215.6 | 3.2 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 3 | A | 2.1 | 27.5 | 8.2 | 92.1 | 2.7 | 2.0 | 39.4 | 1.1 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 4 | B | 2.1 | 30.2 | 8.2 | 92.3 | 2.6 | 2.0 | 24.9 | 1.3 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 5 | B | 2.1 | 29.1 | 7.8 | 92.3 | 2.8 | 1.7 | 65.5 | 5.9 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 6 | B | 2.1 | 27.8 | 7.9 | 92.1 | 2.7 | 2.1 | 28.0 | 1.9 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 7 | B | 2.1 | 27.5 | 8.2 | 92.3 | 2.8 | 1.8 | 33.0 | 0.8 | 0.0 | 42 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 8 | A | 2.1 | 31.6 | 12.7 | 92.5 | 2.7 | 1.7 | 95.0 | 8.3 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 9 | A | 2.1 | 28.0 | 7.9 | 92.1 | 2.8 | 2.0 | 20.9 | 0.5 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 10 | A | 2.1 | 28.5 | 8.0 | 92.0 | 2.7 | 2.2 | 17.4 | 2.2 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 11 | A | 2.1 | 28.9 | 8.2 | 92.0 | 2.8 | 2.0 | 47.7 | 1.3 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 12 | B | 2.1 | 33.4 | 8.3 | 91.7 | 2.8 | 2.3 | 86.9 | 57.1 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 13 | B | 2.1 | 27.9 | 7.9 | 92.2 | 2.7 | 1.9 | 26.9 | 3.5 | 0.0 | 43 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |

| Request | SHA A | SHA B | A stable | B stable | A = B | Reference of main |
|---|---|---|---|---|---|---|
| 16000 | e5088f202231824a | e5088f202231824a | yes | yes | yes | - |

Runtime: 19.8 min for 3 rounds (5.3 min per round); a fixed 3 rounds would take 15.9 min (+0.0 min saved).
