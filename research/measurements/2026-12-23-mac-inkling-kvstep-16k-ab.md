# Mac: the stepped KV of Inkling 2 Mini on Metal, decode and prefill at 16K and one 86K request, 2026-12-23

Apple M1 Max, 32 GB, Inkling 2 Mini IQ3_S with the DSpark drafter (Q8_0), Metal backend, context 262,144. A is
`f35716a7` (the KV of the whole context allocated at the load), B is `3e3401ca` (the KV grows in steps from 16,384
positions, `kv_step.mm`). The compute is unchanged: widths and prefill cuts were bit-identical before the merge.

## 16K pairs

### Plan (written before the run)

- Scope: workload server (16000:256 at --ctx 262144); A `<repo>/work/build/engine` at `f35716a7` against B `<repo>/work/build/engine` at `3e3401ca`; rounds 3 to 3, alternating AB/BA, stop when the primary metrics (all) are decided (alpha 0.05, margin 0.5 %); one discarded warm-up start of A first; a discarded start of each arm before its measured one, every round. One discarded request of about 2K tokens after every start.
- Why this size: 16K is the acceptance point of the stepped KV (16,384 is the first step): the prompt fills the first step, decode crosses into the second; 256 decode tokens give a stable decode rate (decode tokens per prompt as in the targets, default 200)
- Duration: 18-18 min (3-3 rounds of 6.0 min, from round 1)
- Known noise: none for this workload (bench/noise.toml); at least 2 rounds.
- Expectation (B against A, source: no compute change (widths and prefill cuts bit-identical, commit c4b1cdee); spread of the 4-bit KV pairs in research/measurements/2026-12-23-mac-inkling-kv-int4.md (decode +0.8% / -1.4%)):
  - decode: -2 to +2 %
  - prefill: -2 to +2 %
- Active tooling (TONA_*, HSA_*, HIP_*, OMP_*, ROCR_* of each server):
  - A: build commit v1.0.0-rc.8-318-gf35716a712; ROCR_VISIBLE_DEVICES=0
  - B: build commit v1.0.0-rc.8-334-g3e3401cad5; ROCR_VISIBLE_DEVICES=0

### Result

Finding against the plan: the 16K requests stay inside the first step (16,000 prompt tokens plus 256 decode tokens
are below 16,384 positions); none of the six B logs has a "KV of slot 0 grows" line. These pairs therefore compare
the first step against the full allocation and not the growth; the growth is in the 86K request below.

A: `<repo>/work/build/engine` at `f35716a7` env -; B: `<repo>/work/build/engine` at `3e3401ca` env -. Alpha 0.05, margin 0.5 %, rounds 3 of at most 3, stop: 3 rounds (undecided metrics stay open). All rounds are listed; none was dropped.

| Metric | A, per round | B, per round | A median (range) | B median (range) | B vs A, mean [CI] | Decision |
|---|---|---|---|---|---|---|
| prefill@16000: Prefill tok/s after 16000 tokens of prompt | 272.4 / 272.5 / 272.3 | 273.2 / 273.2 / 273.1 | 272.4 (272.3-272.5) | 273.2 (273.1-273.2) | +0.29 % [-0.29, +0.86] | open (undecided at the last round) |
| decode@16000: Decode tok/s after 16000 tokens of prompt | 18.3 / 17.8 / 18.1 | 18.2 / 18.3 / 18.4 | 18.1 (17.8-18.3) | 18.3 (18.2-18.4) | +1.33 % [-0.23, +2.88] | open (undecided at the last round) |

| Round | Order | prefill@16000 B vs A | decode@16000 B vs A | Seconds |
|---|---|---|---|---|
| 1 | AB | +0.30 % | -0.62 % | 360 |
| 2 | BA | +0.27 % | +2.84 % | 360 |
| 3 | AB | +0.30 % | +1.76 % | 360 |

Result against the plan:

| Metric | Measured B vs A | Expected | Verdict |
|---|---|---|---|
| prefill@16000 | +0.29 % | -2 to +2 % | within the expectation |
| decode@16000 | +1.33 % | -2 to +2 % | within the expectation |

Expert cache per request (counts from /status, no statistics):

| Request | A hits / misses per round | B hits / misses per round | identical |
|---|---|---|---|
| 16000 | 0, 0 / 0, 0 / 0, 0 | 0, 0 / 0, 0 / 0, 0 | yes |

| Request | A tokens per pass (draft steps per pass) | B tokens per pass (draft steps per pass) |
|---|---|---|
| 16000 | 2.02 (0.00) / 1.88 (0.00) / 1.97 (0.00) | 1.97 (0.00) / 2.02 (0.00) / 2.00 (0.00) |

Load per server start (percent of one core or of the GPU's time; ours = server and client):

| Start | Arm | CPU ours | CPU system | CPU other | GPU ours | GPU system | GPU other | page-ins MiB | swap-ins MiB | compressed MiB | memory level min | backup | thermal warning | CPU limit min | on battery | power mode | idle before s | to ready s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | A | 4.0 | 32.3 | 12.6 | 85.7 | 3.0 | 3.1 | 11530.5 | 0.8 | 135.2 | 31 | 0.0 | 0.0 | - | 0.0 | 2 | - | 2.0 |
| 2 | A | 2.9 | 37.1 | 7.9 | 92.4 | 2.7 | 1.7 | 2353.0 | 2.9 | 2368.2 | 26 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 3 | A | 2.8 | 26.6 | 7.5 | 92.2 | 2.6 | 1.9 | 33.5 | 0.4 | 0.0 | 30 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 4 | B | 1.9 | 30.8 | 7.9 | 92.4 | 2.9 | 1.9 | 127.3 | 3.6 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 5 | B | 2.0 | 28.5 | 7.6 | 92.7 | 2.7 | 1.8 | 28.1 | 0.6 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 6 | B | 2.0 | 28.7 | 7.4 | 92.8 | 2.6 | 1.7 | 21.2 | 1.8 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 7 | B | 1.9 | 27.9 | 7.4 | 92.4 | 2.6 | 2.0 | 24.2 | 0.4 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 8 | A | 2.9 | 29.9 | 8.9 | 91.7 | 3.2 | 1.9 | 108.5 | 0.4 | 47.4 | 30 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 9 | A | 2.8 | 31.9 | 8.0 | 92.2 | 2.7 | 1.9 | 504.3 | 0.8 | 510.6 | 25 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 10 | A | 2.8 | 28.8 | 7.4 | 92.4 | 2.6 | 1.8 | 35.0 | 0.7 | 0.0 | 30 | 0.0 | 0.0 | - | 0.0 | 2 | 0.1 | 2.0 |
| 11 | A | 2.9 | 27.0 | 7.8 | 92.2 | 2.6 | 1.8 | 34.4 | 1.1 | 0.0 | 30 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 12 | B | 2.0 | 31.4 | 7.6 | 91.3 | 4.1 | 1.7 | 23.0 | 0.7 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |
| 13 | B | 2.0 | 26.3 | 7.5 | 92.6 | 2.7 | 1.8 | 18.6 | 0.4 | 0.0 | 41 | 0.0 | 0.0 | - | 0.0 | 2 | 0.2 | 2.0 |

| Request | SHA A | SHA B | A stable | B stable | A = B | Reference of main |
|---|---|---|---|---|---|---|
| 16000 | 7d97347febfc2fa5 | 7d97347febfc2fa5 | NO | yes | NO | - |

The texts differ (normal mode: sampling of the drafter and rounding may differ; no verdict).

Runtime: 19.6 min for 3 rounds (6.0 min per round); a fixed 3 rounds would take 18.0 min (+0.0 min saved).

## One 86K request

One request each, `TONA_DETERMINISTIC` off, so a direction and not a speed number: 86,122 prompt tokens (the source
tree as text plus a question), context 262,144, server first start on a fresh `HOME` under `work/tmp/`. The full
allocation is `0ff164ca` (the 4-bit default, an ancestor of `f35716a7`; same kernels); the stepped one is
`3e3401ca`. Memory from `vm_stat` and `memory_pressure` every second.

| | Full allocation | Stepped KV |
|---|---:|---:|
| VRAM at the load | 17.36 GB (KV 3.05 GB) | 13.83 GB (KV 0.60 GB) |
| KV growth | - | 16,384 to 131,072 positions in one step, 1,879 MB, 114 ms |
| Prefill | 452.2 s, 190.4 tok/s | 447.0 s, 192.7 tok/s |
| Decode | 689 tokens, 9.6 tok/s, 1.85 tokens per pass | 605 tokens, 10.0 tok/s, 1.92 tokens per pass |
| Wired memory, peak | 23.26 GB | 20.54 GB |
| Available memory, lowest | 4.99 GB | 5.19 GB |
| Memory free per `memory_pressure`, lowest | 26% | 33% |
| Swap | no growth (18.93 GB) | no growth (18.53 GB) |

The answers differ (sampling of the drafter); both name the project and its language correctly. The stepped KV
holds 131,072 positions after this request instead of 262,144, so 2.7 GB less wired memory at the peak with the same
prefill time.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads; GPU: Apple M1 Max, 32.0 GiB unified memory; RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64); no toolkit; no `TONA_*` variables set in the shell
- Battery 100%, on power
- Quiet check before the 16K pairs: warning, load average 3.33 (builds a minute before); after: warning, other
  programs use 9.5% of all CPU threads. Before the 86K request: warning, 5.4%; after: warning, 9.1%. The load of
  every server start is in the table above (other programs 7.4% to 12.6% of one core).
