# Coder IQ1_M offloaded on a fast CPU with PCIe 4.0 x16 (RTX 4090 VM, 2026-11-30)

Same VM and test conditions as `2026-11-30-cuda-bolt-offload-keep-4090.md` (RTX 4090 24 GB, 26 vCPUs of an i7-14700KF, 49 GB RAM,
PCIe 4.0 x16, KVM guest). Build: `feat/cuda-w60` on `3fd022c9` (auto split of W51, stall guard). Raw results:
`work/results/rtx4090vm/2026-11-30-persistent/`.

## Plan

**Question.** The Coder (Qwen3.8-Flash-Next GSQ-RCO IQ1_M, 58.4 GB in two files, plus the MTP drafter mtp-q8_0, 4.1 GB) was calibrated on a
16 GB RTX 5060 Ti. On a 24 GB card with a fast CPU: (1) does the auto split pick the best of the fixed settings, and does the stall guard fire;
(2) what do server decode, plain and with MTP, reach on a code workload; (3) does the pass-cost table of `q4_plan.h`
(`cuda_pass_costs_qwen4exp`, calibrated on the 5060 Ti) pick a wrong width here, and by how much.

**Download.** `tools/get_model.py coder-iq1_m` and `mtp-q8_0` (pinned repository revisions, SHA-256 checked) into `work/models/` on the VM. Disk:
63 GB free before, so my own 21 GB Ornith file was deleted first (15 GB must stay free; 21 GB are left after both models). Rate measured:
about 85 MB/s, 62.5 GB in about 12 minutes plus verification. The VM's Python 3.10 has no `tomllib`; a `tomli` shim in a directory outside the
repository (`PYTHONPATH`) stands in for it.

**Runs.**
1. Pass time with `tona-bolt-bench`: `TONA_CUDA_CPU_KEEP` unset (auto), -1, 0, 8; widths 1/4/8; 3 interleaved rounds (about 10 minutes
   including the model load per start). Expectation: auto at or below the best fixed value, no stall-guard line; the Coder has more
   misses per layer than Bolt (smaller VRAM share), so the CPU/copy ratio decides.
2. Server decode (`tona-server`, one sequence, 256 tokens, temperature 0, prompt = the Rust code task of `cli.py`): plain (`TONA_SPEC_OFF=1`) and
   MTP, auto, 2 rounds, 3 requests per round. Decode rate named per run (tokens per second of the generation, prefill excluded).
3. llama.cpp as yardstick: only if a build exists on this VM; it is not built here.
4. The pass-cost table: read the planner's chosen width from the server log against the measured pass times, no recalibration.

## Result

Download: both models (62.5 GB) in about 13 minutes (about 80 MB/s), hash-checked; 25 GB free afterwards. The host has 49 GB RAM for a 58.4 GB model:
every start reads 16 to 37 thousand major page faults (`/usr/bin/time -v`), the load takes 28 s, 25.5 GB pinned, 162 expert slots per layer, VRAM 23.9 GB.
llama.cpp: not on this VM (no `llama-server` or `llama-bench`, nothing found), not built, so there is no yardstick row.

**1. Pass time, auto against fixed** (`tona-bolt-bench`, prompt 256, 64 generated, widths 1/4/8, 5 interleaved rounds; raw `coder_ab5.txt`; an
earlier 3-round run with widths 1 to 8 in `coder_ab.txt`). Median (min to max) pass ms:

| setting | width 1 | width 4 | width 8 |
|---|---|---|---|
| auto | 17.8 (15.3 to 24.2) | 32.2 (20.7 to 35.5) | 58.5 (25.0 to 65.8) |
| -1 (CPU all) | 16.8 (15.5 to 191) | 35.4 (30.8 to 104) | 54.0 (23.2 to 64.2) |
| 0 (promote all) | 16.4 (15.7 to 17.0) | 31.0 (22.0 to 33.2) | 48.6 (29.4 to 58.3) |
| 8 | 16.2 (14.7 to 18.7) | 28.0 (17.0 to 32.1) | 52.7 (26.1 to 63.5) |

No setting is separable: the start-to-start spread of the same setting (width 8: 25 to 66 ms; keep 0 alone 30 to 57 ms in six starts) is larger than
any difference between settings, and the expert hit statistics of a fast and a slow start are identical (keep 0: 96.6 to 99.6 % hits, 2 to 16 misses
per token and layer-sum in both). The pass is fast (width 1 13 ms, width 8 25 ms) in some starts and 1.7 to 2 times slower in others. Cause not
isolated; what is measured: major faults on every start (the model does not fit the 49 GB RAM beside the pinned experts) and cold first
passes (191 and 108 ms in the first widths of some CPU-compute starts). That is a property of this 49 GB VM and not of the setting.

Auto: the calibration came out as `cpu 0.002 to 0.011 + 0.028 to 0.036 ms, copy 0.099 to 0.109 ms per expert` (keep 1 of 1, 4 of 4, 8 of 8, CPU
for everything) in 4 of 5 starts, and as `cpu 7.9 + 2.5 ms per expert` in 1 of 5 (cold host pages faulted in during the calibration call) with
keep 0 of everything (promote all); in the server, one start had `0.192 + 0.044` and also keep 0 at width 1. So auto can pick the wrong side when the
first CPU call faults pages in; with these numbers the loss is not visible (keep 0 is as fast as the others in the median). The calibration
should discard or repeat the first call when its time is far above the later ones (not done here).

Stall guard: it fired in 14 of 15 CPU-compute bench starts (auto 4 of 5, -1 5 of 5, 8 5 of 5; never with keep 0) and in both MTP server starts (2 of 2),
not in the plain ones. With 26 threads on this VM the guard is needed for the Coder, and it triggers in the first seconds.

**2. Server decode, code task (Rust, 256 tokens, temperature 0), auto, 3 requests per start, 2 rounds** (decode rate = generated tokens over generation time,
prefill excluded; the first request of a start includes cold expert tiers):

| mode | round 1 requests | round 2 requests |
|---|---|---|
| plain (`TONA_SPEC_OFF=1`) | 62.0 / 81.3 / 81.3 tok/s | 74.8 / 80.3 / 80.1 tok/s |
| MTP (mtp-q8_0) | 90.6 / 184.5 / 178.9 tok/s | 93.3 / 185.0 / 183.2 tok/s |

Warm decode: plain 80 to 81 tok/s, MTP 179 to 185 tok/s (2.3 times; 5.69 tokens per pass, 45 passes of about 31 ms for 256 tokens). The
text is identical (same SHA of the output) in all 12 requests, plain and MTP.

**3. Pass-cost table of `q4_plan.h` on this host.** The table (5060 Ti): width 1 / 4 / 8 = 34.0 / 58.0 / 90.8 ms. Measured here (fast-state medians of
the 8 and 0 settings): 16.4 / 28.0 / 48.6 ms, i.e. the table is 2.1, 2.1 and 1.9 times too slow in absolute terms (it was calibrated on another card
and another CPU; expected) and its curve is flatter (width 8 over width 1: 2.7 in the table, 3.0 measured). Which draft width it picks, from
expected tokens per ms with k drafts costing the pass of k + 1 tokens (drafter cost left out, measured pass costs linearly interpolated between
widths 1, 4 and 8): acceptance per draft 0.6 and 0.7: both choose k = 2, no loss; 0.8: table k = 5, measured k = 3, 8.6 % lower throughput; 0.85:
5 against 3, 4.7 %; 0.9: 5 against 4, 1.0 %; 0.95: 5 against 6, 0.4 %. The observed 5.69 tokens per pass on the code task matches about 0.9 or more, so
on this workload the table's choice is within about 1 % of the best; at acceptance 0.8 to 0.85 it would lose 5 to 9 %. Not recalibrated (not part of this block).
