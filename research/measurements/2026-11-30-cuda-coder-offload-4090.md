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

## Rework: calibration with a warm-up, stall guard on a window (same day)

Plan (before the runs). (1) Calibration: `robust_median` in `share_model.h`: first sample thrown away, median of the next five, a sample above 3 times
the median is taken again (at most 4 times); unit test in `test_cuda_plan.cpp`. Check: 6 Coder starts, the calibration line. (2) Guard: find what
fired it in 14 of 15 CPU starts (debug output of window, steal ticks and major faults per candidate), then judge a stall on a window.
Expectation: stalls with steal show ticks and no major faults; the cold-page stalls show major faults and no steal.

**What fired it (debug run, `TONA_STALL_DEBUG`, Coder, window = time since the last snapshot).** Windows with major faults and 0 to 1 ticks
(24 to 791 major faults, 7 to 15 ms calls): cold pages, no steal. Windows without major faults and with 1 to 7 ticks in 12 to 27 ms (2.5 to 5 %
of all CPU time) on every call for seconds: real steal; without the switch the passes were 166, 221 and 278 ms (widths 1, 4, 8), with it 29 to 35 ms.
So the earlier firing was mostly real steal, not page faults. A second kind showed up once the switch was in: a single call of 14.4 to 14.8 ms
with 1 to 3 ticks, once per start (thread-team start under KVM, cause not isolated), after which the switch made the CPU-heavy Coder passes slower
(`-1`: every start switched, width 8 55 to 77 ms; an `auto` start that did not switch: 33 ms; not a controlled comparison). A rule on one slow call against a running median also
missed real Bolt stalls that start with the first pass (the stall becomes the median): 3 outlier runs of 10 with 0 switches.

**Rule now (`cpu/stall_guard.h`).** A window of at least 250 ms over the expert calls, switch to 16 threads when in it: at least 3 calls above 5 ms,
steal above 1 % of all CPU time (26 CPUs: 7 ticks per 250 ms; the stalls cured showed 4 to 6 %), and no major page fault. A single event does not
fire; page-fault windows do not fire; no steal (bare metal, WSL2) never fires. `TONA_STALL_GUARD=0` turns it off, `TONA_STALL_DEBUG=1` prints the
windows and never switches. Cost: one clock read per call, `/proc/stat` and `getrusage` once per window.

**Result, Bolt, keep -1, guard off against on, 10 interleaved pairs** (raw `guard_ab.txt`; pass ms, widths 1/4/8):

| guard | runs with a pass above 40 ms | switched | mean | median | max |
|---|---|---|---|---|---|
| off | 4 of 10 | 0 | 70 / 241 / 245 | 11.5 / 21.8 / 26.2 | 468 / 573 / 576 |
| on | 0 of 10 | 5 | 14.1 / 25.4 / 26.3 | 11.5 / 20.4 / 26.0 | 30 / 39 / 27 |

A further 16 starts with the guard on (`guard_window_runs.txt`): 10 switched at windows of 7 to 79 ticks in 255 to 265 ms; the largest pass of
those runs 63 ms (width 1, the stall window itself); no run with 500 ms passes. The switch costs nothing when it is not needed (medians equal).
Bolt on the host was 11.5 / 20 / 26 ms (width 1 / 4 / 8) in this session against 10.9 / 16.9 / 24.7 ms earlier with identical code for the path;
guard off and on show the same, so it is not the guard; probably host state (the Bolt host pages may have been evicted by the Coder files), not checked.

**Coder, same rule, 6 starts (3 auto, 3 -1):** 1 switched (10 ticks in 256 ms, no major fault in the window), 5 did not. Of the 6, five show
major faults of 6 to 22 thousand in the whole start; none of those fired. Page-fault windows are rejected by the major-fault condition
(unit test: 96 major faults with 2 ticks does not fire).

**Calibration, Coder, 6 starts** (`miss share` line): 5 of 6 `cpu 0.015 to 0.018 + 0.024 ms per expert, copy 0.098 to 0.101 ms` (keep 1 of 1, 4 of 4, 8 of 8);
1 of 6 `cpu 19.7 + 0.34 ms per expert` (keep 0 everywhere). Before: 1 of 5 with `7.9 + 2.5` and one server start with `0.19 + 0.044`.
The 19.7 ms is a fixed cost per call that stays over five samples, so it is a persistent stall (the same 15 to 20 ms signature as the steal stalls),
not a cold first call; keep 0 is the right choice for such a start.

Checks on the VM at this commit: unit tests `cuda_plan`, `stall_guard`, `runtime_env` pass; `tona-check --widths 42 --ref 4` (deterministic): top-1 equal 4 of 4,
0 of 18 rows not bit-identical. `engine/cpu/experts_dispatch.cpp` is shared with the reference CPU-expert path: the guard adds one clock read per call.

## Profile of the Coder MTP decode pass on this host and the first lever (same day)

Plan. Server decode with MTP (the 180 tok/s case), warm, auto split, code task: `nsys` (graph level, 90 passes of the last requests) for the GPU
timeline, host waits and copies; `nsys` with `--cuda-graph-trace=node` and GPU metrics for the kernels; `ncu` (application replay, VRAM
backup of the 24 GB card does not fit in 49 GB RAM, so kernel replay is off) for DRAM and SM throughput of the top kernels. Raw reports in `/root/out/w60/` on the VM;
scripts as in this file's history. Expectation from the pass numbers: about half of the pass is GPU idle.

**Pass, warm server decode, 5.69 tokens per pass, 31.9 ms per pass (nsys, graph level):**

| part | ms per pass | share | limit |
|---|---|---|---|
| GPU busy (131 graph launches of 134 us on average, plus kernels outside graphs) | 20.4 | 64 % | see kernels below |
| GPU idle, gaps of 0.2 to 1 ms (22.5 per pass: the layers that promote experts) | 8.4 | 26 % | PCIe: 122 MB per pass at 19.9 GB/s (copy engine busy 6.1 ms) |
| GPU idle, gaps of 50 to 200 us (12.9 per pass) | 1.5 | 5 % | host: route sync, planning, launch |
| GPU idle, gaps below 50 us (235 per pass) | 1.4 | 4 % | launch latency |
| GPU idle, gaps above 1 ms (0.4 per pass: after the output head) | 0.5 | 2 % | host: sampling, drafter |

Host: `cudaEventSynchronize` 48 per pass (one per MoE layer, the route), median 318 us, 16 ms per pass in total (the host waits for the GPU there);
`cudaStreamSynchronize` 6.4 per pass, 4.1 ms; graph launches 0.95 ms. CPU experts: none computed in this start (the calibration measured
`cpu 0.256 + 0.013 ms per expert` against copy 0.104 and chose to promote every miss); so the CPU is not a limit here, the PCIe copy is: each miss is
promoted over PCIe and the compute stream waited for all copies before its first expert kernel. D2D 13 copies and 146 MB per pass at 554 GB/s (0.26 ms,
state snapshots for the MTP rollback), D2H 199 copies and 7.6 MB (route, 0.56 ms).

**Kernels (node trace of the bench at width 6, 16.7 ms of kernel time per pass; ncu on the top ones, warm):**

| kernel (per pass) | ms | launches | avg us | DRAM % of peak | SM % | limit |
|---|---|---|---|---|---|---|
| `k_matvec_f16_v8_rows` (small dense, 80 blocks / 2560 blocks) | 3.3 | 436 | 7.5 | 23 / 44 | 5 / 74 | latency (80 blocks on 128 SMs) / SM |
| `k_matvec_q8_exp_w32` (routed experts, IQ types 18, 21, 22) | 3.2 | 96 | 33 | 32 to 36 | 60 to 67 | dequantize ALU, not DRAM |
| `k_q6k_dense_smem` (projections, output head 0.57 ms) | 2.7 | 129 | 21 | 37 | 31 | occupancy (warps active 47 %) |
| `k_matvec_q8_exp` | 1.7 | 48 | 36 | n.m. | n.m. | as above |
| `k_matvec_q8` (shared expert and others) | 1.3 | 124 | 10 | n.m. | n.m. | latency |
| `k_deltanet_128` | 0.9 | 36 | 26 | 11 | 14 | 48 blocks on 128 SMs (warps active 17 %) |
| `k_qsa_sparse_split_256` | 0.8 | 12 | 67 | 1 | 7 | latency, 128x2x6 blocks |
| rest (hc, router, combine, norms) | 2.8 | | | | | launch bound |

No kernel is at the DRAM limit; the experts are limited by the dequantize arithmetic (IQ types), the small projections and the DeltaNet by too few
blocks for 128 SMs. The pass is 36 % idle and the idle is mostly the wait for promoted experts.

**Ranked levers (gain per pass of 31.9 ms; the first is built below):**

1. Hit experts before the promoted copies (built): the idle in 22.5 layers per pass is the copy time of 1 to 5 experts at 0.1 ms each; run the resident hits
   during the copies. Expected 1.5 to 3 ms (5 to 9 %).
2. Choose the CPU for the misses when its call is cheap: with a warm calibration (`cpu 0.02 + 0.024`, `copy 0.1` ms per expert) the CPU computes a miss in
   a quarter of the copy time and runs beside the GPU: the idle of lever 1 could drop to 0, 2 to 5 ms. Blocked by the calibration under steal (the start above
   measured 0.256 ms per call and promoted everything); needs the guard's window rule or a calibration that waits for a quiet moment.
3. Remove the route sync from layers that cannot miss (a layer with all 162 slots of 256 resident for the experts of the last passes is not safe; needs a
   device-side hit check and a late fix-up): up to 4 ms of the 11 ms host gaps, large change.
4. More blocks for the small dense matvecs (80 to 320 blocks) and DeltaNet (48 blocks to 128 or more, same per-row reduction order): about 1.5 ms of 4.2 ms.
5. Faster dequantize in the IQ expert kernels (they are at 60 to 67 % SM and 32 to 36 % DRAM): 0.5 ms of 4.9 ms.
6. Output head: 0.57 ms for one launch at 37 % DRAM: a better kernel for the Q6_K rows could save 0.2 ms.

**Lever 1, built: hits first (`TONA_CUDA_SPLIT_HITS`, default on).** `plan_layer` (q4_seq.cu) now records `n_hit_work` and waits only for the earlier fills before the
hit kernels; the promoted experts are waited for by `wait_promoted` right before their own range. The expert part of a layer (`q4_runner_moe.cu`) runs
over a range of the work list; the quantized activations go to their own buffers (`exp_aq`, `exp_am`), because a first version quantized into `xq`, which
the gate and up kernels of the second range still read: it gave different text (SHA `c0c62...`, `3fa4d...`, `abd11...`) and was fixed before this measurement.
Layers with promoted experts leave the hit graph for plain launches (5 kernel launches more per such layer).
Server, MTP, code task, 4 rounds x 4 requests per setting interleaved, warm requests (decode tok/s):
off 182.1 185.2 184.8 179.3 179.0 178.5 187.1 185.0 185.3 187.2 185.5 184.6 (mean 183.6); on 195.6 193.5 194.0 194.1 192.5 192.4 194.2 191.2 191.8 194.5 193.8 192.7
(mean 193.4). **+5.3 %**, spread 1 to 2 %, all 32 requests with the same output SHA (`ee8b0efdbb740a89`), cold first requests 70 to 139 (off) against 70 to 82 tok/s (on).
`tona-check --widths 42 --ref 4` (deterministic, keep 0): top-1 4 of 4, 0 of 20 rows not bit-identical, both settings, same deviation to the CPU
reference. The bench pass times at width 6 are bimodal on this 49 GB host (fast 24 ms, slow 55 ms from start to start, with or without the split, page cache of the
host experts) and cannot resolve the gain; the server numbers can.

## Lever 2 (CPU for cheap misses) and plan of lever 3 (same day, later)

**Lever 2, measured, dropped.** With the minimum calibration the auto split already picks the CPU at 4 and 8 misses (keep 4 of 4, 8 of 8) and promotes at 1.
The remaining step is n = 1, where the CPU call floor (0.2 ms, passive barrier wake, `2026-11-30-cpu-expert-call-floor-4090.md`) decides. With
`GOMP_SPINCOUNT=100000` (policy unset) the calibration measures `cpu 0.015 + 0.024`, copy 0.10, and the split keeps 1 of 1 on the CPU. Coder MTP
server, code task, 3 interleaved rounds, SHA `ee8b0efdbb740a89` in all requests: passive 190.1 to 194.5 tok/s (warm), spin 174.0 to 183.0 tok/s: -6 %.
The model prices the CPU call at 0.04 ms for one expert, the pass pays more (cold host pages of a 58 GB model on 49 GB RAM, the barrier of the call
waits for the slowest thread beside the launch thread). Not a lever on this host; kept passive. Second arm below separates the cost of spinning from the cost of the choice.

**Lever 3, size and design (plan, before building).** The idea as written (no route sync in layers that cannot miss) does not carry: 22.5 of the 48 layers of a pass
promote experts, so no layer is known to be miss-free in advance, and a rollback design would redo about every second layer. What the sync costs the GPU is
the host latency between the route copy and the first expert kernel: the idle gaps of 50 to 200 us (12.9 per pass, 1.5 ms) and part of the gaps below 50 us (1.4 ms).
The 16 ms of `cudaEventSynchronize` is the host waiting for the GPU, not GPU idle. Real size: 1.5 to 2.5 ms of 31.9 ms (5 to 8 %), not 4 ms.

Design that keeps bit-identity: speculative device hit launch. A device copy of the LRU map (`slot_of[layer][expert]`, 256 ints per layer) is updated by the host with
every plan. After the route of a layer the GPU itself builds the hit part of the work list (one block, stable compaction in (token, k) order, the same
order as `plan_layer`) and launches the hit expert kernels with a grid for `nb * n_expert_used` items whose blocks read the count from the device and
leave early. The host syncs the route as before, plans the misses (promote / CPU / fills), appends the promoted items after the device-built hits, and the
promoted range and the combine run as in lever 1. Slots read by the early hit kernels are pinned hits, never victims of the promotion of that layer, and the map is stream-ordered before.
Expected: the hit kernels start without the plan latency; the cost is one tiny kernel per layer and idle blocks. Bit-identical because the work items and their order do not change.
Build only in the Coder (q4) engine first. Expert kernels change (device count); the dense matvec and DeltaNet kernels (lever 4, W51) are not touched.
Keep or drop: kept if decode +1 % or more with one SHA over 3 rounds, else drop-record here.

**Lever 3, measured, not built (drop record).** Timestamps in `Q4OffloadEngine::plan_layer` (temporary, not committed), Coder MTP server, 4000 layers: the host
plan after the route sync takes **6.3 us per layer** (0.3 ms per pass for 48 layers), the wait for the route 272 us per layer (the GPU compute of the pre part; not idle).
So the host work in the critical gap is small; what remains of the 50 to 200 us gaps is the event wake, the work-list H2D and the first launches (about 50 us per layer,
2.4 ms per pass at most, 1 to 1.5 ms realistic after a device-side build). Removing it needs the speculative device hit launch: a device copy of the LRU map, a build kernel and
expert kernels (matvec, silu, quantize) that read the item count from the device. Without that early exit a fixed grid of `nb * n_expert_used` items runs about 60 %
more items than hits and costs about as much as it gains (expert kernels 4.9 ms per pass, hit part about 3 ms). The early exit is a change in the matvec kernels
that lever 4 (W51, 5060 Ti) rewrites, so a merge conflict is likely for a gain of 3 to 5 %. Decision: drop for now; revisit after lever 4 lands, when the kernels take a device count in one place.
Lever 2, second arm (same run, `TONA_CUDA_CPU_KEEP=0`, so the CPU never runs, SHA `ee8b0efdbb740a89`): spin 191.7 and 191.8 tok/s against passive 190.8 and 190.9 in round 1,
so spinning itself costs nothing; the -6 % is the choice of the CPU at n = 1. Round 2 (183 for spin) overlapped a build and is not used.

**Lever 2, cause found and reversed (same day).** Temporary timestamps around `run_cpu_misses` (not committed), Coder MTP server, `TONA_CUDA_CPU_KEEP=-1` so every
miss count occurs, mean call time and tokens per call (nb), one start per policy:

| misses n | passive (ms) | spin `GOMP_SPINCOUNT=100000` (ms) | nb | calibrated (spin, nb = 1) |
|---|---|---|---|---|
| 1 | 0.362 | 0.143 | 5.9 | 0.04 |
| 2 | 0.426 | 0.222 | 5.9 | 0.06 |
| 4 | 0.592 | 0.425 | 6.5 | 0.11 |
| 8 | 1.101 | 0.878 | 6.9 | 0.21 |

The calibration times a synthetic token (nb = 1); a pass has about 6 tokens that share the misses, so a CPU call costs 3.6 times the calibrated price at n = 1 and
0.105 ms per expert instead of 0.024. The reason in the earlier note (cold host pages) was wrong; the cause is the token count. The CPU is nevertheless the better choice:
Coder MTP server, code task, 3 interleaved rounds, SHA `ee8b0efdbb740a89` in all 18 requests: auto with passive (today) 190.7 to 194.1 tok/s, **spin plus
`TONA_CUDA_CPU_KEEP=-1` (all misses on the CPU) 210.1 to 218.0 tok/s, +11 %**. Auto with spin (181) was worse than both because its split model prices the CPU at a
sixth and mixes CPU and promotion. Open: a calibration with the real token count, spin as the offload default (a process-wide runtime_env decision, the reference CPU path shares it).

## Lever 2 follow-up: spin, load and the split model (same day)

Coder MTP server, code task, SHA `ee8b0efdbb740a89` in every request, 3 interleaved rounds, tok/s of the warm requests (mean, min to max, n = 6):

| Arm | tok/s |
|---|---|
| A passive + auto with the token-aware calibration (b) | 192.7 (190.7 to 193.4) |
| B passive + `CPU_KEEP=-1` | 181.0 (178.0 to 183.8) |
| C spin 100000 + auto (b) | 194.7 (194.2 to 195.1) |
| E spin 100000 + `CPU_KEEP=-1` | 213.0 (207.1 to 215.8) |
| D1 spin 20000 + auto (b) | 192.5 (186.0 to 194.5) |
| D2 spin 20000 + `CPU_KEEP=-1` | 211.6 (210.0 to 213.7) |

(b) is the calibration with the real token count (`cpu_tok`, per expert and further token, measured at 1 and 6 tokens, `share_model.h`): `cpu 0.016 + 0.024 ms per expert + 0.014 per further token`.
By itself it changes nothing (A against the old 190.7 to 194.1); with spin +1.0 %. Its split still mixes CPU and promotion (keep 0, 2, 4 for 1, 4, 8 misses at 6 tokens), all-CPU wins.

Under foreign load (busy shell loops with `timeout`, no systemd scope; 26 vCPUs, 26 OpenMP threads; one round):

| Busy processes | A passive auto | E spin 100000 all-CPU | D2 spin 20000 all-CPU |
|---|---|---|---|
| 0 | 192.7 | 213.0 | 211.6 |
| 4 | 191.4 to 191.6 | 103.0 to 168.3 | 81.4 and 78.6 |
| 26 | 100.5 to 117.8 | 6.8 to 6.9 | not run (stopped) |

Spin loses 12 to 60 % with 4 busy processes and 94 % with 26; passive keeps its speed. Spin is not a default; the load measurement matches the reference result of the other backend. Round 2 of the load arms was cut because the first round was decisive.

Split model with the hit time (events around the hit kernels, `hit_per_item`, CPU and copy time only counted beyond the hit time, host enqueue cost): 187.8 tok/s with spin (arm N_spin_auto), against 194.7 without it. Dropped: the model still mixes, and the enqueue of the copies is 0.002 ms per expert, not a cost. What the data shows instead: all-CPU wins exactly when the fixed price of a CPU call is below the copy of one expert (spin: 0.015 against 0.100 ms; passive 0.2 ms: promotion wins, arm B). The rule `cheap_cpu_call()` (cpu0 < pcie_per) sends every miss to the CPU in the Coder engine; with the passive default it is never true, so the default behaviour is unchanged.

**Cause of the missing gain and the fix (same day).** Auto with spin picked all-CPU (debug counter: 4000 of 4000 layers, `cpu0 0.015 < pcie 0.099`) and still decoded at 182 tok/s against 211 with `TONA_CUDA_CPU_KEEP=-1`, the setting that skips the startup calibration.
The calibration ran its CPU calls on the startup thread; libgomp keeps the team of the thread that opens a region, so a second team of 25 threads stayed parked next to the team of the generator thread
that computes the misses later. `measure_share` now times the CPU calls on a thread of its own (`miss_promote.h`). Result, 3 interleaved rounds, one SHA, tona-check widths 42 ref 4: 20 rows, 0 not bit-identical:

| Arm (DeltaNet split of W51 included) | tok/s (mean, min to max, n = 6) |
|---|---|
| passive + auto | 195.9 (194.5 to 196.6) |
| spin 100000 + auto (rule `cheap_cpu_call`: cpu0 < copy of one expert, all misses on the CPU) | 215.1 (200.8 to 220.5) |

With the default (passive) the rule never fires, so the default path changes only by the thread. Spin stays an opt-in: foreign load costs 12 to 94 % (table above).

**More blocks for the small f16 matvecs (4090, 128 SMs): no gain, dropped.** `k_matvec_f16_v8_rows` with rows per block 4, 2 or 1 by SM count (every SM two blocks, bit-identical per row), Coder MTP server, 3 rounds interleaved, one SHA:
fixed 4 rows 192.0 (191.1 to 192.6), by SM count 191.1 (190.6 to 191.5): -0.5 %. The kernel is bound by the activation loads, not by the block count. Code not kept.

**DeltaNet split of W51 (430be8cc), merged.** Same rounds (`TONA_DN_SPLIT=1` is the old kernel): old kernels 192.0, DN split only 195.9 (194.8 to 196.4, +2.0 %), split plus SM-count rows 194.6 (193.2 to 195.3). Kept.

**Ornith and Bolt, the same rule (same day).** Server, code task, one SHA per model, 3 interleaved rounds, tok/s of warm requests. Ornith MTP (`TONA_VRAM_GB=14`, SHA `364facf3aabd63f4`): passive with the old DeltaNet kernel
(`TONA_DN_SPLIT=1`) 208.2 (207.2 to 209.0, rounds 2 and 3), passive with the split of W51 208.5 (rounds 2 and 3; 210.5 with round 1): no effect on this model (+0.1 %);
spin 100000 with auto (rule `cheap_cpu_call`, `cpu 0.014 + 0.008 ms per expert (+ 0.006 per token)`, copy 0.094): **246.8 (227.7 to 262.0), +17 %**.
Bolt with its drafter (SHA `a202f4927e9a2874`): passive 173.0 (172.7 to 173.2); spin 173.6 in round 1 and 181.0 to 193.9 in rounds 2 and 3 (mean 183.5, +6 %; `cpu 0.009 + 0.023`, copy 0.051 ms per expert),
the first round without gain is unexplained. One rule for the three engines: `choose_keep` returns all-on-CPU when `cpu0 < pcie_per` (`share_model.h`); with the passive default it never fires.
Not measured: Ornith and Bolt under foreign load (the Coder result applies to the wait policy, not to the model).
HIP side (read only): `engine/gpu/mega_build_bufs.cpp` sets a constant 60 us per CPU expert and adapts it online in the generator thread (`mega_prefetch.cpp`); no startup calibration on the main thread, so the parked team does not occur there.
