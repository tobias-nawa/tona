# Inkling-2-Mini IQ3_S, CUDA decode: L2 prefetch of the next stage's dense weights on a side stream (#49)

Status: the experiment code is not shipped in this branch (it is a switch that is off by default and gives no gain); this note is the drop record.

Start: `perf/inkling-cuda-decode-w79` (2161c1c5): decode 81.9 / 78.6 / 65.3 tok/s at 512 / 4,096 / 32,768 tokens of depth, 12.2 ms per step at 512. About 7 ms of the step stream weights, about 5 ms is a chain of small dependent kernels.
Idea: the dense weights of a stage are known long before the stage runs. A prefetch kernel on a side graph branch can pull them into L2 while the kernels before it run, so the first loads of the following kernel hit L2 instead of DRAM. The numbers do not change.

## Plan (written before the first change)

| Item | Value |
|---|---|
| Question | Does an L2 prefetch of the weights of the next stage, issued on a side branch while the preceding stage runs, shorten the dependent chain? |
| Evidence for the idea | nsys of one decode (earlier profile, per call): `k_matvec_q8` 24 us for weights of 1 to 3 MB (about 85 GB/s of 448 GB/s: latency and few blocks, not bandwidth), `k_ik_ctl_gate` 22 us and `k_ik_ctl_apply` 16 us for 2.4 MB of controller weights per item (3 items per visit). The gate kernel already prefetches its own row at the start of the kernel; a side branch starts earlier, during the mix before it |
| L2 budget | 32 MB L2. Controller weights per visit: down 4608 x 64 F32 = 1.18 MB, gain and forget 2304 x 64 F32 = 0.59 MB each: 2.36 MB per item, 7.1 MB for q, k and v. The expert kernels stream tens of MB per visit through L2 (gate 41 us, down 32 us at about 450 GB/s), so everything prefetched earlier than the previous visit's experts is gone: the prefetch must start in the same visit, just before the stage |
| Experiment 1 | controller weights only: a kernel `k_ik_prefetch` on `side[kSideK]` (forked before the depth mix of the attention inputs, joined before `launch_ik_controllers`) prefetches `down`, `gain`, `forget` of the three items (`prefetch.global.L2`, one line per thread step, 7.1 MB); the in-kernel prefetch of `k_ik_ctl_gate` stays. A: head 2161c1c5. B: head + experiment 1. Switch `TONA_IK_PF=0` turns it off in the same binary, for the AB |
| Ceiling of experiment 1 | gate + apply in the kept state about 13 + 14 us per message visit (the profile above is inflated by nsys), 48 visits = about 1.3 ms = 10 % of the 12.2 ms step. L2-warm weights remove the DRAM latency of the first loads but not the block sums and barriers: assume 20 to 50 % of the kernel time |
| Expectation of experiment 1 | gain 0.26 to 0.65 ms = +2 to +5 % decode, centre +3 % (35 % of 1.3 ms). Tolerance 2 points. Below +1 % the lever fails and the cause is measured (is the prefetch on time? Does it finish before the controller starts? `ncu` is not available, so: nsys timeline of the prefetch kernel against the mix and the gate) before the lever is dropped |
| Full version (only if experiment 1 gives >= 2 %) | the same for the dense matvec weights of attention (Q, K, V, O, gate projections: `k_matvec_q8` 174 calls per step at 24 us = 4.1 ms in the profile) and the router, each prefetched during the stage before it. Expectation to be written after experiment 1 from its measured fraction |
| Exactness | prefetch changes no value: logits of `--last 8` at 4,096 tokens and the wide hash (`--wide-hash --width 2048 --nll-tail 512`) with `TONA_DETERMINISTIC=1` equal those of the starting head (narrow 8-byte prefix and wide hash from the final check of the previous file) |
| Scope and size | `tona-ik-dump --time 128 --prefill 2048` at 512, 4,096, 32,768, GPU 1 only, AB/BA, 4 rounds, one run per arm, depth and round, under the timing lock. Size as before: the spread of one arm is below 0.1 tok/s and the gain to see is 1.5 to 4 tok/s, so 4 rounds; about 19 min. A first screen with 2 rounds at 512 and 4,096 (about 5 min) decides whether the full 4 rounds are worth it |
| Active tooling | none in the timed runs; nsys only in the profile runs |
| Timing lock | every timed arm under `flock /root/timing.lock` |

## Experiment 1 result: controller weights only (`TONA_IK_PF=1` and `=2`)

Exactness: logits of `--last 8` at 4,096 tokens (`TONA_DETERMINISTIC=1`) SHA-256 prefix fe0a96ba2272a710 and wide hash fnv64 f4be8cadb567480b for the starting head, `TONA_IK_PF=1` and `TONA_IK_PF=2`: identical, as expected (a prefetch changes no value).

Screen, GPU 1, under the timing lock, decode rate in tok/s, round 1 (the second round did not complete: the shared lock gave one arm per 30 to 60 minutes, so the screen was stopped after round 1 with the remaining arms cancelled):

| Depth | A (head) | PF=1 | PF=2 |
|---|---|---|---|
| 512 | 81.85 | 81.68 (-0.2 %) | 81.64 (-0.3 %) |
| 4,096 | 78.60 | 78.50 (-0.1 %) | not run |

Single runs; the spread of one arm is below 0.1 tok/s in the earlier files, so -0.2 % is at the edge of noise: no gain, against the expectation of +2 to +5 % (tolerance 2 points): a finding.

Why (nsys, 64 decode steps, graph nodes traced, mean duration per call, under the lock):

| Kernel | PF=0 | PF=1 | PF=2 |
|---|---|---|---|
| `k_ik_ctl_gate` | 13.7 us | 12.9 us | 12.9 us |
| `k_ik_ctl_apply` | 15.6 us | 15.5 us | 15.5 us |
| `k_ik_depth_mix` | 10.8 us | 10.9 us | 10.8 us |
| `k_ik_prefetch` (new) | none | 3.5 us | 3.5 us |

The gate gets 0.8 us faster (48 visits: 0.04 ms, 0.3 % of the step); the apply kernel does not change. With the weights warm in L2 the controller kernels stay at 13 and 15 us, so their time is not the DRAM latency of the first weight loads: it is the block sums, barriers and the dependent phases inside the kernels. The prefetch kernel itself ends after 3.5 us (it only issues the requests), so `TONA_IK_PF=2` (join before the controllers) costs nothing and gains nothing either.

Ceiling revision: the expectation assumed 20 to 50 % of the controller time was cold-weight latency; measured 0.8 of 29 us = 3 %.

## Attack on the cause: dense attention weights too (`TONA_IK_PF=3`)

The 3 % result says the controllers are not the target; the dense matvecs are 174 calls of 23.7 us per step with 1 to 3 MB of weights each (85 GB/s of 448), so they could still be cold-latency bound. `TONA_IK_PF=3` adds the q, k, v and gate projection weights (the next stage after the controllers) to the prefetch.
nsys, same conditions: `k_matvec_q8` mean 23.7 us (PF=0) to 22.7 us (PF=3), `k_ik_prefetch` 7.3 us; gate 12.9, apply 15.5, mix 10.8 us unchanged. About 1 us of the 23.7 us is cold-weight latency (4 %): 174 calls x 1 us = 0.17 ms per step in the profile, 1.4 % of the 12.2 ms step as an upper bound, since the profile's per-call times are above the unprofiled ones.

AB of `TONA_IK_PF=3` (A = head, one arm per run, under the lock, round 1 only; the shared lock gave one arm per 30 to 60 minutes and the remaining arms were cancelled): 512 tokens A 81.98, PF=3 81.75 tok/s (-0.3 %). The 1 us per matvec seen in the profile does not show up in the unprofiled step: the prefetch kernel's own DRAM traffic (about 12 MB per visit for PF=3, which the matvecs read again anyway) and the L2 lines it evicts take back what the warm weights give.

## Decision: dropped as a default, kept switchable (off)

Result: no gain at 512 and 4,096 tokens (-0.1 to -0.3 %, single runs per arm), against +2 to +5 % expected. Cause measured and attacked: (1) controller kernels with warm weights run 13.7 to 12.9 us and 15.6 to 15.5 us, so their time is block sums and dependent phases, not weight latency; (2) attention projections with warm weights run 1 us faster per call in the profile, which the AB does not confirm. Next candidates, not built: the dependent phases inside the controller and mix kernels (block-sum trees of double-precision shuffles), where the time is.
`TONA_IK_PF` (default 0) stays in the tree only as the switch of this experiment; the code is 30 lines (`k_ik_prefetch`, `prefetch_controllers`). Not part of a pull request.
