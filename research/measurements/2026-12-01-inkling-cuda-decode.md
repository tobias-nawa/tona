# Inkling-2-Mini IQ3_S, CUDA decode: small-op chains and the gap to llama.cpp (#49)

Start: the head of `perf/inkling-cuda-prefill-w51` (decode attention with 4 keys in flight, controller fusion of the wide pass).
Decode rate against llama.cpp b12828 at the start: 0.97 at 512, 0.97 at 4,096, 0.98 at 32,768 tokens of depth. Goal: above 1.0 at all three.

## Plan (written before the first change)

| Item | Value |
|---|---|
| Question | Which launch chains of one visit cost the most on the critical path of a decode step, and how much of it can be taken away without changing a bit? |
| Scope | `tona-ik-dump --time 128 --prefill 2048` at depths 512, 4,096 and 32,768, GPU 1 of the RTX 5060 Ti VM only; AB/BA, 4 rounds, one run per arm and depth and round; profile: nsys `--cuda-graph-trace=node` of 64 decode steps after a 16-token prompt (one kernel list per step) |
| Baseline numbers | 73.9, 71.3 and 60.0 tok/s (512, 4K, 32K) of the starting head, three first runs |
| Profile of the starting head (nsys, one decode step) | the kernel list of a visit is a serial chain; the single-block and few-block kernels dominate the gaps between matvecs: `k_ik_depth_mix` 123 launches per step at 10 us (1.5 ms), `k_ik_ctl_gate` 48 at 22 us (1.1 ms), `k_ik_ctl_apply` 48 at 16 us (0.8 ms), `k_ik_rmsnorm` 103 at 5.3 us (0.55 ms), router 0.6 ms |
| Levers | (1) the three input norms of a visit in one launch; (2) the loop-message mix and the attention mix in one launch (they are independent); (3) controller gate: both block sums in one barrier pair, the weight row and the gain and forget rows of the next kernel prefetched into L2 |
| Expectation | the chain saves about 24 x (9 + 10) us for levers 1 and 2 (0.45 ms of 13.5 ms, 3 %), lever 3 about 0.3 ms (2 %); together +4 to +6 % decode at 512 and 4K, about +3 to +5 % at 32K (the attention dominates more there). Tolerance 2 points |
| Exactness | all three levers keep every float sum in its order: logits of `tona-ik-dump --last 8` at 4,096 tokens and the wide hash (`--wide-hash --width 2048 --nll-tail 512`) with `TONA_DETERMINISTIC=1` must equal those of the starting head |
| Size | 4 rounds x 2 arms x 3 depths; a run is about 25 s (512), 30 s (4K), 90 s (32K): 4 x 2 x 145 s = 19 min; four rounds because the spread of one arm is below 0.1 tok/s and the gain to see is 3 to 4 tok/s |
| Active tooling | none in the timed runs; nsys only in the profile runs (not timing) |
| Timing lock | every timed arm runs under `flock` of the shared timing lock |

## Dropped: the one-token graph in pieces

Observation: under nsys the host needs 1.3 ms for `cudaGraphLaunch` of the 1,344-node graph, and the GPU does not start before it returns
(gap between two steps 1.67 ms in the profile). Change: `TONA_IK_SEGS`, the graph cut after visits 1, 4, 12 and 24 so the GPU runs the
first piece while the host launches the rest (the gap fell to 0.37 ms in the profile). Result without the profiler, 2 rounds at 512
tokens, AB/BA: A 74.04 and 73.90, B 73.96 and 73.97 tok/s (+-0.1): no gain. The launch cost seen in the profile is mostly the profiler's own
overhead; the unprofiled gap between two tokens is already small. Dropped; the code stays out of the tree.

## Result of levers 1 to 3 together (commit of this file; A = starting head, B = working tree)

Exactness: logits of `--last 8` at 4,096 tokens (`TONA_DETERMINISTIC=1`) have the same SHA-256 prefix (fe0a96ba2272a710) for A and B; the
wide hash (`--wide-hash --width 2048 --nll-tail 512`) is 2a02f806e905c558 for both: bit-exact. One arm per run on GPU 1, 4 rounds,
order swapped every round, under the timing lock. Decode rate in tok/s (mean of 4, min to max):

| Depth | A | B | Gain | Expectation |
|---|---|---|---|---|
| 512 | 73.83 (73.80 to 73.86) | 75.53 (75.47 to 75.64) | +2.3 % | +4 to +6 % |
| 4,096 | 71.18 (71.16 to 71.21) | 72.82 (72.79 to 72.84) | +2.3 % | +4 to +6 % |

Below the expectation by more than the tolerance (a finding): the saved launches were worth about 1.7 ms of 13.5 ms less than planned, so
the chain kernels cost less than their time in the profile suggests, or the gate prefetch does not pay as much as assumed. The three
levers were measured together; the split and the next profile follow.

## Lever 4: loads in flight in the small kernels (plan, written before the run)

Profile after levers 1 to 3: `k_ik_ctl_gate` still 19 to 25 us and `k_ik_depth_mix` 10 to 15 us for a few KB of data. Cause (from the
code, loops with one load per iteration and a loop-carried float sum): each iteration waits one L2 latency (d = 2,304 values over 32 to
256 threads: 9 to 72 dependent loads). Change: `ik_sumsq<U>` and unrolled load-then-sum chunks (9 to 12 values loaded together, summed
in the same order) in the depth-mix scores, the weighted sum over the states (all 9 states loaded before the sum), the controller gate,
the RMS norm and the norm of the mix output. Expectation: depth_mix 10 to 5 us, gate 20 to 10 us, norm 6 to 3 us: about 24 x (5 + 5 + 10 + 3) + 24 x ... = 1 to 1.5 ms of
13.5 ms, +7 to +11 % (tolerance 3 points).

Result (C = levers 1 to 3, B = C plus lever 4; one arm per run on GPU 1, 4 rounds, order swapped every round, timing lock; `TONA_DETERMINISTIC=1`
logits of `--last 8` at 4,096 tokens and the wide hash equal to the starting head: bit-exact). Decode, tok/s, mean of 4 (min to max):

| Depth | Start | Levers 1-3 | Lever 4 added | Gain of lever 4 | Gain in all |
|---|---|---|---|---|---|
| 512 | 73.87 (73.81-73.92) | 75.56 (75.50-75.62) | 79.17 (79.11-79.22) | +4.8 % | +7.2 % |
| 4,096 | 71.21 (71.18-71.30) | 72.84 (72.81-72.86) | 76.19 (76.16-76.24) | +4.6 % | +7.0 % |
| 32,768 | 60.03 (60.01-60.07) | 61.19 (61.13-61.23) | 63.61 (63.58-63.65) | +4.0 % | +6.0 % |

Inside the tolerance of the plan for the sum of the levers (+7 %), at the lower end of the expectation. Kept.

## Lever 5: the same pattern in the router, the controller apply and the expert pick (result)

`k_ik_route_logit` (9 loads of weight and input in flight), `k_ik_route_pick` (the 4 keys of a lane and the taken flags in registers instead of
128 global loads per pick), `k_ik_ctl_apply` (4 loads of gain, forget and gate in flight). Exact: same hashes as the start (narrow 4,096 and wide).
Decode, tok/s, mean of 4 (min to max), C = lever 4 state, D = with lever 5:

| Depth | C | D | Gain |
|---|---|---|---|
| 512 | 79.17 (79.11-79.23) | 80.75 (80.65-80.87) | +2.0 % |
| 4,096 | 76.23 (76.21-76.26) | 77.72 (77.67-77.75) | +2.0 % |
| 32,768 | 63.61 (63.57-63.68) | 64.66 (64.62-64.69) | +1.6 % |

## Against llama.cpp b12828 (same GPU, same file, same lock, run before and after the AB above)

`llama-bench -m <Inkling-2-Mini IQ3_S> -p 0 -n 128 -d 512,4096,32768 -r 3 -ngl 99` (flash attention as the build defaults; the same call as the
earlier depth runs), GPU 1, under the timing lock. Decode, tok/s (mean of 3 repetitions, deviation of the repetitions):

| Depth | llama.cpp run 1 | llama.cpp run 2 | Tona (start) | Tona (now) | Ratio now | Ratio at the start |
|---|---|---|---|---|---|---|
| 512 | 75.53 (0.96) | 75.52 (0.94) | 73.87 | 80.75 | 1.069 | 0.978 |
| 4,096 | 72.25 (0.65) | 72.24 (0.65) | 71.21 | 77.72 | 1.076 | 0.986 |
| 32,768 | 61.89 (0.45) | 61.85 (0.44) | 60.03 | 64.66 | 1.045 | 0.970 |

Tona decode is above llama.cpp at all three depths. Conditions: `quiet_check.py` reports the VRAM and load of the other GPU of the machine (a
different job runs on it), not of the GPU used; no process of this work ran on it. Tona's runs are `tona-ik-dump --time 128 --prefill 2048` (greedy decode
after a wide-chunk prompt, logits copied to the host each step), llama.cpp's `tg128 @ dN`.

## Lever 6: one warp per state in the depth mix (result)

`k_ik_depth_mix` had 8 warps for up to 9 states (the ninth state waited for a second round) and read each state in chunks of 12 values.
Now 288 threads (a warp per state), each lane holds its 72 values of the state and of the query in registers and sums them in the
order of the strided loop, so the scores take one load round. The norm of the mix output keeps its 256-thread mapping (the ninth warp adds an exact 0.0
to the block sum); `__launch_bounds__(288)` keeps the registers within the block limit (without it the graph failed to instantiate: too many resources).
Bit-exact: narrow hash fe0a96ba2272a710 and wide hash 2a02f806e905c558 equal to the starting head.
AB/BA, 4 rounds, GPU 1, timing lock, decode tok/s (mean, min to max); D = lever 5 state, F = with lever 6:

| Depth | D | F | Gain |
|---|---|---|---|
| 512 | 80.75 (80.71-80.82) | 81.84 (81.79-81.92) | +1.3 % |
| 4,096 | 77.67 (77.61-77.73) | 78.65 (78.63-78.66) | +1.3 % |
| 32,768 | 64.65 (64.64-64.65) | 65.31 (65.30-65.31) | +1.0 % |

## Drop record: wider load chunks (18) in the controller gate and the router

Loading 18 values per thread instead of 9 in `k_ik_ctl_gate` and `k_ik_route_logit` (one round instead of two) changed the narrow logits
hash (f05a1fc6e1377f20 against fe0a96ba2272a710) while the arithmetic order was meant to be the same; the cause was not pursued (the 9-value chunks are
exact), and the expected gain is below 1 us per call. Dropped: not bit-exact, small.

## Drop record: the expert pick inside the last router block

`k_ik_route_pick` (3 us, one warp) folded into `k_ik_route_logit`: the last block of a token to finish (atomic counter, reset by the block) picks the experts, saving one launch.
Bit-exact (narrow hash equal). AB/BA, 4 rounds: 512: 81.81 against 81.80, 4,096: 78.64 against 78.66, 32,768: 65.31 against 65.32 tok/s (all within the spread of
0.1). Why it is zero: in a graph the gap between two dependent kernels is about 0.1 us (nsys of the step), so a removed launch saves nothing; the time of a kernel is the latency chain
inside it (dependent loads, shuffles, barriers). What helps is a shorter chain, not fewer launches. Reverted.

## Drop records: more work per warp, more registers (three attempts, all kept out)

Profile of the lever 6 state (nsys, one decode step, 64 steps averaged): `k_ik_ctl_gate` 13.0 us, `k_ik_ctl_apply` 13.6 us (a batch of 3 about 19 us, a single one
about 8 us: the batch runs in 4 waves of the GPU, 6,912 warps), `k_ik_attn_merge` 4.3 us, `k_ik_attn_part` 10.6 us, `k_ik_depth_mix` 10.4 us (pair 11.1 us), norms 5.3 us,
`k_ik_route_logit` 4.4 us, `k_ik_route_pick` 2.9 us, `k_ik_short_conv` 4.0 us. Three changes aimed at the next floor, each bit-exact (narrow and wide hashes equal), each no gain:

| Change | Measured | Result |
|---|---|---|
| `k_ik_ctl_apply`: 4 channels per warp (one wave instead of four) | AB/BA, 2 rounds before it was stopped: 512: 81.84 against 81.20, 4,096: 78.68 against 78.04, 32,768: 65.28 against 64.92 tok/s | 0.8 % slower; the longer chain per warp costs more than the three waves saved |
| `k_ik_ctl_gate`: all 72 values of both vectors and the row held in registers, one load round | nsys kernel time 13.00 against 12.69 us | 0.3 us per call (0.1 % of a step): below the 2 % line, left out |
| `k_ik_attn_merge`: the 64 splits (m, s, o) loaded before the first is used | nsys kernel time 4.31 against 6.08 us; AB/BA with the gate change, 2 rounds: 512: 81.78 against 81.32, 4,096: 78.65 against 78.19, 32,768: 65.33 against 65.00 tok/s | slower: 192 live registers per thread cost more than the loads they overlap |

The two-round A/B runs were stopped when the direction was clear (the plan sized 4 rounds for a gain of 1 to 2 %; a loss of 0.5 to 0.8 % with a spread of 0.1 is
resolved in 2 rounds).

## Final check on the rebased tree (all kept levers together, against the head of the prefill branch)

Tree: the four decode commits on top of the head of the prefill branch after its row GEMM and expert tile changes (ab86ca6a). Build of both arms from clean sources on the VM
(`ninja`, every source touched, full rebuild).

Test conditions: RTX 5060 Ti 16 GB (`sm_120`), 2 GPUs in the machine, all runs on GPU 1; AMD EPYC 7742, 503 GiB RAM; Ubuntu 24.04, CUDA 13.2, driver 595; model Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf (10.6 GiB).
`quiet_check.py`: ok before (08:58 UTC) and after (09:12 UTC) this AB; the earlier runs of this file had the other GPU of the machine busy with another job (the check reports the machine, not the GPU of the run).
Active tooling: none. Timing runs under the shared timing lock; one arm at a time.

Bit-exactness (`TONA_DETERMINISTIC=1`, `tona-ik-dump --last 8`): logits of a 4,096-token prompt (SHA-256 prefix fe0a96ba2272a710), of a 32,768-token prompt (c010c838842d778e) and the wide hash
(`--wide-hash --width 2048 --nll-tail 512`, f4be8cadb567480b) are equal for both arms. `test_cuda_ik_attn` and `test_cuda_ik_conv` ok. `test_cuda_ik_mix` reports the controller test
at 200 tokens as FAILED (worst abs error 2.62e-06 against its bound) with the same number on the head of the prefill branch without these commits: not caused by this change.

AB/BA, 4 rounds, decode tok/s (mean, min to max); A = head of the prefill branch, B = with the decode levers:

| Depth | A | B | Gain |
|---|---|---|---|
| 512 | 73.84 (73.80-73.91) | 81.91 (81.87-81.96) | +10.9 % |
| 4,096 | 71.09 (71.02-71.14) | 78.63 (78.60-78.66) | +10.6 % |
| 32,768 | 60.06 (60.03-60.08) | 65.33 (65.32-65.37) | +8.8 % |

llama.cpp b12828, same file, same GPU and lock, `llama-bench -p 0 -n 128 -d 512,4096,32768 -r 3 -ngl 99`, run before and after the AB (mean of 3, deviation of the repetitions in brackets):

| Depth | llama.cpp before | llama.cpp after | Tona B / llama.cpp |
|---|---|---|---|
| 512 | 75.55 (0.91) | 75.54 (0.94) | 1.084 |
| 4,096 | 72.25 (0.64) | 72.27 (0.64) | 1.088 |
| 32,768 | 61.90 (0.44) | 61.89 (0.44) | 1.056 |

## Where the decode step stands (profile of the kept state)

nsys, 64 decode steps, graph nodes traced: the weights streamed by the matvecs and expert kernels are about 7 ms of the 12.2 ms step at 81.9 tok/s; the rest is the dependent
chain of small kernels of a visit (mix 10 to 11 us, controller gate 13 us and apply 8 to 19 us, norms 5 us, attention part 10.6 us and merge 4.3 us, router 4.4 + 2.9 us, convolutions 3 to 4 us, 48 visits).
Further steps that were tried (4 channels per warp, 18-value chunks, registers for all splits, expert pick in the router block, graph in pieces) did not help or were not bit-exact; what is left is the
latency inside each of these kernels (4 to 6 dependent phases of about 1 to 2 us), which a persistent kernel for a whole visit would attack and which this branch does not build.

## Persistent kernel per visit: ceiling estimate (not built)

Question: does one persistent kernel per visit (cooperative, grid barriers between the dependent stages) beat the CUDA graph of about 28 small kernels per visit? Decision: build it if the removable cost is at least 2 % of the 12.2 ms step.

Arithmetic, from the nsys profile above (graph nodes traced):

- Removable: the gap between two graph nodes, measured 0.1 us. 1,344 nodes x 0.1 us = 0.13 ms = 1.1 % of the step. That is the gross ceiling for removing launches.
- Added: one grid-wide barrier per dependent stage, about 28 per visit and 1,344 in the step. Measured on GPU 1 (RTX 5060 Ti, 36 SMs, `cudaLaunchCooperativeKernel`, `cg::grid_group::sync()` in a loop of 1,344, median of 7 launches, under the timing lock): 0.55 us per barrier at 36 / 72 / 144 blocks of 256 or 128 threads (spread 0.547 to 0.555), 0.80 us at 216 blocks of 256 (0.77 us of 128). That is the bare barrier with no imbalance between blocks, five to eight times the 0.1 us gap it replaces: 1,344 x 0.55 us = 0.74 ms, 6 % slower at best (1,344 x 0.80 us = 1.1 ms, 9 %).
- The in-kernel latency chain (dependent loads, shuffles and block barriers inside each kernel, 4 to 6 phases of 1 to 2 us) stays in a persistent kernel; only the kernel-to-kernel handover disappears, and that costs 0.1 us.

Result: ceiling 1.1 % gross, negative net (-6 % to -9 % with the measured barrier), below the 2 % bar. Not built. Drop record: the handover between graph nodes is already almost free on sm_120, so fusing stages saves only where it also removes a dependent phase inside a kernel (done for the mix pair, the norms and the router pick). 

## Overlap of independent chains on graph branches: ceiling estimate (not built)

The attention inputs already run the K, V and gate chains on side streams. What else is independent inside a visit (kernel durations from the nsys profile `ns16`, one visit, dependency read from `ik_visit.cu`):

| Pair | Duration of the shorter one | Per step (48 visits) | Share of 12.2 ms |
|---|---|---|---|
| activation quantization (`k_quantize_x_q8`, 0.9 us) next to the router (`route_logit` 7.3 + `route_pick` 4.7 us) | 0.9 us | 0.04 ms | 0.35 % |
| everything else in the chain (mix, controller gate and apply, norms, expert gate and down matvec, convolution) | each stage reads the output of the one before | none | none |

The model has no shared expert, and the expert ids need the router output, so the 41 + 32 us expert matvecs cannot start early. Ceiling 0.35 %, below the 2 % bar: not built.

Untested idea with a larger ceiling, not part of this branch: the dense weights of the next stage (controller down, gain and forget, attention projections, router) are known in advance; a side-stream L2 prefetch during the preceding latency-bound kernels would turn part of the 5 ms chain into streaming time. It needs its own plan (L2 is 32 MB, the weights of one controller are about 2.4 MB) and a bit-exact check; `ik_prefetch_l2` inside the gate kernel is the first step of it and is in the branch.

## Block-sum trees of the controller and mix kernels: ceiling estimate (not built)

Question: how much of the 12.2 ms step is the reduction phases (shuffle trees, double-precision adds, barriers) of the small kernels, i.e. what would a faster reduction at most give? No new timing run (the lock is contended); inputs are the nsys durations per call of the kept state and the instruction latencies.

Cost of one block sum (`ik_block_sum`): 5 levels of a 64-bit shuffle plus a double add, then a barrier, 4 sequential double adds from shared memory and a second barrier. The double units of this GPU are 1/64 of the float ones, so an add has a latency of about 40 cycles: about 5 x 60 + 160 + 2 barriers = about 600 cycles = 0.25 to 0.3 us at the boost clock (assumed from instruction latencies, not measured).

| Kernel | Calls per step | Reduction phases per call | Time in them | Per step | Share of 12.2 ms |
|---|---|---|---|---|---|
| `k_ik_ctl_gate` (13 us) | 47 | 2 (the paired sum, the final row sum) | 0.6 us | 0.028 ms | 0.2 % |
| `k_ik_depth_mix` (10.8 us) | 120 | up to 4 (state scores per warp, norm sum) | 1.0 us (generous) | 0.12 ms | 1.0 % |
| `k_ik_rmsnorm` (5.3 us) | 101 | 1 | 0.3 us | 0.030 ms | 0.25 % |
| `k_ik_route_pick` (4.8 us) | 48 | the key tree | 0.5 us | 0.024 ms | 0.2 % |
| `k_ik_ctl_apply` (15.5 us) | 47 | warp level only | 0.15 us | 0.007 ms | 0.06 % |
| Sum | | | | 0.21 ms | 1.7 % |

Ceiling: 1.7 % if every reduction cost nothing. A bit-exact change cannot reorder the sums or use float for the double adds (rule 3), so only the barrier count and the dependent-add chain could shrink: about half of the 1.7 %, 0.9 %. Below the 2 % bar: not built.
Consistent with the L2 experiment: warm weights moved the controller kernels by 3 % of their time; the rest of the 13 and 15 us is the loads of the 4,608-value rows, the arithmetic over them and the launch ramp, not the reduction trees.
