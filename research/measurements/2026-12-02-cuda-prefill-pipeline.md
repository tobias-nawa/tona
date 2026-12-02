# CUDA Coder prefill: pipelining the attention half of a chunk with the expert half of the one before

Date 2026-12-02, branch `perf/cuda-prefill-pipeline` (on `perf/cuda-prefill-copies`, #247), RTX 4090 VM, Coder IQ1_M.
Part of #208.

## Question

The layer-major sweep (#247) leaves the GPU idle at every layer and chunk while the host builds the expert lists: after the
router result is on the host the kernels of the chunk have nothing queued. An earlier pipelined version queued the attention
half and the routing of chunk c+1 before the host handled the experts of chunk c. It measured +18 % at 4,096 tokens (2,467 to
about 2,900 tok/s) but changed the numbers (NLL 5.868 against 5.8616). A pure reordering must not change numbers, so the
cause is a missing dependency, not arithmetic. A measured gain is not dropped at the first try (measurement.md).

## Plan (written before the first run)

1. Find the cause. Method: `TONA_PF_DEBUG_HASH=1` prints a hash of the residual streams of every chunk after every layer
   (FNV-1a over the bits, stream synchronised before the hash). Run the sequential order (`TONA_CUDA_PF_NOPIPE=1`) and the
   pipelined order on a 4,096-token prompt (4 chunks, one sweep) with `TONA_DETERMINISTIC=1`; the first (layer, chunk) whose
   hash differs names the operation. Then compute-sanitizer racecheck on a short prompt if the hashes do not name it.
2. Fix it so that the NLL file (16K prompt, 1,000 steps, `TONA_DETERMINISTIC=1`) is byte-identical to the sequential sweep.
3. Measure: 4K and 16K, `--prefill-rounds 2`, last round, 3 runs per arm, arms sequential sweep against pipelined.

Expectation: the same bytes and kernel time as the sequential sweep, the idle time of the window shrinks: 4K window
1.66 s to about 1.40 s (2,467 to 2,900 tok/s, the earlier single measurement), 16K 7.9 s to 7.0 s; tolerance 10 %.
Active tooling: the hash and diagnostics are off in the speed runs.
Size: the decision is whether the lanes stay (they cost about 60 MB of pool). The effect is +10 to +18 %, the run to run
spread of earlier cells below 1 %: three runs per arm and cell decide (about 4 min of GPU time); identity needs three DET repeats
and one NLL file per arm (about 6 min).

## Findings: why the first pipelined version changed the numbers

Two missing dependencies, both in the staging path of the layers without a ring buffer (the borrowed tail layers 45 to 47, every
expert on the host), both invisible while the host synchronised after every step.

1. **Staging buffers inside the phase memory.** `stage_raw` (the two staging buffers for experts that miss the ring) was carved from the
   same pool region as the attention scratch (DeltaNet, QSA and MoE phases overlap in the pool by design). With one chunk at a
   time that is safe; with the attention half of chunk c+1 queued before the experts of chunk c, the attention scratch
   overwrites staged weights. The hash of the residual streams after every layer and chunk (`TONA_PF_DEBUG_HASH=1`, 4,096
   tokens, `TONA_DETERMINISTIC=1`) had 11 differing cells, the first at layer 45 chunk 0, none before it: the layers with a ring
   were exact. Fix: the staging buffers sit outside the phases when sweeps pipeline (the planner adds them to the pool: about
   85 MB). After the fix: 192 of 192 hashes equal at 4,096 tokens and 768 of 768 at 16,384 tokens.
2. **The first copy of a call did not wait for the kernels of the call before.** The staged copies wait on `ev_free_` only from the
   second batch on; the first batch of a call assumed the host had synchronised since the last call (true for chunk by chunk,
   false when the host runs ahead). With the hashes taken after a stream sync this stayed hidden (all 768 hashes equal, but the NLL
   file of the 16K prompt differed: 7.408684 against 7.409363). Fix: every staged copy waits on the free event of its buffer
   (an event that was never recorded is complete). After the fix the NLL files are byte-identical at 4,096 and 16,384 tokens
   (300 steps, `TONA_DETERMINISTIC=1`).

Method note: a per-layer hash that synchronises the stream hides races of the second kind; the NLL file of a long prompt
without the hash is the test for it.

## Result (RTX 4090 VM, Coder IQ1_M, prefill tok/s, `--prefill-rounds 2`, round 2, 3 runs per arm, after both fixes)

| Prompt | sequential sweep (`TONA_CUDA_PF_NOPIPE=1`) | pipelined (default) | gain |
|---|---|---|---|
| 4,096 | 2,439 / 2,443 / 2,446 | 2,581 / 2,558 / 2,589 | +5.4 % |
| 16,384 | 2,071 / 2,066 / 2,071 | 2,153 / 2,177 / 2,155 | +4.3 % |

Rule 3: byte-identical NLL file (16K prompt, 1,000 steps, `TONA_DETERMINISTIC=1`) for sequential, pipelined and pipelined
with `TONA_VRAM_GB=16` (mean nll 7.409363); generated-ids hash of a 4K code prompt equal (a432b7e1e2ec7d08). Quiet check before
(01:25) and after (01:47): ok. Test conditions as in 2026-12-01-cuda-prefill-copies.md.

The gain is a third of the expectation (+18 %, 2,900 tok/s, from a single run of the wrong-number version, whose wrong staged
experts probably skipped work). Where the window goes (nsys, CUDA trace, warm round, 4,096 tokens, one run each; union of the kernel
intervals against the host-to-device copies of 100 KB and more):

| | window | kernels busy | big copies busy (GB) | kernels and copies | copy only (compute idle) | neither |
|---|---|---|---|---|---|---|
| sequential sweep | 1,769 ms | 1,368 ms | 604 ms (11.8) | 350 ms | 254 ms | 148 ms |
| pipelined | 1,600 ms | 1,329 ms | 581 ms (11.9) | 344 ms | 237 ms | 35 ms |

The pipeline removed the host stalls ("neither" 148 ms to 35 ms, 113 ms of the 169 ms gain). What is left is 237 ms in which the
GPU waits for a copy that runs alone. The copies are 581 ms of work for a window of 1,600 ms, so the copy engine has the time;
the copies that are not hidden are the ones issued late: layers whose host set is larger than the ring buffer (the cap is
the 70th percentile of the host-set sizes, so about a third of the layers) and the borrowed tail layers fall back to staging
after the router result; the ring also starts cold (three layers before the first compute). This is the next lever (ring cap and
depth); the kernel busy time (1,329 ms) is the ceiling of the schedule: 4,096 / 1.329 = 3,080 tok/s.
