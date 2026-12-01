# Host-to-device expert copies in the CUDA Coder prefill (RTX 4090)

## Where the time goes (measured, Coder IQ1_M, chunk 1,024, warm round, `TONA_PF_DIAG=1` event timing)

Test conditions: RTX 4090 VM (i7-14700KF, 49 GB RAM, PCIe 4.0 x16, CUDA 13.0, driver 580.95), nothing else running.
Link ceiling, pinned host memory, 1 to 256 MiB copies: 23.5 to 24.2 GB/s (own test, `cudaMemcpyAsync` back to back).

| Prompt | Window | GPU time of the MoE phase (router sync to layer end) | Rest (attention, DeltaNet, dense, router) | Host experts copied | Bytes | Copy time at 24 GB/s |
|---|---|---|---|---|---|---|
| 4,096 (4 chunks x 48 layers) | 1,947 ms | 1,152 ms (59 %) | 795 ms | 11,406 (59 per layer and chunk) | 23.5 GB | 0.98 s |
| 16,384 (16 chunks) | 9,090 ms | 4,693 ms (52 %) | 4,397 ms | 46,341 | 96.6 GB | 4.0 s |

Per layer and chunk: 165 experts are in VRAM slots, 68 are not (non-resident), 59 of those 68 are used by a chunk of 1,024
tokens (87 %). The host buckets take 4 ms of 1,947 ms; the wait on the router sync is the GPU work that precedes it.

Reading: the MoE phase is the copy of the host experts (0.98 s of copy in a 1.15 s phase): the copies start only after the
router result is on the host (sync, buckets, then batch 0), run in batches of 16 experts, and nothing else runs on the GPU
meanwhile. The attention half of the next layer does not overlap with them.

## Ceiling

- Compute alone (kernel busy time, same runs): 1.25 s at 4K, 6.3 s at 16K.
- Copies alone at the link ceiling: 0.98 s at 4K (23.5 GB), 4.0 s at 16K (96.6 GB).
- With full overlap the window is max(compute, copies): about 1.3 s at 4K (3,150 tok/s) and about 6.4 s at 16K (2,550 tok/s).
- We are at 1.95 s (2,103 tok/s) and 9.09 s (1,800 tok/s): 1.5 times and 1.4 times above that ceiling.
- Fewer bytes (layer-major or a wider chunk): 4K copies fall to 0.25 s (all four chunks share one pass) and 16K to 0.25 s; that
  only matters once the copies are hidden, because compute then bounds the window.

## Plan

Step 1 (this branch): copy the whole non-resident expert set of the next layers on the copy stream while the current layer
computes, before the router result is known. 87 % of the non-resident experts are used per chunk, so the extra bytes are
about 15 % (26.8 GB at 4K, 1.12 s of copy, below the 1.25 s of compute). A ring of R layer buffers (R = 3 by default,
`TONA_CUDA_PF_RING`), each sized for the largest non-resident set; the MoE of a layer waits for its buffer's event and runs
all its host experts in one grouped call (the staged-batch code path with a larger batch). An expert that is not in the
prefetched set (cache changed) falls back to the old on-demand path. The numbers do not change: the result of the grouped
call does not depend on where an expert's weights were read from (fixed-point scatter), so TONA_DETERMINISTIC=1 hashes stay equal.
The ring comes out of the prefill pool (the planner's borrowed layers grow by about one).

Expectation: window 1.95 s to 1.35 s at 4K (2,100 to 3,000 tok/s), 9.1 s to 6.8 s at 16K (1,800 to 2,400 tok/s); tolerance 10 %
on the window. If the window stays above 1.5 s the next measurement is the copy stream's idle gaps (event timestamps).
Active tooling during the runs: none (the diagnostic is off).

Run size: 4K and 16K, `--prefill-rounds 2`, last round, 3 runs per arm and prompt (the spread of the earlier cells was under 1 %,
the effect size is 30 %: three runs decide); arms main of the branch (ring off, `TONA_CUDA_PF_RING=0`) against ring on. Rule 3 is not needed for
a copy schedule that leaves the numbers unchanged: the proof is the identical generated-ids hash and identical NLL file (`TONA_DETERMINISTIC=1`,
4K and 16K); a paired NLL run follows only if the hashes differ.

Step 2 (after step 1 is measured): layer-major prefill (all chunks of a layer before the next layer, one copy of each layer's
experts per prompt; arXiv 2510.08055, tested on the HIP backend at +7 to +11 % for 13K), if the copies still bound the window.

## Step 1 findings during the build (RTX 4090, Coder, 4,096 tokens, warm round, single runs, own timing)

- The ring alone, with the small per-layer copies as before, gave 1,824 to 1,943 tok/s against 1,804 to 1,824 (a free-VRAM variant): the copy engine was busy
  1.56 s of 2.14 s, the compute 0.87 s of the window waited on copies. Cause (nsys, kernels against H2D copies): the small
  host-to-device copies of every layer (token lists, task lists, 40 KB) queue in the one H2D DMA engine behind the ring's
  large copies, so every layer waited for the prefetch that had been issued ahead. The kernels now read these lists from mapped
  pinned host memory (`TONA_CUDA_PF_RING > 0`); the window went from 2.11 s to 1.89 s.
- With the ring in the prefill pool (the planner reserves it, slots drop by about 12 %): chunk 1,024 2,102 to 2,230 tok/s.
- The bytes are linear in the number of chunks: `TONA_CUDA_PREFILL_CHUNK=2048` gave 2,903 (ring off) and 3,078 tok/s (ring on),
  4,096 gave 3,355 and 3,301 (the window falls to 1.22 s and is bound by compute).

## Step 2 plan: layer-major sweeps (written before the first run)

Change: the prefill runs in sweeps of S chunks. Within a sweep the layers are the outer loop, so the experts of a layer are copied
once for the S chunks (and kept in the ring buffer until the last chunk of that layer has used them). The residual streams of the
S chunks stay in VRAM (hc x d floats per token: 40 KB, 1,024 tokens 42 MB); S is chosen from the usable VRAM (a thirty-second:
about 18 chunks on 24 GB, 10 on 16 GB), at most the chunks of the longest context. `TONA_CUDA_PF_SWEEP=1` is the old
chunk-by-chunk order. Per chunk and layer the operations and their order are unchanged, the DeltaNet and attention states are
advanced chunk by chunk in the same order, so the tokens stay identical.

Expectation (from the ceiling above, with copies once per sweep): 4K window 1.95 s to about 1.3 s (3,100 tok/s), 16K 9.1 s to about 6.4 s
(2,550 tok/s); tolerance 10 %. If the result is below that the cause is measured with the same nsys overlap numbers.
Size: 4K and 16K, `--prefill-rounds 2`, last round, 3 runs per arm; arms: S = 1 (ring on) and S = default. Identity: DET=1 generated-ids
hash over three repeats and a byte-identical NLL file (16K prompt, 1,000 steps) for S = 1 and S = default. A 16 GB budget is checked
with `TONA_VRAM_GB=16` (the plan, not the speed).
