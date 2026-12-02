# CUDA Coder prefill: the borrowed tail layers copy their experts once per chunk

Date 2026-12-02, branch `perf/cuda-prefill-ring-tail` (on `perf/cuda-prefill-pipeline`, #257), RTX 4090 VM, Coder IQ1_M. Part of #208.

## Measurement that names the lever

After the pipelined sweep (#257) the nsys overlap shows 237 ms of a 1,600 ms window (4,096 tokens) in which compute waits for a
copy. `TONA_PF_DIAG=1` now prints the GPU time of the MoE phase per layer (sum over the chunks of the sweep, warm round, 4,096
tokens, one run):

- layers 0 to 44: 10 to 13 ms each (the ring has the experts, 59 of 68 non-resident ones are used);
- layers 45, 46, 47: 96, 92 and 111 ms. Together 299 ms against 33 ms if they cost what the others cost.

These three are the layers whose VRAM slots the planner borrows for the prefill pool (`try_plan_q4_borrow`): every expert is on
the host, 256 per layer (680 MB at the stage stride), more than a ring buffer holds (76). They use the on-demand staging
(16 experts per batch, double buffered, after the router result) and, being staged per chunk, copy the 680 MB again for every chunk of
the sweep: 4 chunks x 680 MB at about 24 GB/s = 113 ms, which is the 92 to 111 ms measured. The sweep shares the copy of a layer
between chunks only for ring layers.

## Plan (written before the first run)

Change: for a layer that does not fit the ring, the expert phase runs batch-major over the chunks of the sweep: the attention
half and the routing of all chunks of the sweep first, then for every batch of 16 staged experts one copy and, for each
chunk, the grouped kernels on that batch. The copy is paid once per sweep instead of once per chunk (680 MB: 28 ms against 113 ms).
Per chunk the state that lives from the routing to the end of the layer (mixed input, shared-expert output, inject, expert
accumulator, host lists, buckets) exists once per chunk of the sweep (the lanes grow from 2 to the sweep length, about +120 MB
in the pool, reserved by the planner). The accumulation is a fixed-point scatter, so the order of experts and chunks does not
change the numbers.

Expectation: 299 ms for the three layers to about 100 ms (3 x 33 ms, the copy of 680 MB plus compute at the ring layers' cost), so
the 4K window 1.60 s to 1.40 s (2,576 to about 2,900 tok/s, +12 %); 16K 7.55 s to 6.75 s (2,162 to about 2,400, +11 %); tolerance
30 % on the gain. If the gain is below +5 % the cause is measured with the per-layer table and the overlap numbers before the
change is dropped (measurement.md).
Active tooling: speed runs without diagnostics.
Size: the decision is whether a new code path of about 150 lines stays; the expected gain is +11 %, the spread of earlier cells
below 0.5 %, so three runs per arm and cell decide (4K and 16K, about 15 min of GPU time). Identity: byte-identical NLL file
(16K prompt, 1,000 steps, `TONA_DETERMINISTIC=1`) and the generated-ids hash against the pipelined sweep, plus a per-layer residual hash
equal (`TONA_PF_DEBUG_HASH=1`) at 4K.

## Result (RTX 4090 VM, Coder IQ1_M, prefill tok/s, `--prefill-rounds 2`, round 2, 3 runs per arm)

Arms: without (`TONA_CUDA_PF_NOTAIL=1`, the pipelined sweep of #257) against with the batch-major tail path (default).

| Prompt | without | with | gain |
|---|---|---|---|
| 4,096 | 2,585 / 2,610 / 2,579 | 2,950 / 2,940 / 2,942 | +13.6 % |
| 16,384 | 2,165 / 2,155 / 2,155 | 2,407 / 2,410 / 2,416 | +11.7 % |

The plan expected +12 % and +11 %: met. Against main before the whole chain (#232 own GEMM, 1,444 and 1,297 tok/s) the 4K rate is 2.0x and the 16K rate 1.9x.
Rule 3: byte-identical NLL file (16K prompt, 1,000 steps, `TONA_DETERMINISTIC=1`) against the file of the old order, also with
`TONA_VRAM_GB=16` (mean nll 7.409363); generated-ids hash of a 4K code prompt equal (a432b7e1e2ec7d08); per-layer residual hash of
all four chunks equal to the path without the tail at 4K (192 of 192). Quiet check before (02:23) and after (02:44): ok.
Test conditions as in 2026-12-01-cuda-prefill-copies.md.

Ceiling: the kernel busy time at 4K is 1.33 s (3,080 tok/s); the rate is now 2,945, so the schedule is within 5 % of the compute bound
of the current kernels. The next lever is therefore in the kernels, not in the copies.
