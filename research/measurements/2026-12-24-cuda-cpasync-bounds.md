# CUDA: how much the cp.async staging step can still give on the other attention kernels (2026-12-24)

Question: the staging of K/V tiles ahead of the products gave Ornith +18% prefill at 32K and Ministral +14%
(`2026-12-24-cuda-flash-attention-cpasync.md`, `2026-12-24-cuda-ministral-cpasync.md`), Bolt nothing. For each
remaining kernel: upper bound = attention share of the prefill times the gain of the load part. Below 2%: record only.
Arithmetic from existing measurements, no new run; the kernel rates marked "assumed" are not measured for these kernels.

## Inkling (`ik_attn_tc.h`)

- Visits: 48 per token (24 layers, core of 12 layers three times), 8 of them global, 40 sliding with a window of 1,024
  (`inkling2_loop.h`, `docs/backends/cuda.md`). 24 query heads, 8 KV heads, head dim 128.
- Attention FLOP of one prefill of N tokens: global visit 4 x 128 x 24 x N^2 / 2, sliding visit 4 x 128 x 24 x N x 1,024.
  N = 20,905: 8 x 2.69 + 40 x 0.26 = 32 TFLOP. N = 100,000: 8 x 61.4 + 40 x 1.26 = 541 TFLOP.
- Rate assumed 20 TFLOP/s (the dense kernels of this family measured 16 to 31 TFLOP/s before the staging step): 1.6 s at
  20.9K, 27 s at 100K.
- Prefill time (`2026-12-24-cuda-inkling-host-ring-prefill.md`): 15.6 s at 20.9K with the host ring. The rest is linear
  in N: about 75 s at 100K. Attention share: 10% at 20.9K, 26% at 100K.
- The int8 loader of this kernel did its loads and conversions in front of each half tile (plain stores, no copy in
  flight). The same step in the 128-wide F16 kernel took 30.7% off the kernel time. Bound: 3.1% at 20.9K, 8% at 100K.
  Above 2%: built (register-staged, see below).

## Bienenelfe (`models/kolibri1/prefill_attn.h`)

- 50 layers: 40 with a window of 513 and 10 with sparse attention over 2,184 cells; 48 query, 4 KV heads, head dim 128
  (`kolibri1.h`). FLOP per token: 40 x 4 x 128 x 48 x 513 + 10 x 4 x 128 x 48 x 2,184 = 1.0 GFLOP.
- Measured prefill 77 tok/s at 4K (`2026-12-02-kolibri1-cuda-4090.md`, offload bound), 13 ms per token. At an assumed
  kernel rate of 5 TFLOP/s attention is 0.2 ms per token: 1.5% of the time; with 30% off the load part the bound is 0.5%.
- The kernels there are not tensor-core flash kernels (GQA-12 shared-KV sliding and NVFP4 sparse kernels), so the step
  is a rewrite, not a staging change. Below 2% by arithmetic if the kernels reach 2 TFLOP/s or more (assumed, the rate
  is not measured): recorded, not built. A stage timer for Bienenelfe would settle it.

## Coder and Qwen4

The kernel is in (`k_gqa_prefill_tc_256`, int8 cache). Coder uses it for every attention layer (same arch as Ornith);
Qwen4 only for the first 2,048 tokens (the sparse kernel takes over), so its share of a 32K prefill is 0.04%. Timing
of both is a line of the common test (S4).

## What was built

`ik_attn_tc.h`: the int8 tile is fetched in two steps. `ik_tc_fetch_kv8` loads the raw words (4 values and the scale per
chunk, 8 words per thread at 128 threads) into registers before the products of the other half tile;
`ik_tc_store_kv8` converts and stores them after the products. The F16 path (cp.async) is unchanged. The values and the
arithmetic are those of the one-step loader, so the tiles are byte-identical; `test_cuda_ik_tile` compares the two
loaders byte for byte and both against the F16 tiles. Register use and speed are measured in the common test (S3).
