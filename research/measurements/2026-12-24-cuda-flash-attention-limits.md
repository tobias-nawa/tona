# CUDA: what limits the prefill flash attention kernel at 32K and 128K on a 16 GB card (2026-12-24)

Question: the flash attention kernel `k_gqa_prefill_tc_256` is 64% of Ornith's 128K prefill (90 s of 141 s). What limits
it, and how far is it from what its own structure can do? Measurement of the kernel alone; no engine change. Based on
branch `exp/cuda-ornith-prefill-stages` (`2026-12-24-cuda-ornith-prefill-stages.md`).

## Plan (written before the run)

- The harness calls the kernel (header `flash_attn_tc.h`, identical to the engine's) for one attention layer of Ornith
  (16 heads, 2 KV heads, head dim 256) over a prompt of N tokens in 2,048-token passes, the way the engine does, with an
  int8 KV cache (the format the server runs) and, once, an F16 cache. It first has to reproduce the profile of the
  server: 15.6 TFLOP/s at 128K (stage table: 90.1 s for 10 layers).
- Variants leave one part out at a time (softmax, the K/V staging, the barriers, `ldmatrix`, the dequantization, the miss
  traffic of the cache), then several together down to "products only" (the `mma.sync` loop with its operands from
  registers).
- Proof: the parts explain the distance between the full kernel and the products-only value within 10%.
- Stop: when the largest single cause is named. Not bigger: the kernel alone, no model variant, no server run.

## Result (one layer, all 2,048-token passes of the prompt, median of 3 runs at 32K and 2 at 128K, runs within 1%)

Useful work is 4 x head dim x heads x causal pairs = 8.80 TFLOP (32K) and 140.7 TFLOP (128K) per layer.
Measured tensor peak of this card with `mma.sync` m16n8k16 (FP16, FP32 accumulate): 93.2 TFLOP/s.

| Variant | 32K (ms) | 32K TFLOP/s | 128K (ms) | 128K TFLOP/s |
|---|---:|---:|---:|---:|
| Full kernel, int8 KV (as the server) | 441.4 | 19.9 | 8,926 | 15.8 |
| Full kernel, F16 KV | 479.4 | 18.4 | 8,390 | 16.8 |
| No softmax | 401.8 | 21.9 | 8,390 | 16.8 |
| No K/V loads (no staging from global memory) | 186.0 | 47.3 | 2,966 | 47.5 |
| Loads from 8 tiles that stay in L1/L2 | 379.9 | 23.2 | 6,087 | 23.1 |
| Loads of raw int8 (no scale, no conversion) | 379.1 | 23.2 | 8,328 | 16.9 |
| Hot tiles and raw int8 | 318.8 | 27.6 | 5,009 | 28.1 |
| No syncs only | 421.4 | 20.9 | 8,651 | 16.3 |
| No causal mask only | 449.4 | 19.6 | 9,278 | 15.2 |
| Everything but `mma` | 388.8 | 22.6 | 7,806 | 18.0 |
| No softmax, no loads | 182.1 | 48.3 | 2,907 | 48.4 |
| No softmax, no loads, no syncs | 180.6 | 48.7 | 2,880 | 48.9 |
| Products only (also no `ldmatrix`) | 184.4 | 47.7 | 2,951 | 47.7 |

- The harness reproduces the server: 8.93 s per layer at 128K (stage table 9.0 s), 15.8 against 15.6 TFLOP/s. The output
  of the engine's kernel and of variant 0 is identical bit for bit.
- Distance at 128K from the full kernel (8,926 ms) to products only (about 2,880 ms): 6,050 ms. Taking the parts out in
  order: misses of the K/V loads in L1/L2 2,840 ms (8,926 to 6,087), dequantization 1,080 ms (6,087 to 5,009), the rest
  of the staging (load and shared-memory store instructions, load latency not overlapped with the products) 2,040 ms
  (5,009 to about 2,970, the "no loads" row), softmax 60 ms, barriers 30 ms, `ldmatrix` none. The parts add up to 6,050
  ms; taken out one at a time from the full kernel, the staging (5,960 ms) and the softmax (540 ms) add up to 6,500 ms,
  7% above the distance, because softmax hides behind the load stalls.
- **Largest single cause: the K/V staging, 66% of the kernel at 128K (59% at 32K); inside it the loads that miss L1 and
  L2 (32% of the kernel at 128K), then the unoverlapped load and store path (23%), then the dequantization (12%).**
  Softmax is 6% of the kernel at 128K (9% at 32K), not the limit.
- Products only reaches 48.9 TFLOP/s, 52% of the measured peak: the kernel's structure (4 warps of 16 query rows per
  block, two blocks per SM, QK^T then softmax then PV in one dependency chain per warp) tops out there even with free
  staging, so the ceiling of this design is about 2.9 s per layer at 128K (29 s for 10 layers, against 90 s now).

Estimates from the code (not measured): per 32-key tile a block writes 32 KB into shared memory (K and V halves) and
reads 160 KB back with `ldmatrix` (Q fragments 32 KB, K 64 KB, V 64 KB), so shared-memory read traffic is 12.6 B per
clock and SM at the full kernel and 39 B per clock at products only, of 128 B (32 banks of 4 B). Global-to-SM traffic is
18.4 KB per tile and block (int8 plus scales), 138 GB/s over the layer at 128K, with 151 MB of unique cache. Shared
memory bandwidth is not the limit at 32 keys per tile; the loads are latency-bound: 8 warps per SM (2 blocks x 4 warps,
48 KB each of the 100 KB per SM), loads issued and consumed in the same tile with no copy in flight during the products.

## Prior art

- Hardware limits for compute capability 12.x (CUDA programming guide, table of memory information): 64 K 32-bit
  registers per SM, 255 per thread, 100 KB shared memory per SM (99 KB per block), 32 banks of 4 B. `cp.async` and the
  pipeline primitives (`__pipeline_memcpy_async`, commit, wait_prior) are available for copies from global to shared
  memory that overlap the products.
- A third-party tuned FlashAttention kernel reaches 275 of 300 TFLOP/s on another sm_120 card (reported, not measured
  here). One microarchitecture analysis names the softmax as 63% of FlashAttention time on sm_120; for this kernel
  the measurement says 6% to 9%, so it does not apply here.
- The Mac measurement of the same day (keys per tile and half-precision K/V in on-chip memory) does not carry over:
  this kernel already holds K/V as half in shared memory and its on-chip traffic is below a third of the limit.
- No earlier attempt on this kernel is recorded in `research/`; entry 34 is about the sparse HIP kernel of another model.

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 36 SMs, PCIe 4.0 x8
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64); driver 580.196.07; nvcc 13.5, `-O3 -arch=sm_120`
- Load average at the runs 1 to 17 (fuzz jobs of another queue on the processors; the kernel needs one CPU thread);
  `tools/quiet_check.py` after the series: ok (load average 1.3 / 8.5 / 14.5); no kernel soft lockup in `dmesg` during the series
