# CUDA: hide the K/V staging of the prefill flash attention with cp.async (2026-12-24)

Question: the previous measurement (`2026-12-24-cuda-flash-attention-limits.md`) put 66% of the kernel at 128K into the
K/V staging. Does staging raw int8 tiles with `cp.async` one tile ahead, and dequantizing on the way into the products,
hide it? Based on branch `exp/cuda-flash-attn-limits`; code in `engine/backends/cuda/kernels/flash_attn_tc.h`.

## Plan (written before the run)

- Docs (CUDA programming guide, asynchronous copies): `cp.async` copies 4, 8 or 16 bytes, both pointers aligned to the
  size; only the 16-byte form bypasses L1; the destination must not be read and the source not written before the wait.
  It copies raw bytes, so the int8 rows and their f32 scales are copied as they are and dequantized from shared memory.
- Bytes in flight: one 32-key tile of one head is 32 x 256 B of int8 plus 32 x 32 B of scales = 9,216 B for K and the
  same for V, 18.4 KB per block and tile, 36.9 KB per SM with 2 blocks. Tiles ahead = ceil(load latency / time of one
  tile step). Measured tile step at 128K: 3.57 s x 2 blocks per SM / (140.7 TFLOP / 2.10 MFLOP per block and tile / 36
  SMs) = 3.8 us per block and tile; a global load latency of well under that is hidden by one tile ahead, so the plan
  starts with one tile and only deepens it if the rows show stalls on the wait.
- Variant (a): raw tiles by `cp.async` one tile ahead (K and V each double staged, `wait_group 1`), Q fragments kept in
  registers so the 32 KB of Q in shared memory become the staging buffers (34 KB per block, still 2 blocks per SM).
  Variants (b) wider tile and (c) lessons only if (a) misses the stop.
- Proof: output bit-identical to the current kernel (same order of sums), TFLOP/s at 32K and 128K. Not bigger: one
  layer, three runs. Stop: 30 TFLOP/s at 128K, three variants, or 14:30 local. Server step only if bit-identical and at
  least 20% faster: tokens identical at 4K and 32K, ABBA at 32K, one pair at 128K.

## Result, kernel alone (one layer, all 2,048-token passes, int8 KV, 3 runs)

| Variant | 32K (ms) | 32K TFLOP/s | 128K (ms) | 128K TFLOP/s | Differing floats |
|---|---:|---:|---:|---:|---:|
| Current kernel | 440.7 (440.3 to 440.8) | 19.96 | 8,926 | 15.8 | - |
| (a) `cp.async` one tile ahead, Q in registers | 222.9 (222.5 to 223.0) | 39.46 | 3,572.7 (3,564.1 to 3,578.0) | 39.39 | 0 of 8,388,608 (max diff 0) |

The stop of 30 TFLOP/s at 128K was reached by (a), so (b) and (c) were not built. Register use is 254 (same as the
current kernel), no spills. 39.4 TFLOP/s is 42% of the measured 93.2 peak; the "products only" ceiling of this design
is 47.7.

## Result, server (Ornith 1.5 35B A3B Q4_K_M, cold prompt, 2,048-token passes, prefill only, TONA_DETERMINISTIC=1)

Before is `6bf125cb` (early expert copy), after is `b2a3ce83` (same plus this change).

| Prompt | Before (s) | After (s) | Before tok/s (prefill) | After tok/s (prefill) | Answer tokens |
|---|---|---|---|---|---|
| 4K (4,087) | 1.8 | 1.8 | 2,270 | 2,270 | identical (cfc8e760145c3c37) |
| 32K (32,772), ABBA | 17.6, 17.7 | 15.0, 15.0 | 1,862, 1,852 | 2,185, 2,185 | identical (b79fa962b946f8f7) |
| 128K (131,081), one pair | 140.7 | 86.2 | 932 | 1,521 | identical (d89e5bb158546982) |

32K is 15% less time (17.7 to 15.0 s, +18% tok/s), 128K is 39% less time (+63% tok/s). The kernel saves 2.2 s per
layer-set at 32K (10 layers x 0.22 s) against 2.6 s measured; at 128K it saves 53 s (10 x 5.35 s) against 54.5 s.
Decode is untouched (the kernel is the prefill path).

## Prior art

- CUDA programming guide, "Using LDGSTS": sizes 4, 8, 16 B, 16 B bypasses L1, best at 128 B alignment. The rows here
  are 256 B and 32 B aligned to 16 B.
- Multi-stage `cp.async` pipelines are the standard FlashAttention-2 staging on sm_80 and later; the structure here
  (K and V as separate groups, one tile ahead) follows that pattern and is written for this kernel's tile and shared
  memory budget, not copied.

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 36 SMs, PCIe 4.0 x8
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64); driver 580.196.07; nvcc 13.5, `-O3 -arch=sm_120`
- Load average at the start of the 32K series 2.8 (fuzz jobs of another queue had just ended); soft lockup count in
  `dmesg` did not grow (302 before, 297 after, the ring buffer wraps)
