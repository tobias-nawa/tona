# CUDA: cp.async staging for the 128-wide prefill flash attention, and the load latency behind "one tile ahead" (2026-12-24)

Question: does the step that took Ornith's prefill attention from 15.8 to 39.4 TFLOP/s (`2026-12-24-cuda-flash-attention-cpasync.md`)
also help the 128-wide kernel `k_gqa_prefill_tc_128`, which Ministral 3 14B, Bolt and the granite model use? And what
is the load latency that makes one tile ahead enough? Based on branch `exp/cuda-flash-attn-cpasync`; code in
`engine/backends/cuda/kernels/nh_fattn_128.h`.

## Plan (written before the run)

- Which models: from the code, Ministral (40 layers, 32 Q / 8 KV heads, head dim 128), Bolt (`nemotron_h`, 8 attention
  layers of 88, same kernel) and granite call `launch_gqa_prefill_tc_128`. Ministral's cache is K8V4 by default on CUDA,
  but the engine unpacks it to an F16 scratch before every pass (`Forward::prefill_kv`), so the kernel itself reads F16;
  Bolt stores an F16 cache (`k_kv_store_plain`). The kernel therefore needs the F16 variant of the step (16-byte copies
  land in the final swizzled layout, no dequantization). Files on the machine: Ministral and Bolt (no granite).
- Share of attention: Ministral prefill at 32K once with the current server (no profile exists), and the kernel alone
  over one layer in the harness; share = 40 x layer time / prefill time. Stop if below 20% (it is not: see below).
- Variants, at most two, in the harness (one layer, all 2,048-token passes, 3 runs): (a) cp.async one tile ahead, Q in
  registers, at the occupancy bound of the old kernel (4 blocks per SM); (b) the same at 3 blocks per SM. Proof: 0 differing floats at 32K, at
  least 20% faster. Not bigger: one layer, one length. Stop: after two variants.
- Load latency by pointer chase (one thread, random cycle through a buffer, `clock64` per hop) for buffer sizes that fit
  L1, fit L2, and exceed L2 (32 MiB on this card). Tiles ahead = ceil(latency / time of one tile step); the tile step
  is derived from the kernel's rate: block-tile FLOP x blocks per SM x SMs / TFLOP/s.
- Server: tokens identical at 4K and 32K, one ABBA at 32K, one pair at the longest context the card plans for
  Ministral (93,955 tokens with the K8V4 cache, so a 90,000-token prompt).

## Load latency (pointer chase, RTX 5060 Ti, 36 SMs, 32 MiB L2)

| Buffer | Cycles per load | Where it hits |
|---|---:|---|
| 16 KiB, 64 KiB | 44 to 45 | L1 |
| 512 KiB, 4 MiB | 331 | L2 |
| 64 MiB | 628 | DRAM (partly L2) |
| 256 MiB | 771 | DRAM |

At 2.647 GHz: L1 17 ns, L2 125 ns, DRAM up to 291 ns.

Tile step of the kernels: one block and tile is 4 x head dim x 64 x 32 FLOP (2.10 MFLOP at head dim 256, 1.05 MFLOP at
128). At the measured rates this is 3.8 us per block and tile for Ornith's kernel (39.4 TFLOP/s, 2 blocks per SM) and
2.6 us for the Ministral kernel (44.5 TFLOP/s, 3 blocks per SM). Tiles ahead = ceil(291 ns / 2.6 us) = 1. The
latency is 8% to 11% of one tile step, so a second tile ahead adds nothing here; a card whose DRAM latency exceeds
its tile step needs ceil(latency / step) tiles and the shared memory for that many more tiles.

## Result, kernel alone (Ministral shape, one layer, F16 cache, 32K, 3 runs)

| Variant | ms | TFLOP/s | Registers per thread | Blocks per SM | Differing floats |
|---|---:|---:|---:|---:|---:|
| Current kernel | 285.0 (284.6 to 285.9) | 30.87 | 128 | 4 | - |
| (a) cp.async one tile ahead, Q in registers, compiled for 4 blocks per SM (first build) | 208.7 (208.4 to 208.7) | 42.16 | 128, 80 B spilled | 4 | 0 of 8,388,608 |
| (a) same, compiler free to use registers (second build) | 221.9 (221.1 to 222.2) | 39.64 | 186 | 2 | 0 of 8,388,608 |
| (b) same, compiled for 3 blocks per SM | 197.6 (197.4 to 197.6) | 44.52 | 164, no spill | 3 | 0 of 8,388,608 |

Variant (a) was built twice: first for 4 blocks per SM, which spills 80 bytes per thread, then with no occupancy
bound, where the compiler takes 186 registers and only 2 blocks fit. The middle point, 3 blocks per SM, is (b).

(b) is 30.7% faster and went into the server. One layer is 8.80 TFLOP of useful work at 32K.

## Result, server (Ministral 3 14B Q4_K_M, K8V4 cache, cold prompt, 2,048-token passes, TONA_DETERMINISTIC=1)

Before is `b2a3ce83`, after is `76a6a136` (the 128-wide kernel is the only difference for this model).

| Prompt | Before (s) | After (s) | Prefill tok/s before | after | Answer tokens |
|---|---|---|---|---|---|
| 4K (4,100) | 2.1 | 2.1 | 1,952 | 1,952 | identical (9f061351b86a601f) |
| 32K (32,764), ABBA | 26.1, 26.1 | 22.9, 22.9 | 1,255 | 1,431 | identical (8746b54da55a8844) |
| 90K (90,009), one pair | 128.8 | 103.9 | 699 | 866 | identical (ad9cb7e45778198a) |

Attention is 40 x 285 ms = 11.4 s of the 26.1 s prefill at 32K (44%). The kernel gain predicts 40 x 87 ms = 3.5 s, the
server shows 3.2 s. At 90K the share is larger, so is the gain (19% less time). The per-pass unpacking of the K8V4
cache to F16 (`launch_kv8_to_f16`, over all cells of the prompt so far on every pass) is not in the kernel and is a
separate cost that grows with the context; it was not measured here.

## Result, Bolt (Nemotron 3.5 Bolt 74B A9B 24GB, DFlash drafter loaded, cold prompt, TONA_DETERMINISTIC=1)

Same kernel and an F16 cache, but 8 attention layers of 88, so the attention share is small. Before `b2a3ce83`, after
`76a6a136`.

| Prompt | Before (s) | After (s) | Answer tokens |
|---|---|---|---|
| 4K (4,099) | 3.3 | 3.3 | identical (dc995f436774e727) |
| 32K (32,777), ABBA | 25.8, 25.8 | 25.8, 25.8 | identical (8ff9e6b779d8b07e) |

No loss and, as the share predicts, no visible gain. Bolt is covered for correctness; the change is for Ministral and
the other models with a large share of attention.

## Unpacking the K8V4 cache to F16 before each pass (Ministral)

`launch_kv8_to_f16` unpacks all cells of the prompt so far on every 2,048-token pass, for each layer. Timed alone in a
harness over the passes of a prompt (K8V4 rows of 8 KV heads x 128, 5 runs):

| Prompt | One layer, all passes (ms) | 40 layers (s) | Share of the prefill after the change | Rate |
|---|---:|---:|---:|---:|
| 32K | 4.50 (4.50 to 5.10) | 0.18 | 0.8% of 22.9 s | 364 GB/s |
| 90K | 33.9 (33.8 to 34.4) | 1.35 | 1.3% of 103.9 s | 352 GB/s |

The unpack runs at about 80% of the card's memory bandwidth (448 GB/s), so the kernel is not the thing to tune. By
arithmetic, unpacking only the tiles needed does not help: every query block of a pass reads the whole cache prefix, so
unpacking inside the copy step would repeat the work once per query block (up to 32 times per pass) instead of once.
The most any change could save is the 1.35 s at 90K (1.3%), by writing and reading the F16 copy less; not worth code.

## Prior art

- CUDA programming guide, "Using LDGSTS": 4, 8 or 16 bytes, 16 bytes bypass L1, best at 128-byte alignment. Rows here
  are 256 bytes, 16-byte aligned.
- The pointer-chase method for cache latencies is standard microbenchmarking on NVIDIA GPUs; the buffer sizes here are
  chosen from the L1 size per SM and the L2 size the device reports (32 MiB).

### Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads
- GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, 36 SMs, PCIe 4.0 x8
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64); driver 580.196.07; nvcc 13.5, `-O3 -arch=sm_120`
- Load average at the start of the runs 1.2 to 1.8 (the farm's jobs had finished); soft lockup count in `dmesg` did not
  grow (296 to 294, the ring buffer wraps)
