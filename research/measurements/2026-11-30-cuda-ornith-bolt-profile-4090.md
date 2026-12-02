# Ornith MTP and Bolt with drafter on the RTX 4090 VM: timeline profile, 2026-11-30

Plan: same method as the Coder profile (`2026-11-30-cuda-coder-offload-4090.md`): `nsys` with graph nodes traced, server decode (passive wait policy, default offload settings, `TONA_VRAM_GB=14`), the last 0.9 s (Ornith) and 1.0 s (Bolt) of kernel activity, per-pass numbers from the count of `k_embed` launches in the window (this counts the embedding of the drafter pass as well, so "per unit" below is per embed launch, not per output token). One run each, no counters (no ncu): the kernel limits are not measured, only the share of the timeline.
Expectation: as with the Coder, the idle time is the wait for promoted experts.

| | Ornith MTP | Bolt dflash |
|---|---|---|
| unit (ms) | 15.8 | 30.3 |
| GPU busy | 6.7 ms (42 %) | 15.6 ms (51 %) |
| idle gaps 200 us to 1 ms | 15.3 per unit, 5.8 ms (36 %) | 21.1 per unit, 9.8 ms (32 %) |
| idle gaps above 1 ms | 0.1 ms | 2.2 ms (7 %) |
| idle gaps 50 to 200 us | 10.5 per unit, 1.3 ms (8 %) | 8.6 per unit, 1.1 ms (3 %) |
| idle gaps below 50 us | 926 per unit, 1.9 ms (12 %) | 1313 per unit, 1.7 ms (5 %) |
| H2D copies (copy engine busy) | 107 MB, 5.3 ms | 310 MB, 15.2 ms |
| `cudaEventSynchronize` (host wait) | 6.3 ms, 40 per unit | 22.4 ms, 41 per unit |

Largest kernels per unit: Ornith `k_matvec_q8_exp_pair` 1.21 ms, `k_q6k_dense_smem` 1.11, `k_q4k_dense_coal` 0.71, `k_q4k_dense_coal_pair` 0.56, `k_q6k_exp_smem` 0.52, `k_rmsnorm_q8_t` 0.49 (90 launches of 5.4 us); the DeltaNet kernel is 0.25 ms.
Bolt `k_matvec_q8_rows` 4.0 ms, `k_matvec_mma` 3.6, `k_matvec_q8_exp_w32_rows` 3.3, `k_matvec_f16_v8_rows` 0.65, `k_mamba_scan_warp_128` 0.59, `k_matvec_f32_v4` 0.57.

Ranked levers (ms per unit):
1. Misses on the CPU without the wait-policy floor (done, `2026-11-30-cuda-coder-offload-4090.md`): the copy-bound idle is a third of the timeline on both models; with spin Ornith +17 %, Bolt +6 to 9 %. Open: a way to have the spin only on a quiet machine (the spin loses 12 to 94 % under foreign load).
2. Fewer copies per unit: Bolt moves 310 MB per unit (15.2 ms of copy engine for 30 ms), Ornith 107 MB. A cache or prefetch policy that raises the hit rate has the same size as lever 1 (up to 5.8 and 9.8 ms), and is a research item (prediction of the next layer, expert cache by recency of the last passes).
3. Launch-bound small kernels: Ornith 926 gaps below 50 us and 90 launches of the 5.4 us norm kernel per unit (1.9 ms of gaps, 0.5 ms norm); fusing the norm into the quantize of the next matvec saves at most 0.4 ms (2.5 %). Not built.
4. Host wait in `cudaEventSynchronize` (6.3 and 22.4 ms) is GPU compute time, not idle.
Not measured here: DRAM and SM limits of the top kernels (no counters this run), so no statement on the dequantize kernels.
