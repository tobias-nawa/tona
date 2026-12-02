# CUDA Coder prefill: the QSA block-scoring kernel runs in double precision

Date 2026-12-02, branch `perf/cuda-qsa-score` (on `perf/cuda-prefill-ring-tail`, #259), RTX 4090 VM, Coder IQ1_M. Part of #208.

## Measurement that names the lever

nsys CUDA trace, warm round, own sum of kernel time by name (the tree of #259), Coder, one run each:

| Prompt | window | kernel time | `k_f16_gemm` (dense) | `k_ikx_tile` (experts) | `k_qsa_score_blocks` | `k_qsa_sparse_prefill_256` | DeltaNet |
|---|---|---|---|---|---|---|---|
| 4,096 | 1,397 ms | 1,331 ms | 332 ms (25 %) | about 440 ms (33 %) | 51 ms (3.8 %) | 95 ms | 83 ms |
| 16,384 | 6,826 ms | 6,599 ms | 1,342 ms (20 %) | about 2,100 ms (32 %) | 1,039 ms (15.7 %) | 666 ms | 338 ms |

At 16K the indexer scoring is the second largest single kernel: 6.2 ms per launch. It computes, for each token and each pooled key
block, the sum over the indexer heads of relu(q . k) with every product accumulated in `double`
(`k_qsa_score_blocks`, `q4_qsa_ops.h`). A 4090 has FP64 at 1/64 of FP32 (about 1.3 TFLOP/s): 6.2 ms is the FP64 roofline of the work
(about 8 GFLOP per launch at 16K), so the kernel cannot get faster in double. The score is a tiny batched GEMM; it needs no double.

## Plan (written before the first run)

Change (prefill only, the decode and MTP launches keep the kernel as it is): a register-tiled FP32 kernel, 64 tokens x 64 pool blocks
per thread block, 4 x 4 outputs per thread, the query and pool tiles staged in shared memory over the 128 dims, relu per head,
sum over heads, the same final scale and `isfinite` guard as the old kernel (the scale in double, once per output). Tiles that lie
entirely beyond the causal range of their tokens return early. The numbers change in the last bits of a float (FP32 accumulation of
128 products against double), so the top-k selection can differ where two block scores tie to about 1e-6.

This is a measured change, not a bit-exact one (AGENTS.md rule 3): quality check = NLL of the 16K prompt over 1,000 teacher-forced
steps (`TONA_DETERMINISTIC=1`) old against new, and the agreement of the selected blocks (a debug count of tokens whose top-k set differs
between the two kernels on the same scores, 4K and 16K). Acceptance: |delta mean nll| below 0.002 (the spread between two
unrelated kernel variants earlier in this chain was below 0.0007), and fewer than 0.5 % of the tokens with a different block set.

Expectation: `k_qsa_score_blocks` 1,039 ms to about 60 ms at 16K (FP32 at 30 to 50 % of 82 TFLOP/s), 51 ms to 5 ms at 4K; the 16K window
6.8 s to 5.9 s (2,411 to about 2,780 tok/s, +15 %), 4K 1.40 s to 1.35 s (+3.5 %); tolerance 30 % on the gain.
Active tooling: speed runs without diagnostics.
Size: 3 runs per arm at 16K and 4K (spread under 0.5 % earlier, effect +15 % and +3.5 %: three runs decide, about 12 minutes of GPU time);
quality: one NLL file per arm (about 4 minutes) and the block-set comparison (one 4K and one 16K prefill each).
