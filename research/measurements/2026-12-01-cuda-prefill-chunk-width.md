# CUDA prefill: chunk width, the cuBLASLt on/off cells and the variants dropped on the way to our own GEMM (#193)

Records of the research behind `2026-12-01-cublaslt-replacement.md`, written in the final state of the work: what was measured, what was built, what was dropped and why.
Cards: RTX 5060 Ti (16 GB, 448 GB/s, sm_120) and RTX 4090 (24 GB, 1,008 GB/s, sm_89), one process at a time.

## What was built and what was not

| Item | State | Where |
|---|---|---|
| Own F16 tensor-core GEMM for every dense matrix, shape and weight type; fused decode kernel up to 64 tokens | built | `dense_gemm.h`, `kernels/f16_gemm.h`, `kernels/ik_gemm.h` |
| Grouped expert GEMM (W85) | built | `kernels/ik_expert_gemm.h`, `grouped_experts.*` |
| cuBLASLt (dlopen wrapper, algorithm cache, `TONA_CUDA_LT_CANON`), thin-shape kernel `gemm_rows`, 32 MiB workspace | removed | this branch |
| F16 accumulate per 64-wide chunk | built as opt-in `TONA_CUDA_DENSE_ACC16=1`, off by default | drop record below |
| Call timing of the prefill GEMMs (`gemm_diag`) | dropped after the accounting | drop record below |
| Wider prefill chunk with a per-card width rule | not built; the numbers below wait for the shared chunk-width header | below |

## Drop record: F16 accumulate as the default

Idea: `mma.sync` with F16 accumulate runs at twice the rate of F32 accumulate on GeForce; the 64 products of one 64-wide chunk are summed in F16 and the chunk is added to an F32 sum in a fixed order.
Microbenchmark, dense shape 2,048 tokens x 8,192 rows x k 2,560, RTX 5060 Ti: library call 52.9 TFLOPS, own F32 accumulate 50.7 TFLOPS, own F16 accumulate 81.4 TFLOPS.
End to end, Coder prefill, 3 rounds, spread under 1 tok/s: 4,096 tokens library 663.5, own F32 653 (-1.6 %), own F16 accumulate 678 (+2.2 %); 16,384 tokens 566, 558.5 (-1.3 %), 576.7 (+1.9 %); decode unchanged.
Rule 3 on the Coder (paired NLL, 14 segments of 4K, 7,168 pairs): F16 accumulate minus library -0.0007, 95 % upper +0.0034; 16K, 2 segments: -0.0004, +0.0006. Ornith, 4 segments of 4K: -0.0014, upper +0.0061.
Why dropped as the default: on Nemotron-H Bolt every NLL step is NaN (the chunk sum exceeds 65,504); an overflow to NaN on inputs not tested outweighs a gain of about 2 %. The kernel stays as an opt-in for models whose sums stay in range.

## Drop record: call timing of the prefill GEMMs

CUDA events around every GEMM call (`TONA_CUDA_GEMM_DIAG=1`) accounted for the first own dense path: Coder, 4K prompt, 2,936 dense calls: library 845 ms, own kernels 874 ms; the experts run the same code in both arms; wall time 6.95 s own against 6.84 s library.
The 0.35 s gap of the first runs came from the decode inside the kernel repeated per token tile (first version -20 %), then from the copy addresses of the weight tile; both were fixed by decoding once per matrix and by computing the copy addresses once per thread.
The tool did its job and was removed with the library; the remaining gap of the F32 path (1 to 2 % on the dense calls) is the cost of the copy addresses and loop overhead, a later fix.

## cuBLASLt on and off (decision record of the Windows release question)

`tona-cuda-bench MODEL IDS --prompt N --gen 64 --ctx 18000 --prefill-rounds 1`, the warm second prefill counts; A = library, B = a shim that makes `dlopen` of cublasLt fail; three rounds, AB/BA; rounds r1 / r2 / r3.
Without the library `available()` was false and `prefill_chunk()` returned 0, so the whole batched prefill was off, not one GEMM.

| Card, model, prompt | Prefill A | Prefill B |
|---|---|---|
| 4090, Coder, 4K | 1,386 / 1,524 / 1,512 | 333 / 324 / 333 |
| 4090, Coder, 16K | 1,332 / 1,332 / 1,330 | 275 / 275 / 275 |
| 4090, Inkling, 4K | 5,521 / 5,493 / 5,499 | 5,517 / 5,496 / 5,501 |
| 5060 Ti, Coder, 4K | 663 / 663 / 662 | 108 / 108 / 108 |
| 5060 Ti, Coder, 16K | 565 / 566 / 566 | 92 / 92 / 92 |
| 5060 Ti, Inkling, 4K | 2,156 / 2,144 / 2,143 | 2,155 / 2,143 / 2,145 |

The Coder prefill was 4.3 to 4.8 times slower on the 4090 and 6.1 to 6.2 times on the 5060 Ti without the library; Inkling never loaded it. This is why the replacement had to match the library cell by cell (the final state does: see the other note).

## Chunk width: the cost model and the wider-chunk result

Model t(T, d) = F + (p0 + a d) T for a chunk of T tokens at depth d, fitted offline from `tona-ik-dump --chunk-probe` (chunks of 128 to 2,048 tokens after depths of 0 to 24,000 positions, 2 rounds, 30 samples per round).
Fits (Inkling-2-Mini IQ3_S): RTX 4090 F = 78.2 ms, p0 = 0.1452 ms per token, a = 9.6e-7 ms per token and position; RTX 5060 Ti F = 91 ms, p0 = 0.42 ms. The fit predicted +10 % prefill at a chunk of 4,096 and +16 % at 6,144 on the 4090.
Measured on the 4090 (warm rounds, two process rounds in opposite order, rounds agree within 0.5 %), tok/s:

| Prompt | 2,048 | 3,072 | 4,096 | 6,144 |
|---|---|---|---|---|
| 4,096 tokens | 5,350 | 5,303 (-0.9 %) | 5,530 (+3.4 %) | 5,525 (+3.3 %) |
| 16,384 tokens | 5,175 | 5,237 (+1.2 %) | 5,340 (+3.2 %) | 5,378 (+3.9 %) |
| 32,768 tokens | 4,968 | 5,055 (+1.8 %) | 5,117 (+3.0 %) | 5,149 (+3.6 %) |

On the 5060 Ti a chunk of 4,096 gained 0.4 % over 2,048. The fixed cost per extra chunk between 2,048 and 4,096 is about 25 ms, not the 78 ms of the fit: the fit covers widths 128 to 2,048, where a narrow chunk gives the expert tiles few tokens each,
so p0 is higher at small T and the intercept overstates the cost of one more chunk. The model is good as a bound of the chunks it was fitted on (residual 7 to 12 ms) and wrong for the saving of wider chunks; a width rule must fit over the widths it chooses between.
Rule 3 on the 4090 (paired NLL against 2,048, positions both widths score, 2 segments of 24,576 tokens): 4,096: 6,142 pairs, mean +0.00082, 95 % interval -0.00146 to +0.00310; 6,144: 4,094 pairs, mean -0.00202, interval -0.00478 to +0.00074. Both pass (0.01).
Decision: the gain (+3.0 to +3.9 % on the 4090, about 0 on the 5060 Ti) is allowed, but the rule that picks the width per card waits for the shared chunk-width header; the test commit that raised the widest pass to 6,144 is not part of any pull request.
