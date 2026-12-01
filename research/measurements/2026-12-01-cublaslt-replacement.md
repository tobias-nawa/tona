# Replacing cuBLASLt in the CUDA backend by our own kernels (#193 follow-up)

Decision rule (project rule): cuBLASLt goes if it brings no value over our own kernels. Measured value today (RTX 4090, `LD_PRELOAD` shim whose `dlopen` returns
null for cublasLt, 3 rounds AB/BA, the Inkling measurement file `2026-11-30-inkling-cuda-forward.md`, section "Prefill with and without cuBLASLt on CUDA"):
Coder prefill 1,386 to 1,524 tok/s (4K) and 1,330 tok/s (16K) with the library, 324 to 333 and 275 without it; Inkling does not use it. Without the library
`available()` is false and `prefill_chunk()` returns 0, so the whole batched prefill is off, not one GEMM.

## Plan (written before any code or run)

Call sites (all through `CublasLt::gemm_nt` / `gemm_nt_stream`, F16 x F16 to F32 or F16, weights `[out_rows][k]`, activations `[n_tok][k]`):
1. dense matrices of the DeltaNet and attention layers: `prefill.cu:170,174` (`gemm_raw`: dequantise the matrix to F16, then GEMM), `q4_prefill.cu:169`, `nh_prefill.cu:174`;
2. the experts: `prefill_moe.cu:52,54,57`, `nh_prefill_moe.cu:128,134` (per expert, M = tokens routed to it, canonical algorithm of M = 512).
Types of the Coder (`tools/gguf_info.py`): IQ2_S, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q5_K, Q6_K, Q8_0 (all in the type list of `ik_gemm_launch`) and BF16, F16, F32
(matrices of the router, gate, alpha and beta: `k_ik_rowgemm_tc`, which takes F32 and BF16 weights; F16 gets a small variant).

Steps, each its own pull request, each with rule 3 (paired NLL, upper end < 0.01 nats) or a cut-invariance and DET=1 identity where the numbers do not change, and a prefill
AB/BA on both cards (RTX 4090 and RTX 5060 Ti) that must reach the speed of the cuBLASLt path:
- Step 1, dense: a launcher `launch_dense_gemm(type, ...)` over the `k_ik_gemm` family: one weight matrix as one expert slot, tasks of 128 rows built by a one-block kernel from `n_tok`
  (no host copy), weights decoded in the kernel (the dequantise-to-F16 pass and its F16 buffer of `out_rows x k` go away), F32 accumulation with a fixed k order (the tile loop is
  sequential over k: the row sum order is independent of M, which the cut-invariance rule needs and which `TONA_CUDA_LT_CANON` tried to force on cuBLASLt).
  `fp16_acc` (Nemotron-H) is dropped: F32 accumulation is exact enough and the 4090 and 5060 Ti run F16 accumulation at the same rate as F32 only on the data-centre parts, so
  the old option had speed value only on GeForce; measured, not assumed, in the AB.
- Step 2, experts: the grouped kernel (`k_ik_gemm_split` for M < 768 and `k_ik_gemm` BM 64 above) in place of the per-expert calls; tasks from the router output as in `ik_prefill.cu`.
- Step 3: remove `cublaslt.h`, `TONA_CUDA_LT_CANON`, the dlopen, the docs; `chunk_size()` no longer depends on the library.

Constraint (maintainer): our own design, grown from the `k_ik_gemm` family and the grouped expert kernel, shaped for our models and quant formats; no copy of cuBLASLt (its kernels are
not disassembled, not profiled kernel by kernel and not imitated: the NVIDIA licence forbids reverse engineering), no port of CUTLASS, llama.cpp or other GEMM code. Papers and public
techniques are inspiration only and are cited with what we do differently. The goal is to beat the library on our shapes (fused dequantisation, no F16 weight copy, grouped experts), not to
match its structure.

Expectation and size: the share of the GEMMs in the Coder prefill is measured from the outside, as the time of each call site of `gemm_nt` and of `launch_dequant_to_f16` with CUDA events
around the calls (our own code), 4,096-token prefill, both cards; no kernel-level profile of the library. The estimate for the gain of step 1 is then (the dequantise share removed) minus
(the speed difference of our 36 to 40 TFLOPS tile against the library, measured by the AB itself), tolerance a factor 2.
Prior art (inspiration only): quantised-weight matrix kernels that decode in the main loop (llama.cpp MMQ, ggml-org/llama.cpp#33351) and tensor-core tiling in the literature. What we do
differently: our decode is per sub-block into F16 shared memory with the scale folded in one rounding (`ik_h_store_*`), a single-buffered weight tile with cp.async activations for five
blocks per SM, split-K partial sums with a fixed order, and grouped tasks per expert over one launch; none of it taken from those sources.

## Step 1, dense matrices: plan of the first run (written before it)

Change: `dense_gemm()` (`engine/backend/cuda/dense_gemm.h`) in the three `gemm_raw` of the batched prefill (Coder `prefill.cu`, Gemma-type `q4_prefill.cu`, Nemotron-H `nh_prefill.cu`):
the weights of types in `ik_gemm_supported` are decoded in the `k_ik_gemm` family (BM 32 / 64 / 128 by token count, `IkGemmArgs::dense_n` replaces the task list), no F16 copy of the
matrix, F32 accumulation (the `fp16_acc` option is not used on this path). Other types and shapes (BF16, F16 and F32 matrices, k not a multiple of 64) keep the old path for now.
Temporary A/B switch `TONA_CUDA_OWN_GEMM=0` (removed in step 3). Unit test: `test_cuda_ik_gemm` dense by token count, BM 32 / 64 / 128, all 13 types (done: 39 cases ok).
Run: Coder (IQ1_M), `tona-bolt-bench ... --prompt N --gen 64 --ctx 18000 --prefill-rounds 1 --logits-out`, prompts 4,096 and 16,384, arms O (own kernels) and L (`TONA_CUDA_OWN_GEMM=0`),
3 rounds AB/BA, RTX 5060 Ti under the timing lock; the prefill tok/s of the warm round and the first decode logits of both arms (deviation, top-1 agreement). The 4090 follows after the
5060 Ti if the first card is not worse. Expectation: the dense matrices are 20 to 40 % of the Coder prefill pass (the rest: experts through the library, attention, DeltaNet, CPU experts);
the own kernel saves the dequantise pass (one F16 write and read of every matrix per chunk) and runs at 36 to 40 TFLOPS against the library's unknown rate, so the dense part changes by -10 to
+30 % and the prefill by -3 to +10 % (tolerance wide: no earlier number on this model). The decision rule of the replacement: no cell below the library; a cell below says by how much and why before moving on.
Size: 2 prompts x 2 arms x 3 rounds = 12 processes of about 1.5 minutes = 18 minutes; the spread of the earlier cells (below 0.5 %) is far under the effect sizes that matter (3 %).

### Result of the first run (decoding in the kernel for every size), and the change that follows

RTX 5060 Ti, Coder, 3 rounds AB/BA under the timing lock, quiet check ok before and after (the plan above): prefill with the library 664 / 663 / 663 tok/s (4K) and 566 / 566 / 566
(16K); own kernels 533 / 532 / 532 (4K, -19.8 %) and 465 / 465 / 466 (16K, -17.8 %). Decode equal (33.7 against 33.7, 26.2 against 26.4 tok/s; same expert cache state in these runs).
The first decode logits differ from the library path by a mean of 0.105 (4K) and 0.207 (16K) with the same top-1 token (max 1.5): different sum order and rounding of the dequantised
weights in the F16 tile, to be judged by rule 3 once the speed is right. Below the library by 18 to 20 %, so the plan's rule applies: say why before going on.
Cause (from the structure, check follows): the kernel decodes the weight tile inside the block that uses it, so for a matrix of n_tok tokens every one of the n_tok / 128 token tiles repeats the
decode of the same weights (IQ3_S, IQ2_S, IQ4_NL ... : sign tables, grid lookups, byte permutes), where the library path decodes the matrix once (`launch_dequant_to_f16`, one pass at
memory speed: 8,192 x 2,560 halves written = 42 MB, about 0.1 ms) and then multiplies without any decode work. The grouped experts do not have the problem to the same degree (a tile of 32 to 64
rows is all an expert gets). Change: tall dense matrices (above 64 tokens) decode once to the F16 scratch the engines already own and run `k_f16_gemm` (`kernels/f16_gemm.h`: the same tile
loop and epilogue as `k_ik_gemm`, the F16 weight tile arriving by cp.async, double buffered); matrices up to 64 tokens keep the fused kernel (one tile, no repetition); F16 matrices are read in place.
Same run again (A/B, 4K and 16K, 3 rounds) after the change; expectation: at least the library's speed on the dense part, so the prefill within +-3 % of 663 / 566 tok/s.

### Result: own dense GEMM against the library, end to end, and rule 3 (RTX 5060 Ti, Coder IQ1_M)

Plan (written before the runs): arms L (library, `TONA_CUDA_OWN_GEMM=0`), O (own kernels, F32 accumulate), A (own kernels, `TONA_CUDA_DENSE_ACC16=1`: F16 accumulate per 64-wide chunk,
chunk sum added in F32, fixed order). Part 1: prompts 4,096 and 16,384, 3 rounds in rotating order under the timing lock, warm-round prefill and decode tok/s, first decode logits against L.
Expectation: O within -3 to +3 % of L (microbenchmark 50.7 against 52.9 TFLOPS on the dense calls), A above L (microbenchmark 81.4 TFLOPS), decode unchanged.
Part 2 (rule 3, `TONA_DETERMINISTIC=0`, real path): teacher-forced NLL of 512 steps after a 4,096 prompt at 14 disjoint offsets (7,168 pairs) and after a 16,384 prompt at 2 offsets (1,024 pairs);
pass: 95 % upper bound of the paired NLL difference below 0.01 nat. Size: the first 5 segments gave a 4K bound of 0.0109 for O-L (2,560 pairs, per-token mean|d| 0.08), so 9 more
were added to bring the bound under the threshold (about 20 minutes).

Part 1 (prefill tok/s, warm round, 3 rounds, spread under 1 tok/s; decode unchanged within noise: 4K about 33.7, 16K about 26.3 tok/s):

| Prompt | L library | O own F32 | A own F16-acc |
|---|---|---|---|
| 4,096 | 663.5 | 653 (-1.6 %) | 678 (+2.2 %) |
| 16,384 | 566 | 558.5 (-1.3 %) | 576.7 (+1.9 %) |

First decode logits against L (mean|d|, max|d|; top-1 same in all four): 4K O 0.102 / 1.14, A 0.122 / 1.12; 16K O 0.167 / 1.83, A 0.167 / 3.24.

Part 2 (paired NLL difference, mean and 95 % upper bound, nat):

| Prompt | O-L | A-L | A-O |
|---|---|---|---|
| 4,096, 14 segments | +0.0001, +0.0042 | -0.0007, +0.0034 | -0.0008, +0.0031 |
| 16,384, 2 segments | +0.0005, +0.0018 | -0.0004, +0.0006 | -0.0008, +0.0009 |

Segment-level 95 % bounds (t distribution, 14 segments): O-L +0.0048, A-L +0.0024, A-O +0.0033. All inside 0.01. The first 5 segments alone gave +0.0109 (O-L) and +0.0100 (A-L):
that is the sampling noise of 2,560 tokens, it shrank with the sample and the means stayed near zero. The bench does not write per-step logits together with the NLL, so top-1
agreement is only the first decode token (same in all cells above), not a per-step rate.

Decision (superseded below by the Nemotron-H result): F16 accumulate passes rule 3 on the Coder and beats the library by about 2 % on the 5060 Ti; F32 accumulate stays 1 to 2 % below the library.

### Finding: F16 accumulate gives NaN on Nemotron-H

RTX 5060 Ti, Nemotron-H Bolt 74B, own dense path with F16 chunk sums: every teacher-forced NLL step is NaN (a 4,096-token prompt and a 512-token prompt alike); the same runs with F32 accumulation
(`TONA_CUDA_DENSE_ACC16=0`) give a finite NLL (0.363 against 0.371 for the library over 16 steps). The chunk sum of 64 products exceeds the F16 maximum of 65,504 on this model's matrices, so the
apparent prefill gain on Bolt (2,127 against 1,250 tok/s) was garbage. An overflow to NaN is a stability failure on inputs not tested, and the gain on the Coder and Ornith is about 2 %, so
F32 accumulation is the shipped path in every engine and `TONA_CUDA_DENSE_ACC16=1` is an opt-in for experiments. Ornith, own F16 accumulate against the library, 4 segments of 4K (2,048 pairs):
mean -0.0014, 95 % upper +0.0061 nat; 16K, 1 segment (512 pairs): +0.0010, upper +0.0028 (the F16 variant, kept as a record).

### Finding: no arm is bit-exact cut-invariant on CUDA, the library included

Coder, 4,096 prompt, `TONA_DETERMINISTIC=1`, md5 of the logits file, 5060 Ti: every arm is repeat-identical (library 013f89c2, own F32 4437d81b, own F16-acc 7a487c4c, two runs each); with the prefill chunk
width forced to 256 the hash differs for the library (eb44d5f0), for own F32 (19dcd43c) and for own F16-acc (91763f6b; also at 2,048: 4a04c33a, equal at 1,024 and at the default). So the equality of the
cut does not hold at any of them. The dependence is not in the dense GEMM (a token's row sums in one order whatever the number of tokens: test_cuda_dense_gemm), the cause lies in attention, DeltaNet or
the experts and is not isolated (pre-existing).

### Finding: the F32 arm stays 1 to 2 % below the library

Prefill, Coder, RTX 5060 Ti, warm round, 3 rounds, spread under 1 tok/s: 4,096 tokens library 663.5, own F32 653 (-1.6 %); 16,384 tokens 566, 558.5 (-1.3 %). The dense calls take 874 ms against
845 ms for the library over 2,936 calls (the experts run the same code in both arms); the microbenchmark on the dense shape gives 50.7 against 52.9 TFLOPS. In the ablation of the copy loop the gap is
the cost of the copy addresses and loop overhead of the weight tile, not the tensor-core instruction mix; a fix (tile order, wave quantisation, a persistent kernel) is later work.

### Result: the library removed, every matrix through the own GEMM

`dense_gemm` takes every shape and type: the fused kernel for up to 64 tokens when k is a multiple of 64 and the rows are even, else the weights decode once to F16 and the tile kernel runs with masked row and
k tails; a plain kernel for k % 8 != 0. The thin shapes (DeltaNet beta and alpha, routers), the F16 expert slices of the per-expert path and the Nemotron-H slices call the same function. Removed: the dlopen
wrapper, its algorithm cache and `TONA_CUDA_LT_CANON`, the thin-shape kernel `gemm_rows` and its test, the call timing `gemm_diag`, the 32 MiB workspace term in the three plans. No binary links or names cuBLASLt (see
the check below).

### Result: rule 3 of the library-free path (RTX 5060 Ti, F32 accumulate, own dense and own experts), against the library

Plan (written before the run): the shipped path of `perf/cuda-no-cublaslt` (every matrix and the experts through our kernels, F32 accumulate, grouped experts) against the library arm of main,
paired teacher-forced NLL of 512 steps after the prompt, `TONA_DETERMINISTIC=0`, pass when the 95 % upper bound is below 0.01 nat. The library arm reuses the NLL files of the earlier runs on the same
segments (same prompts, same GPU). Coder: 6 segments of 4K (3,072 pairs) and 1 of 16K; Ornith: 4 and 1; Bolt: 4 and 1. Size: the earlier 4K bounds with 2,000 to 7,000 pairs were 0.004 to 0.011, so 2,000+ pairs decide
near the threshold; the run costs about 30 minutes. Not an A/B of speed (single round, cold expert tiers).

| Model | Prompt | Segments / pairs | Mean | 95 % upper | NaN |
|---|---|---|---|---|---|
| Coder IQ1_M | 4,096 | 6 / 3,072 | -0.0021 | +0.0050 | 0 |
| Coder IQ1_M | 16,384 | 1 / 512 | -0.0003 | +0.0002 | 0 |
| Ornith Q4_K_M | 4,096 | 8 / 4,096 | +0.0018 | +0.0073 | 0 |
| Ornith Q4_K_M | 16,384 | 1 / 512 | +0.0006 | +0.0018 | 0 |
| Nemotron-H Bolt | 4,096 | 4 / 2,048 | -0.0008 | +0.0019 | 0 |
| Nemotron-H Bolt | 16,384 | 1 / 512 | -0.0001 | +0.0001 | 0 |

All inside 0.01 nat; the Ornith 4K bound is the closest (0.0094, 2,048 pairs). Prefill of the first (cold) round, tok/s, for orientation: Coder 691 to 704 (4K), 594 (16K); Ornith 2,287 to 2,317 (4K), 2,150 (16K);
Bolt 1,329 to 1,335 (4K), 1,298 (16K); the library arm measured 663 (Coder 4K), 566 (Coder 16K) and about 1,250 (Bolt) on the same card.

Ornith 4K extension (the first four segments gave +0.0094, too close to 0.01 to call): four more segments at offsets 8000, 24000, 40000 and 56000, library arm from a build of the base commit with `TONA_CUDA_OWN_GEMM=0 TONA_CUDA_OWN_MOE=0`,
quiet check ok before (20:59:53) and after (21:04:32). The four new segments alone: mean +0.0017, upper +0.0097; all eight (4,096 pairs): mean +0.0018, upper +0.0073 over tokens. The eight segment means spread from -0.0134 to +0.0159,
so the bound over segments (t distribution, 8 segments) is +0.0098: below 0.01, with little margin. Cold-round prefill, library against own: 2,201 to 2,223 against 2,289 to 2,312 tok/s on the four new segments. Repeat identity of the final binary
(`TONA_DETERMINISTIC=1`, Coder, 4,096-token prompt, 32 generated tokens, two runs): logits hash 24a43ee6a187 both times.
