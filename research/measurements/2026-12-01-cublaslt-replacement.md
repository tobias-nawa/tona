# Replacing cuBLASLt in the CUDA backend by our own kernels (#193 follow-up)

Decision rule (project rule): cuBLASLt goes if it brings no value over our own kernels. Measured value today (RTX 4090, `LD_PRELOAD` shim whose `dlopen` returns
null for cublasLt, 3 rounds AB/BA, [Inkling file](2026-11-30-inkling-cuda-forward.md#prefill-with-and-without-cublaslt-on-cuda-decision-for-the-windows-release)):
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

Expectation and size: unknown until the share of the GEMMs in the Coder prefill is known; first measurement (before any code): an `nsys` profile of a 4,096-token Coder prefill with
cuBLASLt on both cards, to get the share of cuBLASLt kernels and of `launch_dequant_to_f16` in the pass. The estimate for the gain of step 1 is then (dequantise share removed) minus (the
difference in GEMM speed at 36 to 40 TFLOPS of our tile against cuBLASLt), tolerance a factor 2.
Prior art: llama.cpp MMQ (ggml-org/llama.cpp#33351, quantised weights decoded in the matrix kernel, no F16 weight copy); our own `k_ik_gemm` family measured against it in the Inkling file.
