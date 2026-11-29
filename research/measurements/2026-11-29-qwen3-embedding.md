# 2026-11-29: Qwen3-Embedding-0.6B in the engine, CPU reference and CUDA path (#66)

## Plan (written before the runs)

**Question and decision.** (1) Do the engine's vectors match an independent implementation? Decision: below the
threshold the module is wrong and is fixed before anything else is built on it. (2) How many tokens per second does the CUDA
path embed on a DGX Spark (sm_121), so that the scheduler (#67) can price an index run? Decision: the figure goes into
the cost model; a figure below the llama.cpp yardstick means the kernels are tuned before the route is offered.

**Model.** `Qwen3-Embedding-0.6B-Q8_0.gguf` (Apache-2.0, 639 MB, SHA-256 06507c7b...3e439, the revision pinned in the
code search measurement of research/74).
Why this one of the two candidates of research/74: dense Qwen3 decoder with last-token pooling, the same blocks as the
engine's Qwen3 family (GQA, per-head QK norm, SwiGLU, RMSNorm, NeoX RoPE), so the module is small; EmbeddingGemma 2 needs a
bidirectional encoder, mean pooling and extra dense layers. Quality of the two on this repository's queries is a tie
(recall@10 0.76 against 0.72 dense, 50 queries, one query is 0.02), so size of the implementation and licence decide;
both are Apache-2.0.

**Scope.**

| Run | What | Where | Rounds |
|---|---|---|---|
| A tokens | ids of 43 fixed texts (`engine/tests/data/embed_texts.jsonl`: code, prose, six scripts, combining marks, whitespace, emoji, 2 long) against `llama-tokenize` of llama.cpp b11876 | Spark, CPU | 1 (deterministic) |
| B vectors | cosine of each text: engine CPU path, engine CUDA path, llama.cpp b11876 on CPU (`-ngl 0`) and on CUDA, `--pooling last`, one request per text | Spark | 1 each (deterministic up to the last digits) |
| C kernels | `test_qwen3_embed_cuda`: every kernel against its CPU primitive on random data | Spark | 1 |
| D throughput | `tona-embed --repeat 4` on 4,537 chunks of the first 1,000 text files of this repository at commit 14c49d81 (`scripts/embed_corpus.py`, chunks of whole lines up to 1,600 characters with the path as first line): first pass warm-up, then 3 timed passes; llama.cpp b11876 `llama-server` on the same chunks as yardstick (3 passes, 4 sequences in parallel) | Spark | 3 + 3 |

**Thresholds (fixed before the run).**

- A: all 43 token sequences identical (the EOS the engine appends included). One difference is a bug in the tokenizer.
- B: minimum over the 43 texts of cos(engine CPU, llama.cpp CPU) >= 0.999. Expectation >= 0.9999: both use the Q8_0
  weights and quantize the activations to Q8_0 before every product; the differences are the F16 K and V of llama.cpp's
  attention path (if it takes one), the order of the float sums and `expf`. cos(engine CUDA, engine CPU) >= 0.99999:
  the matrix products are bit-identical by construction, the rest differs only in summation order and `expf`.
- C: GEMM, embedding gather, norm + quantize, final norm, RoPE: bit-identical; SwiGLU quantization: at most one step of
  the Q8 value apart (libm and CUDA `expf` differ by an ulp); attention: relative difference < 1e-5.
- D expectation: 5,000 to 40,000 tokens/s (about 1.8 M tokens in the corpus, so 45 s to 6 min). Source: 0.9 GMAC per token
  against an int8 tensor-core rate of the order of 100 TOPS at 20 to 40 % use, plus attention on the CUDA cores of the
  simple first kernel; the 5060 Ti run of research/74 indexed 5,073 chunks (about 1.9 M tokens) in 101 s with llama.cpp,
  about 19,000 tokens/s. A figure outside the band is a finding.

**Active tooling.** No profiler, no `TONA_*` variable, `CUDA_VISIBLE_DEVICES` unset (one GPU). Engine built with
`-DTONA_EMBED_CUDA=ON -DCMAKE_BUILD_TYPE=Release`, `--fmad=false` for the kernels. The Spark is a rented cloud host,
shared at the provider's level: no figure here is a claim for the reference PC.

## Results

Built from the commit that carries this file's plan (same sources as the working tree on the Spark, checked with an
rsync dry run). Test conditions of the Spark (`tools/hw_report.py`): 121.7 GiB RAM, 117.0 GiB available, nvcc 13.2,
aarch64, no `TONA_*` variable, a container on a shared cloud host. `tools/quiet_check.py`: ok before runs A to C, a
load warning after them (load average 6.6, the llama.cpp servers of run B had just stopped), ok before, between and after run D.

**A tokens.** All 43 sequences identical to `llama-tokenize` of llama.cpp b11876 (EOS included). Threshold met.

**B vectors** (43 texts, 1,024 values each):

| Pair | min cosine | mean cosine | worst text |
|---|---|---|---|
| engine CPU against llama.cpp CPU | 0.99941 | 0.99967 | 13 |
| engine CUDA against engine CPU | 0.99949 | 0.99970 | 39 |
| engine CUDA against llama.cpp CUDA | 0.99934 | 0.99965 | 22 |
| llama.cpp CPU against llama.cpp CUDA | 0.99933 | 0.99968 | 22 |

The threshold (CPU against llama.cpp >= 0.999) is met. The two expectations written in the plan are **not** met:
CPU against llama.cpp is 0.9994 instead of >= 0.9999, and engine CUDA against engine CPU is 0.9995 instead of >= 0.99999.
Finding: llama.cpp's own CPU and CUDA runs differ by the same 0.9993, so this is the noise floor of the format, not a
defect of one implementation. Every product quantizes its activations to Q8_0; a last-digit difference in a float sum
(order of summation, `expf`) moves a value across a rounding step and the step is carried through 28 layers. The plan's
assumption that a bit-identical matrix product keeps the rest within 1e-5 was wrong for this arithmetic. Not measured:
the cosine of any of these against an F32 run of the model (the reference implementation of the model is not on the
machine), so the distance of the Q8_0 arithmetic itself from the exact model is open.

**C kernels.** `test_qwen3_embed_cuda`: ok (every kernel against its CPU primitive within the thresholds of the plan);
`test_qwen3_embed`: ok.

**D throughput** (4,537 chunks, 2,335,336 tokens with the engine's tokenizer, 2,334,752 with llama.cpp's; the corpus is
larger than the 1.8 M tokens the plan assumed; first pass warm-up, three timed passes; embedding of the whole index, one
process, tokenizing excluded for the engine):

| | pass 1 | pass 2 | pass 3 | mean | spread |
|---|---|---|---|---|---|
| engine CUDA, tokens/s | 14,204 | 14,187 | 14,173 | 14,188 | 31 |
| llama.cpp b11876 CUDA, 4 sequences in parallel, tokens/s | 21,456 | 21,422 | 21,281 | 21,386 | 175 |

These are prefill-only rates (an embedding has no decode). Index of 1,000 files: 164.6 s (engine), 109.2 s (llama.cpp).
The engine figure is inside the expected band of 5,000 to 40,000 tokens/s but below the llama.cpp yardstick on the same machine. Decision from the
plan: the engine is 34 % below the yardstick, so the kernels (GEMM tiling, attention, launch count) are tuned before the
route is offered to the scheduler; for #67 the cost until then is 14,000 tokens/s on this machine.

Not done: the HTTP route `/v1/embeddings` is covered by the build but was not exercised against a running server on
the Spark; the superseding note in research/74 belongs on the branch that holds that file.

## Tuning of the CUDA path (plan, written before the tuning runs)

**Question and decision.** Where do the 34 % to the llama.cpp yardstick go, and can the engine beat 21,386 tokens/s on
the same 1,000-file index? Decision: the engine's kernels are tuned until the figure is above the yardstick with a margin
that the spread does not explain; each step is kept only if the vectors stay within the noise floor of the table above
and the kernel tests stay green.

**Diagnosis.** `TONA_EMBED_PROF=1` (device time per kind of kernel, events between the kernels), one pass over the
corpus, before any change: attention 61 %, the four GEMM groups 24 %, the elementwise kernels (SwiGLU, RoPE, norms and
quantization) 15 % of 163 s. The profile adds event gaps, so its totals are a guide, not a rate.

**Steps, in this order, each with its own profile and a vector check.**
1. Attention: a block per tile of 32 query tokens and the two query heads of a KV head, K and V tiles in shared memory.
2. Fusions that keep the arithmetic bit for bit: SwiGLU and quantization into the epilogue of the gate and up
   products, quantization of the attention output into the attention epilogue. Expectation: the traffic of the FP32
   intermediates is the limit of the elementwise kernels (273 GB/s unified memory), so each fusion removes its share
   of that time.
3. GEMM: larger tiles and a deeper pipeline for the same accumulation order per output element; the products stay
   identical to the CPU primitive.
4. Pass size and packing of the chunks by length.

**Check per step.** `test_qwen3_embed_cuda` and `test_qwen3_embed` ok; minimum cosine against the engine CPU vectors of the
43 fixed texts >= 0.9993 (the noise floor measured above); GEMM, quantization and norm kernels stay bit-identical to
their CPU primitives.

**Final measurement.** The run of D unchanged (4,537 chunks, one warm-up pass and three timed passes, engine and
llama.cpp, same machine in the same session, quiet check before, between and after), built from a pushed commit.
Expectation: at least 25,000 tokens/s (the attention step alone measured 25,400 in a single profiled pass; the later
steps remove time from the other 60 %), with a spread under 1 %. A result below 21,386 tokens/s would make the llama.cpp
route the better one for the scheduler until it is understood. Active tooling in the final run: none (no profiler, no
`TONA_*` variable).
