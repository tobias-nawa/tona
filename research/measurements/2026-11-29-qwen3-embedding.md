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
