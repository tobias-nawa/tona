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

## Tuning results

Run D of the plan above, unchanged, on the same machine in the same session, built from the sources of commit
54d118f8 (a clean work tree; the rented host has no access to the repository, so the sources were copied, not fetched).
`tools/hw_report.py` as above, no `TONA_*` variable, no profiler; `tools/quiet_check.py` ok before, between the engine and
llama.cpp runs, and after. The host is shared at the provider's level.

| | warm-up | pass 1 | pass 2 | pass 3 | mean of 3 | spread |
|---|---|---|---|---|---|---|
| engine CUDA, tokens/s | 56,349 | 56,025 | 55,953 | 55,929 | 55,969 | 96 (0.17 %) |
| llama.cpp b11876 CUDA, 4 sequences in parallel, tokens/s | 21,182 | 21,322 | 21,378 | 21,339 | 21,346 | 56 (0.26 %) |

Prefill only. Index of 1,000 files: 41.7 s (engine) against 109.4 s (llama.cpp), 2.62 times the yardstick. The expectation
of the plan (at least 25,000 tokens/s, spread under 1 %) is met and exceeded; the figure of the first run (14,188) was
3.9 times lower. For the scheduler (#67): 56,000 tokens/s on this machine.

**Where the time went** (`TONA_EMBED_PROF=1`, one pass over the corpus per row, so the totals carry the event gaps and
are a guide to the order of the steps, not rates):

| Step | seconds per pass | tokens/s | what changed |
|---|---|---|---|
| start | 163.4 | 14,300 | attention 61 % |
| attention tiled in FP32 | 91.8 | 25,400 | a block per 32 query tokens and both heads of a KV head, K and V tiles in shared memory |
| fused epilogues | 78.9 | 29,600 | SwiGLU and the attention output quantized in the epilogue |
| 128 x 128 GEMM tiles | 86.8 | 26,900 | slower: the 4-byte copies of the scales were a third of the GEMM time |
| block-major scales | 69.3 | 33,700 | a scale tile is 32 copies of 16 bytes |
| attention on FP16 tensor cores | 50.7 | 46,100 | FP32 accumulation and softmax |
| warp per token for norm and quantization | 47.8 | 48,800 | no block-wide synchronization |
| Q norm and RoPE in the attention, FP16 K and V | 41.6 | 56,200 | the FP32 traffic of Q, K and V is gone |

Findings on the way: (1) a copy-only experiment (no mma, no scale arithmetic, no loads, one at a time) showed the matrix
product limited by its tile loads, not by the tensor cores or the scale arithmetic; (2) a loop of independent
`mma.sync` int8 products reaches 230 TOPS on this chip, 165 TOPS with the per-block scale arithmetic of Q8_0, and the
GEMM reaches 65 to 95 TOPS, so the four product groups, 28 of the 41.6 s, are the next step (a deeper pipeline with more
blocks per SM, `ldmatrix`, TMA copies); (3) two blocks per SM (two stages of 22.5 KB) beat three stages of one block.

**Vectors after the tuning.** Tokens: 43 of 43 identical to llama.cpp on the 43 texts, as before. Cosine on the 43 texts:

| Pair | min cosine | mean cosine |
|---|---|---|
| engine CUDA now against engine CPU | 0.99928 | 0.99966 |
| engine CUDA now against llama.cpp CPU | 0.99916 | 0.99968 |
| engine CUDA now against llama.cpp CUDA | 0.99911 | 0.99965 |
| engine CUDA now against engine CUDA before (FP32 attention) | 0.99919 | 0.99965 |

The minimum against the engine CPU is 0.99928: 2e-5 below the 0.9993 that the pairs before the tuning set as the noise
floor (llama.cpp against itself: 0.99933). The FP16 products add noise of the same order; the mean moved by 4e-5. On the
4,537 chunks of the index, against the independent llama.cpp vectors (one request per chunk): mean cosine 0.99962 both before and
after the attention change, top-10 neighbours in common 0.9788 after against 0.9778 before. The 52 chunks whose token
ids differ from llama.cpp's (all of them hold literal special-token text such as the end tag of a thinking block, which
llama.cpp parses as the special token and the engine keeps as plain text) have cosines down to 0.889; the 4,485 chunks with
identical ids have a minimum of 0.99599 and a mean of 0.99972.

**API.** `tona-server` on the Spark with the embedding model, `scripts/embed_api_check.py`: the OpenAI request form, batch
of 43 inputs, base64 form, a single string, and three refused forms (empty list, token ids, no input) answer as designed;
the vectors equal those of `tona-embed` (minimum cosine 1.0). The server builds on Linux with `-DTONA_EMBED_CUDA=ON` as a
plain C++ target for the embedding model; a chat backend that adds its own `tona-server` takes precedence.

Raw outputs: `work/results/spark/2026-11-29-embedder/` (ignored).

Open: the literal handling of special-token text in the input (the engine keeps it as text, which suits a search index of
code; llama.cpp parses it) is a decision for the maintainer; the GEMM tuning above; the HIP path is a separate ticket.

## Decisions

- **Decision: FP16 attention, because retrieval quality is unchanged.** The minimum cosine on the 43 texts against the
  engine CPU is 2e-5 under the noise floor (0.99928 against 0.9993), but on all 4,537 chunks of the index the mean cosine
  against the independent llama.cpp vectors is 0.99962 before and after, and the top-10 neighbours in common are 0.9788
  after against 0.9778 before. For a search index that is the quality check that matters.
- **Decision: special-token text in documents stays literal text.** Text from files must never turn into control tokens
  of the model; this is also a safety property. The reference tokenizer (llama.cpp) parses such text as the special
  token. Numbers: 52 of the 4,537 chunks differ in their token ids, all of them hold special-token text (the end tag of a
  thinking block, chat markers); their cosine against llama.cpp goes down to 0.889. The 4,485 chunks with identical ids have a
  minimum of 0.99599 and a mean of 0.99972. `test_qwen3_embed` checks that `</think>`, `<|im_start|>` and `<|endoftext|>` in
  input text tokenize as plain text.

## Open points

- GEMM: the four product groups are 28 of 41.6 s and reach 65 to 95 TOPS against 165 TOPS for the mma loop with the
  Q8_0 scale arithmetic. Next steps: a deeper pipeline with more blocks per SM, `ldmatrix` for the fragments, TMA bulk
  copies for the tiles. Not done in this ticket.
- The HIP path is a separate ticket; the entry in the API capabilities waits for #69.
