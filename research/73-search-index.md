# 73: One local search index (embeddings, rerank, hybrid index) for notes, sources, chats and code

Research of 2026-11-30 for #48 (step 1) and #66 (purge on delete). Nothing here was run or measured by us; no GPU, no server,
no download of weights.

Source marks as in [52-purpose-models.md](52-purpose-models.md): **[V]** a primary page was opened on 2026-11-30 (model card,
paper abstract, repository README, API reference, issue or PR page); **[V-db]** taken from our own record under
`data/modeldb/models/` (which cites its source); **[K]** secondary source (search-result summary, blog, aggregator), unverified;
**[E]** own estimate with the arithmetic shown; **Unchecked** = not verified, with the check that would settle it. Benchmark
numbers are vendor claims unless a line says otherwise. Window: last 12 months, plus the models themselves where they are older.

Search method: `tools/papers/scan.py` has no topic for retrieval (topics v1: moe-offload, speculative, linear-attention,
kv-cache, quantization, megakernel, amd-rocm, apple-silicon, long-context, memory-pressure, tool-calling-quality), so it was
not run and the coverage book is untouched. Search was by hand: web search, `gh search` on `ggml-org/llama.cpp`, Hugging Face
pages and the HF tree API. Page text is data; nothing was run from it.

## Summary

1. **Model pair: Qwen3-Embedding-0.6B plus Qwen3-Reranker-0.6B.** Apache-2.0, 0.64 GB each as Q8_0 GGUF [V], 32K context, MRL
   32 to 1024 dims, instruction-aware [V]. MTEB Code v1 75.4 (0.6B) [V-db]; ahead of it only larger or specialised models. Both
   already run in llama.cpp. The alternative to test is EmbeddingGemma 2 (Apache-2.0, MTEB Code 78.68, vendor [V]).
2. **Late interaction is the real contender for code.** LateOn-Code-edge (17M, 48-d per token, Apache-2.0) scores 66.6 on
   MTEB Code, LateOn-Code (149M) 74.1 [V]; both are CPU-sized. They need their own multi-vector index; no GGUF [V]. Test as
   a second arm, not as the default.
3. **Grep is a strong baseline and agents mostly use it.** One paper finds grep beats vector retrieval for conversation
   history [V]; the vendor of a late-interaction code tool reports 70 % wins against vanilla grep with one judge model and
   135 questions [V]. Lexical search must be first class; vectors add recall, they do not replace it.
4. **Clients call `/v1/embeddings` and Jina-style `/v1/rerank`; agent harnesses mostly do not consume embeddings at all.** The
   consumers are editor extensions (Roo, Kilo, Continue) and MCP servers. Tona fits them with the OpenAI route, the rerank
   route and a search route plus MCP wrapper.
5. **Purge at once (#66) rules out plain SQLite FTS5.** SQLite documents that `secure_delete` does not scrub FTS5 shadow tables
   [V]. The index needs its own deletion path and a test that searches the file bytes after a delete.
6. **Placement: the query side runs on the CPU, the build side at idle time on the GPU.** A query needs the embedder at query
   time, while the coder owns the GPU. A 0.64 GB embedder on the CPU costs about 20 ms per query [E]; reranking on the CPU does
   not (seconds [E]).

## 1. Models

All licences below are allowed by the licence policy except where marked. Sizes are file sizes.

### Dense embedders

| Model | Params, file | Licence | Context, dims | MTEB Code v1 | Source |
|---|---|---|---|---|---|
| **Qwen3-Embedding-0.6B** | 0.6B; GGUF Q8_0 639,150,592 B, f16 1,197,629,632 B | Apache-2.0 (tag and text agree) | 32K; 32 to 1024, MRL; instruction-aware | 75.41 (paper table via [V-db]); 75.42 in LightOn's table | [card V](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), [GGUF tree V](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), [LightOn card V](https://huggingface.co/lightonai/LateOn-Code-edge), [modeldb](../data/modeldb/models/qwen3-embedding.json) |
| Qwen3-Embedding-4B / 8B | GGUF 4B Q4_K_M 2.50 GB, Q8_0 4.28 GB [V] | Apache-2.0 | 32K; 8B up to 4096 dims | 80.06 / 80.68 [V-db] | [8B card V](https://huggingface.co/Qwen/Qwen3-Embedding-8B), [4B GGUF V](https://huggingface.co/Qwen/Qwen3-Embedding-4B-GGUF) |
| **EmbeddingGemma 2** | 740M total: 270M text core, 170M vision, 300M audio loadable separately | Apache-2.0 (card; Gemma 4 licence page, [V-db] read) | 8,192 shared; 768, MRL 512/256/128 | **78.68** (vendor) | [card V](https://huggingface.co/google/embeddinggemma-2), [modeldb](../data/modeldb/models/embeddinggemma-2.json) |
| EmbeddingGemma 300M (v1) | 300M; QAT Q4_0, Q8_0 | Gemma Terms of Use, commercial use "limited" [V-db] | 2,048; 768, MRL to 128 | 68.76 (Q8_0 QAT 68.70, 128-d 62.96) | [card V](https://huggingface.co/google/embeddinggemma-300m) |
| jina-code-embeddings 0.5B / 1.5B | 0.49B / 1.54B | **CC-BY-NC-4.0** (offerable with "non-commercial" notice, [policy](../data/modeldb/README.md)) | 32K; 896, MRL 64 to 896; five task prefixes | 78.94 (1.5B, paper, vendor) | [0.5B card V](https://huggingface.co/jinaai/jina-code-embeddings-0.5b), [modeldb](../data/modeldb/models/jina-code-embeddings-1.5b.json) |
| nomic-embed-code | 7B | Apache-2.0 by tag, no licence file [V-db] | | CodeSearchNet only; heavy | [modeldb](../data/modeldb/models/nomic-embed-code.json) |
| bge-m3 | 0.57B (Q8_0 0.63 GB [V-db]) | MIT by tag, no licence file [V-db] | 8K; dense, sparse and multi-vector in one model | not code-tuned | [modeldb](../data/modeldb/models/bge-m3.json) |
| ml-embed-0.6b, pplx-embed-v2-context (0.6B) | 0.6B | Apache-2.0 / MIT by tag, files not read [V-db] | | vendor claims only | [modeldb](../data/modeldb/models/ml-embed-0.6b.json), [modeldb](../data/modeldb/models/pplx-embed-v2-context.json) |

Excluded: llama-embed-nemotron-8b (NVIDIA non-commercial plus Llama licence [V-db]); the 8B/4B Qwen sizes beside the coder
(2.5 to 4.3 GB of VRAM that the coder needs). Cross-check of the vendor claims: an independent 60-query note search found
recall@5 50.0 % (EmbeddingGemma 1) vs 58.3 % (EmbeddingGemma 2) [V-db, weak, small set]; a hosted-Qwen vendor's 30-query
test gives Qwen3-0.6B 97.9 % nDCG@10 on 60 passages [V-db, weak]. Neither tells us anything about this repository.

The newest code-retrieval benchmark is CORE-Bench (EMNLP 2026, 180K queries, 106K context labels): the authors report "a sharp
drop from traditional code search to code retrieval in agentic coding settings" and that supervised fine-tuning of embedders
helps a lot [V abstract only, [arXiv 2606.11864](https://arxiv.org/abs/2606.11864)]. Model tables were not read. MTEB Code
(v1) is a mix of code search tasks and does not model "find the file an agent should open".

### Late-interaction (multi-vector) models

| Model | Params | Licence | Per token | MTEB Code v1 | Notes | Source |
|---|---|---|---|---|---|---|
| LateOn-Code-edge | 17M | Apache-2.0 | 48-d; doc 2048, query 256 tokens | 66.64 (BM25 44.41, EmbeddingGemma 1 68.76) | ONNX, int8 variants; used by ColGrep | [V](https://huggingface.co/lightonai/LateOn-Code-edge) |
| LateOn-Code | 149M (ModernBERT base) | Apache-2.0 | 128-d; doc 2048, query 256 | 74.12 (Qwen3-0.6B 75.42) | ONNX; no GGUF; training-data licences not stated | [V](https://huggingface.co/lightonai/LateOn-Code) |
| ColBERT-Zero | 0.1B | Apache-2.0 | 128-d; 519-token docs | BEIR 55.43 (text, not code) | PyLate | [V](https://huggingface.co/lightonai/ColBERT-Zero) |
| mxbai-edge-colbert-v0-32m | 32M | Apache-2.0 | 64-d; 32K tokens | BEIR 0.521 (text) | PyLate, ONNX tag | [V](https://huggingface.co/mixedbread-ai/mxbai-edge-colbert-v0-32m), [paper](https://arxiv.org/abs/2510.14880) |

Training-data licences of the LateOn models are not stated on the cards (**Unchecked**; check before an offer, the model db
rule applies to weights, not data).

### Rerankers

| Model | Params, file | Licence | Context | MTEB-Code (rerank top 100 of Qwen3-Emb-0.6B) | Source |
|---|---|---|---|---|---|
| **Qwen3-Reranker-0.6B** | 0.6B; ggml-org GGUF Q8_0 639,153,184 B | Apache-2.0 (tag; no LICENSE file [V-db]) | 32K | 73.42 (MTEB-R 65.80) | [V](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B), [GGUF tree V](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF) |
| Qwen3-Reranker-4B / 8B | 4B / 8B | Apache-2.0 | 32K | 81.20 / 81.22 | same card |
| BGE-reranker-v2-m3 (baseline) | 0.6B | not read | | 41.38 | same card |
| Nemotron 3.5 Rerank 8B | 16.75 GB BF16, no GGUF | OpenMDW-1.1 | | not code | [V-db](../data/modeldb/models/nemotron-3.5-rerank-8b.json) |

The 0.6B reranker gains little on code over the dense retriever alone: 73.42 against 75.41 for the embedder it reranks [V,
V-db]; the pool is the same top 100, so the number only says that the 0.6B reranker is no better than its own retriever on
this benchmark. The 4B reaches 81.2. **Open check:** whether a 0.6B reranker adds anything on our queries.

### Engine support for the pair

| Item | State | Source |
|---|---|---|
| Qwen3 embedding architecture in llama.cpp (bidirectional attention, dense_2 output projection) | merged, PR 30607 | [V](https://github.com/ggml-org/llama.cpp/pull/30607) |
| Skip the LM head for pooled embeddings | merged, PR 30445 | [V](https://github.com/ggml-org/llama.cpp/pull/30445) |
| Qwen3-Reranker instruction (prompt template) support in the server | open, PR 20009 | [V title](https://github.com/ggml-org/llama.cpp/pull/20009) |
| `dimensions` parameter on `/v1/embeddings` | open, PR 24898, issue 25210 | [V](https://github.com/ggml-org/llama.cpp/issues/25210) |
| Cancelled long embedding never released, `/health` stays ok (Vulkan) | open issue 31704 | [V](https://github.com/ggml-org/llama.cpp/issues/31704) |
| Qwen3-Embedding-8B Q8_0 on Metal returns all-null embeddings for some code inputs | open issue 29216 | [V](https://github.com/ggml-org/llama.cpp/issues/29216) |

Reading: the quality of llama.cpp's embedding path on exactly our model is still moving (open bugs on a code-shaped input and
on a Metal build). Tona runs its own forward pass for the coder; for a 0.6B dense Qwen3 encoder the new kernels are small, but the
reference to compare tokens and vectors against is llama.cpp and the Hugging Face model, one of them to be pinned.

## 2. How engines and agent tools expose and consume embeddings

### Server routes

| Server | Embeddings | Rerank | Source |
|---|---|---|---|
| llama.cpp `llama-server` | `/v1/embeddings` (OpenAI shape); native `/embedding`, `/embeddings` (all pooling types); `--embedding`, `--pooling`, `embd_normalize` default L2 | `--rerank`; routes `/reranking`, `/rerank`, `/v1/rerank`, `/v1/reranking`; request with `documents` gives Jina shape (`results[].index`, `relevance_score`), with `texts` gives TEI shape; `top_n`; scores in [0, 1] | [README V](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md) (first 100,000 of 145,062 characters read) |
| Ollama | `/api/embed`, L2-normalised; `/v1/embeddings` not mentioned on the embeddings page | none found | [V](https://docs.ollama.com/capabilities/embeddings) |
| OpenAI (the reference shape) | `POST /embeddings`: `input` string, array, token ids; `model`; `dimensions` (3-series only); `encoding_format` float or base64; response `data[].embedding/index`, `usage.prompt_tokens/total_tokens`; max 8,192 tokens per input, 2,048 inputs, 300,000 tokens per request | n/a | [V](https://developers.openai.com/api/reference/resources/embeddings/methods/create) |

### Consumers

| Client | What it calls | Index | Source |
|---|---|---|---|
| Roo Code (and Kilo Code, same design) | embedding provider: OpenAI, Gemini, Ollama, **OpenAI Compatible (API key plus base URL)**, Mistral and others; tool `codebase_search` | Qdrant required (local or cloud); tree-sitter chunks, 100 to 1,000 characters (not tokens); file watcher, hash cache; no reranker mentioned | [V](https://roocodeinc.github.io/Roo-Code/features/codebase-indexing) |
| Continue | role `embed`: Voyage, Ollama (`nomic-embed-text`), built-in Transformers.js (all-MiniLM-L6-v2, VS Code only), TEI, OpenAI, LMStudio and others; role `rerank`: TEI, Cohere, Voyage | own | [embed V](https://docs.continue.dev/customize/model-roles/embeddings), [rerank, search result only K](https://docs.continue.dev/customize/model-roles/reranking) |
| Claude Context (MCP server) | embedding providers OpenAI, Voyage, Ollama, Gemini; vector DB Milvus or Zilliz Cloud; MCP tools `index_codebase`, `search_code`, `clear_index`, `get_indexing_status`; AST chunks, hybrid BM25 plus dense, Merkle-tree change detection; MIT; "about 40 % fewer tokens at equal retrieval quality" (own evaluation, not reviewed) | Milvus | [V](https://github.com/zilliztech/claude-context) |
| ColGrep (LightOn) | none: runs LateOn-Code-edge on ONNX Runtime itself; grep-like CLI, hooks for Claude Code, OpenCode, Codex | NextPlaid: memory-mapped multi-vectors, PQ 2/4-bit, SQLite metadata, add and delete without rebuild, Apache-2.0 | [blog V](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling), [NextPlaid V](https://lightonai.github.io/next-plaid) |
| Aider | none: repo map by graph ranking, 1k-token default budget; no embeddings on the page | | [V](https://aider.chat/docs/repomap.html) |
| Claude Code, Codex, Gemini CLI | grep and glob in the agent loop; secondary sources say Claude Code dropped an early vector index for agentic search | | [paper V](https://arxiv.org/abs/2605.15184), claim about Claude Code [K](https://dev.to/harrisonsec/agent-retrieval-is-a-cost-curve-problem-why-claude-code-doesnt-use-rag-5c6m) |

Evidence on "grep or vectors":

- [arXiv 2605.15184](https://arxiv.org/abs/2605.15184) (14 May 2026) [V abstract]: "grep generally yields higher accuracy than
  vector retrieval" on 116 LongMemEval questions, over four harnesses; it concerns conversation history, not code, and scores
  depend strongly on the harness.
- LightOn: 135 questions over several repositories, one judge model (the same model that ran the agent), 70 % wins for ColGrep,
  56 % fewer search operations; the baseline won on one repository because identifiers were descriptive; no latency, index size or
  hardware reported [V]. Vendor claim, small, single judge.

Reading for Tona: **a harness that already greps will not call an embeddings route.** The routes serve editor extensions and
tona-app. For coding agents the way in is an MCP tool (and a hook or skill text that tells the agent when to use it), and its
output must be lean (LightOn: verbose output gave 9x more text with no accuracy gain [V]).

## 3. Index designs for one user

| Design question | Options found | Evidence and status |
|---|---|---|
| Lexical plus dense | BM25 (FTS5) plus vectors fused with Reciprocal Rank Fusion, k = 60 typical | sqlite-vec author's SQL example [K](https://simonwillison.net/2024/Oct/4/hybrid-full-text-search-and-vector-search-with-sqlite/); [scrydb, arXiv 2608.24060](https://arxiv.org/abs/2608.24060) (25 Aug 2026, FTS5 plus sqlite-vec, reranking and fusion; abstract has no numbers, no delete handling) [V]. Claude Context and ColGrep both combine lexical filters or BM25 with vectors [V]. |
| Vector store | sqlite-vec: float, int8, binary `vec0` tables; pre-v1, "expect breaking changes", 464 commits [V](https://github.com/asg017/sqlite-vec); ANN not confirmed on the page | Flat scan is enough at our scale: 1 M chunks x 512 dims x 1 byte = 512 MB, read at 72 GB/s measured RAM read ([reference platform](../docs/backends/reference-platform.md)) = about 7 ms [E]. |
| Quantization | int8 costs at most 1.5 points vs float32; binary is "significantly worse across every task category"; halving dims once is not detectable above m = 16; 8x fewer dims plus int8 = 32x less storage at 94.4 % of baseline; retrieval degrades faster than other task types | [arXiv 2611.06859](https://arxiv.org/abs/2611.06859) (4 Nov 2026, 38 MTEB tasks, 4 models) [V abstract]. A May 2026 paper argues binary codes work for contrastive embeddings [arXiv 2605.17524, K](https://arxiv.org/html/2605.17524v1): conflicting; test int8 first, binary only as a first stage with float rescoring. Qwen3-VL-Embedding: 1024 to 512 dims costs 1.4 % [K, search summary]. EmbeddingGemma 1: 768 to 256 dims costs 2.0 points on code (68.76 to 66.74); QAT Q8_0 costs 0.06 [V]. |
| Late interaction | multi-vector per token, MaxSim, PQ-compressed index (NextPlaid 2/4-bit) | Size [E]: 1 M tokens x 48 dims x 1 byte = 48 MB (edge), x 128 = 128 MB (LateOn-Code), before PQ. NextPlaid: "A million documents fit in memory", about 300 vectors x 128 dims per document [V]. |
| Chunking | AST-based, recursive split of large nodes, merge of siblings under a size budget: +4.3 Recall@5 on RepoEval, +2.67 Pass@1 on SWE-bench ([arXiv 2506.15655](https://arxiv.org/abs/2506.15655), June 2025, search summary [K]); Roo: tree-sitter plus 100 to 1,000 **characters** [V]; ColGrep: tree-sitter, `.gitignore`, file-size ceiling [V] | No source found for tokenizer-aware sizing; a survey of coding-agent evaluation warns that structural chunking does not repair a stale index or a wrong query [K](https://arxiv.org/pdf/2608.13867). Own rule: chunk by the embedder's tokenizer (limit is in tokens, 32K context for Qwen3, 8K for EmbeddingGemma 2), fall back to windows for files that fail to parse. |
| Incremental update | per-file content hash (ColGrep, Roo); Merkle tree (Claude Context); both skip unchanged files | [V] |
| Delete (#66: purge at once) | SQLite `secure_delete = ON` zeroes deleted content in ordinary tables; `FAST` zeroes where it costs no I/O; **FTS5 shadow tables may keep traces even with it on**; `VACUUM` after the delete is the documented fallback; WAL interaction not stated on the page | [V](https://www.sqlite.org/pragma.html#pragma_secure_delete). NextPlaid supports delete without rebuild, but whether bytes are purged is not stated [V]. |

Consequence for delete: either run the lexical index outside FTS5 (own posting lists, rewritten per segment on delete), or
accept a `VACUUM`-class rewrite after each delete batch (cost grows with the database; for a notes database in the hundreds of
MB this is seconds [E, unmeasured]). Whichever way, the acceptance test is byte-level: write a unique token, delete the source,
search the index file, the WAL and the temporary files for it.

Versions: "only the current version of a note is indexed; deleting a chat, note, source or block purges its entries at once"
(#66 comment). Both are satisfied by keying every chunk with `(source id, version)` and deleting by source id.

## 4. CPU or GPU under one model at a time

Rule: the coder owns the GPU; a purpose model replaces it for the time it runs ([52](52-purpose-models.md#switching-one-model-at-a-time)).
An index has two jobs with opposite shapes.

| Job | Shape | Placement options | Numbers |
|---|---|---|---|
| Build (corpus tokens, once; then changes) | compute-bound batch, hours-old data is fine | GPU at idle (the coder is stopped): fast; CPU any time: slow but no switch | [E] 0.6B dense encoder = about 0.9 GFLOP per token (2 x 0.44B non-embedding params; the 0.6B counts the 0.15B embedding table that costs no FLOPs; assumption). 10 M tokens (this repository tracked: 41 MB of text = about 10 M tokens at 4 B/token, [E]) = 9e15 FLOP = about 200 s at 46 TFLOPS of the GPU, about 2.5 h at an assumed 1 TFLOPS on the CPU (the assumptions of [52](52-purpose-models.md#embeddings-and-rerankers-for-code-search)). |
| Query embedding | one sequence of 10 to 50 tokens, latency matters, arrives while the coder runs | CPU resident; GPU would force a coder stop | [E] 20 tokens x 0.9 GFLOP = 18 GFLOP = about 20 to 100 ms at 0.2 to 1 TFLOPS effective CPU; Q8_0 file 0.64 GB of RAM. Unmeasured. |
| Rerank top 30 | 30 x 300 tokens through the 0.6B reranker | GPU only at idle; CPU too slow | [E] 9,000 tokens x 0.9 GFLOP = 8 TFLOP = about 8 s at 1 TFLOPS: too slow for an interactive query; **optional step, off while the coder holds the GPU**. |
| Late-interaction query side | 17M encoder plus MaxSim over stored vectors | CPU | [E] 20 tokens x 34 MFLOP (17M x 2) = under 1 GFLOP; MaxSim of 20 x 48 against 1 M x 48 = 1 GFLOP-class scan. Fits the CPU easily. |

Measured throughput found in sources (none for our hardware, none for CPU):

| Source | Number | Status |
|---|---|---|
| Jina, 3B embedding model, L4 GPU, llama.cpp, flash attention, ubatch 512, context 2048 | 4,143 tokens/s; larger contexts slower (3,758 at 8192, 2,852 at 16384); Q8_0 about 3,767 | [V](https://jina.ai/news/optimizing-ggufs-for-decoder-only-embedding-models) |
| Qwen3-Embedding-0.6B 4-bit, M4, MLX, 1k-token input | about 2,017 prompt tok/s | [K](https://omlx.ai/benchmarks/xdtcoero) (community, search summary) |
| llama.cpp vs vLLM, Qwen3-Embedding-8B, L4 | vLLM ahead at every context tier at concurrency >= 2 | [K](https://huggingface.co/datasets/LostGentoo/hf-inference-endpoint-benchmarks) |
| CPU tokens/s for Qwen3-Embedding-0.6B | **no source found**; ONNX int8 exports exist (cosine 0.9997 vs fp32 [K]) | measure |

Reading: the GPU build is cheap (minutes) but needs the coder stopped, so it belongs to a "switch to indexer, then back"
job at a moment the user does not use the coder (trigger: the engine's own idle state). The CPU path needs no switch and is the exception that
[52](52-purpose-models.md#switching-one-model-at-a-time) already names for embeddings. CPU load competes with the coder's
CPU-side work (expert offload, sampling): **Unchecked**; the measurement must run with the coder decoding.

## Proposal

**Model pair.** Qwen3-Embedding-0.6B (Q8_0, 0.64 GB) for chunks and queries, MRL-truncated to 512 dims, stored as int8;
Qwen3-Reranker-0.6B (Q8_0, 0.64 GB) as an optional second stage when the GPU is free. Arms to compare before this is fixed:
EmbeddingGemma 2 (higher vendor MTEB Code, 8K context, smaller text core), LateOn-Code-edge (17M, CPU-sized, ColGrep's model), and
jina-code-embeddings-1.5b as a ceiling only (CC-BY-NC).

**API.** (1) `POST /v1/embeddings` in the OpenAI shape: `input` string or array, `dimensions` (MRL, re-normalised),
`encoding_format` float or base64, `usage`; L2-normalised output; `--embedding`-style models only. (2) `POST /v1/rerank` with
the Jina shape (`query`, `documents`, `top_n`; `results[].index/relevance_score` in [0, 1]), TEI `texts` accepted: the shapes
llama.cpp serves. (3) Tona-native `POST /v1/search` (`query`, `scope` notes, sources, chats, code, `k`, filters; returns
chunk, source id, score, locator) and the same as an **MCP server** with two or three lean tools for coding agents. Roo and
Continue then work against (1) and (2) with their own stores; tona-app and MCP clients use (3).

**Placement.** Query embedding and BM25 on the CPU, always, with the 0.64 GB embedder resident in RAM; no GPU switch for a
query. Index build and rebuild at idle on the GPU (coder stopped, started back), with the CPU as the fallback that runs slowly
in the background; rerank only when the GPU is free or the result is not time-critical (notes search in tona-app).

**Index design.** One store per user: SQLite for metadata (`secure_delete = ON`, WAL checkpoint after a delete) and
chunk text; own lexical index (BM25 posting lists in segments, no FTS5, so a delete can rewrite segments); int8 512-d vectors
in a flat array (about 512 B per chunk, 1 M chunks = 512 MB [E]), scanned exhaustively, deletes by swap-with-last plus zeroing;
RRF (k = 60) over both lists; chunks by the embedder's tokenizer (target 256 to 512 tokens, AST nodes for code via tree-sitter,
heading blocks for notes, turn blocks for chats, windows as the fallback); per-source content hash for incremental updates;
every chunk keyed by `(source id, version)`, only the current version indexed.

**Drawbacks.**

- Own lexical index and own deletion path are more code than FTS5 plus sqlite-vec (pre-v1 library, FTS5 leaves traces); the
  price of #66.
- Flat scan stops being fine at several million chunks (about 5 M x 512 B = 2.6 GB, 36 ms [E]); beyond that an ANN structure and
  its delete problem arrive. One user's notes and repositories should stay well under.
- Qwen3-Embedding-0.6B is not code-specialised: 75.4 vs 78.9 for jina-code-1.5b and 78.7 for EmbeddingGemma 2 (vendor numbers
  on different harnesses); an agent that greps may gain more from lexical quality than from this choice (finding 3).
- CPU query embedding takes CPU from the coder; unmeasured.
- The 0.6B reranker may add nothing (73.42 vs 75.41 on one pool [V]); the 4B (2.5 GB at Q4_K_M for the embedder family, reranker
  GGUF size not read) does not fit beside the coder.
- llama.cpp's own path has open bugs on this model family (section 1); an own implementation needs its own reference run.
- Late interaction needs a second index format and has no GGUF; ColGrep's numbers are one vendor's, one judge.

## Yardstick to measure next

Question: does a hybrid index with the proposed pair beat plain grep and lexical-only search on **this repository's** real
questions, at what time and size? Decision: pick default pair, whether rerank ships, whether late interaction becomes an arm of
the product. The plan file (scope, expectation with tolerance, tooling, quiet check, hardware report) comes first, as AGENTS.md
rule 2 requires; no GPU run before that plan is written.

| Item | Proposal |
|---|---|
| Corpus | tracked files of this repository at one commit (3,489 files, 41 MB): code, `docs/`, `research/`, plus a set of chat-like and note-like documents |
| Query set | about 200 queries in four classes: symbol or identifier ("where is X"), natural-language description of behaviour, documentation question, "which research note covers Y"; ground truth is the file (and function where code) a maintainer marks as the answer, written before any run; 30 queries held out |
| Arms | grep or ripgrep by terms an agent would pick (baseline); BM25 only; Qwen3-Embedding-0.6B dense; hybrid RRF; hybrid plus Qwen3-Reranker-0.6B; EmbeddingGemma 2 hybrid; LateOn-Code-edge; jina-code-embeddings-1.5b as ceiling |
| Quality | recall@5, recall@10, MRR, nDCG@10 per class; several chunking settings (256, 512 tokens; AST vs windows) |
| Time | build: tokens/s and wall time on GPU (idle) and on CPU (alone and while the coder decodes); query: p50 and p95 of embed, lexical, fuse, rerank on the CPU; five runs each with spread |
| Size and purge | index bytes per chunk and per source; purge test: unique token in a deleted note, byte search in database, WAL, temporary files and vector file, plus time of the delete |
| Conditions | `tools/hw_report.py` and `tools/quiet_check.py` before and after (AGENTS.md rule 2); files under `research/measurements/` and one row in [BENCHMARKS.md](../BENCHMARKS.md) |
| Reference for vectors | llama.cpp and the Hugging Face model on the same inputs: cosine of vectors, top-1 agreement (rule 3: bit-exact or measured) |

Where to run it: query and index quality on a VM or the PC (no tempo claim); build time on GPU at idle and CPU load beside the
coder only on the PC.

## Open checks (nothing was run)

1. CORE-Bench model tables ([arXiv 2606.11864](https://arxiv.org/abs/2606.11864) v3): which embedders and rerankers lead on
   issue-to-edit localisation; only the abstract was read.
2. Training-data licences of LateOn-Code and the other code models (the cards do not say).
3. Qwen3 tokenizer against the coder's tokenizer: one shared token count for chunking, or two?
4. Whether FTS5 can be made purge-safe with `'delete'`, `optimize` and `VACUUM`; a test, not a guess.
5. CPU tokens/s of the 0.6B encoder on the Zen 5 CPU, alone and under coder load.
6. Behaviour of the Qwen3-Reranker prompt template without the open llama.cpp PR 20009 (our own route would define it).
