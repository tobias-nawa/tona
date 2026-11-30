# 73: One local search index (embeddings, rerank, hybrid index) for notes, sources, chats and code

Research of 2026-11-30 for #48 (step 1) and #66 (purge on delete). No GPU run, no server, no model in the
product. Own runs are named where they occur: the FTS5 purge probe of section 3 (`bench/retrieval/purge_probe.py`) and a CPU
smoke test of the evaluation harness; numbers of a sister project's search are marked as measured there, not re-measured here.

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
5. **FTS5 can purge at once, with the right clean-up.** SQLite's page says FTS5 shadow tables may keep traces under
   `secure_delete` [V]. Own probe (24 combinations, SQLite 3.51.2, contentless table with `contentless_delete=1`): after a delete,
   `secure_delete=ON` plus `optimize` plus a WAL checkpoint left no byte of the deleted document in database, WAL or shm for the
   trigram and the unicode61 tokenizer; `OFF` and `FAST` left bytes until `VACUUM`; a delete alone leaves bytes in every
   setting (section 3). So the lexical store can be FTS5, and an own BM25 stays a reference arm.
6. **Placement: the query side runs on the CPU, the build side at idle time on the GPU.** A query needs the embedder at query
   time, while the coder owns the GPU. A 0.64 GB embedder on the CPU costs 20 to 100 ms per query [E]; a CPU smoke run measured 96 to 106 ms (section Open checks, 5); reranking on the CPU does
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
| Lexical store | **SQLite FTS5, `tokenize='trigram'`, contentless (`content=''`, `contentless_delete=1`), kept current by triggers with `INSERT OR REPLACE` (never a plain INSERT on an existing rowid: with contentless tables FTS5 does not check it and the index becomes undefined; measured there with SQLite 3.51: two INSERTs keep both texts, three keep the last); every query word one quoted phrase (no query syntax, `RE-2026-0042` found whole, no syntax error echoing input); words under 3 characters on a separate contains path; `ORDER BY rank` (bm25) for the top hits; `pgsz` 4000 instead of 4050 where a page cipher reserves bytes per page; 64 MiB page cache** | **Measured in a sister project, not re-measured here:** 50,000 mails, 151 MiB of text, one run: file 672 MiB (index 3.0 times the text), `optimize` 5 to 8 s, search of 10 terms x 30 runs, top 20 by bm25: p50 20 to 24 ms, p95 60 to 70 ms, with the page cipher on; hit counts equal to a ground-truth count in C# for all 10 terms. `detail=column` halves the file but turns search into `LIKE` (p95 1.9 s encrypted, no rank): not usable. Contentless saves the stored text (531 MiB instead of 722 MiB) at equal search time. Here: two arms in the yardstick (trigram, unicode61 with porter), p50 and p95 on this repository's chunks. |
| Lexical plus dense | BM25 (FTS5) plus vectors fused with Reciprocal Rank Fusion, k = 60 typical | sqlite-vec author's SQL example [K](https://simonwillison.net/2024/Oct/4/hybrid-full-text-search-and-vector-search-with-sqlite/); [scrydb, arXiv 2608.24060](https://arxiv.org/abs/2608.24060) (25 Aug 2026, FTS5 plus sqlite-vec, reranking and fusion; abstract has no numbers, no delete handling) [V]. Claude Context and ColGrep both combine lexical filters or BM25 with vectors [V]. |
| Vector store | sqlite-vec: float, int8, binary `vec0` tables; pre-v1, "expect breaking changes", 464 commits [V](https://github.com/asg017/sqlite-vec); ANN not confirmed on the page | Flat scan is enough at our scale: 1 M chunks x 512 dims x 1 byte = 512 MB, read at 72 GB/s measured RAM read ([reference platform](../docs/backends/reference-platform.md)) = about 7 ms [E]. |
| Quantization | int8 costs at most 1.5 points vs float32; binary is "significantly worse across every task category"; halving dims once is not detectable above m = 16; 8x fewer dims plus int8 = 32x less storage at 94.4 % of baseline; retrieval degrades faster than other task types | [arXiv 2611.06859](https://arxiv.org/abs/2611.06859) (4 Nov 2026, 38 MTEB tasks, 4 models) [V abstract]. A May 2026 paper argues binary codes work for contrastive embeddings [arXiv 2605.17524, K](https://arxiv.org/html/2605.17524v1): conflicting; test int8 first, binary only as a first stage with float rescoring. Qwen3-VL-Embedding: 1024 to 512 dims costs 1.4 % [K, search summary]. EmbeddingGemma 1: 768 to 256 dims costs 2.0 points on code (68.76 to 66.74); QAT Q8_0 costs 0.06 [V]. |
| Late interaction | multi-vector per token, MaxSim, PQ-compressed index (NextPlaid 2/4-bit) | Size [E]: 1 M tokens x 48 dims x 1 byte = 48 MB (edge), x 128 = 128 MB (LateOn-Code), before PQ. NextPlaid: "A million documents fit in memory", about 300 vectors x 128 dims per document [V]. |
| Chunking | AST-based, recursive split of large nodes, merge of siblings under a size budget: +4.3 Recall@5 on RepoEval, +2.67 Pass@1 on SWE-bench ([arXiv 2506.15655](https://arxiv.org/abs/2506.15655), June 2025, search summary [K]); Roo: tree-sitter plus 100 to 1,000 **characters** [V]; ColGrep: tree-sitter, `.gitignore`, file-size ceiling [V] | No source found for tokenizer-aware sizing; a survey of coding-agent evaluation warns that structural chunking does not repair a stale index or a wrong query [K](https://arxiv.org/pdf/2608.13867). Own rule: chunk by the embedder's tokenizer (limit is in tokens, 32K context for Qwen3, 8K for EmbeddingGemma 2), fall back to windows for files that fail to parse. |
| Incremental update | per-file content hash (ColGrep, Roo); Merkle tree (Claude Context); both skip unchanged files | [V] |
| Delete (#66: purge at once) | SQLite `secure_delete = ON` zeroes deleted content in ordinary tables; `FAST` zeroes where it costs no I/O; **FTS5 shadow tables may keep traces even with it on**; `VACUUM` after the delete is the documented fallback; WAL interaction not stated on the page | [V](https://www.sqlite.org/pragma.html#pragma_secure_delete). NextPlaid supports delete without rebuild, but whether bytes are purged is not stated [V]. |

**Own probe, 2026-11-30** (`bench/retrieval/purge_probe.py`; SQLite 3.51.2; 1,500 documents of this repository; one document with the
token `zqxjvkwpl` added, deleted, then cleaned up; bytes of the token, and of its trigrams beyond the chance level of a control run
with another token, searched in the database, WAL and shm file). Trigram and unicode61 tokenizer gave the same picture:

| `secure_delete` | delete only | `optimize` | `optimize` + `wal_checkpoint(TRUNCATE)` | + `VACUUM` |
|---|---|---|---|---|
| `OFF` | bytes remain (trigrams 6; token 1 for unicode61) | more copies remain (trigrams 12 to 21; token 3 in the db, WAL included) | remain | **0** |
| `FAST` | bytes remain | remain (trigrams 8 to 14) | remain | **0** |
| `ON` | bytes remain | **0** | **0** | **0** |

A delete alone hides the row (a `MATCH` finds nothing) but leaves its index bytes in every setting. `optimize` rewrites the
segments; with `secure_delete=ON` the freed pages are zeroed. Time of that clean-up on the tracked text of this repository (19 MB of
text, trigram index 44 MB): `optimize` 0.41 s; the sister project measured 5 to 8 s at 480 MiB. The cost grows with the index, so
a purge is "delete now, `optimize` and checkpoint right after, in the same operation, batched when many sources go at once".
Limits of this probe: one SQLite version, one document, no SSD or file-system journal analysis (bytes in an OS journal, a backup or a
wear-levelled block are out of reach of any index design; disk encryption covers them), `FTS5` shadow tables of a content table
(`content=''` avoids them), and the byte match sees unencrypted files only. The recorded repeat runs inside the yardstick job.

The vector side has no such problem: a flat array of int8 vectors is rewritten in place (the deleted row is overwritten with
the last row and zeroed).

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

**Decision proposal (measured on the dev split, confirmed once on the held-out split; section "Measured on the GPU").**

- **Lexical base:** SQLite FTS5 with the trigram tokenizer (quote classes, substring paths, the purge recipe) plus a
  unicode61 table with porter for prose; both feed the fusion. Trigram alone has the best symbol and heading recall;
  unicode61 ranks the paraphrase classes better (heading-para 0.575 against 0.542). Own BM25 stays a reference arm.
- **Semantic arm: late interaction, LateOn-Code (149M, 128 dimensions, Apache-2.0 on its card) fused with the lexical
  lists by a query-shape router**, not a dense embedder and not a reranker. Dev macro MRR@10 0.720 and held-out 0.718,
  against 0.610 and 0.574 for trigram FTS5 alone, 0.651 and 0.631 for the best dense hybrid (Qwen3-Embedding-0.6B). The
  CPU-sized LateOn-Code-edge (17M, 48 dimensions) reaches 0.691 alone (0.704 for the large model) and is the fallback for
  small machines.
- **Rerank: no** as a default. Qwen3-Reranker-0.6B costs 520 to 640 ms per query, lowers the quote classes when applied
  to all queries, and on questions only (0.711 on dev, 0.685 held-out) is not better than late interaction (0.704, 0.711)
  at 40 ms. Keep the route as an optional, GPU-idle feature for notes search.
- **Dense embedder:** only where a client asks for `/v1/embeddings` (Roo, Continue); Qwen3-Embedding-0.6B (512 dimensions,
  int8) stays the model of that route. No dense model beat it by more than the class spread (EmbeddingGemma 2 wins
  heading-para, jina-code only behaviour and is CC-BY-NC).

Candidates before the measurement, kept for the record: Qwen3-Embedding-0.6B (Q8_0, 0.64 GB) with Qwen3-Reranker-0.6B as a
second stage; EmbeddingGemma 2; LateOn-Code-edge; jina-code-embeddings-1.5b as a ceiling only.

**API.** (1) `POST /v1/embeddings` in the OpenAI shape: `input` string or array, `dimensions` (MRL, re-normalised),
`encoding_format` float or base64, `usage`; L2-normalised output; `--embedding`-style models only. (2) `POST /v1/rerank` with
the Jina shape (`query`, `documents`, `top_n`; `results[].index/relevance_score` in [0, 1]), TEI `texts` accepted: the shapes
llama.cpp serves. (3) Tona-native `POST /v1/search` (`query`, `scope` notes, sources, chats, code, `k`, filters; returns
chunk, source id, score, locator) and the same as an **MCP server** with two or three lean tools for coding agents. Roo and
Continue then work against (1) and (2) with their own stores; tona-app and MCP clients use (3).

**Placement.** Measured on a GPU only; the CPU placement of late interaction is open (MaxSim over 33,619 chunks, 247
vectors each). Original proposal: query embedding and BM25 on the CPU, always, with the embedder resident in RAM; no GPU
switch for a query. Index build and rebuild at idle on the GPU (coder stopped, started back), with the CPU as the fallback that runs slowly
in the background; rerank only when the GPU is free or the result is not time-critical (notes search in tona-app).

**Index design.** One store per user: SQLite for metadata and chunk text (`secure_delete = ON`); a contentless FTS5 table with
the trigram tokenizer for the lexical path, as the sister project runs it (triggers with `INSERT OR REPLACE`, quoted phrases,
short words on a contains path, bm25 rank, `pgsz` and cache tuned), plus a unicode61 table for prose if the yardstick says it
ranks better; own BM25 stays a reference arm; delete = row delete, `optimize` and `wal_checkpoint(TRUNCATE)` right after (probe:
no trace); int8 512-d vectors
in a flat array (about 512 B per chunk, 1 M chunks = 512 MB [E]), scanned exhaustively, deletes by swap-with-last plus zeroing;
RRF (k = 60) over both lists; chunks by the embedder's tokenizer (target 256 to 512 tokens, AST nodes for code via tree-sitter,
heading blocks for notes, turn blocks for chats, windows as the fallback); per-source content hash for incremental updates;
every chunk keyed by `(source id, version)`, only the current version indexed.

**Search UI and latency budget** (rules from the sister project, whose 50,000-mail measurement is quoted above; adopted as the
starting point): one search field for everything (notes, sources, chats, code; Ctrl+K), grouped hits under the field while typing
(a few per group, debounce 150 ms), Enter shows all hits in the matching area; hits are cheap lexical hits first, the vector and
rerank steps refine in the background and never block the first list. Budget: **p95 under 100 ms for the lexical path as typed**,
measured per tokenizer on this repository's chunks (yardstick), not asserted; with 150 ms debounce the first list is on screen
before the next keystroke is judged. Testing rule adopted for the store and the harness: every new test is shown red once by
sabotage on a copy of the file (the yardstick's test table lists it).

**Drawbacks.**

- FTS5 trigram costs 3 times the text in index size (sister project; here 44 MB for 19 MB of text, pilot) and an `optimize` per
  purge that grows with the index; the guarantee rests on one SQLite version and on the clean-up order, so the byte test belongs
  in the test suite of the store (and runs on every SQLite upgrade).
- Words under 3 characters need their own path; trigram search matches substrings, so rank quality on prose can trail unicode61
  (the yardstick measures both).
- Flat scan stops being fine at several million chunks (about 5 M x 512 B = 2.6 GB, 36 ms [E]); beyond that an ANN structure and
  its delete problem arrive. One user's notes and repositories should stay well under.
- Qwen3-Embedding-0.6B is not code-specialised: 75.4 vs 78.9 for jina-code-1.5b and 78.7 for EmbeddingGemma 2 (vendor numbers
  on different harnesses); an agent that greps may gain more from lexical quality than from this choice (finding 3).
- CPU query embedding takes CPU from the coder; unmeasured.
- The 0.6B reranker may add nothing (73.42 vs 75.41 on one pool [V]); the 4B (2.5 GB at Q4_K_M for the embedder family, reranker
  GGUF size not read) does not fit beside the coder.
- llama.cpp's own path has open bugs on this model family (section 1); an own implementation needs its own reference run.
- Late interaction needs a second index format and has no GGUF. The multi-vector index is large: about 316 MB per 10,000
  chunks at int8 for LateOn-Code (631 MB at float16), 118 MB for the edge model; this repository (33,619 chunks) takes
  about 1.0 GB at int8, and 1 M chunks would take about 32 GB, so a big corpus needs token pruning or a PLAID-style
  candidate stage (both unmeasured here).
- The query-shape router (a question word or a trailing question mark) is fitted to this repository's query classes;
  the product has to confirm it on real queries. The fused arm costs p50 80 ms, p95 125 ms on the 4090 box with the
  lexical side in Python; the budget (p95 under 100 ms for the lexical path as typed) holds for the lexical path only.
- The weights are Apache-2.0 on both model cards (pinned revisions); the training data (a distilled code set derived from
  a larger embedder's outputs) was not reviewed here.

## Yardstick to measure next

Question: does a hybrid index with the proposed pair beat plain grep and lexical-only search on **this repository's** questions,
at what time and size? Decision: pick the default pair, whether rerank ships, whether late interaction becomes an arm of the
product. The plan file (scope, expectation with tolerance, size, tooling, quiet check, hardware report) comes first, as AGENTS.md
rule 2 requires: [2026-11-30-retrieval-yardstick.md](measurements/2026-11-30-retrieval-yardstick.md). No hand-marked ground truth:
the query set is generated from the repository by `bench/retrieval/make_queries.py` at one commit, so it is reproducible.

| Item | Proposal |
|---|---|
| Corpus | text files tracked at one commit, at most 256 KB each, no `.log`, `.out`, `.jsonl` |
| Query classes | (a) **commit**: subject of a non-merge commit of main without its `type(scope):` prefix and `(#n)` marks; answers: the files that commit changed and that exist at the corpus commit; only commits touching 1 to 5 files, no style or format commits. (b) **symbol-doc**: the comment block above a function, struct or class definition; answer: the file(s) that define that name. (c) **symbol-name**: the identifier alone. (d) **heading**: the heading text of a Markdown file under `docs/` or `research/`; answer: the file(s) holding that heading; the paraphrase step is optional and offline (`--paraphrases`) |
| Paraphrase classes | (e) `heading-para`, `symbol-doc-para`, `behaviour`: the answer described in other words, written offline by model calls, filtered by tf-idf overlap with the answer file, stored in `bench/retrieval/data/` ([plan and difficulty](measurements/2026-11-30-retrieval-paraphrase-set.md)); these decide the dense question, the quoting classes do not |
| Split | 20 % held out by hash of the query id; chunk size, RRF k and other settings are chosen on the other 80 %; the held-out part is run once at the end |
| Bias | classes (b) and (d) quote the answer file; every query records the share of its terms found in the answer file (`overlap`); classes are reported separately and never pooled |
| Arms | grep (all terms), grep (three rarest terms), own BM25, **FTS5 trigram (OR and AND of quoted phrases), FTS5 unicode61 with porter**, dense Qwen3-Embedding-0.6B, hybrid RRF, hybrid plus Qwen3-Reranker-0.6B, EmbeddingGemma 2 hybrid, LateOn-Code-edge, jina-code-embeddings-1.5b as ceiling |
| Quality | hit@5, hit@10, MRR@10, nDCG@10 per class, at file level (a chunk counts for its file, best chunk first); paired bootstrap interval and discordant counts against BM25 |
| Time | build: tokens/s and wall time per arm; query: p50 and p95 of every arm, five rounds, against the 100 ms budget; GPU and CPU placement as in section 4 |
| Size and purge | index bytes per chunk and per source; purge test with a unique token in a deleted note, byte search in database, WAL, temporary files and vector file |
| Conditions | `tools/hw_report.py` and `tools/quiet_check.py` before and after (AGENTS.md rule 2); one file per run under `research/measurements/` and one row in [BENCHMARKS.md](../BENCHMARKS.md) |
| Reference for vectors | the Hugging Face reference implementation of each model produces the vectors the harness scores; the product implementation later has to match them (rule 3: cosine and top-1 agreement) |

Only 41 commits exist on main (the history starts at one root commit), so class (a) is small; its intervals are wide and it is
the most realistic class. Classes (b) to (d) give thousands of queries. Symbol and heading queries are synthetic; their value is
the paired difference between arms, not the absolute level.

## Measured so far (CPU-only arms, 2026-11-30)

First recorded run of the yardstick ([plan and results](measurements/2026-11-30-retrieval-yardstick.md)): 1,930 dev queries
over this repository, 26,341 chunks, 5 rounds, rankings identical in every round; the machine was found disturbed afterwards (timings
agree within 4 %). hit@10 per class (n): heading (647) / symbol-doc (652) / symbol-name (617) / commit (14, descriptive).

| Arm | heading | symbol-doc | symbol-name | commit | p95 ms | index |
|---|---|---|---|---|---|---|
| grep (all words) | 0.825 | 0.963 | 0.925 | 0.643 | up to 18 | none |
| grep-rare (3 rarest words) | 0.816 | 0.954 | 0.925 | 0.786 | under 1 | none |
| own BM25 | **0.971** | **1.000** | **0.935** | 0.929 | up to 38 | memory |
| FTS5 trigram, OR | 0.946 | 0.997 | 0.925 | 0.929 | up to 30 | 62 MB (3.2 x text) |
| FTS5 trigram, AND | 0.952 | 0.989 | 0.925 | 0.071 | up to 6 | same |
| FTS5 unicode61 + porter | 0.932 | 0.997 | 0.898 | 0.929 | up to 19 | 12.6 MB (0.65 x text) |

Readings: FTS5 trigram is within 0.03 of own BM25 on every class (heading -0.025 [-0.039, -0.012], symbol-name -0.010) and under the
100 ms budget, so **FTS5 trigram is the lexical store** and own BM25 stays a reference. unicode61 is 0.04 behind on heading and
symbol-name. grep trails by 0.15 on heading queries (phrases of several words) and is on par on identifiers (symbol-name -0.010):
the case for vectors rests on questions in words, not on names. Heading, symbol-doc and symbol-name quote their answer; their level
is high by construction, only the differences count. The purge probe was repeated inside the job with the same result as in section 3.
Not yet measured: every dense arm, hybrid, rerank, late interaction, the held-out split, and latency on a quiet machine.

**The paraphrase set** ([build and difficulty](measurements/2026-11-30-retrieval-paraphrase-set.md)): the quoting classes reward lexical search by
construction, so a second set describes the answer in other words (classes `heading-para`, `symbol-doc-para`, `behaviour`; written offline by model
calls, filtered by tf-idf overlap with the answer file, 255 to 350 dev queries per class, in the repository as data). Lexical hit@10 on it:
FTS5 trigram 0.78 / 0.63 / 0.37, unicode61 with porter 0.80 / 0.67 / 0.42, own BM25 0.75 / 0.55 / 0.33, grep 0.69 / 0.22 / 0.11
(heading-para / symbol-doc-para / behaviour). **The order of the two FTS5 tokenizers reverses** against the quoting set: with other word forms the
stemmer helps (+0.02 to +0.04). The statement "FTS5 trigram is the lexical store" therefore holds for identifiers and quoted phrases; for
questions in words unicode61 is as good or better and its index is a fifth of the size (12.6 MB against 62 MB). Both can sit in one file, and
the dense run decides what the lexical side must carry.

## Measured on the GPU (dense, hybrid, rerank, late arms; 2026-11-30)

Plan, all tables, stop rules and the held-out run: [2026-11-30-retrieval-dense-stages.md](measurements/2026-11-30-retrieval-dense-stages.md).
Set: 2,875 dev and 725 held-out queries over this repository at `3bbd2a90`; file-level MRR@10 per class, macro over the six
classes with enough queries.

| arm | dev macro | held-out macro | dev p50 / p95 ms |
|---|---|---|---|
| FTS5 trigram | 0.610 | 0.574 | 12 / 29 |
| own BM25 | 0.604 | 0.573 | 19 / 38 |
| Qwen3-Embedding-0.6B, dense | 0.491 | 0.468 | 35 / 68 |
| dense hybrid (RRF, router) | 0.657 | 0.631 | 58 / 103 |
| rerank on questions | 0.711 | 0.685 | 519 / 550 |
| LateOn-Code alone | 0.704 | 0.711 | 41 / 75 |
| LateOn-Code fused with both lexical sides, router (chosen) | 0.720 | 0.718 | 80 / 126 |

Findings: dense alone loses to lexical on quoted symbols and headings (0.48 and 0.49 against 0.71 to 0.89) and wins only the
behaviour questions; no fixed fusion weight keeps a hybrid at the lexical level on the quote classes, a query-shape router
does; a reranker over the top 30 chunks costs half a second and helps only questions; late interaction is the strongest
semantic arm in every class except symbol-name. Two defects of the harness surfaced and were fixed (chunks of up to 56,745
tokens from single JSON lines, now cut; VRAM held per arm).

## Open checks (nothing was run)

1. CORE-Bench model tables ([arXiv 2606.11864](https://arxiv.org/abs/2606.11864) v3): which embedders and rerankers lead on
   issue-to-edit localisation; only the abstract was read.
2. Training-data licences of LateOn-Code and the other code models: the weights of LateOn-Code and LateOn-Code-edge are Apache-2.0
   on their cards (pinned revisions); the training data (a distilled code set) was not reviewed.
3. Qwen3 tokenizer against the coder's tokenizer: one shared token count for chunking, or two?
4. (closed by the probe in section 3) FTS5 purge: `secure_delete=ON` plus `optimize` plus checkpoint; to repeat inside the
   yardstick job and on every SQLite version we ship; also try `automerge` or incremental `merge` instead of a full `optimize`
   for large indexes.
5. Smoke test of the dense arms on 120 files, CPU, 20 queries, while another job ran: encoding 969 chunks with Qwen3-Embedding-0.6B
   took 203 s (about 4.8 chunks/s), a query p50 of 96 to 106 ms, and 30 chunks through Qwen3-Reranker-0.6B 5.2 to 6.7 s per
   query; all arms ran end to end. A smoke test, not a measurement. Still open: CPU tokens/s of the 0.6B encoder on the Zen 5 CPU, alone and under coder load.
6. Behaviour of the Qwen3-Reranker prompt template without the open llama.cpp PR 20009 (our own route would define it).
