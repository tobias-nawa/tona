# 74: The semantic arm of the search index: runtime, size, latency, cost

Proposal for stage 2 of #48, a follow-up of [73-search-index.md](73-search-index.md). No code, no new run: the quality and GPU numbers are
the measured ones of [2026-11-30-retrieval-dense-stages.md](measurements/2026-11-30-retrieval-dense-stages.md); the lexical numbers are
`measurements/2026-11-30-search-lexical-latency.md` (pull request 139, linked once it is on main). Marks as in 73: **[V]** page opened on 2026-11-30,
**[M]** measured here, **[E]** own estimate with the arithmetic, **Unchecked** = to settle before a release.

## Decision for Tobias

| | Option A: sidecar `tona-embed` on the CPU, index in the app | Option B: inside the engine (own encoder, GPU build at idle, CPU query) |
|---|---|---|
| Runs | separate sandboxed process like `tona-parse`; ONNX Runtime with the authors' ONNX files; int8 MaxSim kernel (AVX-512) in the sidecar | new model in `engine/` (ModernBERT forward, HIP kernels for the build, CPU path for the query); `/v1/search` route |
| Notes search without the engine | works (as today) | **does not**: the engine must run |
| GPU | none | build only with the coder stopped; a query on the GPU is excluded (megakernel waits on the CPU, [AGENTS.md](../AGENTS.md#backend-safety)) |
| New dependency | ONNX Runtime (MIT, **Unchecked**: pin, size, licence text) | none |
| Index build, 10,000 chunks | CPU, background: LateOn-Code-edge about 3 min, LateOn-Code about 18 min [E] | GPU at idle: LateOn-Code about 26 s [M-derived: 79 s for 30,780 chunks]; CPU fallback as A |
| Reference for rule 3 | the model authors' ONNX and PyLate (cosine, top-1) | Hugging Face model; llama.cpp is not a reference yet (below) |
| Reference backend | untouched | new arch isolated behind the registry; the shared route code must not slow the reference |

**Recommendation: A.** The search must work for notes without the engine, must never touch the GPU while the coder runs, and `tona-parse` already
shows the process pattern. B's one real gain, the GPU build, is an accelerator that can be added later behind the same index format; start
B's encoder work only if the CPU build time of A (about 3 min per 10,000 chunks with the edge model) proves too slow in use.
**Model: LateOn-Code-edge as default** (17M, 48-d, macro MRR@10 0.691 alone, 0.671 fused before tuning against 0.686 for the large model; index 118 MB per 10,000 chunks), **LateOn-Code
(149M, 128-d, 0.704 alone, 0.720 fused tuned, 316 MB) as the option on the 64 GB class**: the gap is 0.013 macro alone and 0.015 fused, but 0.077 on `behaviour`
(0.419 against 0.496), the class where vectors earn their cost. Both Apache-2.0 on their cards [V].

## Model, licence

| | LateOn-Code-edge | LateOn-Code |
|---|---|---|
| Parameters, base | 17M, Ettin-17M [V] | 149M ModernBERT-base [V card table; the vendor blog says 130M: not reconciled] |
| Per token | 48-d | 128-d (linear 768 to 128, no bias, MaxSim) [V] |
| Licence | Apache-2.0 [V] | Apache-2.0 [V] |
| Formats | safetensors, ONNX [V]; int8 file sizes not listed | safetensors, ONNX [V] |
| MTEB Code v1 | 66.64 [V] | 74.12 [V] |
| Training data | CoRNStack, CoIR sets, a distilled code set [V]; **licences not stated: Unchecked** | same |

The weights are licensed; the training data is not stated on either card. Before an offer the data licences are checked (rule of
[73](73-search-index.md#open-checks-nothing-was-run) open check 2); a grey result removes the model, not the design.

## Index size per 10,000 chunks (256-token chunks average 247 vectors [M], 2.47 M vectors)

| | float16 | int8 | pooled or pruned |
|---|---|---|---|
| LateOn-Code (128-d) | 631 MB | **316 MB** | unmeasured |
| LateOn-Code-edge (48-d) | 236 MB | **118 MB** | unmeasured |
| lexical SQLite file (both FTS5 tables, chunk text) | | **58 MB** [M] | |

Repository-sized corpus (33,619 chunks): 1.06 GB (LateOn-Code) or 0.40 GB (edge) at int8. Pooling halves an index at equal quality and degrades more
gracefully than pruning ([arXiv 2603.22434](https://arxiv.org/abs/2603.22434) [V abstract via search summary]; pruning:
[arXiv 2603.09933](https://arxiv.org/abs/2603.09933); fixed-size document encodings: [ConstBERT, arXiv 2504.01818](https://arxiv.org/abs/2504.01818)): a stage-3 option, not measured.
Embeddings leak text: a delete zeroes the vectors and the purge rule of the lexical index applies to the vector file.

## Latency, with the arithmetic (query of 20 tokens, 8 threads, int8, Zen 5; none of it measured on this CPU)

| Step | Arithmetic | LateOn-Code | LateOn-Code-edge |
|---|---|---|---|
| Encode the query | 2 x non-embedding params x 20 tokens: 2 x 110M x 20 = 4.4 GFLOP (edge at most 2 x 17M x 20 = 0.7 GFLOP); at 0.2 to 0.5 TOPS effective, plus 3 ms for tokenizing and the runtime call | 12 to 25 ms | 3 to 5 ms |
| MaxSim scan, exhaustive | 20 x 2.47 M x 128 = 6.3 G MAC (edge 20 x 2.47 M x 48 = 2.4 G MAC); at 60 GMAC/s per core (VNNI, assumed): 105 ms on one core, 13 ms on 8; the read of 316 MB at 50 GB/s is 6 ms, so compute-bound | 13 ms | 5 ms |
| Fusion and chunk fetch | RRF over three lists, one SQL fetch | 2 ms | 2 ms |
| **Semantic side** | encode + scan + fusion | **about 30 to 40 ms** | **about 10 to 12 ms** |
| **Fused query** | max(lexical p95 45 ms [M, quiet CPU job], semantic side), arms run in parallel | **about 50 ms p95** | **about 50 ms p95** |

Budget p95 under 100 ms holds at 10,000 chunks without load. Two risks: with the coder decoding, half the cores are free (scan and encode
double: LateOn-Code about 80 ms), and at 33,000 chunks the exhaustive scan of LateOn-Code is 44 ms on 8 cores; above about 30,000 chunks a
centroid stage is needed (PLAID, WARP: [arXiv 2501.17788](https://arxiv.org/abs/2501.17788), single-threaded CPU, 41 x faster than the XTR reference and 3 x faster than PLAID, SIGIR 2025 [V]).
Reference on a GPU, Python harness [M]: late alone p50 41 ms, p95 75 to 110 ms; fused p50 80 ms, p95 125 ms.

## RAM and VRAM against the coder on 16 GB VRAM

| | Option A | Option B |
|---|---|---|
| VRAM | 0 | 0 at query time; build: 0.3 GB weights (149M, float16) plus activations, **only with the coder stopped** (the expert slots take all free VRAM minus a 1,024 MB desktop reserve, [how-it-works.md](../docs/how-it-works.md#how-the-engine-uses-ram-and-vram)) |
| RAM, model | edge about 0.02 GB, LateOn-Code about 0.15 GB at int8, plus runtime working memory about 0.3 GB [E] | the same inside the engine's budget (`budget.h`) |
| RAM, index (page cache, evictable) | 0.12 or 0.32 GB per 10,000 chunks | same |
| Against the 64 GB class | 25.15 GB experts pinned; a 1 GB index is 1.6 % of the RAM | same |
| Against the 32 GB class | experts are served from the page cache: index pages compete with them, so the edge model only | same |
| CPU | the scan and the encoder take cores from the coder's expert misses: **Unchecked**, measure with the coder decoding | same |

## How it plugs into the arm interface (`app/internal/index`)

`index.Arm` already exists: `Rank(query, kinds, limit) []int64` returns chunk ids, best first; `SetSemantic` registers it, and `QueryShape` (router:
a leading question word or a trailing `?`) decides when it joins the fusion. The sidecar arm sends the query text, gets chunk ids back and returns them.
Vectors are keyed by `chunks.id`; the syncer hands every new or changed chunk (content hash) to the sidecar and every deleted id to its zeroing path.
Fusion: lookups stay lexical (the router); questions fuse late interaction with both lexical lists, lexical weight 0.1 on that branch (the setting chosen on dev:
`lhybrid:lateon+lex=both+route=6+qw=0.1`, macro 0.720 dev, 0.718 held out). The weights are new code in `fuse`; the interface does not change.

## What the research found

| Item | State | Source |
|---|---|---|
| ColGREP / NextPlaid: the same design, Apache-2.0, Rust: Tree-sitter units, LateOn-Code-edge int8 on ONNX Runtime (CPU), memory-mapped quantized PLAID index, SQLite metadata, FTS5 trigram plus RRF, incremental by content hash; ColGREP wins 70 % of 135 questions against plain grep (one judge model, vendor) | adopt the design; the sidecar could embed NextPlaid instead of a flat scan (fallback above 30,000 chunks); no number for index size per document given; no Windows build named | [V](https://lightonai.github.io/next-plaid), [blog](https://blog.lighton.ai/blog-posts/lateon-code-colgrep-lighton-unveils-state-of-the-art-code-retrieval-models-and-code-search-tooling-1) |
| NextPlaid CPU search at 8,674 to 522,931 documents: P95 235 to 455 ms including encoding (GTE-ModernColBERT-v1, int8 ONNX) | the CPU engine is slower than our exhaustive scan at 10,000 chunks | [V](https://lightonai.github.io/next-plaid) |
| llama.cpp: per-token ColBERT output with `--pooling none` and a separate output width for LFM2-ColBERT | merged 2026-01-05, PR 18607 | [V](https://github.com/ggml-org/llama.cpp/pull/18607) |
| llama.cpp: the Dense projection of ColBERT models on BERT and ModernBERT (GTE-ModernColBERT-v1, cosine 0.99998 against Hugging Face) | **open**, PR 24435, no review yet; LateOn-Code is not covered by a merged path | [V](https://github.com/ggml-org/llama.cpp/pull/24435) |
| llama.cpp: ModernBERT reranker gives nondeterministic, wrong scores on Vulkan (RADV gfx1036, our iGPU) | open issue 33338 | [V](https://github.com/ggml-org/llama.cpp/issues/33338) |
| Go binding of ONNX Runtime (cgo, MIT) | exists; the sidecar needs none | [V](https://github.com/yalue/onnxruntime_go) |

## Open checks before a build

1. Training-data licences of both models (Unchecked); Ettin-17M and ONNX Runtime licence texts and pins; the size of the ONNX Runtime library on each target (Unchecked).
2. CPU timing of the two query steps and of the build on the Zen 5 CPU, alone and with the coder decoding: one measurement file with a plan first, before the choice of A is final.
3. int8 quality: the yardstick runs the float models; the int8 ONNX files need the same run (cosine and top-1 against float, then MRR@10).
4. Whether the 0.077 gain on `behaviour` of LateOn-Code over the edge model is seen on real notes queries; the router rule is fitted to this repository's questions.

## Licence check of the two models (2026-11-30, cards and papers opened; the first open check)

Rule applied: [licence-policy.md](../docs/contribute/licence-policy.md#4-models-the-installer-offers-or-downloads): a licence that is not stated blocks, and for derivatives the
strictest licence of the chain applies. The coordinator's rule for this check: a grey result drops the model.

| Link of the chain | Licence on its card | What the card or paper says about its data |
|---|---|---|
| Ettin-17M (`jhu-clsp/ettin-encoder-17m`) | MIT [V] | about 2T tokens (DCLM, Dolma v1.7, code and others); data licences not stated |
| mxbai-edge-colbert-v0-17m, built on Ettin-17M | Apache-2.0 [V] | the paper ([arXiv 2510.14880](https://arxiv.org/abs/2510.14880) [V html]): pre-training on nomic-embed-unsupervised-data, bge-m3-data and CoRNStack; distillation from the teacher StellaV5 1.5B on queries and passages including text generated by Gemini 2.0 Flash; ColBERT training on MS MARCO scored by the BGE-Gemma2 reranker; no data licence is stated |
| LateOn-Code-edge-pretrain, from mxbai-edge-colbert-v0-17m | Apache-2.0 [V] | six CoRNStack subsets; no data licence stated |
| **LateOn-Code-edge** | Apache-2.0 [V] | fine-tuned on `lightonai/nv-embed-supervised-distill-dedup-code`: Apache-2.0 tag, built from the CoIR training sets (apps, synthetic text2sql, cosqa, codefeedback, stackoverflowqa, codetrans, CodeSearchNet), hard negatives mined with gte-modernbert-base; the licences of those sets are not stated on the card |
| `lightonai/LateOn-v0`, the base of LateOn-Code | page returns 401 (not public) | the card of LateOn-Code names it as base and calls its parent `LateOn` unreleased |
| **LateOn-Code** | Apache-2.0 [V] | CoRNStack and the same CoIR sets; **the chain is not verifiable: base unreleased** |
| CoRNStack (`lightonai/cornstack`, `nomic-ai/cornstack-*`) | Apache-2.0 tag | text-code pairs from the deduplicated Stack v2; no licence filtering of the code is described |
| CoIR-Retrieval sets (stackoverflow-qa, codetrans-contest, codefeedback-mt) | no licence on the page | upstream sources not named on the page |

Findings: no non-commercial or research-only component and no distillation from a model with use restrictions was found in the code models' own training; the edge chain
upstream (mxbai) trains on MS MARCO and distils from a Gemma-based reranker's scores and Gemini-written text, whose terms were not read; LateOn-Code rests on an unreleased base.
Result under the rule: **grey for both**; LateOn-Code is blocked outright until `LateOn-v0` or `LateOn` is published with a licence. The weights carry Apache-2.0 on every card,
which is all that [licence-policy.md](../docs/contribute/licence-policy.md) tests for the coder models too; the unstated data licences are shared by nearly every code retriever
(Qwen3-Embedding states none either). The decision is the maintainer's.

## ONNX Runtime (the dependency of option A)

PyPI metadata ([V](https://pypi.org/project/onnxruntime), JSON API read 2026-11-30): newest release **1.32.0** (2026-11-13), licence MIT. CPU wheels with the runtime library inside: Linux x86-64
27.8 MB, Linux aarch64 23.2 MB, macOS arm64 22.5 MB, Windows x64 16.7 MB, Windows arm64 16.0 MB (Python 3.12 wheels; sha256 in the JSON). The GitHub release page and
the native C-API archives could not be opened from here (404 on the tool): **Unchecked**: native archive names, sizes and hashes; whether the licence text and third-party notices ship in the archive.
Pin candidates: the C-API archive of the chosen release with its sha256, or the extracted library of the wheel with the wheel's sha256. No macOS x86-64 wheel is listed for 1.32.0.

## Measured on the CPU (stage 2, 2026-11-30; plan and tables: [2026-11-30-search-semantic-cpu.md](measurements/2026-11-30-search-semantic-cpu.md))

The estimates of the latency table above were too pessimistic; LateOn-Code-edge on the Zen 5 CPU, ONNX Runtime 1.32.0, machine loaded by other work (upper bounds):

| Step | Estimated | Measured |
|---|---|---|
| Query encoder (22 tokens, batch 1, 4 to 8 threads, float file) | 3 to 5 ms | p50 0.65 ms, p95 1.0 ms |
| MaxSim scan, 10,000 chunks (1.97 M vectors), 8 threads, int8 AVX-512 VNNI | 5 ms | p50 1.8 ms, p95 3.3 ms (1 thread: 11.8 ms; 30,558 chunks, 16 threads: p95 6 ms) |
| Build, 10,000 chunks, 16 threads | 170 s | 47 s |
| Index size, 10,000 chunks | 118 MB | 102.6 MB (197 vectors per chunk, 52 bytes per vector) |

The **int8 ONNX model of the authors is dropped** (per-token cosine 0.956, macro MRR@10 0.634 against 0.6925): the sidecar uses the **float ONNX file** (68 MB, bit-for-bit the reference: cosine 1.0000000), with the stored vectors in int8 (no loss: 0.6925 against the reference 0.691).
The fused query on the CPU is therefore bound by the lexical arm (p95 about 45 ms), the semantic side adds under 10 ms. The run under coder load is still to be measured.

The GitHub release pages and API of microsoft/onnxruntime returned 404 on 2026-11-30; the pinned source is therefore the official PyPI wheel of onnxruntime 1.32.0 (sha256 per platform in [licenses.md](../docs/contribute/licenses.md)), and the sidecar takes the shared library from that wheel (#141).

## Implementation stages (option A)

Branch `feat/search-semantic`, from `origin/main` after the lexical index (#139). Each stage ends with its tests and a read.

| Stage | Content | Done when |
|---|---|---|
| 1 `tona-embed` | `app/embed`: tokenizer (own byte-level BPE, same ids as `tokenizers`), ONNX Runtime through the C API (`dlopen`; header vendored, library from the pinned PyPI wheel), encoder (prefix tokens, skip list, int8 per vector), vector store and AVX-512 VNNI MaxSim with a portable fallback, frame protocol | tokenizer parity on 70 texts, scan agrees with float MaxSim on the same vectors, vectors of 200 chunks equal the Python pipeline (cosine) |
| 2 app wiring | `index.vec` table with delete triggers (schema version 2), `internal/semantic` (client, `index.Arm`, builder), `engine.Client.Busy`, flags `--embed-bin`, `--embed-ort`, `--embed-model`; the builder encodes only while the engine is idle, 32 chunks per step | the first end-to-end question in the app returns a note that the lexical arms do not rank first; a deleted note leaves `index.db` including `-wal` |
| 3 sandbox | seccomp and Landlock of `tona-parse` for `tona-embed` after the model is loaded; the allow-list from `strace` of a full run; hostile-input tests (a chunk of 50,000 tokens, invalid UTF-8) | the integration test of `tona-parse` repeated for `tona-embed` |
| 4 packaging | `just embed`, `tools/get_model.py lateon-code-edge`, installer and unit files, CI job, status in the UI ("semantic search: 4,200 of 9,000 chunks") | `just test` runs the Go tests of the sidecar |
| 5 quality in the app | the yardstick through `tona-app` (the app's own chunker), fused with the lexical arms through the router | macro MRR@10 not below the Python stage result (0.691 alone, fused value of the dense stages) |

Elastic build (#116): `engine.Client.Busy` is true while a chat or agent stream is open and for 2 s after; the builder sleeps while it is true,
so the encoder (8 threads) never competes with a decode except for the batch already running. A query takes 4 search threads
(the encode of 22 tokens takes 0.7 ms): measured cost of the load beside the coder, [2026-11-30-search-semantic-cpu.md](measurements/2026-11-30-search-semantic-cpu.md).

**Thread rule (decision, measured beside the coder, [2026-11-30-search-semantic-cpu.md](measurements/2026-11-30-search-semantic-cpu.md)).** While the engine streams (`engine.Client.Busy`), a search scans with **2 threads**: an unpaced query loop on 2 threads costs the coder's decode 4.8 % (4 threads: 8.4 %), a paced one (one query per 250 ms, what typing produces) about 2 %. When the engine is idle, a search uses 4 threads. The build runs **only while the engine is idle** (a build on 1 thread costs the decode 4.4 %, on 4 threads 13.8 %), with 8 threads (as fast as 16). The base rate drifts by 2.5 % within a round, so the figures are good to about 1.3 percentage points.
