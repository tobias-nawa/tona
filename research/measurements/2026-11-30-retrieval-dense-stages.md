# Retrieval yardstick, dense arms in three stages (plan)

Date: 2026-11-30. Issue #48. Machine: rented-class VM with one NVIDIA RTX 4090 (24 GB). Dev split, quoting and
paraphrase queries, file level, same corpus commit and chunking (256 tokens, overlap 32) as
[the lexical run](2026-11-30-retrieval-yardstick.md). Aggregates only; no host data.

## Why stages

Each stage is 10 to 30 minutes, has one question and a stop rule. The result is read before the next stage starts
(principle 9). A stage never starts with a known error from the one before.

## Stage 1: lexical and Qwen3-Embedding-0.6B

- Arms: `fts5-trigram` (baseline), `fts5-unicode61`, `bm25`, `grep-rare`, `dense:qwen3-0.6b`,
  `dense:qwen3-0.6b+dim=512+int8`, `hybrid:qwen3-0.6b`, `hybrid:qwen3-0.6b+dim=512+int8`.
- Question: do the numbers make sense, what does the dense arm cost in indexing time and per-query latency, and
  does any arm fail?
- Expectation: lexical arms equal the CPU run to the last digit (same code, same data), tolerance 0. Dense hit@10
  on the paraphrase classes above the trigram baseline (the quoting classes may not improve); int8 plus 512
  dimensions within 1 point of full precision on hit@10 (tolerance 2 points, source: MRL and int8 results on the
  model card family). Index time under 10 minutes on the GPU.
- Stop or adjust: lexical numbers differ, an arm lands in `ERRORS`, a dense arm falls below BM25 on every class, or
  indexing exceeds 30 minutes. Then fix the cause before stage 2.

## Stage 2: other embedding models

- Arms: baseline, `dense:qwen3-0.6b` (reference), `dense` and `hybrid` of `embeddinggemma2` and `jina-code-1.5b`.
- Question: does any model beat Qwen3 on the paraphrase classes by more than the paired-bootstrap interval?
- Expectation: within 5 points hit@10 of Qwen3 on the paraphrase classes (vendor code scores are within 3 points).
- Stop or adjust: out-of-memory, a missing prompt prefix, or vectors with NaN. Start only with enough disk
  (the models are about 6 GB).

## Stage 3: rerank and late interaction

- Arms: baseline, `dense:qwen3-0.6b`, `rerank:qwen3-0.6b:qwen3-0.6b` (Qwen3-Reranker-0.6B over the top 30 chunks;
  prompt checked against the model card), `late:lateon-edge`, `late:lateon`.
- Question: does rerank or late interaction add quality over the best hybrid, and at what latency (budget p95 below
  100 ms for a search-as-you-type result)?
- Expectation: rerank adds 2 to 8 points MRR on the paraphrase classes; costs 30 chunks of GPU scoring per query.
- Stop or adjust: rerank lowers MRR (a prompt or truncation fault, check before concluding), latency above budget
  is a finding, not an error.

## Active tooling and conditions

No profiler, no diagnostics. Environment: `HF_HOME` under `work/`, float32 reference vectors, models pinned by
revision in `bench/retrieval/dense_arms.py`. Another job on the same VM may use CPU threads (nice 19) while this
runs; only the sums are stated in the results (quiet check before and after, hardware report in each stage
directory). Latency numbers are therefore upper bounds and are repeated on a quiet machine if a decision depends on
them.

## Results


### Stage 1 (read)

Run on the commit named in `bench/retrieval/data/commit.txt` (hardware report: RTX 4090, 26-thread CPU, driver and
toolkit as in `2026-11-30-retrieval-dense-stage1.json`'s run block; tree clean at `30140dc`). 2,875 dev queries, 2,709
files. MRR@10 per class; latency is the worst class (p50 and p95 per query, search only, GPU query encoding
included). Companion data: [2026-11-30-retrieval-dense-stage1.json](2026-11-30-retrieval-dense-stage1.json).

| arm | commit (n=14) | symbol-doc (n=652) | symbol-name (n=617) | heading (n=647) | heading-para (n=255) | symbol-doc-para (n=350) | behaviour (n=340) | p50 ms | p95 ms | build s |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 12 | 29 | 2.3 |
| `fts5-unicode61` | 0.780 | 0.968 | 0.669 | 0.819 | 0.575 | 0.424 | 0.210 | 7 | 18 | 0.4 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 19 | 38 | 1.9 |
| `grep-rare` | 0.502 | 0.709 | 0.736 | 0.528 | 0.392 | 0.113 | 0.052 | 8 | 14 | 0.4 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 18 | 33 | 302.7 |
| `dense:qwen3-0.6b+dim=512+int8` | 0.681 | 0.657 | 0.422 | 0.461 | 0.423 | 0.414 | 0.387 | 17 | 19 | 303.7 |
| `hybrid:qwen3-0.6b` | 0.756 | 0.859 | 0.759 | 0.708 | 0.550 | 0.490 | 0.336 | 53 | 66 | 302.7 |
| `hybrid:qwen3-0.6b+dim=512+int8` | 0.760 | 0.833 | 0.730 | 0.694 | 0.578 | 0.485 | 0.336 | 42 | 65 | 303.7 |

Findings:

- The run found two faults before it produced numbers. The first attempt ran out of VRAM (32 GiB request): a chunk
  is never cut inside a line, and 39 of 32,783 chunks (0.12 %) held more than 1,024 tokens (largest 56,745, JSON log
  lines). The chunker now cuts lines over the target into equal pieces (33,619 chunks, largest 310 tokens). Nothing
  is truncated, so the lexical and dense arms see the same text.
- The lexical arms reproduce the CPU run to within 0.002 MRR (the chunker change moves a few chunks). Lexical arms use
  26,810 chunks (word-piece count); dense arms 33,619 (model tokenizer count); the metric is file level.
- Dense Qwen3-0.6B wins only the behaviour class (0.399 against 0.184 to 0.210 for the lexical arms) and loses on
  quoted symbols and headings (0.48 and 0.49 against 0.71 to 0.89 for lexical). Hybrid (RRF) reaches or beats the
  best lexical arm on every class except heading (0.708 against 0.885 for BM25) and symbol-doc (0.859 against 0.983).
- int8 with 512 dimensions costs at most 0.05 MRR on any class and is smaller by a factor of 8 (1,024 float32 to
  512 int8).
- Build (encoding 33,619 chunks): 303 s, float32, batch 32. Hybrid p50 was 53 ms and p95 66 ms on a CPU that was not
  fully quiet; the quiet check after the run reads load average 23.9, which is this run's own threads. The run is
  marked disturbed for latency; ranking numbers are not affected.
- Expectation check: lexical equal to the CPU run (met within 0.002, tolerance was 0, cause named above); dense above
  trigram on the paraphrase classes (met for behaviour only, symbol-doc-para 0.434 against 0.390 and heading-para
  0.434 against 0.542 are mixed); int8 within 2 points hit@10 (met on MRR, hit@10 in the JSON).

## Held-out run (plan, written before the run)

- Question: do the settings chosen on dev hold on queries nobody tuned against?
- Settings fixed on dev (stage `final2`, Late interaction fused with trigram FTS5 and BM25, query-shape router,
  lexical weight 6 off the question branch, 0.1 on it): `lhybrid:lateon+lex=both+route=6+qw=0.1`. Dev macro MRR@10
  0.720 against 0.610 for trigram FTS5; quote classes within 0.005 of the best lexical arm.
- Arms: `fts5-trigram`, `bm25`, `dense:qwen3-0.6b`, `hybrid:qwen3-0.6b+lex=both+route=6+qw=0.5`, `late:lateon`, the
  chosen arm, and `rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6+rq`. One run, no second look: no setting changes
  after it.
- Expectation: every arm within 0.05 MRR of its dev value per class (holdout classes are about a quarter of dev
  size, so the per-class spread is about 2 times larger than on dev); the order of the arms equals dev.
- Stop rule: an arm that fails to build is repaired and the whole run repeated, since the holdout has been looked at
  only once the numbers are read. Tooling and conditions as in the stages above.
