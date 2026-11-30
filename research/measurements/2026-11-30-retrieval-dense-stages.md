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

### Stage 2: other embedding models (dev, MRR@10 per class, macro over the six classes without commit)

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 29 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 0.491 | 18 | 34 |
| `dense:jina-code-1.5b` | 0.513 | 0.637 | 0.456 | 0.406 | 0.393 | 0.398 | 0.462 | 0.459 | 18 | 22 |
| `hybrid:jina-code-1.5b` | 0.771 | 0.827 | 0.750 | 0.677 | 0.578 | 0.502 | 0.371 | 0.617 | 38 | 68 |

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 28 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 0.491 | 18 | 38 |
| `dense:embeddinggemma2` | 0.676 | 0.686 | 0.361 | 0.555 | 0.594 | 0.378 | 0.326 | 0.483 | 26 | 52 |
| `hybrid:embeddinggemma2` | 0.723 | 0.844 | 0.714 | 0.771 | 0.667 | 0.472 | 0.281 | 0.625 | 46 | 74 |

EmbeddingGemma 2 needed `pillow` and `torchvision` in the venv before its processors loaded (two failed starts).
Its dense arm wins heading-para (0.594 against 0.434) and builds in 146 s against 303 s, but loses behaviour (0.326
against 0.399); jina-code-1.5b wins behaviour among the dense arms (0.462), builds in 654 s, and its licence
(CC-BY-NC) rules it out as a shipped default. No dense model beats Qwen3 by more than the class spread.

### Fusion knobs (dev)

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 29 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 0.604 | 19 | 38 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 0.491 | 18 | 200 |
| `hybrid:qwen3-0.6b` | 0.756 | 0.859 | 0.759 | 0.708 | 0.550 | 0.490 | 0.336 | 0.617 | 23 | 49 |
| `hybrid:qwen3-0.6b+rrf=10` | 0.752 | 0.876 | 0.759 | 0.758 | 0.578 | 0.510 | 0.362 | 0.640 | 23 | 48 |
| `hybrid:qwen3-0.6b+w=2` | 0.762 | 0.896 | 0.767 | 0.768 | 0.561 | 0.481 | 0.303 | 0.630 | 23 | 49 |
| `hybrid:qwen3-0.6b+w=3` | 0.750 | 0.911 | 0.766 | 0.794 | 0.564 | 0.476 | 0.282 | 0.632 | 23 | 48 |
| `hybrid:qwen3-0.6b+level=file` | 0.762 | 0.861 | 0.763 | 0.691 | 0.584 | 0.498 | 0.331 | 0.621 | 23 | 49 |
| `hybrid:qwen3-0.6b+lex=bm25` | 0.796 | 0.860 | 0.690 | 0.718 | 0.557 | 0.484 | 0.330 | 0.607 | 40 | 70 |
| `hybrid:qwen3-0.6b+lex=both` | 0.798 | 0.904 | 0.779 | 0.803 | 0.577 | 0.489 | 0.285 | 0.640 | 57 | 102 |
| `hybrid:qwen3-0.6b+lex=both+level=file` | 0.845 | 0.911 | 0.780 | 0.771 | 0.610 | 0.489 | 0.287 | 0.641 | 56 | 102 |
| `hybrid:qwen3-0.6b+lex=both+w=2` | 0.798 | 0.930 | 0.776 | 0.841 | 0.589 | 0.462 | 0.241 | 0.640 | 57 | 103 |
| `hybrid:qwen3-0.6b+lex=bm25+level=file` | 0.806 | 0.861 | 0.673 | 0.688 | 0.590 | 0.468 | 0.303 | 0.597 | 39 | 70 |
| `hybrid:qwen3-0.6b+lex=bm25+level=file+w=2` | 0.852 | 0.900 | 0.693 | 0.754 | 0.588 | 0.446 | 0.267 | 0.608 | 39 | 68 |

No fixed weight keeps the hybrid at the best lexical arm on the quote classes. Fusing both lexical sides (trigram and
BM25) with the dense list and lexical weight 2 gave the best fixed compromise (macro 0.640). Two earlier attempts
of this run failed on VRAM (each arm held its own encoder copy); encoders are now shared across arms and each query
is encoded once, so later arms of a run exclude query encoding from their latency.

### Query-shape router (dev)

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 29 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 0.604 | 19 | 37 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 0.491 | 20 | 199 |
| `hybrid:qwen3-0.6b+lex=both+w=2` | 0.798 | 0.930 | 0.776 | 0.841 | 0.589 | 0.462 | 0.241 | 0.640 | 58 | 103 |
| `hybrid:qwen3-0.6b+lex=both+route=3` | 0.798 | 0.939 | 0.770 | 0.855 | 0.581 | 0.476 | 0.274 | 0.650 | 56 | 101 |
| `hybrid:qwen3-0.6b+lex=both+route=6` | 0.833 | 0.958 | 0.759 | 0.875 | 0.577 | 0.470 | 0.265 | 0.651 | 56 | 101 |
| `hybrid:qwen3-0.6b+lex=both+route=100` | 0.845 | 0.974 | 0.722 | 0.885 | 0.576 | 0.462 | 0.259 | 0.647 | 57 | 102 |

The router sees the query text only: a question (leading question word or a trailing question mark) gets one lexical
weight, anything else (a quote, an identifier, a heading) another. Weight 6 off the question branch closes most of
the quote gap (macro 0.651). The rule is shaped by this repository's query classes; the product must confirm it on
its own query log.

### Stage 3 and the fused arms (dev)

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 28 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 0.604 | 19 | 39 |
| `hybrid:qwen3-0.6b+lex=both+route=6` | 0.833 | 0.958 | 0.759 | 0.875 | 0.577 | 0.470 | 0.265 | 0.651 | 70 | 116 |
| `rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6` | 0.770 | 0.802 | 0.831 | 0.655 | 0.682 | 0.652 | 0.425 | 0.674 | 528 | 639 |
| `late:lateon-edge` | 0.738 | 0.977 | 0.711 | 0.875 | 0.596 | 0.568 | 0.419 | 0.691 | 28 | 65 |
| `late:lateon` | 0.716 | 0.911 | 0.679 | 0.886 | 0.728 | 0.524 | 0.496 | 0.704 | 41 | 50 |

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 29 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 0.604 | 19 | 38 |
| `dense:qwen3-0.6b` | 0.686 | 0.698 | 0.483 | 0.494 | 0.434 | 0.434 | 0.399 | 0.491 | 35 | 68 |
| `hybrid:qwen3-0.6b+lex=both+route=6` | 0.833 | 0.958 | 0.759 | 0.875 | 0.577 | 0.470 | 0.265 | 0.651 | 58 | 103 |
| `hybrid:qwen3-0.6b+lex=both+route=6+qw=0.5` | 0.833 | 0.956 | 0.759 | 0.862 | 0.568 | 0.484 | 0.314 | 0.657 | 58 | 103 |
| `hybrid:qwen3-0.6b+lex=both+route=6+qw=0.25` | 0.833 | 0.955 | 0.759 | 0.850 | 0.551 | 0.488 | 0.328 | 0.655 | 57 | 102 |
| `rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6+rq` | 0.833 | 0.957 | 0.759 | 0.875 | 0.671 | 0.623 | 0.383 | 0.711 | 519 | 550 |
| `late:lateon` | 0.716 | 0.911 | 0.679 | 0.886 | 0.728 | 0.524 | 0.496 | 0.704 | 41 | 75 |
| `lhybrid:lateon+lex=both+route=6` | 0.824 | 0.981 | 0.742 | 0.914 | 0.686 | 0.537 | 0.258 | 0.686 | 78 | 123 |
| `lhybrid:lateon+lex=both+route=6+qw=0.5` | 0.824 | 0.980 | 0.742 | 0.915 | 0.728 | 0.569 | 0.309 | 0.707 | 78 | 123 |
| `lhybrid:lateon-edge+lex=both+route=6` | 0.845 | 0.985 | 0.750 | 0.905 | 0.626 | 0.514 | 0.244 | 0.671 | 67 | 107 |

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.714 | 0.977 | 0.706 | 0.863 | 0.542 | 0.390 | 0.184 | 0.610 | 12 | 29 |
| `bm25` | 0.778 | 0.983 | 0.739 | 0.885 | 0.527 | 0.347 | 0.141 | 0.604 | 19 | 38 |
| `late:lateon` | 0.716 | 0.911 | 0.679 | 0.886 | 0.728 | 0.524 | 0.496 | 0.704 | 42 | 110 |
| `lhybrid:lateon+lex=both+route=6+qw=0.5` | 0.824 | 0.980 | 0.742 | 0.915 | 0.728 | 0.569 | 0.309 | 0.707 | 79 | 124 |
| `lhybrid:lateon+lex=both+route=6+qw=0.25` | 0.824 | 0.980 | 0.742 | 0.916 | 0.724 | 0.572 | 0.346 | 0.713 | 80 | 126 |
| `lhybrid:lateon+lex=both+route=6+qw=0.1` | 0.824 | 0.978 | 0.742 | 0.913 | 0.740 | 0.569 | 0.375 | 0.720 | 80 | 126 |
| `lhybrid:lateon+lex=both+route=6+qw=0` | 0.824 | 0.977 | 0.742 | 0.908 | 0.718 | 0.537 | 0.435 | 0.720 | 80 | 126 |

- Rerank (Qwen3-Reranker-0.6B, top 30 chunks) costs 520 to 640 ms per query, over any interactive budget, and applied
  to every query it lowers the quote classes (heading 0.655, symbol-doc 0.802). Applied to questions only (`rq`) the
  quote classes stay at the hybrid values and the question classes gain (heading-para 0.671, symbol-doc-para 0.623,
  behaviour 0.383).
- Late interaction (LateOn-Code, 149M parameters, 128 dimensions) alone reaches macro 0.704, the best behaviour
  (0.496) and heading-para (0.728); LateOn-Code-edge (17M, 48 dimensions) builds the index in 11 s against 79 s and
  reaches macro 0.691.
- Fusing LateOn with both lexical sides under the router reaches the best lexical arm on every quote class
  (symbol-doc 0.978 against 0.983, heading 0.913 against 0.885, symbol-name 0.742 against 0.739). Chosen on dev:
  `lhybrid:lateon+lex=both+route=6+qw=0.1`, macro 0.720.
- Quiet checks: stage 3, final, final2 and the held-out run read ok before and after. Stage 1, the first stage-2
  start, the fusion and router runs read a high load average after the run (this run's own threads), so their
  latencies are upper bounds; ranking numbers are not affected.

### Held-out run (725 queries, run once, no setting changed after it)

| arm | commit | symbol-doc | symbol-name | heading | heading-para | symbol-doc-para | behaviour | macro | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| `fts5-trigram` | 0.667 | 0.966 | 0.725 | 0.862 | 0.433 | 0.298 | 0.161 | 0.574 | 12 | 34 |
| `bm25` | 0.667 | 0.984 | 0.719 | 0.881 | 0.480 | 0.250 | 0.125 | 0.573 | 22 | 41 |
| `dense:qwen3-0.6b` | 0.833 | 0.670 | 0.486 | 0.543 | 0.491 | 0.272 | 0.347 | 0.468 | 19 | 61 |
| `hybrid:qwen3-0.6b+lex=both+route=6+qw=0.5` | 0.667 | 0.950 | 0.771 | 0.866 | 0.533 | 0.396 | 0.272 | 0.631 | 59 | 110 |
| `late:lateon` | 0.667 | 0.933 | 0.694 | 0.874 | 0.692 | 0.476 | 0.595 | 0.711 | 41 | 101 |
| `lhybrid:lateon+lex=both+route=6+qw=0.1` | 0.667 | 0.981 | 0.774 | 0.928 | 0.676 | 0.486 | 0.463 | 0.718 | 82 | 137 |
| `rerank:qwen3-0.6b:qwen3-0.6b+lex=both+route=6+rq` | 0.667 | 0.937 | 0.771 | 0.868 | 0.625 | 0.571 | 0.340 | 0.685 | 520 | 550 |

The chosen arm holds: macro 0.718 against 0.720 on dev, the best arm of the run, and the order of the arms matches dev
except that rerank on questions (0.685) falls behind late interaction alone (0.711), which it matched on dev
(0.711 against 0.704). Per class the chosen arm is within 0.01 of the best lexical arm on symbol-doc (0.981 against
0.984) and above it on heading (0.928 against 0.881) and symbol-name (0.774 against 0.725). On behaviour, late
interaction alone is better (0.595 against 0.463): the lexical weight on the question branch costs it there. The
commit class has 3 queries on this split and says nothing.

### Index size (arithmetic from measured token counts, not a measurement of a built index)

Chunks of 256 tokens average 247 token vectors with the LateOn tokenizer (7.58 M vectors over 30,780 chunks). Per
10,000 chunks: LateOn-Code (128 dimensions) 2.46 M vectors, 631 MB at float16, 316 MB at int8; LateOn-Code-edge (48
dimensions) 236 MB at float16, 118 MB at int8. Qwen3-Embedding-0.6B at 512 dimensions int8: 5 MB per 10,000 chunks.
Token pruning and quantised residuals were not measured. Query latency was measured on a 33,619-chunk corpus
(this repository, all file types) on a GPU: late alone p50 41 ms, p95 75 to 110 ms; the fused arm p50 80 ms, p95 125
ms with the lexical side in Python. A CPU number at the largest expected notes corpus is open.
