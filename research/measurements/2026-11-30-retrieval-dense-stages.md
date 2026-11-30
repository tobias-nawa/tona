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

Filled in per stage below after each read.
