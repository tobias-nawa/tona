# retrieval: the yardstick of the search index (#48)

Compares retrieval arms on questions about this repository: where is the file that answers a query. A research tool: nothing
here ships. The vectors of the dense arms come from the reference implementations of the models; the product implementation of the
search index has to match them (AGENTS.md rule 3). Study: [research/73-search-index.md](../../research/73-search-index.md); plan and
results: [research/measurements/2026-11-30-retrieval-yardstick.md](../../research/measurements/2026-11-30-retrieval-yardstick.md).

| File | What |
|---|---|
| `make_queries.py` | generates the query set from git at one commit: commit subjects, doc comments of definitions, identifiers, Markdown headings; 20 % held out by hash |
| `paraphrase.py` | the paraphrase query set: samples items for offline writers, filters their queries by tf-idf overlap with the answer file, assembles `data/paraphrase-queries.jsonl` |
| `data/` | the paraphrase set and what it is made of: writer outputs (`out-r1.json`, `out-r2.json`), item lists, writer instructions, the filter report, the corpus commit (`commit.txt`) |
| `run_all.sh` | **one call on a fresh machine: venv, models, every arm, both query sets** (below) |
| `rcorpus.py` | the text files of a commit, cut into chunks by a token count (plain pieces by default, a model tokenizer for dense arms) |
| `rlexical.py` | arms in plain Python: `grep`, `grep-rare`, own BM25, SQLite FTS5 (trigram, unicode61) |
| `dense_arms.py` | `dense:`, `hybrid:`, `rerank:`, `late:` arms through sentence-transformers and transformers (venv below) |
| `evaluate.py` | runs arms, writes rankings and `summary.json` (hit@5, hit@10, MRR@10, nDCG@10, p50 and p95 per class, paired difference to a baseline) |
| `purge_probe.py` | does a deleted document leave bytes in an FTS5 index (#66) |
| `run_lexical.sh` | the recorded CPU-only run, for the queue |
| `test_retrieval.py` | tests of the tool (`python3 -m pytest bench/retrieval`) |

```sh
python3 bench/retrieval/make_queries.py --rev origin/main --out work/retrieval/queries.jsonl   # prints commit and sha256
python3 bench/retrieval/evaluate.py --arms grep,bm25,fts5-trigram --split dev --out work/retrieval/try
scripts/gpu_queue.py --kind cpu --label retrieval-lexical -- bench/retrieval/run_lexical.sh   # the recorded lexical run

bench/retrieval/venv.sh                       # work/venv-retrieval: pinned torch (CUDA build with nvidia-smi, else CPU), transformers, sentence-transformers
HF_HOME=work/hf-cache work/venv-retrieval/bin/python bench/retrieval/evaluate.py \
    --arms dense:qwen3-0.6b,hybrid:qwen3-0.6b,rerank:qwen3-0.6b:qwen3-0.6b,late:lateon-edge --split dev --out work/retrieval/dense

bench/retrieval/run_all.sh                    # a fresh VM: clone, then this one call (about 12 GB of models, GPU recommended)
ARMS=bm25,dense:qwen3-0.6b bench/retrieval/run_all.sh    # a subset
python3 bench/retrieval/paraphrase.py assemble --rev "$(cat bench/retrieval/data/commit.txt)" --raw bench/retrieval/data --out /tmp/x   # rebuild the set from the data
```

`run_all.sh` writes `work/retrieval/<date>-stage<N>/ (or -stageall)`: `dev-all.summary.json` (every arm, every class, paired difference to `fts5-trigram`),
the quiet check before and after, `hw.md`, `freeze.txt` (package versions) and the logs. An arm that fails to build (a model that needs another
library version) is listed under `_errors` in the summary and does not stop the others. All files stay under `work/`.

Two query sets: the quoting set from `make_queries.py` (classes below) and the paraphrase set in `data/` (`heading-para`,
`symbol-doc-para`, `behaviour`: the answer described in other words; plan and difficulty in
[research/measurements/2026-11-30-retrieval-paraphrase-set.md](../../research/measurements/2026-11-30-retrieval-paraphrase-set.md)).
Both are pinned to the corpus commit in `data/commit.txt`; pass that commit as `--rev`.

Query classes of the quoting set: `commit` (files a commit changed), `symbol-doc` and `symbol-name` (file that defines a function, struct or class),
`heading` (file that holds a Markdown heading). The last three quote their answer; `overlap` in every query says how much. Report
the classes apart and compare arms by their paired difference. `--paraphrases FILE` (JSON, query id to text) replaces query texts
without changing ids.

Arm names for `--arms`: `grep`, `grep-rare`, `bm25`, `fts5-trigram`, `fts5-trigram-and`, `fts5-unicode61`,
`dense:<model>[+dim=N][+int8]`, `hybrid:<model>[+dim=N][+int8][+lex=bm25]` (lexical half: FTS5 trigram, or own BM25), `rerank:<model>:<reranker>`, `late:<model>`; models in
`dense_arms.py` (`MODELS`), each pinned to a revision of its Hugging Face repository. Vectors are cached in `work/retrieval/cache`.
Size and test conditions of every run: the measurement file. Model files and the venv stay under `work/` (large, never `/tmp`).
`--max-files N --limit M` runs a smoke test of a new arm on a few files; its numbers are not results.
