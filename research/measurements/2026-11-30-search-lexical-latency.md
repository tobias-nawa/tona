# Search index, lexical path: latency on 10,000 chunks (plan, then results)

Study: [73-search-index.md](../73-search-index.md), #48. Stage 1 of the index in tona-app (`app/internal/index`): two FTS5 tables
(trigram, porter) fused by reciprocal rank. This file measures the budget set in the study: p95 under 100 ms for the lexical path as typed.

## Plan (written before the run)

**Question and decision.** Does the lexical path of the app index (Go, `modernc.org/sqlite` 3.54.1, in process) stay under p95 100 ms on
10,000 chunks, in every query class? If a class is over, the arms are timed one by one before anything is changed; if all are under, the
stage is accepted and the semantic arm is built against this budget.

**Scope.**
- Corpus: the Markdown files tracked in this repository (`git ls-files '*.md'`, at most 256 KB each), chunked by `NoteChunks` (heading
  blocks, at most 1,500 runes), indexed as notes until 10,000 chunks are reached.
- Queries (fixed seed, 200 per class, the same in every round): `heading` (a heading text as typed), `words` (three consecutive words
  of a chunk), `ident` (a token with `_` or `.`), `typed` (a prefix of 3 or more letters of a word, as the field holds it mid-word),
  `short` (a two-letter word and a word).
- 5 rounds of all classes in one process (round 1 includes cold caches and is reported on its own), through `Index.Search` with
  `Limit: 5` per kind. HTTP, JSON and the debounce are not in the number; they add to it in the app.
- Maintenance, 3 times on the full index: saving one page (replace of its chunks, then the purge the sync runs after a pass) and
  deleting one page (remove with purge).
- Run: `TONA_SEARCH_BENCH=<repo> scripts/go.sh -C app test -count=1 -run Latency -v ./internal/index`. One CPU core is the worker; no GPU.
  Expected duration under one minute.

**Expectation.** Yardstick (Python `sqlite3`, 26,341 chunks): trigram p95 up to 30 ms, porter up to 19 ms. Here the corpus is 2.6 times
smaller, two arms run per query, a third query fetches the chunks, and the pure-Go SQLite is usually 1.5 to 3 times slower than the C one.
Expected p95 per class: 10 to 40 ms; tolerance: anything under 100 ms passes, anything over 60 ms is a finding. `short` (contains path
over the table) is expected to be the slowest class. Purge after a save: unknown (the study names only that `optimize` grows with the
index); a guess of 50 to 400 ms. If the purge exceeds 1 s, the sync must not run it after every save.

**Active tooling.** None: no profiler, no tracing, no `TONA_*` variable. `secure_delete` is on (it is part of the product).

**Test conditions** (`tools/hw_report.py`, `tools/quiet_check.py` before and after) are in the sections below.

## Results (2026-11-30, `7d0afda1` plus the index, dirty tree)

### Test conditions (`tools/hw_report.py`)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.62 GiB held by others before the run, 7 % busy before the run
- RAM: 60.5 GiB, 49.1 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 7.6, 12.53, 9.47
- CPU use by other programs over 0.5 s: 1.9 % of all threads, swap in use 5.84 GiB
- sandbox: no

Quiet check before: warning (1.6 GiB of VRAM held by others, the system was swapping 1 to 3 pages per second); after: the same
warnings, DISTURBED by the tool's verdict. The run is CPU only, one thread; the load average was 10 to 14 from other work on the
machine, so the numbers are an upper bound for a quiet machine. The spread over the five rounds is under 5 % in every class.

Corpus: 10,000 chunks of 1,499 tracked text files (`.md`, `.py`, `.go`, `.cpp`, `.h`, `.hip`, `.cu`, `.sh`, `.toml`, `.yml`), indexed in
3.6 s; database 58 MB (5.8 KB per chunk, trigram and porter tables and the chunk text together), 62 MB after the maintenance runs.

| class | p50 ms (5 rounds) | p95 ms (5 rounds) | max ms |
|---|---|---|---|
| heading | 12.1 to 13.0 | 61.5 to 63.4 | up to 87 |
| words | 6.0 to 6.2 | 17.8 to 18.3 | up to 27 |
| ident | 1.9 to 2.1 | 6.5 to 6.7 | up to 21 |
| typed | 3.7 to 3.9 | 10.5 to 10.6 | up to 22 |
| short | 7.0 to 7.3 | 30.3 to 31.4 | up to 41 |

Reading, against the plan:

- All classes are under the budget of p95 100 ms; `ident`, `typed`, `words` and `short` are within the expectation (10 to 40 ms).
  `heading` is the finding: the p95 sits at the 60 ms line of the plan. Cause, measured by timing the arms apart: the trigram arm over
  headings of 12 to 20 words (a pasted sentence), whose common words match most chunks and whose bm25 ranking costs 80 to 120 ms; the
  porter arm needs 15 ms at p95. First run of this stage had heading p95 at 82 ms; two changes brought it to 62 ms: the OR list of an arm
  is skipped when the AND list already has 20 chunks, and the trigram arm keeps the six longest words of a query. Both are
  recall trade-offs for very long queries, set before the quality part of the yardstick can judge them; they are named in `search.go`.
- A save of one page costs 1 to 3 ms for the replace and 230 to 345 ms for the purge (merge of both FTS tables and a WAL truncate);
  it grows with the index (230 ms at 6,500 chunks, 340 ms at 10,000). The expectation (50 to 400 ms) held, but 340 ms is too much to pay
  after every save in the path of a search. Decision: the search after a save runs the sync without the purge; the timer pass
  (every 30 s) and the close purge the edits. A delete still purges at once (346 ms), as the study asks.
- Not measured here: HTTP and JSON (they add under 1 ms locally), the first sync of a large notes folder (indexing 10,000 chunks took
  3.6 s), and the semantic arm (next stage).

## Plan 2 (written before the run): what the two latency shortcuts cost in ranking

**Question and decision.** The first run kept the p95 of the `heading` class under 100 ms with two shortcuts in `search.go`: an arm skips its OR
list when its AND list already has 20 chunks, and the trigram arm keeps only the six longest words of a query. Both change the ranking.
Decision rule (set before the run): a shortcut stays if the 95 % bootstrap interval of the paired MRR@10 difference to the run without it
contains zero in every class (the interval is the spread of the class), or its mean difference is above -0.005; otherwise it is dropped or
its limit raised.

**Scope.** `app/internal/index` `TestYardstick`: the yardstick of `bench/retrieval` at commit `3bbd2a90` (`rcorpus.load_corpus`: 2,709 text files; queries
from `make_queries.py --rev 3bbd2a90`, plus `data/paraphrase-queries.jsonl`; dev split only: 652 symbol-doc, 647 heading, 617 symbol-name, 14 commit,
and the three paraphrase classes). Each file is one source, chunked by `NoteChunks` (heading blocks or windows of 1,500 characters; the chunking of
the Python arms was 256 pieces, so absolute numbers differ from the table of research/73; only the differences between variants count). Variants:
`none` (both shortcuts off), `skip-or-at-20`, `six-longest`, `both` (the product setting). File-level MRR@10 and hit@10 from `Index.Search` with
`Limit: 10`; paired bootstrap (1,000 resamples, fixed seed) of the difference to `none` per class; latency p50 and p95 over 3 rounds per variant.
Rankings are deterministic, so the quality numbers come from round 1. One CPU thread; about 10 minutes. No GPU.

**Expectation.** The shortcuts only drop low-ranked chunks, so MRR@10 differences within 0.01 (within the interval of zero) in the quoting classes; the
paraphrase classes (more words per query, fewer exact matches) are where a lost OR list could show: up to -0.02. Latency: `none` has the heading-like
classes at p95 above 80 ms on this larger corpus (30,000 chunks), `both` below 60 ms.

**Active tooling.** None. Conditions: as above; the machine is shared with other work (load 10 to 14).

### Plan 3 (written after the first yardstick run, before the second)

The first run (results below) showed: `skip-or-at-20` changes no ranking and no measurable time, so it is removed from the code; `six-longest` costs
`behaviour` -0.0136 MRR@10 with an interval that excludes zero, which fails the rule of Plan 2. Second run: `none`, 8, 10 and 6 longest words, 1 timing round each
(the first run's three rounds agreed), same corpus, queries, split and bootstrap. Expectation: the cost of the cap shrinks with its size (8: about
-0.006, 10: about -0.003); time grows with it. Rule: the largest cap whose `behaviour` interval contains zero or whose mean is above -0.005, if its
p95 for the yardstick's long queries is better than `none`; else no cap.

## Results 2: ranking cost of the shortcuts (yardstick, 2026-11-30, same disturbed machine)

Corpus 2,709 files, 17,995 chunks (chunks of 1,500 characters, heading blocks for Markdown: fewer and larger than the 256-piece chunks of the Python
arms, so the absolute MRR differs from research/73; here symbol-name 0.712, heading 0.922, symbol-doc 0.835, behaviour 0.092). Dev split, file-level
MRR@10, difference to the run without any cap with the 95 % bootstrap interval of the paired difference. Two runs of the test (run 1: variants `none`,
`skip-or-at-20`, `six-longest`, `both` with 3 timing rounds; run 2: `none`, 6, 8, 10 longest words with 1 round); the rankings of the two runs agree.

| shortcut | behaviour | heading-para | symbol-doc-para | heading | symbol-doc | symbol-name, commit |
|---|---|---|---|---|---|---|
| skip the OR list at 20 AND chunks | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 6 longest words | -0.0136 [-0.0246, -0.0033] | -0.0100 [-0.0343, +0.0155] | -0.0056 [-0.0190, +0.0066] | -0.0023 [-0.0062, +0.0008] | -0.0009 | 0 |
| 8 longest words | -0.0029 [-0.0100, +0.0043] | +0.0037 [-0.0143, +0.0248] | -0.0006 [-0.0108, +0.0094] | -0.0008 [-0.0023, 0.0000] | 0 | 0 |
| 10 longest words | -0.0010 [-0.0022, 0.0000] | -0.0044 [-0.0133, +0.0007] | -0.0002 [-0.0037, +0.0039] | 0 | 0 | 0 |

Time on these queries, which are long (sentences of 10 to 30 words, not what is typed): p95 in ms without a cap / 10 / 8 / 6 longest words: behaviour
163 / 149 / 134 / 117, heading 169 / 150 / 145 / 124, symbol-doc 223 / 201 / 193 / 170, heading-para 173 / 151 / 139 / 138. symbol-name (one word): p95 4 to 7 ms.
Short queries are not touched by the cap (it only acts above its number of words).

Reading, against the rule of Plan 2 and Plan 3:

- `skip-or-at-20` changes no ranking and gave no measurable time: removed from the code.
- 6 longest words fails the rule (behaviour -0.0136, interval excludes zero). 8 passes in every class; 10 passes by the mean rule (-0.001) and costs
  nothing measurable in the quoting classes. **The product keeps 10** (the largest that passes, as Plan 3 says); its time gain on long queries is about 10 %.
- **Finding:** the sentence-length queries of the yardstick exceed the 100 ms budget (p95 150 to 200 ms at 18,000 chunks on this machine, which was loaded),
  with or without a cap; the cap shrinks, but does not remove, the cost. Cause: every quoted word is a phrase of trigrams on a `detail=full` table, and the
  OR list of that many words ranks nearly every chunk. The budget holds for the queries as typed (first section: p95 up to 62 ms at 10,000 chunks, measured with a 6-word cap).
  Options, not built: a pasted query over about 8 words runs the porter arm only; or the trigram arm runs on the rarest words found by `fts5vocab`.
- The first section's numbers were taken with the 6-word cap and with the skip rule; the typed classes (at most 3 words) are not touched by either, so they stand.
  They are still the numbers of the disturbed machine; a re-run when `quiet_check.py` says ok is due and will replace them.
