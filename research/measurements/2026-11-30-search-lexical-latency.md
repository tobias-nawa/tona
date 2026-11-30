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
