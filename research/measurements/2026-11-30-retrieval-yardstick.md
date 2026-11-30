# Retrieval yardstick: lexical arms on the CPU (plan, then results)

Study: [73-search-index.md](../73-search-index.md), #48. This file is the plan of the CPU-only part. The dense, hybrid, rerank and
late-interaction arms (`bench/retrieval/dense_arms.py`) are not part of it; they run elsewhere after this report.

## Question and decision

Which lexical arm is the base of the search index, and what does it cost? Arms: `grep` (all query words), `grep-rare` (the three rarest
words), `bm25` (own BM25 in plain Python, the quality reference), `fts5-trigram` (SQLite FTS5, `tokenize='trigram'`, OR of quoted
phrases, bm25 rank), `fts5-trigram-and` (the same with AND: what a search box does while typing), `fts5-unicode61` (porter, OR).
Second question: does a deleted document leave bytes in an FTS5 index (#66, purge at once), and which clean-up removes them?

| Outcome | Decision |
|---|---|
| an FTS5 arm is within 0.03 hit@10 of `bm25` on the classes without quoting (commit, symbol-name) and its p95 stays under 100 ms | FTS5 is the lexical store; own BM25 stays a reference arm only |
| FTS5 is more than 0.05 behind `bm25` at equal chunking | keep own posting lists; FTS5 stays an arm |
| `grep` or `grep-rare` is within 0.03 of the best lexical arm | vectors must show a larger gain than that to pay for themselves (decided with the dense arms) |
| a delete leaves bytes with `secure_delete=ON`, `optimize` and a WAL checkpoint | the index needs a rewrite step (VACUUM) per purge or an own store |

## Size (AGENTS.md rule 2, measurement.md "Size of a run")

Quality: hit@10 is binary per query, arms are paired on the same queries. Detecting a difference δ with 80 % power at 5 % two-sided
level needs about n = 7.84 · d / δ² queries, d being the share of queries on which the two arms differ (discordant pairs; paired
bootstrap and the counts are in the summary).

| δ to see | d (assumed) | n needed | dev queries per class (symbol-doc, symbol-name, heading) | held out per class |
|---|---|---|---|---|
| 0.05 | 0.15 | 471 | 632 to 645: enough | 155 to 168: not enough |
| 0.05 | 0.20 | 627 | 632 to 645: enough, just | not enough |
| 0.10 | 0.20 | 157 | enough | 155 to 168: just |
| 0.03 | 0.10 | 871 | not enough: report as undecided | not enough |

Class commit has 11 dev and 6 held-out queries (main has 41 commits since its root commit): descriptive only, no test of arms. The
classes are never pooled. The generator caps each class at 800 queries, which is the size the table needs; more queries would not
change a decision.

Time: query latency is read per class from 632 to 645 queries, p50 and p95, and the spread over 5 rounds (the whole run repeated,
rankings must be identical, timings are compared). Cost: one round about 3 to 4 minutes (grep vocabulary lookups about 1 to 2 minutes,
builds and 3 FTS5 indexes seconds, bm25 and FTS5 queries about 1 minute each), 5 rounds plus one run at 512-token chunks plus the
purge probe: about 25 minutes of one CPU core. No GPU. The held-out part (20 % of ids) is not run here: chunk size is chosen on dev
together with the dense arms, then the held-out part runs once for every arm.

## Plan

- **What runs** (`bench/retrieval/run_lexical.sh`, queued as `--kind cpu`): quiet check and `tools/hw_report.py` before; the query set
  at `origin/main` (commit and sha256 of the file recorded in the log); 5 rounds of the six arms on the dev split at 256-token chunks
  (32 overlap); one round of `bm25` and the three FTS5 arms at 512 (64); `purge_probe.py`; quiet check after with `--compare`.
- **Corpus:** text files tracked at the commit, at most 256 KB, no `.log`, `.out`, `.jsonl`: 2,688 files, about 19 MB of text. Chunks
  of about 256 pieces (words and punctuation marks, a plain-Python count, not a model tokenizer), cut at line ends. A file is as good as
  its best chunk. Ranking is at file level.
- **Query set:** `bench/retrieval/make_queries.py`, classes commit, symbol-doc, symbol-name, heading; 20 % held out by hash of the id.
  Classes symbol-doc, symbol-name and heading quote their answer (overlap 1.0); their absolute level is high by construction and only
  the difference between arms counts. Class commit is the realistic one and small.
- **Expectation** (pilot of 2026-11-30: 40 queries per class, a smoke run on this machine while another job used it; tolerance ±0.08
  absolute on hit@10 at n = 640, ±0.2 on a class with n = 11):

| Arm | symbol-doc hit@10 | symbol-name | heading | commit | p50 / p95 ms per query |
|---|---|---|---|---|---|
| grep | 0.9 to 1.0 | 0.85 to 0.95 | 0.8 to 0.95 | 0.4 to 0.8 | under 1 / under 5 once the word cache is warm |
| bm25 | 0.95 to 1.0 | 0.8 to 0.9 | 0.95 to 1.0 | 0.7 to 0.9 | 15 to 40 / 40 to 100 |
| fts5-trigram | 0.95 to 1.0 | 0.8 to 0.9 | 0.9 to 1.0 | 0.7 to 0.9 | 5 to 15 / 15 to 40 |
| fts5-trigram-and | 0.95 to 1.0 | 0.8 to 0.9 | 0.9 to 1.0 | 0.0 to 0.3 (an AND of a whole sentence rarely matches) | 1 to 4 / 2 to 8 |
| fts5-unicode61 | 0.95 to 1.0 | 0.85 to 0.95 | 0.85 to 0.95 | 0.7 to 0.9 | 4 to 10 / 10 to 25 |

  Index size: trigram about 3.2 times the text (61 MB; a sister project's measurement: 3.0 times at 151 MiB of mail text, not
  re-measured here), unicode61 about 0.65 times (12.5 MB). Source of every number: the pilot above, not a literature value.
  FTS5 budget from the study: p95 under 100 ms for the lexical path as typed.
- **Purge probe expectation:** with `secure_delete=ON` followed by `optimize` and a WAL checkpoint, no byte of the deleted document in
  the database, WAL or shm file (exploratory run of 2026-11-30, 24 combinations of tokenizer, `secure_delete` and clean-up, see the
  study); with `OFF` or `FAST` bytes remain until `VACUUM`. This run repeats it as the recorded one.
- **Active tooling:** Python 3.14 standard library only, SQLite 3.51.2 (`sqlite3`), WAL, page cache 64 MiB, no profiler, no test
  switches, no environment variables of the engine; arms run one after the other in one process; the index files are under `work/`.
- **Disturbance:** the machine is shared; the quiet check runs before and after. A warning is not repaired by an agent: the numbers are
  reported with the check output, and a round that differs from the others in timing is marked.

## Tests of the tool

`bench/retrieval/test_retrieval.py`, 14 tests, all green. Each one was shown red once by sabotage on a copy of the file (the copy
under `work/`, the tracked file untouched):

| Sabotage on the copy | Red test |
|---|---|
| chunk budget doubled | chunks respect the budget |
| overlap loop disabled | chunks overlap by whole lines |
| whole identifier no longer added | terms keep the whole identifier |
| idf replaced by 1.0 | BM25 puts the rare term first |
| grep match `in` replaced by `==` | grep matches substrings |
| quoting of FTS5 phrases removed | FTS5 keeps identifiers whole and survives query syntax |
| reciprocal rank without the cut at 10 | metrics values |
| `>` replaced by `>=` in the discordant count | metrics values |
| commit size limit 5 raised to 9 | commit queries filter size |
| `format` removed from the formatting filter | commit queries filter formatting |
| code-fence tracking removed | heading queries skip code blocks |
| split modulus changed | split rule |
| paraphrase lookup removed | paraphrase replaces the text |
| byte count replaced by 0 | purge probe counts bytes |

## Results

(To be filled from `work/retrieval/<date>-lexical/` after the queued run.)
