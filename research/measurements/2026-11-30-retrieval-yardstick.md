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

Run of 2026-11-30 as one queue job (`--kind cpu`), `bench/retrieval/run_lexical.sh` at tool commit `7ee41177`, corpus and queries at
`origin/main` = `3bbd2a90` (it had moved since the pilot): 2,709 files, 19.25 MB of text, 26,341 chunks at 256 pieces (13,715 at 512).
Query set sha256 `0d420bb5f4fcc91b333b18f96a28109db17031f74fc548f0808167261ad5a747`; dev split 1,930 queries: commit 14, heading 647,
symbol-doc 652, symbol-name 617 (held out: 3, 153, 148, 183, not run). Raw per-round summaries:
[2026-11-30-retrieval-yardstick-lexical.json](2026-11-30-retrieval-yardstick-lexical.json); the 7 MB ranking files stay in `work/`.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.18 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 53.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: `TONA_CPU_LOCK_HELD=1`
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 2.47, 7.91, 7.12
- CPU use by other programs over 0.5 s: 0.8 % of all threads, swap in use 5.25 GiB
- sandbox: no
- Commit: `7ee41177` (clean tree)

- Python 3.14.10, SQLite 3.51.2, WAL, page cache 64 MiB; the index files on the local disk under `work/`.
- Quiet check before (10:19): warning, 1.18 GiB of 15.9 GiB VRAM held by others, 1.0 % CPU by others, no swapping.
- Quiet check after (10:26): **do not measure**: other programs 9.3 % of all CPU threads, 14.84 GiB of 15.9 GiB VRAM held by others,
  swapping (8 pages in 1 s). The run is marked **disturbed**. The five timing rounds agree within 4 % per number (table below), the
  rankings of all five rounds are byte-identical; a repeat on a quiet machine decides whether the latencies stay.

### Quality (dev split, 256-piece chunks, file level)

hit@10, mean over the class; the paired difference is to `bm25` with a 95 % bootstrap interval, and `only bm25 / only arm` count the
queries on which exactly one of the two hit.

| Class (n) | grep | grep-rare | bm25 | fts5-trigram | fts5-trigram-and | fts5-unicode61 |
|---|---|---|---|---|---|---|
| commit (14) | 0.643 | 0.786 | 0.929 | 0.929 | 0.071 | 0.929 |
| heading (647) | 0.825 | 0.816 | **0.971** | 0.946 | 0.952 | 0.932 |
| symbol-doc (652) | 0.963 | 0.954 | **1.000** | 0.997 | 0.989 | 0.997 |
| symbol-name (617) | 0.925 | 0.925 | **0.935** | 0.925 | 0.925 | 0.898 |

| Class | arm | diff to bm25 | 95 % interval | only bm25 / only arm |
|---|---|---|---|---|
| heading | grep / grep-rare | -0.145 / -0.155 | [-0.173, -0.119] / [-0.186, -0.127] | 95 / 1 and 101 / 1 |
| heading | fts5-trigram | -0.025 | [-0.039, -0.012] | 18 / 2 |
| heading | fts5-trigram-and | -0.018 | [-0.033, -0.006] | 16 / 4 |
| heading | fts5-unicode61 | -0.039 | [-0.056, -0.022] | 28 / 3 |
| symbol-doc | grep / grep-rare | -0.037 / -0.046 | [-0.052, -0.023] / [-0.063, -0.031] | 24 / 0 and 30 / 0 |
| symbol-doc | fts5-trigram, fts5-unicode61 | -0.003 | [-0.008, 0.000] | 2 / 0 |
| symbol-doc | fts5-trigram-and | -0.011 | [-0.018, -0.003] | 7 / 0 |
| symbol-name | grep / grep-rare / fts5-trigram | -0.010 | [-0.026, +0.005] / same / [-0.023, +0.003] | 15 / 9 and 11 / 5 |
| symbol-name | fts5-unicode61 | -0.037 | [-0.057, -0.019] | 30 / 7 |
| commit (14, descriptive) | grep / grep-rare | -0.286 / -0.143 | [-0.500, -0.071] / [-0.357, 0.000] | 4 / 0 and 2 / 0 |
| commit | fts5-trigram, fts5-unicode61 | 0.000 | [0, 0] | 0 / 0 |
| commit | fts5-trigram-and | -0.857 | [-1.0, -0.643] | 12 / 0 |

MRR@10 (same order of arms as the first table): heading 0.513, 0.528, **0.890**, 0.867, 0.879, 0.826; symbol-doc 0.777, 0.709,
**0.984**, 0.977, 0.978, 0.967; symbol-name 0.736, 0.736, **0.738**, 0.706, 0.706, 0.669; commit 0.286, 0.502, 0.778, 0.714, 0.071, 0.780.
With 512-piece chunks hit@10 changes by at most 0.015 on the three large classes (`bm25` heading 0.958; commit: one query of 14 for `bm25`, 0.857) and MRR@10
drops by 0.03 to 0.05 on heading (0.847 / 0.821 / 0.848 / 0.780): 256 stays the setting. `fts5-trigram` and `fts5-trigram-and` are the
same query on a single word (symbol-name rows identical).

### Query time (ms per query on the CPU, median of five rounds; range over the rounds in brackets)

| Class | arm | p50 | p95 |
|---|---|---|---|
| heading | bm25 | 11.6 (11.4 to 11.8) | 26.6 (25.4 to 27.1) |
| heading | fts5-trigram | 6.4 (6.4 to 6.5) | 16.2 (16.1 to 16.3) |
| heading | fts5-unicode61 | 4.0 (4.0 to 4.1) | 10.8 (10.5 to 10.9) |
| heading | fts5-trigram-and | 1.5 | 3.2 |
| heading | grep / grep-rare | 3.0 / 0.14 | 10.1 / 0.5 |
| symbol-doc | bm25 | 18.0 (17.8 to 18.3) | 37.8 (37.3 to 38.5) |
| symbol-doc | fts5-trigram | 11.9 (11.8 to 11.9) | 29.6 (29.2 to 30.2) |
| symbol-doc | fts5-unicode61 | 7.6 (7.5 to 7.7) | 18.5 (18.4 to 19.1) |
| symbol-doc | fts5-trigram-and | 2.3 | 5.7 |
| symbol-doc | grep / grep-rare | 3.6 / 0.06 | 11.1 / 0.3 |
| symbol-name | bm25 / fts5-trigram / fts5-unicode61 | 0.85 / 0.25 / 0.06 | 5.9 / 0.7 / 0.4 |
| commit (14) | bm25 / fts5-trigram / fts5-unicode61 | 11.1 / 6.7 / 4.7 | 16.3 / 11.9 / 8.1 |
| commit | grep / grep-rare | 9.4 / 0.12 | 16.0 / 0.4 |

Every FTS5 arm stays under 30 ms at p95 (budget: 100 ms for the lexical path). The grep arms scan the vocabulary
for each new word once per process; `grep` runs first and pays for it (1.2 to 9.4 ms at p50, up to 17.8 ms at p95), `grep-rare` then reuses the
cache of the same words and is only ranking (0.06 to 0.14 ms). Its time is therefore not comparable with `grep`.

### Build and size

| Arm | build s (5 rounds) | index size |
|---|---|---|
| grep, grep-rare | 0.46 to 0.47 (word table) | in memory |
| bm25 | 1.92 | in memory (Python dicts), 26,341 chunks |
| fts5-trigram, fts5-trigram-and | 2.1 to 2.2 (insert and `optimize`) | 62.0 MB (3.2 times the text); at 512: 59.2 MB |
| fts5-unicode61 | 0.35 to 0.36 | 12.6 MB (0.65 times the text); at 512: 12.4 MB |

### Purge probe (recorded repeat)

Same picture as the exploratory run quoted in the study: for both tokenizers, `secure_delete=ON` followed by `optimize` leaves no byte of
the deleted document in the database, WAL or shm file (excess 0), with or without the checkpoint; `OFF` and `FAST` leave bytes
(trigram: 4 to 10 excess trigram matches; unicode61: the whole token 1 to 2 times) until `VACUUM`; a delete alone leaves bytes in every
setting. Full table: `purge` section of the JSON file.

## Against the plan

| Item | Expectation | Result | Verdict |
|---|---|---|---|
| decision: FTS5 within 0.03 of bm25 on classes without quoting, p95 under 100 ms | | trigram: commit 0.000 (n = 14), symbol-name -0.010 [-0.023, +0.003]; heading -0.025 [-0.039, -0.012]; p95 at most 30 ms | **FTS5 trigram qualifies**; unicode61 does not on symbol-name (-0.037) and heading (-0.039) |
| decision: grep within 0.03 of the best lexical arm | | only symbol-name (-0.010); heading -0.145 to -0.155, symbol-doc -0.037 to -0.046, commit -0.14 to -0.29 (n = 14) | vectors are measured against `bm25` and FTS5, not against grep; grep stays a baseline for identifier queries |
| decision: purge leaves bytes after `ON` + `optimize` + checkpoint | none | none | FTS5 can purge; no own store needed for #66 |
| bm25 hit@10 symbol-name 0.8 to 0.9 | | 0.935 | above (pilot was 40 queries) |
| bm25 hit@10 commit 0.7 to 0.9 | | 0.929 (n = 14) | above, wide interval |
| bm25 p50 15 to 40 / p95 40 to 100 ms | | 0.9 to 18 / 6 to 38 ms | faster than the pilot (it ran beside another job) |
| fts5-trigram p50 5 to 15 / p95 15 to 40 ms | | 0.25 to 11.9 / 0.7 to 29.6 | inside or faster |
| grep p50 under 1 / p95 under 5 ms | | 1.2 to 9.4 / 1.5 to 17.8 | outside (the vocabulary scan per new word is not free) |
| trigram index about 3.2 times the text, unicode61 about 0.65 | | 3.2 and 0.65 | inside |
| quiet machine | quiet | before: warning; after: do not measure | **disturbed**; timings repeated by five rounds, spread under 4 %; repeat on a quiet machine before a latency number is quoted outside this study |

Findings that were not in the plan: (1) on the three classes that quote their answer, `bm25` leads FTS5 by at most 0.04 and the
order `bm25 > trigram > unicode61` holds on heading, symbol-name and MRR; (2) `fts5-trigram-and` (what a search box does while
typing) is as good as the OR form on heading (0.952) and symbol-doc (0.989) but finds almost nothing for commit subjects (0.071,
n = 14): an AND of a whole sentence rarely matches; a typed query is short, a question is not; (3) the `grep` arm loses 0.15 on
heading queries (a phrase of three or more words), where it ranks by the number of distinct words matched.
