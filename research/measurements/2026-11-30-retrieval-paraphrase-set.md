# Retrieval yardstick: the paraphrase query set (plan, build, lexical difficulty)

Study: [73-search-index.md](../73-search-index.md), #48. The first query set quotes its answer (headings, comments, identifiers), which rewards
lexical search by construction ([2026-11-30-retrieval-yardstick.md](2026-11-30-retrieval-yardstick.md)). This set describes the answer in other
words, to decide the dense question. No GPU, no model of ours; the writers are model calls, the rest is Python.

## Question and decision

Do hybrid and dense arms beat FTS5 on queries that do not share their words with the answer? The set must be hard for lexical search
and still answerable, large enough to see a difference of the size that decides, and reproducible.

| Outcome (decided with the dense arms) | Decision |
|---|---|
| hybrid beats the best lexical arm by 0.07 or more hit@10 on two of the three classes | vectors are part of the index |
| a difference under 0.05 on all classes | vectors are not worth their memory and CPU for this corpus; lexical store only |
| in between | decided with the held-out part and the reranker arm |

## Size

Paired comparison of two arms on the same queries; n = 7.84 · d / δ² with d the share of queries on which the arms differ. Observed d of
the lexical arms against each other on this set: 0.14 to 0.19 (symbol-doc 0.14, heading 0.15, behaviour 0.19). With the dev queries below
the smallest difference seen with 80 % power at d = 0.2 is δ = sqrt(7.84 · 0.2 / n): 0.068 for behaviour (n = 340), 0.067 for symbol-doc (350),
0.078 for heading (255); at d = 0.15 it is 0.059, 0.058 and 0.068. A difference of 0.05 is not decidable on this set, 0.07 is. Writing more would
move it by little (n of 500 gives 0.056 at d = 0.2) and costs writers and review: not done. The held-out 20 % (58 to 96 per class) is run once
at the end and decides only differences of 0.12 or more.

## Plan and rules (stated in `bench/retrieval/paraphrase.py` before the first assembly)

- **Classes:** `heading-para` (the documentation section, written from its text and title), `symbol-doc-para` (a function or type, written from
  its comment and code), `behaviour` (a function without its comment, written as a question about what it does: "where do we check X before
  Y"). Not a class: commit and symbol-name (already realistic or already identifiers).
- **Sample:** per class 500 items at seed 73 from the candidates of commit `3bbd2a90` (2,709 files): headings of `docs/` and `research/` with a
  section of 300 or more characters (not measurements, not paper lists), at most 3 files holding the heading; functions and types with 3 to 60
  lines, a name of 4 or more characters, defined in at most 3 files; behaviour from functions of 6 to 60 lines that contain a condition or loop and
  are not in the symbol-doc candidates. Round 1 drew 500 per class; round 2 drew from the rest (500, 500 and all 404 remaining headings) because the
  filter kept only about a third of round 1.
- **Writers:** 20 batches of about 140 items, written offline by model calls (Sonnet), one query of 8 to 25 words per item, instructions in
  `bench/retrieval/data/writer-instructions.md`: no identifier or piece of one, no words of the title, no rare technical words, no phrase of three
  words from the text. Round 2 added one sentence to the instructions: queries with a distinctive term of the answer file are dropped, so use
  general words (the filter had removed half of round 1 for that). The model outputs are data in the repository (`out-r1.json`, `out-r2.json`); the
  set is rebuilt from them without calling a model: `paraphrase.py assemble --rev <commit> --raw bench/retrieval/data --out ...` (same sha256
  `0a52ee0a...` as the committed `paraphrase-queries.jsonl`).
- **Filter (automatic, stated up front):** the distinctive terms of a file are its 30 terms of highest tf-idf (terms as in `rlexical.terms`,
  three or more characters, no pure digits, document frequency over the 2,709 files). A query is dropped when (1) it contains the symbol name
  (symbol classes), (2) any of its content terms is among the 10 most distinctive terms of an answer file (`strict term`), or (3) more than
  0.15 of its content terms are among the top 30 of an answer file (`overlap`). A query with a duplicated id (a name defined twice) keeps the
  first. A query with no content term is dropped.
- **Split:** 20 % held out by hash of the id, as for the first set.
- **Active tooling:** Python 3.14 standard library only for sampling, filter and the lexical run; `scripts/gpu_queue.py --kind cpu` for the lexical
  run (a CPU smoke test of the dense arms ran beside it, so no timing from it is quoted).

## Results

### Yield of the filter

| Class | written | dropped: symbol name | strict term | overlap | duplicate id | kept | dev | held out |
|---|---|---|---|---|---|---|---|---|
| heading-para | 904 | 0 | 497 | 94 | 0 | 313 | 255 | 58 |
| symbol-doc-para | 990 | 42 | 430 | 84 | 10 | 434 | 350 | 84 |
| behaviour | 977 | 46 | 413 | 82 | 23 | 436 | 340 | 96 |

(round 1 alone: 500 written per class and 169 / 216 / 222 kept)

### Overlap with the answer file (share of the query's content terms among the file's top-30 tf-idf terms; per query, the largest over its answer files)

| Set | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| paraphrase, written, heading-para | 904 | 0.077 | 0.143 | 0.214 | 0.286 | 0.500 |
| paraphrase, written, symbol-doc-para | 990 | 0.067 | 0.100 | 0.200 | 0.273 | 0.556 |
| paraphrase, written, behaviour | 977 | 0.056 | 0.100 | 0.182 | 0.273 | 0.625 |
| **paraphrase, kept**, heading-para | 313 | 0.000 | 0.062 | 0.091 | 0.111 | 0.143 |
| **paraphrase, kept**, symbol-doc-para | 434 | 0.000 | 0.059 | 0.091 | 0.111 | 0.143 |
| **paraphrase, kept**, behaviour | 436 | 0.000 | 0.000 | 0.091 | 0.111 | 0.143 |
| quoting set, heading | 800 | 0.000 | 0.250 | 0.429 | 0.600 | 1.000 |
| quoting set, symbol-doc | 800 | 0.100 | 0.200 | 0.294 | 0.429 | 1.000 |
| quoting set, symbol-name | 800 | 0.250 | 0.500 | 0.750 | 1.000 | 1.000 |

The measure separates the sets only loosely (quoting heading queries have a median of 0.25 because the heading's words are often common in the
file); what the filter removes is the tail and every query that uses one of the 10 most distinctive terms. Mean length of a kept query: 19 words.

### How hard is the set for lexical search (dev, CPU, 256-piece chunks, file level)

hit@10 / MRR@10, 945 dev queries, one round; differences are to `fts5-trigram` (paired, 95 % interval). Timings are not quoted (a smoke
test of the dense arms ran on the same CPU).

| Arm | heading-para (255) | symbol-doc-para (350) | behaviour (340) |
|---|---|---|---|
| grep | 0.694 / 0.431 | 0.217 / 0.074 | 0.112 / 0.038 |
| grep-rare | 0.612 / 0.392 | 0.260 / 0.113 | 0.132 / 0.052 |
| bm25 (own) | 0.749 / 0.527 | 0.549 / 0.346 | 0.327 / 0.141 |
| fts5-trigram (OR) | 0.780 / 0.542 | 0.631 / 0.390 | 0.371 / 0.184 |
| fts5-trigram (AND) | 0.000 | 0.000 | 0.000 |
| fts5-unicode61 + porter | 0.796 / 0.577 | 0.671 / 0.422 | 0.415 / 0.209 |
| unicode61 minus trigram | +0.016 [-0.031, +0.063] | +0.040 [0.000, +0.080] | +0.044 [0.000, +0.088] |
| grep minus trigram | -0.086 [-0.149, -0.028] | -0.414 [-0.471, -0.363] | -0.259 [-0.312, -0.209] |

The set is hard for lexical search (behaviour 0.37 to 0.42, compared with 0.93 to 1.00 on the quoting classes) and not impossible, which leaves room
for vectors to show a gain. grep falls to 0.11 and 0.22 on the function classes. On these queries the order of the two FTS5 tokenizers is the
reverse of the quoting set: unicode61 with the porter stemmer is better by 0.02 to 0.04 (the interval includes zero for heading and starts at zero for
the other two), as expected when the query and the answer use other word forms. AND of a whole question finds nothing.

Answers are files: a behaviour question may fit several files that do something similar, and the one defining file is the only answer counted;
absolute levels are therefore a lower bound. Examples of kept queries (random): "How does the benchmark wait for a launched server to accept
connections, and what error is raised if the process dies or exceeds memory limits?" (a function in `scripts/ab_server.py`); "Which graphics
driver module parameters and sysfs entries matter for how much system memory the GPU may use?" (a section of `research/58-vram-instant-giveback.md`).

## Against the plan

| Item | Expectation | Result |
|---|---|---|
| kept per class after filtering | 300 dev | 255 heading-para (the pool holds 904 headings, all used), 350 symbol-doc-para, 340 behaviour: heading is short of 300, and decides 0.078 instead of 0.07 |
| the set is hard for lexical search | hit@10 of FTS5 well below 0.9 | 0.37 to 0.80 |
| reproducible from the repository | same hash | same sha256 from `out-r1.json`, `out-r2.json` and the item lists |

Not measured here: every dense arm. The writer outputs were checked by sampling (21 queries read), not in full; the filter and the lexical run are
the only automatic checks of quality.
