# Document QA: Bolt against Ornith on long documents, full context and retrieval lane (#60)

Quality measurement on the CUDA build (`feat/cuda`). Speed numbers in this file come from a shared cloud VM with an
RTX 5060 Ti and are not the reference platform's; they only show the order of magnitude of prefill per document.

### Test conditions

- CPU: AMD EPYC 7742 64-Core Processor, 64 cores / 128 threads
- GPU: 2 x NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM each; only GPU 1 is used here, GPU 0 belongs to another job
- RAM: 503.5 GiB, 330.3 GiB available before the run
- OS: Ubuntu 24.04.5 LTS, kernel 6.8.0-138-generic (x86_64)
- Driver and toolkit: cuda 13.2, nvcc 13.2, NVIDIA driver 595.104.02
- TONA_* variables: `TONA_BACKEND=cuda`, `CUDA_VISIBLE_DEVICES=1`, `OMP_NUM_THREADS=24`; nothing else
- sandbox: yes (container on a shared cloud host: other tenants and a second job on GPU 0 add noise to speed, not to answers)
- Build: `feat/cuda` at `23a74b54`, `-DTONA_CUDA_ARCHS=120`, Release

Quiet check (`tools/quiet_check.py`) before the run (2026-11-29 14:44): "do not measure" because GPU 0 is held and busy
by the other job (15.2 GiB held, 100 % busy) and the own server on GPU 1 was already loaded. Measured anyway: this file is a
quality measurement, and answers do not depend on the load of the neighbour. The check after the run is at the end.

## Plan

- **Question:** which of Bolt (74B-A9B, IQ2_XXS + NVFP4) and Ornith 1.5 (35B-A3B, Q4_K_M) answers questions about long documents
  better, and does the retrieval lane (outline + BM25, whole sections up to 25K tokens) keep the quality? Decisions: the model
  of the documents tab; whether the retrieval lane may answer first.
- **Scope:** 40 questions over 5 documents (`bench/docqa/`, 67K to 175K tokens), kinds: single (17), cross-section (7), table (6),
  code (5), not-in-document (5). Two models x two lanes = 4 runs of 40 questions, one pass each, greedy (`temperature 0`), thinking
  off (`enable_thinking: false`), `max_tokens 400`, server defaults (speculative drafter on). Full lane: the whole document in the
  system message, the question last, so the checkpoint at the last message serves questions 2..n of a document from the cache.
  Retrieval lane: BM25 over document sections (heading counts 3x), best sections up to 25K tokens in document order, plus the outline
  of all section headings; no cache. Scored by `bench/docqa/score.py` (no LLM): required key strings, token F1, cited quotes verbatim
  in the document, cited quote at the gold passage.
- **Expectation (no prior measurement of either model past 64K, `research/81` section 5):**
  - Full lane, accuracy: Ornith 75 % +-15 points, Bolt 70 % +-15 points. Source: vendor numbers for the bigger siblings of
    Bolt on AA-LCR (about 69 % for the 120B model, `research/81` section 9) set the order of magnitude; these questions are easier (one
    fact, key string match) but the models are smaller and quantised.
  - Retrieval lane: within +-10 points of the full lane, higher on single and table, lower on cross-section. Source: the gold
    sections are in the selected set for 35 of 35 answerable questions (checked offline with the same BM25), so a loss can only come from
    the model.
  - Not-in-document: the weak spot of small models; expectation under 60 % correct.
  - Duration: prefill 1,300 +-30 % tok/s per model on this card at 67K-175K (`research/81` section 1); about 520K prompt tokens
    in the full lane per model, so Ornith 10 min and Bolt 20 min of prefill plus decode of 40 x 40 tokens; the whole plan under 90 min.
- **Active tooling:** none (no diagnostics, no profiler); `TONA_DETERMINISTIC` is off. Scratch files in the worker's own folder.
- **Rounds:** one pass per cell, because decode is greedy; a second pass only for cells where the result decides the model choice and
  differs by 2 questions or fewer between models.

## Results


Raw replies, token counts and server timings of the four runs: `2026-11-29-docqa-runs/*.jsonl`. Scoring: `python3 bench/docqa/report.py <docs> <run.jsonl>`
(documents from `bench/docqa/build_docs.py`). Token counts of the documents: Ornith 66.6K, 115.5K, 76.6K, 123.7K, 175.0K; Bolt 66.9K, 117.0K, 77.0K, 123.6K, 171.6K
(NIST, PostgreSQL, TLS, HTTP, Rust).

### Accuracy (correct answers out of 40; key-string match, see `bench/docqa/README.md`)

| Model | Lane | Correct | single (17) | cross (7) | table (6) | code (5) | not in document (5) |
|---|---|---:|---:|---:|---:|---:|---:|
| Ornith 1.5 35B-A3B | full document (67K-175K) | **38 (95.0 %)** | 17 | 5 | 6 | 5 | 5 |
| Ornith 1.5 35B-A3B | retrieval lane (20K-28K) | **38 (95.0 %)** | 17 | 5 | 6 | 5 | 5 |
| Bolt 74B-A9B | full document (67K-172K) | **38 (95.0 %)** | 17 | 7 | 6 | 5 | 3 |
| Bolt 74B-A9B | retrieval lane (20K-29K) | **39 (97.5 %)** | 17 | 7 | 6 | 5 | 4 |

One pass each, greedy. A 95 % interval of 38 of 40 is roughly 83-99 % (Wilson), so the four cells do not differ. Differences between models are
two or three questions in two kinds (cross, not in document) and are listed below, not averaged away.

Per document (correct of 8): Ornith full 8 / 6 / 8 / 8 / 8 and retrieval 8 / 6 / 8 / 8 / 8; Bolt full 8 / 8 / 7 / 8 / 7 and retrieval 8 / 8 / 7 / 8 / 8
(NIST, PostgreSQL, TLS, HTTP, Rust).

### Where each model fails

| Cell | Question | What went wrong |
|---|---|---|
| Ornith, both lanes | pg01 (cross: initdb option against trust authentication, default `password_encryption`) | names the password options of initdb (`-W`, `--pwprompt`) instead of `-A scram-sha-256`; half right |
| Ornith, both lanes | pg03 (cross: autovacuum trigger for 10,000 rows) | answers 2,500 instead of 2,050; quotes the formula and the right threshold, then computes with the wrong value |
| Bolt, full and retrieval | tl08 (not in document: post-quantum group) | answers `X25519` (full) and `x25519 and x448` (retrieval): a classical group named as the answer |
| Bolt, full | rs08 (not in document: `opt-level` of the dev profile) | answers `0` and cites an unrelated sentence about the debug build |
| both, all cells | not-in-document questions | the quote field is filled with a passage in 1 to 3 of 5 cases although the answer is a refusal (a format error, not a wrong answer) |

Ornith answered all five questions without an answer correctly in both lanes; it never named a value. Bolt invented one in 2 of 5 (full) and 1 of 5
(retrieval). Bolt answered all seven cross questions correctly; Ornith 5 of 7.

### Citations (no LLM; `verbatim`: every cited quote is in the document after whitespace and markup normalisation; `gold passage`: a quote lies at the gold passage)

| Model | Lane | verbatim | gold passage |
|---|---|---:|---:|
| Ornith | full | 72.5 % | 82.5 % |
| Ornith | retrieval | 80.0 % | 85.0 % |
| Bolt | full | 70.0 % | 75.0 % |
| Bolt | retrieval | 75.0 % | 77.5 % |

The verbatim rate counts the not-in-document questions as failures when a quote is given (see above), so it understates the rate for answered
questions: on the 35 answerable questions verbatim is 77.1 / 80.0 / 74.3 / 77.1 % and gold passage 88.6 / 85.7 / 80.0 / 80.0 % (Ornith full, Ornith
retrieval, Bolt full, Bolt retrieval). Other causes of a
failed check: the model drops table or list markup, merges two lines or inserts `...` without marking it. Ornith cites the right place slightly
more often (7.5 points in both lanes, 6 to 9 on the answerable questions) than Bolt; with 40 questions this is three questions.

### Speed on this VM (shared host, other job on the neighbouring GPU; not the reference platform)

| | Ornith | Bolt |
|---|---:|---:|
| Cold **prefill** of the document, 66K / 77K / 116K / 124K / 175K tokens (tok/s) | 1,341 / 1,277 / 1,168 / 1,136 / 991 | 1,071 / 1,034 / 945 / 968 / 865 |
| Time to the first answer of a document, full lane (s) | 51 / 62 / 101 / 110 / 180 | 66 / 81 / 132 / 130 / 209 |
| Retrieval lane: cold prefill of 20K-29K tokens (tok/s, 36 requests) | 1,290-1,570 (median about 1,510) | 940-1,120 (median about 1,050) |
| Retrieval lane: wall time of one answer (median, s) | 16 | 25 |
| Further questions of a document, full lane (cache hit, median wall, s) | 3.9 | 6.5 |
| **Decode**, short answers of 30-80 tokens (median tok/s) | 57 (full), 90 (retrieval) | 16 |

The cache works as planned: after the first question of a document, 99.97 % of the prompt comes from the checkpoint. The Bolt **decode** rate of 16 tok/s on
short answers is far below the 36-40 tok/s of the reference platform (`research/81` section 4.1); the cause was not investigated (a card with 16 GB
and the neighbour's load; the server's speculative drafter is on for both). Prefill rates fall with length for both models as expected from attention
(`research/81` section 1.2).

## Reading against the plan

| Plan | Result | Verdict |
|---|---|---|
| Full lane accuracy: Ornith 75 +-15 %, Bolt 70 +-15 % | 95.0 % and 95.0 % | **outside, above**: the questions are easier than assumed (the questions use the words of the document, one fact each) |
| Retrieval lane within +-10 points of the full lane | 0 and +2.5 points | inside; the 35 answerable gold sections are in the 25K selection (offline check), so a loss could only come from the model |
| Retrieval lane lower on cross-section | no (Ornith equal, Bolt equal) | not seen; the retrieval lane has an easy job here (BM25 finds the gold section for every question) |
| Not-in-document under 60 % correct | Ornith 100 %, Bolt 60 % (full) and 80 % (retrieval) | **outside, above** for Ornith; Bolt at the edge |
| Prefill 1,300 +-30 % tok/s (910-1,690) | Ornith 991-1,341 (retrieval median 1,510), Bolt 865-1,071 (retrieval median 1,050) | inside, except Bolt at 172K (865); Bolt runs at about 0.75-0.8x of Ornith |
| Duration under 90 min | about 55 min of requests (Ornith 21 min, Bolt 32 min) plus two model loads | inside |
| A second pass where the difference is two questions or fewer | not run | greedy decoding makes a repeat identical up to the drafter; the open uncertainty is the question set (40 questions), not the run, so a harder set is the next step |

**Scorer changes after the first look at the answers.** Three `must` lists were widened because correct answers were scored wrong: `tl05` (ticket lifetime
"7 days" and "604800 seconds" for "a week"), `rs03` ("wrap around" for "wrapping"), `ni07` ("Paragraph f" for "03.05.07.f"); the refusal phrases
("does not contain", ...) for the not-in-document questions had been added before the first count. Before the three `must` changes the counts were 37, 36, 36 and 38 of 40 (Ornith full, Ornith
retrieval, Bolt full, Bolt retrieval). The gold answers were not changed.

## Findings

1. **The set does not separate the two models on the whole: 38, 38, 38, 39 of 40.** Both are far above the plan's expectation. The questions are too
   easy to rank models at this level; what they show is the kind of failure. It is not evidence about 150K documents with several lookalike passages
   (the Nemotron 3.5 report finds multi-needle disambiguation the weak spot of the family, `research/81` section 9).
2. **Bolt fills a missing answer with a plausible value (2 of 5 in the full lane, 1 of 5 retrieval); Ornith never did (0 of 10).** Ornith fails the other way:
   two cross-section questions of the PostgreSQL manual, identically in both lanes (an arithmetic slip and a half-read recommendation).
3. **The retrieval lane keeps the quality at 23K tokens instead of 67K-175K** (equal for Ornith, +1 question for Bolt) and answers in 16 s (Ornith) or 25 s (Bolt)
   instead of 51-209 s for the first full-lane answer. With a BM25 that finds the gold section for 35 of 35 questions this is the easy case; a retrieval
   miss is not measured here.
4. **Cached follow-ups cost 4-7 s** (a checkpoint hit plus 30-80 tokens decode on this VM), as `research/81` section 2 expects.
5. **Open:** a set with lookalike candidates, tables spanning pages and questions that combine three or more passages; 150K+ documents (only one is above
   130K); a second document in the prefix chain; Bolt decode of 16 tok/s on this card.

## Quiet check after the run

2026-11-29 15:47: "do not measure": 14.9 GiB of GPU 0 held and the GPU busy 100 % by the other job; GPU 1 (used here) was free, no server of this run left. Load average
6.0 / 8.2 / 8.9, 0.8 % CPU by other programs.
