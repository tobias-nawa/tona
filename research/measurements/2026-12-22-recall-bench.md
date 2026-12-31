# Recall bench: how often does word search bring back the archived section a request needs? (#1637)

Plan: Lookback archives old sections and brings them back with `recall_hits` (`engine/context/rank.cpp`): the request
and each section are reduced to lowercase ASCII words of three or more letters, a section counts when it holds at least
two request words and at least 50% of the request's IDF mass, and `update_recall` takes up to three sections within 10%
of the context (`compactor.h`: `recall_cover` 0.50, `recall_frac` 0.10, `recall_sections` 3). The bench asks how often
that finds the one section a new request needs, and when it misses. Offline, no model, CPU, seconds. Scope is one
session. Expectation, set before the first run: requests with the words of the fact find it often, requests with other
words or in the other language almost never, requests that need nothing old rarely fire.

Tools: `tools/compaction/recall_bench.py` (sessions, requests, scoring), `recall_facts.py` and
`bench/quality/recall-german.json` (facts and wordings), `engine/context/tools/tona_recall_probe.cpp` (runs the
engine's own `split_sections`, `section_terms` and `recall_hits`, and the same selection loop as `update_recall`),
`recall_embed.py` (meaning search, offline). Unit tests: `tools/tests/test_recall_bench.py`,
`engine/context/tests/test_recall_words.cpp`.

## Method

- 12 sessions of 40 turns from `synth_session.Gen` (reading, editing, tests; module and noun words are shared by all
  sections). In each session 10 of 24 invented settings are planted in one turn each: in a user message, in tool output
  (a config file with snake_case keys) or in a decision of the agent. 3 of the 10 are stated in German (user message or
  decision), 7 in English. The last three sections stay the verbatim tail; every earlier section is archived and searched.
- One request per kind and fact, each in two styles: `ask` (a short question) and `task` (an instruction with filler
  words). Kinds: `same` (the words of the fact), `inflect` (the same words in the plural), `other` (other words for both
  parts of the fact), `xlang_de` (German request about an English fact), `xlang_en` (English request about a German
  fact), `same_de` (German about German), `role` (the {limit, name, ...} "we set earlier for the <subject>"). Per
  session 15 requests need nothing old: `none/task` (an instruction in the area of earlier work), `none/general` (a
  general question that shares the words of a setting), `none/new` (a topic that never came up).
- Hit at 1 or 3: the section with the fact is the first or among the first three that `update_recall` would take
  (budget 10% of 92,928 tokens). Gold is the section that holds the message with the fact, known by construction.
  Tokens added are estimated with 4 characters per token, capped at a third of the recall budget per section.
- Intervals are Wilson 95% over requests. Requests of one session share the background, so the standard deviation of the
  per-session rate is reported by the script as well (9 to 26 points per kind); read the intervals as lower bounds of
  the real spread.
- Deterministic: same seeds, same numbers. Only the meaning-search speeds depend on load.

Limits: the facts, the filler and the synonyms are written by the bench author; the stemmer and the identifier split
are tested against the plural and snake_case forms the bench contains, so their numbers show that they work, not how
much of real use they cover. Requests are one message; the engine also appends the assistant and tool messages that
follow the last user message (up to 3,000 characters), which adds words. `none/task` repeats the sentence templates of
earlier turns, so an earlier section is a fair answer there; it is reported as the cost of recall, not as an error.

## Baseline (shipped settings), hit at 3 in percent, 12 sessions

Hit at 1 equals hit at 3 within 4 requests per kind (one gold section). Columns after the baseline switch one word
option on alone (`identifiers`, `stem`, `german`, `known`) or the first three together with a lower cover.

| Kind | n | baseline | identifiers | stem | german | known | words, cover 0.40 | words, cover 0.35 |
|---|---|---|---|---|---|---|---|---|
| same/ask | 84 | 73% | 100% | 73% | 73% | 73% | 100% | 100% |
| same/task | 84 | 32% | 56% | 61% | 32% | 96% | 100% | 100% |
| inflect/ask | 84 | 5% | 5% | 73% | 5% | 58% | 100% | 100% |
| inflect/task | 84 | 0% | 0% | 58% | 0% | 85% | 100% | 100% |
| other/ask | 84 | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| other/task | 84 | 0% | 0% | 0% | 0% | 29% | 0% | 0% |
| xlang_de/ask | 84 | 0% | 0% | 0% | 0% | 2% | 0% | 0% |
| xlang_de/task | 84 | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| xlang_en/ask | 36 | 0% | 0% | 3% | 0% | 3% | 3% | 6% |
| xlang_en/task | 36 | 0% | 0% | 0% | 0% | 8% | 0% | 0% |
| same_de/ask | 36 | 0% | 0% | 0% | 19% | 100% | 92% | 100% |
| same_de/task | 36 | 0% | 0% | 0% | 0% | 97% | 19% | 86% |
| role/ask | 84 | 35% | 32% | 29% | 35% | 65% | 56% | 68% |
| role/task | 84 | 0% | 0% | 0% | 0% | 30% | 27% | 33% |
| none/task | 60 | 100% (1675 t) | 100% (1630 t) | 100% (1700 t) | 100% (1675 t) | 100% (1675 t) | 100% (1651 t) | 100% (1651 t) |
| none/general | 60 | 0% (0 t) | 0% (0 t) | 0% (0 t) | 0% (0 t) | 85% (162 t) | 3% (9 t) | 23% (96 t) |
| none/new | 60 | 0% (0 t) | 0% (0 t) | 0% (0 t) | 0% (0 t) | 22% (309 t) | 0% (0 t) | 0% (0 t) |

Wilson 95% intervals, baseline and words cover 0.40, hit@3:
- same/ask: 73 [62, 81]; 100 [96, 100]
- same/task: 32 [23, 43]; 100 [96, 100]
- inflect/ask: 5 [2, 12]; 100 [96, 100]
- inflect/task: 0 [0, 4]; 100 [96, 100]
- other/ask: 0 [0, 4]; 0 [0, 4]
- other/task: 0 [0, 4]; 0 [0, 4]
- xlang_de/ask: 0 [0, 4]; 0 [0, 4]
- xlang_de/task: 0 [0, 4]; 0 [0, 4]
- xlang_en/ask: 0 [0, 10]; 3 [0, 14]
- xlang_en/task: 0 [0, 10]; 0 [0, 10]
- same_de/ask: 0 [0, 10]; 92 [78, 97]
- same_de/task: 0 [0, 10]; 19 [10, 35]
- role/ask: 35 [25, 45]; 56 [45, 66]
- role/task: 0 [0, 4]; 27 [19, 38]

What the numbers say about the misses:

1. **Filler words and the 50% rule.** The words of the request that no section holds get the highest IDF, so a request
   with four topical words and four filler words cannot reach 50%: `same/task` finds 32%, `same/ask` 73%.
2. **Identifiers.** Tool output holds `retry_limit` as one word; the request says "retry limit". All 46 of the
   `same` requests (both styles) about a fact in tool output missed in the baseline, against 46 of 72 for a fact in a
   user message and 42 of 50 for a decision. Identifier parts fix them (`same` 46 of 46 with the three word options and cover 0.40).
3. **Word forms.** Plural forms of the same words: 5% and 0%. Light stemming: 73% and 58%.
4. **German.** Umlauts split a word, so a German word often drops below three letters or loses its ending, and German
   filler words (no stop list) dilute the share. German about German: 0% and 0%.
5. **Other words, other language.** Zero shared words: `other` 0%, `xlang` 0% to 8%. No word option changes that.
6. **Role references** find the section only through the subject words: 35% and 0% (an `ask` has fewer filler words).
   The role word alone ("the limit we set earlier") names no section; see the note below.
7. **Requests that need nothing old.** `none/general` and `none/new` fire 0% of the time in the baseline; the
   `known` option (below) makes the share found ignore words that no section holds and then fires 85% and 22%.
   `none/task` always fires (about 1,650 tokens added per request): earlier work in the same area shares most words.

Intervals (Wilson 95%), hit at 3, baseline and words with cover 0.40: same/ask 73 [62, 81] and 100 [96, 100]; same/task
32 [23, 43] and 100 [96, 100]; inflect/ask 5 [2, 12] and 100 [96, 100]; same_de/ask 0 [0, 10] and 92 [78, 97];
same_de/task 0 [0, 10] and 19 [10, 35]; role/ask 35 [25, 45] and 56 [45, 66]; role/task 0 [0, 4] and 27 [19, 38];
other, xlang_de: 0 [0, 4] in both.

## Word options alone and together

Built in `engine/context/` behind `TONA_LOOKBACK_RECALL_WORDS` (comma list of `identifiers`, `stem`, `german`, `known`;
unset: the plain words, bit-identical to before). `tona-recall-probe` takes the same options.

Mean hit at 3 over the `ask` and `task` styles, and false alarms (`none/general`, `none/new`, `none/task`):

| Setting | same | inflect | same_de | role | other | none/general | none/new |
|---|---|---|---|---|---|---|---|
| baseline, cover 0.50 | 52 | 2 | 0 | 17 | 0 | 0 | 0 |
| identifiers | 78 | 2 | 0 | 16 | 0 | 0 | 0 |
| stem | 67 | 66 | 0 | 14 | 0 | 0 | 0 |
| german | 52 | 2 | 10 | 17 | 0 | 0 | 0 |
| known | 85 | 71 | 99 | 48 | 16 | 85 | 22 |
| identifiers, stem, german, cover 0.50 | 92 | 90 | 10 | 16 | 0 | 0 | 0 |
| identifiers, stem, german, cover 0.45 | 99 | 98 | 53 | 29 | 0 | 3 | 0 |
| identifiers, stem, german, cover 0.40 | 100 | 100 | 56 | 42 | 0 | 3 | 0 |
| identifiers, stem, german, cover 0.35 | 100 | 100 | 93 | 51 | 0 | 23 | 0 |
| identifiers, stem, german, cover 0.30 | 100 | 100 | 96 | 58 | 0 | 47 | 0 |
| identifiers, stem, german, cover 0.25 | 100 | 100 | 100 | 63 | 0 | 98 | 0 |
| baseline words, cover 0.35 | 74 | 29 | 24 | 44 | 0 | 22 | 0 |
| baseline words, cover 0.30 | 75 | 31 | 24 | 48 | 0 | 45 | 0 |
| known, identifiers, stem, german, cover 0.60 | 100 | 100 | 100 | 46 | 7 | 30 | 17 |
| known, identifiers, stem, german, cover 0.70 | 100 | 100 | 100 | 21 | 5 | 20 | 0 |

The three options are needed together: without
them a lower cover finds `same` in 74% and `inflect` in 29% only. `known` alone gains everywhere and pays in false
alarms; once the three word options are on, a plain cover of 0.35 to 0.40 does the same without it.

Time: the probe runs 97 requests against 599 sections (600 turns) in 0.19 s including the JSON load, with and without
the options (below 2 ms per request). Per-section memory is the sorted word list that `index_terms` already stores;
identifier parts add about one word per identifier.

## Meaning search, offline

`tools/compaction/recall_embed.py` embeds every archived section (first 2,400 characters) and every request with
`tona-embed` on the CPU (Qwen3-Embedding-0.6B, Q8_0, 639 MB, 1,024 dimensions, request with the model's instruction
prefix) and ranks by cosine. Same 12 sessions, 456 sections, 1,164 requests. Hit at 3 of the dense ranking without any
threshold, hit at 3 when the best cosine must reach a threshold chosen so that 10% of `none/general` and `none/new`
fire (0.529; chosen on the same requests, so optimistic), and a reciprocal rank fusion (k = 60) of the dense ranking
with the word ranking (all options on, no thresholds):

| Kind | n | dense | dense with threshold | fusion |
|---|---|---|---|---|
| same/ask | 84 | 94 | 88 | 100 |
| same/task | 84 | 98 | 95 | 100 |
| inflect/ask | 84 | 94 | 87 | 100 |
| inflect/task | 84 | 98 | 95 | 100 |
| other/ask | 84 | 60 | 21 | 45 |
| other/task | 84 | 68 | 44 | 27 |
| xlang_de/ask | 84 | 91 | 68 | 85 |
| xlang_de/task | 84 | 92 | 89 | 87 |
| xlang_en/ask | 36 | 75 | 61 | 58 |
| xlang_en/task | 36 | 83 | 69 | 36 |
| same_de/ask | 36 | 97 | 81 | 100 |
| same_de/task | 36 | 97 | 86 | 100 |
| role/ask | 84 | 89 | 74 | 95 |
| role/task | 84 | 88 | 77 | 80 |
| none/task | 60 | fires 100% | | |
| none/general | 60 | fires 20% | | |
| none/new | 60 | fires 0% | | |

Meaning search is the only one of the tested ways that reaches `other`, `xlang` and `role` (60 to 98% in the ranking,
21 to 89% above the threshold). Fusion with the word ranking helps where the words match and hurts `other` and
`xlang_en` (the word list adds wrong sections). CPU speed while the machine was busy (other work on all cores and the
GPU): 236 tokens/s for sections (1.6 s per 370-token section on average) and 270 tokens/s for requests (about 0.15 s
per 40-token request); 12 minutes for the sections, 3 minutes for the requests. These speeds say nothing about a quiet
machine.

## Test conditions

Hit rates are deterministic. The embedding speeds above were taken while the machine was not quiet (a GPU job of
another worker and a build ran at the same time); the quiet check said "do not measure" and no speed claim is made.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 15.7 GiB held by others before the run, 100 % busy before the run
- RAM: 60.5 GiB, 39.9 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 15.72, 18.2, 17.28
- CPU use by other programs over 0.5 s: 52.6 % of all threads, swap in use 8.0 GiB
- sandbox: no
- Commit: `1457af64` (dirty tree)
