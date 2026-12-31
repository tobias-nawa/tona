# Recall: search words from a second call after the summary (#1637)

Date: 2026-12-24

Decision: the summary call keeps its prompt and schema byte for byte; a second short call in the same pause writes the
search words (`words_en`, `words_user`). Recall searches the words only when the words of the sections find nothing.
The direction "German question about an English statement" stays at 0% and is open.

## Plan (written before the runs)

- **PROOF:** (1) the summary request is unchanged (unit test: sha256 of system text, user text and schema); (2) Inkling gives
  the same summary answers in two runs with `TONA_DETERMINISTIC=1`; (3) set 4, 6 sessions, Ornith: xlang_en at 20% or more
  (the single-call design had 22 to 28%), 0 changed answers where the plain search hits, no new false alarm; (4) the time of
  the second call per section.
- **NOT BIGGER:** set 4 with 6 sessions (228 sections, 2 short calls each); Inkling 24 sections with a planted fact, 8 of
  them again.
- **STOP:** 2 of the first 8 summary answers not whole JSON; the log was read about every minute.
- **Model:** Ornith 1.5 35B Q4_K_M; Inkling 2 Mini. Sampling: temperature 0, thinking off, strict json_schema.

## Results

Ornith, set 4, 6 sessions, user sample in German (3 lines), hit at 3, final wording of the instruction:

| Class | Plain | Second call |
|---|---|---|
| xlang_en/ask (English question, German statement) | 0.0% | 27.8% |
| xlang_en/task | 0.0% | 16.7% |
| other/ask, other/task (synonyms) | 0.0%, 0.0% | 0.0%, 0.0% |
| xlang_de/ask, xlang_de/task | 0.0%, 0.0% | 0.0%, 0.0% |
| role/ask, role/task | 95.2%, 45.2% | 95.2%, 59.5% |
| false alarms none/general, none/new (30 each) | 0, 0 | 0, 0 |

Changed answers where the plain search hits: 0 of 274; 16 requests newly answered. The first wording of the instruction gave
22.2% and 16.7% on xlang_en (same run size).

Cost per section on Ornith (228 sections): the words call takes 0.94 s on average (max 1.5 s), writes 68 tokens (max 112, the
limit), and its prompt is about 1,250 tokens that the summary call already holds. The summary call takes 1.7 s. 2 of 202
words answers were cut at the limit; those sections have no words.

Inkling, 24 sections with a planted fact (deterministic mode, so the times are not those of a normal run): the summary is
whole in 24 of 24, the planted value stays in 3 of 24 (3 of 24 without any words), 55 tokens per summary; the 8 repeated
sections gave the same summary answers and the same words answers. A run without the deterministic flag gave the same summary
answer in only 3 of 8 repeats. Non-deterministic run on 10 sections: summary 1.6 s, words 1.3 s.

## Why the German direction stays at 0%

106 of 200 sections with words have German words (user sample in German), but the exact match needs the model's compound to
equal the one in the question. "below threshold" and "no shared word" are the two ways a query misses.

## Cut summaries and the retry

16 of 114 summaries (14%) of Ornith are cut at 1,024 tokens (26 of 228 in the run above). In 14 of the 16 the loop is inside
the text of the first `add` item; the grammar writes `add` before `section_summary`, so the summary was never written. The
loop guard does not fire for them: its bound is 4,096 periodic tokens and these calls end at 1,024. Without a retry a
section with a cut answer gets its extractive digest; the parser reads none of the 16 as a summary, so no looped text reaches
the index. A rescue of the text before the loop was tried on the 16 recorded answers and found nothing, because no summary
text exists in them.

Decision: when a summary answer is cut or does not parse, one more call asks the same conversation for `section_summary` alone
(`kSummaryOnlyTokens` = 60 words at 3 tokens plus 16 for the frame = 196). No ledger items come from it. Whole answers keep
request, answer and path.

Run: set 4, 6 sessions, Ornith, German sample, the same server and settings as above. 17 of 228 sections needed the retry
(7.5%); 17 of 17 retries were whole JSON (none cut again), 1.0 s and 39 tokens on average. All 17 summaries were read against
their section (messages and the Edit calls): each is true; the renames, test counts, failing tests and the planted values
(beehive interval, shift length, booking limit) match the section. One is loosely worded (2/30: "rates-in-CSV note not added
to ledger"). The 3 first sections of a session (`ledgerd` start) read as the opening goal.

| Class | Without retry | With retry |
|---|---|---|
| xlang_en/ask, xlang_en/task | 27.8%, 16.7% | 38.9%, 16.7% |
| role/ask, role/task | 95.2%, 59.5% | 95.2%, 59.5% |
| xlang_de/ask, xlang_de/task | 0.0%, 0.0% | 0.0%, 0.0% |
| false alarms none/general, none/new (30 each) | 0, 0 | 0, 0 |

Changed answers where the plain search hits: 0 of 274, 16 newly answered (as without the retry). The difference in xlang_en
between the two runs is the run to run spread of the words, not an effect of the retry.

## Compound parts for the German direction (dropped)

Ceiling, counted offline on the recorded set 4 words (84 xlang_de requests, 6 sessions): in 57 of 84 a stored word is the
beginning or end of a question word (or the reverse, parts of 4 letters or more), and in 42 of 84 such a part is held by
one section only (the gold section); the parts held by at most 3 sections reach 46. Generic parts ("einstellung") are held
by 14 sections and fall out by rarity.

Tried: in the second pass, a search-only word that is a part of a query word counts as that word when at most ln(n + 1)
sections hold a part of it (n = sections of the session, no length and no list). Result at the same cover (0.5): xlang_de
0.0% and 0.0% as before (the compound adds 1 or 2 matched words of about 8, the best candidate reaches a cover of 0.38 to
0.42), the first pass untouched (0 of 274 changed answers where the plain search hits). Lowering the cover of the second
pass to make the parts count gives false alarms at once:

| Cover of the second pass | xlang_de/ask, task | other/ask | none/general, none/new false alarms (of 30 each) |
|---|---|---|---|
| 0.50 | 0.0%, 0.0% | 0.0% | 0, 0 |
| 0.40 | 0.0%, 2.4% | 0.0% | 7, 2 |
| 0.35 | 2.4%, 4.8% | 19.0% | 9, 9 |
| 0.30 | 2.4%, 11.9% | 28.6% | 16, 13 |
| 0.25 | 2.4%, 23.8% | 28.6% | 22, 13 |

The rarity bound does not remove these false alarms, so the code was not kept (the stop rule). Open point: the cover is
low because the question's other words (filler in another language) count at 0.4 of their mass; a match of the part against
the section's own text (the trigram index) was not tried.

## Test conditions

Ornith and Inkling on one RX 9060 XT, ctx 8,192, `TONA_LOOKBACK=off` in the server (the bench sends the requests itself).
Load average 8.2 at the end of the run (other programs used 19% of the CPU threads); the times above are per call and were
taken while the machine was shared.
