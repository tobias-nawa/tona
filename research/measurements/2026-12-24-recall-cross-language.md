# Recall across languages: which signal can find a statement in another language (#1637)

Date: 2026-12-24

Question: a German question about an English statement finds nothing (0%); an English question about a German statement
reaches 28 to 39% with the model-written search words (`2026-12-24-recall-words-second-call.md`). Which signal that needs
no word list, no second model and no delay of the answer closes the gap, for any language pair?

## Prior art

- Document translation beats query translation for BM25 in most of the cross-language studies found (CLIRudit,
  English-French scientific documents, arXiv 2504.16264); the failure of query translation is a translated keyword that is
  not the word the document uses, which is the failure seen here. Query translation wins in some domains (medical).
- Generative query expansion with multilingual LLMs helps most for the languages with the weakest baseline
  (arXiv 2511.19325); it works on the query side, at question time, so it adds delay and was not an option here.
- No paper found on document-side keyword expansion in a second language for sparse retrieval; the survey arXiv 2509.07794
  covers the query side. The idle-time words of this engine are document-side expansion.

## Plan (written before the runs)

- **PROOF:** on fact sets 3 and 4 (6 sessions each, 42 xlang_de and 18 xlang_en requests per style) and a new set 5 (French
  statements and questions, English statements, same classes): the weak direction clearly up, 0 changed answers where the
  plain search hits, no more false alarms (none/general, none/new), processor time within 5%.
- **Candidates on the host first (no model run):** (a) acceptance by the margin between the best and the second section
  instead of an absolute cover; (c) shared tokens (names, numbers, identifiers); (d) the token embedding table of the loaded
  model. Compounds split with a rarity bound are not repeated (dropped in the second-call file).
- **NOT BIGGER:** recorded words and recorded relaxed runs; embeddings of the words of 6 sessions per set.
- **STOP:** a candidate whose ceiling is under 10 points in the weak direction is dropped.

## Result of the host step

(c) and (a), from the recorded relaxed runs (cover 0, one term; words of the second-call run, search fallback on):

| Set | Class | Requests | Gold shares a word with the question | Gold ranked first (cover 0) | Right / wrong at margin 0.2 (min 2 words) |
|---|---|---|---|---|---|
| 3 | xlang_de/ask | 42 | 4 | 0 | 0 / 2 |
| 3 | xlang_de/task | 42 | 9 | 3 | - |
| 4 | xlang_de/ask | 42 | 7 | 1 | 0 / 3 |
| 4 | xlang_de/task | 42 | 17 | 5 | - |
| 3 | xlang_en/task | 18 | 17 | 12 | 4 / 0 |
| 4 | xlang_en/task | 18 | 18 | 11 | 1 / 0 |

Shared words are not there: the ceiling of any rule on the words is 10 to 17% of the German requests. (c) has nothing to
work on in the bench, and the margin rule adds at most a few xlang_en hits (set 3 task: 4 to 6 of 18 at margins 0.1 and 0.2,
0 wrong; false alarms none/general 16 of 30 at margin 0.1, 1 of 30 at 0.2, none/new 0 of 30).

(d) the token table of the loaded model (`work/tmp/d/dexp.py`, scratch): each word of a text is the mean of the table rows
of its tokens, centered on the mean over all words and normalized. For each question word that no section holds, the best
cosine against the rare words of each section (held by at most ln(n + 1) + 1 sections), standardized over the sections,
summed over the question words. No threshold, hit at 1 / 3 / 10 over 6 sessions:

| Model | Set | xlang_de/ask | xlang_de/task | xlang_en/ask | xlang_en/task |
|---|---|---|---|---|---|
| Ornith | 3 | 0 / 4.8 / 54.8 | 0 / 2.4 / 40.5 | 11 / 11 / 33 | 11 / 11 / 28 |
| Ornith | 4 | 0 / 2.4 / 64.3 | 0 / 2.4 / 47.6 | 5.6 / 16.7 / 38.9 | 0 / 5.6 / 38.9 |
| Inkling | 3 | 2.4 / 4.8 / 69.0 | 0 / 4.8 / 76.2 | 33 / 67 / 89 | 11 / 39 / 83 |
| Inkling | 4 | 2.4 / 4.8 / 66.7 | 0 / 2.4 / 71.4 | 28 / 56 / 78 | 5.6 / 33 / 72 |

The right section is in the top 10 (26% is chance with 38 sections) and never in the top 3: the sections that hold German
statements lie closer to a German question than the English section with the fact. Accepting the first section when it
leads the second by 1.0 of the standard deviation over the sections gives 0 right of 42 in every cell for the German
direction, with 0 to 21% wrong sections, and 0 to 6% right in the English direction. Removing the language effect (the
mean score of every section over all requests of the session is subtracted before the standardization) lifts none/general
false alarms to 18 of 30 and none/new to 22 of 30 (margin 0.5) and still gives 0 right in the German direction (10 to 36%
wrong sections). Decision: the token table is dropped as the signal for the weak direction (same finding as arm D in
`2026-12-22-recall-arms.md`, now with a margin rule on sets 3 and 4 and both default models); input embeddings carry too
little cross-language meaning for a rule without false alarms.


## The words call with a translation instruction

Plan: the second short call after the summary asks for the key terms of the section in the language of the user (the usual
compound, its parts, one or two variants; nothing for names, numbers and code). `tools/compaction/recall_words_call.py` sends
the engine's call with either wording to a running server (summary call cached, strict two-list schema, reasoning off); the
sample of the user's language is the German statements of the session's own German facts (a first run took the sample from
facts that the session states in English and gave the translations away: it was discarded).
**PROOF:** xlang_de at least 20 points up on set 4, no changed answer where the plain search hits, no false alarms.
**NOT BIGGER:** set 4, Ornith, 3 sessions (21 requests per xlang_de class, 9 per xlang_en class). **STOP:** after the first 3 sessions.

Ornith, set 4, sessions 0 to 2, search words as a fallback, hit at 3 (false alarms for none):

| Class | Engine wording (recorded run) | Translation wording |
|---|---|---|
| same/ask, same/task, inflect/ask, inflect/task | 21 of 21 each | 21 of 21 each |
| xlang_de/ask, task | 0 of 21, 0 of 21 | 0 of 21, 0 of 21 |
| role/ask, role/task | 19 of 21, 11 of 21 | 19 of 21, 11 of 21 |
| same_de/ask, task (German statement, German question) | 6 of 9, 0 of 9 | 6 of 9, 1 of 9 |
| xlang_en/ask, task | 6 of 9, 5 of 9 | 6 of 9, 4 of 9 |
| none/general, none/new (15 each) | 0, 0 | 0, 0 |

Cost per section: 61 completion tokens and 2.8 s (translation wording) against 79 tokens and 4.3 s (engine wording, same
run on a shared machine). Answers that changed: 3 lost, 3 gained of 246. The same-language classes and the roles are
equal; the two wordings differ only by one request each way.

Why xlang_de does not move: in 16 of 21 requests the German question shares no word with the words of the gold section
even now, and in the other 5 the shared word is one of three or four content words, under the cover. The question words
are compounds that translate the English terms word by word (Wendeabstand for "turning interval", Schichtlaenge for "shift
length"); the model writes Patrouille and Schicht, a correct translation that is not the compound of the asker. The words
are common German compounds in form, but about 6 of 20 in set 4 and 6 of 24 in set 3 are rare as a real user's word
(Jaetetrupp, Schubkarrenpool, Vogelscheuchenwettbewerb). Replacing them would not change the cause: no translation gives
the asker's compound.

## The question side: the model translates the key words of the question (dropped)

Plan: when the plain search finds nothing, the loaded model writes the key words of the question in English (one short
call, `tools/compaction/recall_query_words.py`), and the search runs again with them added to the question
(`recall_bench.py --query-words`). The German question "Jaetetrupp" would give "weeding crew", which shares a word with
"weed patrol". **PROOF:** at least 5 of 42 xlang_de requests found per class (the rule of the coordinator: fewer than 5 of
21 is dropped), no false alarm. **NOT BIGGER:** set 4, Ornith, 6 sessions, 582 questions (all of them, to also see the other
classes). **STOP:** one pass.

Cost: 21.9 completion tokens and 0.47 s per question, 90 prompt tokens, a separate short call (no cached prompt shared with
the chat).

Set 4, 6 sessions, hit at 3, the words of the engine as the base:

| Class | Base | With question words |
|---|---|---|
| xlang_de/ask, task (42 each) | 0, 0 | 0, 1 |
| xlang_en/ask, task (18 each) | 9, 6 | 9, 6 |
| same_de/ask, task (18 each) | 12, 0 | 14, 2 |
| other/ask, task (42 each) | 0, 0 | 0, 0 |
| role/ask, task (42 each) | 40, 23 | 40, 23 |
| none/general, none/new (30 each) | 0, 0 | 0, 0 |

Result: 1 of 84. The model translates the question's words correctly into words of its own ("Jaetetrupp" to "squad",
"Schichtlaenge" to "shift length"), and the section's words are the ones of another author ("weed patrol", "stint"): the
two sides need the same word for one thing, and neither side knows the other's choice. That is the bound of a lexical
route in both directions. Same-language German questions gain 4 of 36 (the translation words reach a German statement that
has English technical words); no false alarm. That gain is not a reason to build the call: it costs a model call on every
request that finds nothing, for 11% of one class.

Decision: no question-side call. Cross-language recall of a word that neither side shares stays at 0% on this bench; the
embedding route (a second model) is outside the rules of this task. Closed for rc.9.

## Set 5 (French user, English statements and the reverse), plain search without words

`bench/quality/recall-set5.json` holds 20 facts of a choir club (English statements, French statements and questions), same
classes as sets 3 and 4, written before any run. Plain search (shipped options, no words), 6 sessions: same 100%, same
language (French) ask 100% and task 44%, role ask 83%, xlang_de (French question, English statement) 0 of 42 and 0 of 42,
xlang_en (English question, French statement) 1 of 18 and 1 of 18, false alarms none/general 2 of 30, none/new 0 of 30.
