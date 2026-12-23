# Recall bench: language classes and the four arms (plan, written before the run)

Question: do word options hold across languages and mixed text, and which extra mechanism closes the remaining gap
(other words for the same thing, a question in another language) without a second model in the product?
Test data only: `bench/quality/recall-langs.json` is never training data for the decision model (#1643).

## Items

- Sets: fact set 1 (tuning), fact set 2 and the language sets (first run reported).
- Language sets: DE, FR, ES, IT, mixed German-English; request classes same word, other word form, other words,
  English question about a foreign statement (`toen`), foreign question about an English statement (`cross`);
  false alarms `none/general` and `none/new` per language. Smoke set PL, TR, RU, JA, ZH: nothing may break and a
  same-word request must find its section.
- Settings: shipped (plain), E, F (shipped default), G (F plus `inside`), and F plus `requests` for tool sessions.

## Arms (each alone and on top of F; threshold chosen on set 1, false alarms read on the other sets)

| Arm | What | Expectation | Drop rule |
|---|---|---|---|
| A | model writes 8 to 12 search words per section (own language, English, code terms) | other words +25 points or more, 80 completion tokens or fewer per section | false alarms above 10% on none/general or none/new, or same/form drop more than 3 points |
| B | dictionary alternatives after word lookup, weight 0.6 | other words +10 points on DE and EN, little elsewhere; weak for FR, ES, IT | no gain over F on other words, or false alarms +5 points |
| C | static multilingual vectors, 8 bit, cut to frequent tokens | cross-language +30 points; false alarms need a threshold | cross-language gain under 15 points, or shipped size over 100 MB |
| D | token table of the loaded model, IDF mean, mean and first component removed | between B and C; costs no download and no RAM | no gain over F, or worse than C by more than 15 points on every class |
| Ref | Qwen3-Embedding-0.6B | upper bound for C and D | none, comparison only |

Reported per arm: hit at 3 per class and language, false alarms, download size, extra RAM, time per request.
Share-alike dictionary data is a measurement arm only and is never committed.

## Request statistics (tool-driven sessions)

Expectation: weighting query words by one minus the share of earlier requests that contain them lowers firing on the
30 real requests from 22 to 15 or fewer with no loss of the needed recalls (tokens added per call drop by a third).
Drop: a needed recall is lost in the replay, or the none/task false alarms stay at 100%.

## Results: word options per language (CPU probe, 12 sessions per set, first run on the language sets)

Hit at 3 in percent; false alarm classes are the share of requests that recall something. Shipped = legacy words, E =
identifiers and English stemming with cover 0.40, F = shipped default (unicode words, shared start, unknown 0.4),
G = F plus `inside`.

| Class | shipped | E | F | G |
|---|---|---|---|---|
| same word, de / fr / es / it | 8 / 50 / 29 / 92 | 25 / 71 / 71 / 100 | 65 / 100 / 100 / 100 | 52 / 100 / 100 / 100 |
| other word form, de / fr / es / it | 0 / 0 / 0 / 12 | 12 / 60 / 50 / 29 | 62 / 100 / 100 / 100 | 50 / 100 / 100 / 100 |
| other words, de / fr / es / it | 0 | 0 | 0 | 0 to 4 |
| English question about a foreign statement (toen), de / fr / es / it | 0 / 10 / 0 / 17 | 0 / 19 / 0 / 23 | 0 / 46 / 6 / 42 | 21 / 46 / 6 / 42 |
| foreign question about an English statement (cross) | 0 | 0 | 0 | 0 |
| mixed German-English: same / form / other | 58 / 17 / 0 | 75 / 71 / 8 | 75 / 79 / 17 | 75 / 79 / 17 |
| smoke pl / tr / ru / ja / zh, same | 100 / 100 / 0 / 0 / 0 | 100 / 100 / 0 / 0 / 0 | 100 across | 100 across |
| smoke, other word form: pl / tr / ru / ja / zh | 0 / 0 / 0 / 0 / 0 | 0 / 33 / 0 / 0 / 0 | 67 / 67 / 100 / 33 / 67 | same as F |
| false alarms none/general, de / fr / es / it | 0 | 0 | 0 / 25 / 0 / 75 | 0 / 25 / 0 / 75 |
| false alarms none/new, all four | 0 | 0 | 0 | 0 |

Read: F lifts every language the shipped words did not handle and nothing breaks on the smoke set (Cyrillic, Han, kana
and Polish now work; shipped finds nothing in Russian, Japanese and Chinese). German is weaker than FR, ES and IT
(65 against 100) because of compounds. The decision rule for the false alarms (10% and at most 5 points above shipped)
fails for Italian (75%) and French (25%) on the general question: its frame words ("valore", "servizio", "piccolo")
match a section through the shared start at cover 0.50 to 0.58, just above the cut. Italian and French have no
language stop list, so the frame words count as much as any word. Next candidate: a statistics-based stop rule
(words that more than a third of the sections hold count nothing), measured on all sets before it changes a default.

## Results: the arms (CPU, same sessions; dense scores use one threshold chosen on set 1)

Tables per class and arm: `work/tmp/arms*` (scratch). Summary (hit at 3 without a threshold; the threshold column is
the share that also passes a threshold chosen on set 1 and applied unchanged):

| Class | F words | B dictionaries | C potion best match | D Inkling table best match | D Ornith table best match |
|---|---|---|---|---|---|
| other words, set 1 / set 2 | 0 / 2 | 0 / 2 | 22 / 62 | 18 / 36 | 20 / 40 |
| other words, de fr es it | 0 | 0 | 72 | 92 | 92 |
| other words, mixed | 17 | 21 | 92 | 100 | 96 |
| xlang_de (set 1 / set 2) | 0 / 0 | 0 / 0 | 28 / 48 | 26 / 28 | 9 / 14 |
| toen / cross (langs) | 0 / 0 | 2 / 0 | 8 / 18 | 6 / 6 | 5 / 2 |
| same_de (set 1 / set 2) | 64 / 78 | 84 / 86 | 100 / 100 | 98 / 100 | 85 / 100 |

Above the set 1 threshold the dense arms keep little of this: other words falls to 0 to 8% on sets 1 and 2 and to 0
for the token tables on the language sets when the threshold is the best cosine, and to 2 to 38% with the best cosine
in standard deviations above the request mean (z). The false alarms do not transfer either: none/general reaches 25
to 100% on the language sets for the token tables, and none/task is 100% for every arm that was not tuned for it. The
scores of a request depend on the other sections of the session, so one number chosen on one bench is not a
threshold for another.

Verdicts against the rules above:
- B: no gain on other words (0 to 2% against F); gains only for same-word German (+20 on set 1, +8 on set 2) and mixed
  same (+17). Drop as the mechanism for other words. Kept as a measurement arm only (CeCILL-C, CC BY-SA sources).
- C and D: the signal is there (other words 72 to 100% at 3 on the language sets for D, up to 62% for C on set 2;
  `xlang` stays at 26 to 50%), but not one threshold lets it fire without false alarms. Not adopted. Needs a relative
  rule or a trained judge (#1643) on top of the top 3 candidates.
- No arm recovers the cross class (`cross`, `toen`: 0 to 19%): a question in one language about a statement in another
  is out of reach for static tables built on word pieces here.

## Results: request statistics on recorded tool-driven sessions (8 sessions, 153 model calls, 30 new user requests)

Query built as the engine builds it (`current_request`: newest user message and the steps after it, clipped to 3000
characters), one probe run per model call, all archived sections but the last three searchable.

| Setting | calls that recall something | selection changes | tokens added at the changes | new requests that recall something |
|---|---|---|---|---|
| shipped words | 74 of 153 | 71 | 119,000 | 25 of 30 |
| F | 119 of 153 | 72 | 172,000 | 25 of 30 |
| F plus `requests` | 119 of 153 | 75 | 168,000 | 25 of 30 |

Read: with the engine's own query, F recalls in 78% of the model calls against 48% for the shipped words and adds 44%
more tokens at the points where the selection changes. Weighting by the share of earlier requests (`requests`) changes
the tokens by 2% and the firing by nothing. Drop rule (firing 22 to 15 or fewer on the new requests) is not met:
dropped for tool-driven sessions. The cause is in the query, not in the wording statistics: the steps after the user
message carry file names and tool output that match sections that read the same files. Next idea (ii) (no recall for a
section whose content is still in the prompt, or whose words come from the tool steps of the current request only) is
not yet measured.

## Drop record: frame words by statistics

Option tried: a query word that more than a share of the archived sections hold counts nothing (shares 0.25, 0.33 and
0.5, sessions with 8 sections or more), as a language-free stop rule. Expectation: Italian and French false alarms on
the general question fall to 10% or less without a loss elsewhere. Result: no change for Italian (75%) and French
(25%); set 2 same_de 78 to 72 (0.25 and 0.33) or 76 (0.5), none/general 0 to 3%. The matched words of the false alarms
are the words of the topic itself (the general question names the planted thing), so no frame rule removes them.
Dropped; the code was not kept. The Italian and French general-question false alarms stay open and are reported as a
limit of the word search alone; a judge on the top candidates (#1643) is the next step.

## Decision: arms B and C dropped

B (dictionaries): no gain on other words (0 to 2%), only same-word German (+8 to +20). C (static vectors): the same
signal as D on other words, but a download of 13 to 52 MB; D (token table of the loaded model) is as good and free.
Both dropped. The scripts stay as measurement tools (`recall_dict.py`, `recall_static.py`); share-alike dictionary
data is never committed.

## Candidate quality of the two-stage design (words F, token table of Inkling in best-match mode, both joined)

Ranking without any threshold; hit at 1, 5 and 10 per group, tool: `recall_candidates.py` (candidate files for the
decision model are written by it; set 1 = tuning, set 2 and the language sets = unseen).

| Group | Set 1 F | Set 1 table | Set 1 joined | Set 2 F | Set 2 table | Set 2 joined | Languages F | Languages table | Languages joined |
|---|---|---|---|---|---|---|---|---|---|
| same word, at 1/5/10 | 97/100/100 | 95/99/99 | 97/100/100 | 100/100/100 | 100/100/100 | 100/100/100 | 98/100/100 | 100/100/100 | 99/100/100 |
| other word form | 100/100/100 | 90/95/98 | 95/99/100 | 100/100/100 | 98/100/100 | 99/100/100 | 99/100/100 | 99/100/100 | 99/100/100 |
| role | 54/63/85 | 35/61/82 | 35/61/88 | 100/100/100 | 83/90/95 | 92/95/95 | - | - | - |
| other words | 11/17/23 | 15/26/38 | 10/23/35 | 13/21/21 | 24/40/45 | 20/38/43 | 44/80/81 | 56/97/100 | 56/97/100 |
| other language (xlang, toen, cross) | 18/34/42 | 13/46/59 | 11/50/60 | 12/29/30 | 18/57/69 | 12/60/72 | 3/4/6 | 2/11/20 | 2/12/21 |

Read:
- Same word and other word form are solved at the candidate stage (hit at 5 is 99 to 100 everywhere). The 65% for
  German same-word after the cover rule is not a ranking problem: the right section is ranked first in 96% of the
  German requests. The cover rule drops it because German function words ("was", "hatten", "wir", "als", "vereinbart")
  have no entry in the English stop list and count in the cover (unseen words weigh 0.4 each). A judge removes this.
- Other words is the hard class on sets 1 and 2 (table at 10: 38 and 45%) and nearly solved on the language sets
  (97 to 100% at 5 and 10). Reading 205 misses at 10 on sets 1 and 2: 142 (69%) have a routine work section
  (write, rename, explain or read a file of the same domain) as their first candidate, because the generated
  paraphrases ("border width", "stack tally", "preset nation" for the planted words) are far from the section words
  and the domain nouns of the filler sections (store, report, balance) match better. The other 31% are paraphrases
  with no shared meaning to a model without a language context. The language sets use closer pairs and shorter
  filler, which is why they are higher.
- The language crossing (a question in one language about a statement in another) stays low even at 10 (20 to 21% on
  the language sets, 59 to 72% on sets 1 and 2 where only the two German-English facts are crossed).
- Joining by rank fusion adds little over the better of the two for hit at 10 and does not lose the F strength for
  same-word requests. Ceiling of the two-stage design with a perfect judge on 5 candidates: same, form, role 95 to
  100%, other words 23 to 97% (set 1 to language sets), other language 12 to 60%.

## Fallback for the words F as default (release condition: false alarms on general questions at most 10% in every language)

No cover value reaches the false alarm target together with the F hit rate, but a stricter cover keeps every
language below 10% and still beats the shipped words on the same-word and word-form classes everywhere. Set 2 and
the language sets, first run, cover only changed:

| Cover | same de/fr/es/it | form de/fr/es/it | none/general de/fr/es/it | set 2 same / inflect / role | same_de set 2 |
|---|---|---|---|---|---|
| shipped words | 8/50/29/92 | 0/0/0/12 | 0/0/0/0 | 38 / 0 / 23 | 8 |
| F 0.50 | 65/100/100/100 | 62/100/100/100 | 0/25/0/75 | 99 / 95 / 97 | 78 |
| F 0.55 | 38/94/96/100 | - | 0/17/0/17 | 90 / 86 / 93 | 53 |
| F 0.575 | 19/81/85/100 | 17/77/83/100 | 0/17/0/17 | 89 / 85 / 92 | 32 |
| F 0.59 | 19/77/62/100 | 17/73/58/100 | 0/8/0/0 | 82 / 79 / 68 | 24 |
| F 0.60 | 19/77/60/100 | 17/73/56/100 | 0/8/0/0 | 68 / 67 / 68 | 24 |

Fallback if the judge does not arrive: F with cover 0.59. It meets the false alarm target in every language and beats
the shipped words on every same-word and word-form class, but it gives up half of the F gain in German (19% against
65%) and Spanish (62 against 100). A request-statistics weight (`requests`) did not change these numbers.

## Plan: word weight from the tokenizer of the loaded model (written before the run, first numbers below)

Idea: in a BPE vocabulary a word that is one early token is common in every language the model knows; such a word
counts little in the cover (`recall_scale.py`: scale 1 for words of several tokens, min(1, id / (alpha * vocabulary))
for one token; query side only, `RecallOptions::word_scale`). Tuning: alpha on set 1 and the language sets,
first run on set 2. Goal: same word at 95% or more in all languages and false alarms on general questions at most
10%, at cover 0.50, so that this replaces the cover 0.59 fallback.
Expectation: German same word 65 to 90, Italian and French general false alarms at most 10%, no loss in French,
Spanish, Italian. Drop: any language loses more than 5 points of same-word hit, or a general question stays above 10%.

First numbers (Ornith tokenizer, language sets, cover 0.50; same word de/fr/es/it, general false alarms de/fr/es/it,
same/mixed): F 65/100/100/100, 0/25/0/75, 75; alpha 0.05: 75/85/100/100, 0/25/0/8, 71; alpha 0.10: 71/77/100/100,
0/25/0/8, 54; alpha 0.20: 71/71/100/92, 0/25/8/8, 54. Read: Italian general false alarms fall from 75 to 8% and
German rises by 6 to 10 points, but French loses 15 to 29 points and its false alarm stays at 25%, and the mixed class
loses. Does not meet the goal yet. Open: the token id is only a rank proxy (in the Inkling vocabulary the whole-word
tokens sit in one block that starts at id 149,900, so ids are not comparable across models), the weight also lowers the
topic words that are common technical words ("limit", "journal", "timeout" are single early tokens).

Split before the sweep (fixed in `recall_langs.py split_half`, seed "langs-split"): the word weight is tuned on fact set 1
plus the language sessions l0..l11 listed by that function (sessions 0, 2, 4, 5, 7 and 9;
`--half tune`); the first run for the verdict is fact set 2 plus the other six sessions and the five smoke sessions
(`--half held`). The numbers above (all sessions) were looked at before the split and count as exploration only. Rule: at
most two further variants (merge rank, merge rank with section words at full weight); if neither reaches the goal on the
held-out half, the cover 0.59 fallback stays and the judge is the route.

## Result: tokenizer word weight on the split language sessions (cover 0.50 unless noted; same word de/fr/es/it | general-question false alarms de/fr/es/it)

Merge rank of the Ornith vocabulary as the rank (`--scale-by merges`), n = 12 requests per language and class in each half.

| Setting | Tuning half: same | Tuning half: false alarms | Held-out half: same | Held-out half: false alarms |
|---|---|---|---|---|
| F | 67/100/100/100 | 0/0/0/100 | 62/100/100/100 | 0/50/0/50 |
| F, merge rank, alpha 0.02 | 67/100/100/100 | 0/17/0/17 | - | - |
| F, merge rank, alpha 0.05 | 75/92/100/100 | 0/0/0/17 | 75/79/100/100 | 0/50/0/0 |
| F, merge rank, alpha 0.10 | 75/83/100/100 | 0/0/0/17 | - | - |
| F, merge rank, scale only unseen words, alpha 0.05 | 67/100/100/100 | 0/17/0/100 | - | - |
| F, merge rank, scale only unseen words, alpha 0.20 | 71/100/100/100 | 0/17/33/100 | - | - |
| F, cover 0.59 (fallback) | 17/79/62/100 | 0/0/0/0 | 21/75/62/100 | 0/17/0/0 |

Verdict: the goal (same word 95% or more in every language, false alarms at most 10%) is not reached by either
variant on the tuning half, so the rule stops the sweep there; the held-out first run of the best tuning setting (merge
rank, alpha 0.05) confirms it: German 75 and French 79 for the same word, French false alarm 50%. Dropped: the weight
helps Italian (false alarms 100 to 0 or 17%) and German (+8 to +13 points), costs French same word (100 to 79 to 92) and
does not remove the French false alarm; scaling only the unseen words changes the German function words but leaves
the Italian false alarms. The code stays behind a case field (not an engine option) for later use with the trained
judge. Fallback measured on the held-out half: cover 0.59 gives general-question false alarms 0/17/0/0, so French is
still above 10% on 12 requests (2 hits); cover 0.60 is the next step if the judge does not arrive. Smoke set at cover
0.59: same word 100% in Polish, Turkish, Russian, Japanese and Chinese.

## Cover choice: false alarms on 360 realistic general and no-match requests, and what a false alarm costs (2026-12-22, evening)

Data: `bench/quality/recall-negatives.json` (60 requests per language group de, en, es, fr, it, mixed: 30 general, 30 no-match,
in ordinary wording, written for this check; 30 per language and half; halves fixed by `recall_negatives.py split`). Every request runs against
the 12 language sessions, so one request gives 12 trials; the table shows false alarms / trials [95% interval of the trials], and the
number of distinct requests (of 30 per language and half) that fire in at least one session. Trials of one request are not independent: the interval is too narrow
in that sense; the request counts show the real spread. Choosing half = the half used to choose, first run = the other half, read once.

| Lang | Half | cover 0.5 | cover 0.55 | cover 0.59 | cover 0.6 | cover 0.65 |
|---|---|---|---|---|---|---|
| de | choose | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| de | first | 8/360 [1, 4]; 2 of 30 | 6/360 [1, 4]; 2 of 30 | 1/360 [0, 2]; 1 of 30 | 1/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 |
| en | choose | 59/360 [13, 21]; 9 of 30 | 35/360 [7, 13]; 6 of 30 | 30/360 [6, 12]; 3 of 30 | 29/360 [6, 11]; 3 of 30 | 22/360 [4, 9]; 2 of 30 |
| en | first | 8/360 [1, 4]; 2 of 30 | 1/360 [0, 2]; 1 of 30 | 1/360 [0, 2]; 1 of 30 | 1/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 |
| es | choose | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| es | first | 4/360 [0, 3]; 3 of 30 | 2/360 [0, 2]; 2 of 30 | 1/360 [0, 2]; 1 of 30 | 1/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 |
| fr | choose | 7/360 [1, 4]; 2 of 30 | 2/360 [0, 2]; 1 of 30 | 2/360 [0, 2]; 1 of 30 | 2/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 |
| fr | first | 6/360 [1, 4]; 2 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| it | choose | 3/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| it | first | 1/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| mixed | choose | 5/360 [1, 3]; 3 of 30 | 3/360 [0, 2]; 2 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |
| mixed | first | 1/360 [0, 2]; 1 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 | 0/360 [0, 1]; 0 of 30 |

Cost of a false alarm (all 4,320 trials per cover; tokens of the recall block the probe adds): cover 0.50: 102 false alarms, mean 978, maximum 2,617 tokens; 0.55: 49, mean 780, max 2,081; 0.59: 35, mean 781, max 2,021; 0.60: 34, mean 744, max 1,989; 0.65: 22, mean 777, max 1,989. The recall block enters the prompt only at a batch (checked by `test_lookback_shape`); a false alarm therefore costs one change of the prompt head at that batch (the cached prefix after the block is computed again) and about 780 tokens of context until the next batch that drops it.

The gain side (hit at 3, same word and other word form, before the choice; tuning = fact set 1 and the tuning half of the language sessions, first run = fact set 2 and the held-out half; n = 24 requests per language and class in each half):

| Cover | Set 1 same / inflect / same_de / role | Tuning half same de/fr/es/it | Held-out half same de/fr/es/it | Set 2 same / inflect / same_de / role |
|---|---|---|---|---|
| 0.50 | 100 / 100 / 64 / 36 | 67/100/100/100 | 62/100/100/100 | 99 / 95 / 78 / 97 |
| 0.55 | 100 / 100 / 31 / 25 | 42/96/92/100 | 33/92/100/100 | 90 / 86 / 53 / 93 |
| 0.59 | 99 / 98 / 22 / 18 | 17/79/62/100 | 21/75/62/100 | 82 / 79 / 24 / 68 |
| 0.60 | 98 / 97 / 22 / 18 | 17/79/62/100 | 21/75/58/100 | 68 / 67 / 24 / 68 |
| 0.65 | 94 / 90 / 17 / 12 | 4/67/33/100 | 0/50/29/100 | 65 / 64 / 8 / 64 |

Read:
- The false alarms on the templated bench class (Italian 75%, French 25%) were an artifact of the template: its general question names the planted thing ("quale valore per {thing}"), so the topic words are in the section. With requests in ordinary wording cover 0.50 gives 0 to 2% of the trials in German, Spanish, French, Italian and mixed text on the first-run half (8/360 in German, 4 in Spanish, 6 in French, 1 in Italian and in mixed text), and 0 to 1.5% on the choosing half except French 2% and mixed 1.4%.
- English is the language that fires: 59/360 trials (16%, [13, 21], 9 of 30 requests) at cover 0.50 on the choosing half, 8/360 on the first-run half; 35/360 (10%) at 0.55; 30/360 (8%) at 0.59, then 22/360 (6%) at 0.65. The sessions of this bench carry English filler work sections, so general English questions share words with them.
- Cover costs German same word: 62 to 67% at 0.50, 33 to 42% at 0.55, 17 to 21% at 0.59 (the loss of the main language). The decision between 0.50 and 0.59 is therefore between a measured English false alarm rate of 8 to 16% on the choosing half (2% on the first-run half) and a loss of 40 to 45 points of German same-word hits. No change of the cover default beyond 0.59 was made by this measurement; the choice is the coordinator's.


## Decision: default cover 0.50, intervals by request, English false alarms

Decision: the default cover of the recall search is 0.50 (`CompactParams::recall_cover`; env `TONA_LOOKBACK_RECALL_COVER` overrides it).

- On the first-run half every language is at or below 2% of the trials (limit 10%).
- Cover 0.59 would cost German 40 to 45 points of same-word recall (62% to 21% on the held-out half).
- A false alarm costs about 980 tokens at a batch (mean at 0.50; at most 2617) and happens once per batch, while a miss costs the answer.

Weak side: English on the choosing half is 59/360 trials (16%), 9 of 30 requests; both halves together 67/720 trials (9%). English is close to the limit.

Intervals: the 360 trials of a language and half are 30 requests times 12 sessions, so the trials are not independent. `recall_negatives.py` now reports a bootstrap over the requests (2000 resamples of whole requests, 95%), not Wilson over the trials. Per language group at cover 0.50, 15 requests per class and half (choosing / first-run half, rate of the 180 trials, interval by request):

| Group | Choosing half | First-run half |
|---|---|---|
| en general | 16.1% [0, 34] | 3.9% [0, 12] |
| en new | 16.7% [3, 36] | 0.6% [0, 2] |
| de general / new | 0% / 0% | 2.2% [0, 7] / 2.2% [0, 7] |
| fr general / new | 3.9% [0, 11] / 0% | 1.1% [0, 3] / 2.2% [0, 7] |
| es general / new | 0% / 0% | 1.7% [0, 4] / 0.6% [0, 2] |
| it general / new | 0% / 1.7% [0, 5] | 0% / 0.6% [0, 2] |
| mixed general / new | 1.7% [0, 4] / 1.1% [0, 3] | 0% / 0.6% [0, 2] |

The intervals of the English choosing half reach 34 to 36%, because 3 to 6 of 15 requests carry all of the false alarms.

English false alarms, read request by request (the 11 English requests that fire at 0.50 on either half, the shared words with the section that was taken):

| Request | Sessions that fire (of 12) | Shared words |
|---|---|---|
| Which log level should a small service run at in production? | 12 | production, service, small (of a section that describes the service) |
| What is seed data for, and how do you keep it maintainable? | 9 | and, for, how, keep |
| How do union types differ from enums in TypeScript? | 8 | from, how |
| Please explain how to name test functions so a failure is self-explanatory. | 7 | explain, failure, how, name, please |
| Write a test for the new parse_address function, please. | 12 | for, please, the, write |
| We need an auditor role with read-only access to all reports. | 12 | need, read, with |
| Add a test checking that logout destroys the session. | 2 | add, the |
| Generate TypeScript types for the weather API response. | 2 | for |
| Let's add an XML export format, including a schema file. | 1 | add |
| Write a small CLI that lists all invoices of one customer. | 1 | write, small |
| Can you write a function that reads semicolon-separated CSV files? | 1 | write |

Cause: there is no single one. In 8 of the 11 the shared words are frame words of requests (how, for, please, write, add, need, with, the) that meet a short section of the English filler work (for example "Please make audit faster for large entry files.", "Please write the rules export for rule data."), whose few words are almost all frame words, so a request that shares 3 of 5 of them reaches the cover. In 3 the shared words are domain nouns of the planted facts (service, production). A stop list of English frame words would be one fix, but it is the frame-word rule that was tried and dropped (the section "Drop record: frame words by statistics"), and a language-specific list is excluded by the language direction. No fix was proposed or tuned. The judge model of #1643 decides "fits or not" for the candidates this search produces, and takes over these cases.

First run on a fresh set (30 new English requests, 15 general and 15 new, written for this check, after the cover choice, `bench/quality/recall-negatives-fresh-en.json`; no tuning was done before it), cover 0.50, 12 sessions: 16 of 360 trials fire (4.4%), 4 of 30 requests (2 general, 2 new), mean 857 tokens at a false alarm and at most 2081. Within the limit of 10%, and consistent with the first-run half of the main set (8/360). The choosing-half result of 16% is the high end.

## Drop record: no recall for a section whose words the prompt already holds (idea ii)

What the code does today: `update_recall` takes candidates from the closed sections before the cut (the part that left the
verbatim window) and from the archive, and skips only the sections that are already in the recalled block. The verbatim
window is outside the candidates by construction. A section whose summary or digest stands in the frozen head can still be
recalled (the verbatim text then comes in addition to the summary), and nothing compares the words of a candidate with the
text the prompt carries.

Plan: an option that skips a candidate when the share of its words that the verbatim part of the prompt holds reaches a
threshold. The share counts each word by its rarity among the candidates (the idf of the search), the prompt words are those
of the messages after the compacted head except the newest user message (the request itself; the steps after it count, they
carry the tool output that read the same files). Tested offline in the probe on the 8 recorded sessions (153 model calls,
30 new user requests, cover 0.50, words F) and on the planted-fact benches (sets 1 and 2, 12 sessions each). The head of the
real engine (summaries, ledger block) is not modeled offline; only the verbatim tail is.

Results (the share of the 63 sections taken at the 30 new requests): median 0.30, maximum 0.65; 20 sections at 0.4 or more,
5 at 0.5, 3 at 0.6, none at 0.7. At all 285 taken sections of the 153 calls: median 0.36, 42 at 0.5 or more, none at 0.7.
No section in the recorded sessions is in the prompt as a whole or nearly so.

| Threshold | calls that recall something | new requests that recall something | tokens at the new requests | set 1 same-word hit at 3 | set 2 same-word hit at 3 |
|---|---|---|---|---|---|
| off (cover 0.50, words F) | 119 of 153 | 25 of 30 | 70,253 | 100% | 100% / 98.8% (ask / task) |
| 0.8 and above | 119 | 25 | 70,253 | 100% | unchanged |
| 0.6 | 115 | 23 | 66,262 | 78.6% | 100% / 98.8% |
| 0.5 | 110 | 23 | 65,925 | 45.2% | 59.5% / 58.3% |
| 0.4 | 95 | 21 | 52,023 | 32.1% | 36.9% |
| 0.3 | 52 | 18 | 39,730 | 31.0% | 31.0% |

The shipped words (`plain`) recall in 74 calls and in 25 of 30 new requests at cover 0.50 (66,702 tokens at the new
requests). The earlier table of this file already gave 25 of 30 for both; the "22" of its drop rule text is not
reproduced by any run here (not checked where it came from).

Read: where the threshold removes anything in the real sessions (0.6 and below), it removes planted facts in the bench in the
same range (78.6% at 0.6, 45.2% at 0.5 on set 1), because the filler work of the bench repeats the vocabulary of the planted
sections as much as the real sessions repeat theirs; the word share cannot tell "the same content is in the prompt" from
"the same project vocabulary is in the prompt". Where it loses no planted fact (0.8 and above), it changes nothing in the real
sessions. Drop condition (no planted fact lost) is met only by a threshold that does nothing. Dropped; the code (option,
share function, probe flag) is removed. What stays open is the question for the part this test does not see: whether the
summary or the ledger block of the head already holds the section's facts. That needs the live prompt of the engine, not
the offline probe, and a measure better than shared words (the judge of #1643 fits: "is this fact already in the text
above").

## Drop record: arm A, search words written by the loaded model (A1 run, set 2 first run)

Plan and run: the model wrote about 10 to 12 search words per archived section (436 sections per fact set, 520 in the language
sessions), one call per section, never seeing a question; the words went to the probe as search-only terms. Result against the
shipped options without the words (hit at 3 with the cover rule at 0.50):

| Class (set 2) | without words | with words |
|---|---|---|
| other words, ask / task | 0% / 3.6% | 0% / 3.6% |
| foreign-language question (xlang_de) | 0% / 0% | 0% / 0% |
| general question that shares a setting's words (false alarms) | 0 of 60 | 59 of 60 |
| completion tokens per section (limit 80) | - | 293 |

Language sessions: other words unchanged at 0%, but an English question about a foreign statement (toen) rises from 0 / 6 / 46 / 42%
to 52 / 67 / 73 / 62% (de / es / fr / it). Rule of the plan: no gain on other words, false alarms and tokens beyond the limit, so
arm A is dropped as it was run. Reading of the three failures (CPU only, from the words and the probe files of the run):

- Why other words does not move by one hit. It is not the cover rule. Of the 168 other-word pairs of set 2, 119 have no shared word
  with the gold section even at cover 0 and one word needed, and in the other 49 the gold section ranks with one shared
  word and a cover of 0.03 to 0.10 (ranks 0 to 24 in the 20 pairs read). The cause is in the words: 96% of the word tokens the model wrote (6,216 of 6,454) already stand in the
  text of the section they belong to (4,986 of 5,187 phrases consist only of tokens of the section text; 201 phrases carry a token that is not in it). Given a section
  and told to write search words, the model repeats the identifiers and names of the section, never the other names ("approximation
  policy", "stack tally") a later request may use. The prompt never asked for other names; a prompt that does is a new run.
- Why the general questions fire. 59 of 60 take the first section (the goal message) with 3 matched words: "small" and "service"
  (in 1 of 38 sections, so a document-frequency rule would call them rare, not generic) and "suit" of "would suit a small service",
  which the start-alike match joins to "suite" of the model's word "test suite" for that section. Removing that single phrase
  gives 0 of 5 false alarms in the case file; so does removing the start-alike match (0 of 60 on set 2) at the cost of the word
  forms (inflect/ask 100% to 60%, inflect/task 89% to 23% on set 2). Keeping only words that add a term the section text lacks does not
  help, since "suite" is such a term (59 of 60 still fire). On set 1 the same words give 2 of 60, as without them. A repair would be
  to match search words exactly only; it was not built, since there is no gain on the other side to protect.
- Tokens. The words are about 35 tokens of content per section; the other 258 of the 293 are the model's reasoning at the server
  default. Switching the reasoning off is a fix of the cost, not of the gain, and needs a run.
- The English question on a foreign section (toen). The words are English renderings of a foreign section, which is why it gains 20 to
  60 points. Without a model call the second stage does not reach it: the token table brings the right section into the top 10 for
  27 / 6 / 4 / 15% (es / fr / it / de) and words F for 17 / 8 / 4 / 8%, against 52 to 73% at 3 with the words (the candidate files rank without a
  cover threshold; F's hit at 3 of 4 to 12% there against 0 to 46% in the thresholded plain row is not explained, so the
  comparison is rough).

Not built, and not tested (needs the model): (1) the text of the section summary, which the engine writes anyway and does not
index, added to the section's search terms (no extra tokens; it would carry English renderings of foreign sections and other names the
summary uses); (2) the arm A prompt asking explicitly for other names and for the section language's translation, with reasoning
off. The plumbing for model-written words stays in the engine (optional `search_words` of the diff, store, persistence, forget scrub,
merge of the chunks) so that either can go in without a new schema.
