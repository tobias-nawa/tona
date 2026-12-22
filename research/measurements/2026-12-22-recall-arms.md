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
