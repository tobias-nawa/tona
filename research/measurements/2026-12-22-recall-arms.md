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
