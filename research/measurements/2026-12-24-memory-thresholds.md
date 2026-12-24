# Project memory thresholds measured (#1637)

Date: 2026-12-24

Question: four values of the project memory were set by design (`kSameStatement`, `kForgetMatch`, `kForgetMargin`,
`kEntryCover`). Set them from data, and keep the data as a test.

**PROOF:** a curve per value on pairs that mean the same, differ in the value, are similar in subject, or are unrelated,
in five languages; each value at the point the curve gives. **NOT BIGGER:** 12 statements of a project, 5 languages
(English, German, French, Spanish, Russian), 6 forms each, written by hand; no model. **STOP:** the curves.

## Set

`engine/context/tests/data/memory_statement_pairs.tsv`: 360 rows. Per statement and language: A the stored statement, P the
same meaning in other words, C the same subject with another value, R a similar subject about another thing, K a short
phrase for A (what a user says after "forget that"), L the same for R, Q a question about the subject of A without its
value (how an entry is asked for). Words only overlap by chance in P, which is why the same-meaning column stays low: the
overlap is by words, not by meaning.

## Same statement (`kSameStatement`), overlap of two entries, share at or above the value

| Value | Other value (C, replace) | Same meaning (P) | Similar subject (R, keep) | Other topic (keep) |
|---|---|---|---|---|
| 0.45 | 96.7% | 35.0% | 13.3% | 0.0% |
| 0.50 | 96.7% | 25.0% | 8.3% | 0.0% |
| 0.55 | 86.7% | 16.7% | 8.3% | 0.0% |
| 0.60 | 78.3% | 11.7% | 1.7% | 0.0% |
| 0.70 | 53.3% | 5.0% | 0.0% | 0.0% |

Replacing a similar statement loses an entry; keeping an old value beside a new one only adds one. At a replacement three
times as costly as a miss the knee is 0.60 (0.50 and 0.60 give the same cost). Kept at 0.6.

## Forget (`kForgetMatch`, `kForgetMargin`), request = short phrase (K), similar subject (L), another topic

| Match | Right entry | Wrong entry | Nothing | Similar statement erased | Other topic erased |
|---|---|---|---|---|---|
| 0.2 | 98% | 0% | 2% | 22% | 5% |
| 0.3 | 94% | 0% | 6% | 6% | 0% |
| 0.4 | 88% | 0% | 12% | 0% | 0% |
| 0.5 | 72% | 0% | 28% | 0% | 0% |

(margin 1.5; 1.25 and 2 change nothing above 0.3.) An erase of the wrong entry is lost data; "nothing found" asks the
user to say it again. Set to 0.4 (was 0.3). With whole sentences (P and R) the same curve is lower (right 40% at 0.4, 66%
at 0.3): `forget` is sent the key phrase, not the sentence.

## Entries shown (`kEntryCover`), 150 wanted (paraphrase, changed value, question about the subject), 50 similar, 1100 other

| Cover | Wanted shown | Similar subject shown | Other topic shown |
|---|---|---|---|
| 0.30 | 96.7% | 82.0% | 3.1% |
| 0.35 | 95.3% | 76.0% | 2.0% |
| 0.40 | 92.0% | 66.0% | 0.7% |
| 0.50 | 82.0% | 40.0% | 0.1% |

Per request with a store of ten entries, the expected cost is 3 x (1 - wanted) + 9 x other: 0.38 at 0.30, 0.32 at 0.35,
0.30 at 0.40, 0.38 at 0.45. The minimum is flat between 0.35 and 0.40. Set to 0.35 (was 0.30) because the wanted share
stays at 95%. Without the question form Q (the first set) the curve favored 0.40, and the existing Russian test question
about the subject of an entry failed there: the form was added for that reason.

## Judge mass (`kJudgeMinMass`)

`tona-option-probs` with the judge prompt on the 480 labeled sentences of `memory_judge_sets.tsv`, both default models, one
pass each (per-sentence rows: `2026-12-24-judge-mass-ornith.tsv`, `2026-12-24-judge-mass-inkling.tsv`).
Inkling: lowest mass 0.982, median 1.000, so the value has no effect on it at any setting. Ornith: lowest 0.383, median
0.963. Sentences under the value, and what a guard at that value changes (a lasting answer A to D turned into "none"):

| Value | Ornith sentences below | Lasting answers lost (gold lasting) | Wrong stores prevented (gold not lasting) |
|---|---|---|---|
| 0.4 | 3 | 0 | 0 |
| 0.5 | 6 | 0 | 0 |
| 0.6 | 9 | 1 | 0 |
| 0.7 | 17 | 4 | 0 |
| 0.8 | 42 | 5 | 0 |

No value in the range prevents a wrong store on this set; from 0.6 up the guard costs right answers. Kept at 0.5 as a guard
for a model that answers in prose (no sentence of the set is changed at 0.5).
