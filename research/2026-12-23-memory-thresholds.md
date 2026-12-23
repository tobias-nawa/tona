# Thresholds of project memory

Where each number of the memory comes from. "Measured" names the data; "by design" means no measurement is on file.

## Judge: share of the lasting classes, 0.7 (`JudgeThresholds::noted`)

Source: Inkling-2-Mini probabilities for the six class letters on the labeled sentences of
`engine/context/tests/data/memory_judge_sets.tsv` (480 rows, 213 lasting), judge prompt as in
`memory_judge_prompt.h` without message context. A sentence is stored when the four lasting classes together reach the
threshold. The first table counts only rows the pre-filter hands to the judge (389 of 480, 209 of 213 lasting rows);
the second counts every row.

| Threshold | Lasting found | Lasting missed | Wrongly stored | Precision |
|---|---|---|---|---|
| 0.7 | 209 | 4 | 39 | 0.84 |
| 0.8 | 208 | 5 | 36 | 0.85 |
| 0.9 | 207 | 6 | 36 | 0.85 |

| Threshold, all 480 rows | Lasting found | Wrongly stored | Precision |
|---|---|---|---|
| 0.7 | 211 | 73 | 0.74 |
| 0.8 | 210 | 69 | 0.75 |
| 0.9 | 209 | 64 | 0.77 |

The probabilities are close to 0 or 1 for most rows, so a higher threshold removes few wrong rows (3 of 39 at 0.8) and
costs one or two lasting rows. 0.7 stays: the kept entry is only noted, and the user can see and remove it. The wrong
rows are reported speech ("The README says ..."), hedged or past sentences, and project facts the label calls none.

With the message beside the sentence, 0 of 23 one-off form instructions in 8 languages are stored and 21 of 21 standing
rules are kept (`engine/context/tests/data/memory_oneoff_pairs.tsv`).

## Judge: minimum mass on the six letters, 0.5 (`kJudgeMinMass`)

By design, not measured. Below half of the probability on the letters the model did not answer the question; the
sentence counts as none. The offline runs showed a median mass near 1 for Inkling, so the value has no measured effect
there; it protects a model that answers in prose.

## Store and selection

| Constant | Value | Source |
|---|---|---|
| `kSameStatement` | 0.6 | By design: shared share of words (union) that makes two entries of one kind one statement. Not measured. |
| `kForgetMatch` | 0.3 | By design: share of words a "forget that" must share with an entry. Not measured. |
| `kForgetMargin` | 1.5 | By design: the best entry must score 1.5 times the second best, else nothing is forgotten (a wrong erase costs more than a missed one). Not measured. |
| `kEntryCover` | 0.30 | By design: share of an entry's words (by weight) that a request must contain for the entry to be shown. Not measured. |

Open: a measurement set for the four store and selection values (paraphrase pairs per language) would replace "by design".
