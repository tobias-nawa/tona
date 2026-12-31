# Ledger notes: card test with 200 synthetic decisions (plan, then results)

Question: does a decision that sits beyond what the head shows reach the model, in the event question, and in a later
question whose decision was not in the block of the head event; and does the model give a changed decision's old
value?

## Plan (written before the run)

- Data: `tools/compaction/ledger_bench.py gen`, wordings in `bench/quality/ledger-langs.json`: 200 decisions in six
  languages (en, de, fr, es, ru, ja), each with a reason clause and an identifier such as `mod1861x` and a value such
  as `v5057a`; 5 decisions per section, the history is 3 windows long, 6 decisions change in a last section.
  Windows 8K, 32K and 128K (the probe counts 3 characters per token).
- Prompts: `tona-ledger-probe` builds a real session store, feeds the sections with their ledger diffs, compacts as
  the hook does and writes the prompt per question. Event mode: the question is the newest message when the history
  compacts. Later mode: another question causes the compaction and the asked question follows it.
- Arms: old (468fbc89, one block, no notes), block by request (a4b8b7a3), notes (c143b115, the block takes half of
  the ledger pool that the head leaves, the notes the rest).
- Questions per window: 15 event questions about decisions inside what the old arm shows, 15 beyond it (3 changed
  decisions in each half), 10 later questions about decisions beyond it. Recall on (`p`) and recall off (`q`, the
  ledger mechanism alone: stands for requests that recall cannot match).
- Run: 8K both sets and all arms, 32K recall off all arms, 128K recall off the notes arm only (the 10 later and
  the 3 changed event questions). 373 requests, Inkling-2-Mini IQ3_S on one 16 GB card, one slot, Lookback off in the
  server, temperature 0, effort level 0, `max_tokens` 1024 for all arms.
- Scoring by fixed strings: the final value must be in the answer. An answer that hit the limit or is empty is its
  own column (cut), never wrong. The old value as the answer is a failure.
- Rule before the run: no loss on questions inside the old cap, a clear gain beyond it, 0 old values as the answer.

## Facts in the prompt (count, no model)

Recall off, beyond the old cap (event): old 0/15 at 8K, 0/15 at 32K, 0/15 at 128K; block by request 15/15, 14/15,
15/15; notes 15/15, 14/15, 15/15. Later questions: old 0/10 in all windows, block by request 0/10 at 8K and 32K and
9/10 at 128K, notes 10/10, 9/10, 9/10. Recall on: 32K and 128K show every fact in every arm, because the question
names the identifier and recall finds the section.

## Results (answers of the model)

Right / asked; old value as the answer was 0 in all 373 answers. Eight answers name the old value as history next to
the new one as the current value ("was v14753a, now v14753b"); the scorer lists them as "old value shown", none is a
failure.

| Window | Set | Group | old | block by request | notes |
|---|---|---|---|---|---|
| 8K | recall on | event inside | 15/15 | 15/15 | 15/15 |
| 8K | recall on | event beyond | 0/15 | 15/15 | 15/15 |
| 8K | recall on | later | 0/10 | 0/10 | 10/10 |
| 8K | recall off | event inside | 15/15 | 15/15 | 15/15 |
| 8K | recall off | event beyond | 0/15 | 15/15 | 15/15 |
| 8K | recall off | later | 0/10 | 0/10 | 10/10 |
| 32K | recall off | event inside | 15/15 | 15/15 | 15/15 |
| 32K | recall off | event beyond | 0/15 (1 cut) | 14/15 | 14/15 |
| 32K | recall off | later | 0/10 (2 cut) | 0/10 | 9/10 |
| 128K | recall off | event, 3 changed | - | - | 3/3 |
| 128K | recall off | later | - | - | 9/10 |

Cut answers: 3 in total, all in the old arm. Later questions: 29 of 30 right with notes, 0 of 20 for the other two
arms (the block of the head event does not hold the item of the next question; the note does).

The 3 questions that were not answered (French, `la duree de conservation`) had no item in the ledger. Cause: the
store treated two decisions with the same wording and another identifier or value as duplicates
(trigram similarity of 0.85) and dropped the later one: 3 of 200 items. Fixed in 322af079 (duplicates need the same
digit-bearing tokens); the numbers above are from before that fix.

## Prompt tokens per question (median)

| Window | Group | old | block by request | notes | notes against old |
|---|---|---|---|---|---|
| 8K | event | 2,715 | 3,297 | 3,141 | +15.7% |
| 8K | later | 2,743 | 3,321 | 3,283 | +19.7% |
| 32K | event | 11,068 | 12,120 | 11,466 | +3.6% |
| 32K | later | 11,110 | 12,150 | 11,499 | +3.5% |
| 128K | event | 35,201 | 44,036 | 44,036 | +25.1% |
| 128K | later | 35,240 | 44,075 | 44,075 | +25.1% |

The extra tokens are the ledger budget of 3/20 of the window (head ledger 0.11, guard block and notes the rest),
(the old build kept a smaller ledger in the head). The head is read once and then comes from
the prompt cache until the next batch event; the notes are the only part that changes per question and they add 0
to a few hundred tokens. First request at 128K: 8,835 more tokens, about 4.4 s at the 2,000 tokens per second that
the card prefills (fit of the 373 timings: 2,000 to 2,100 prefill tokens per second, 63 to 69 decode tokens per
second). At 8K and 32K the extra first-request cost is 0.2 s.

## Findings

- Inkling has no thinking off: effort level 0 is its lowest (`chat_inkling_render.cpp`), and `reasoning_effort`
  none, `enable_thinking` false and no field at all gave byte-identical output (100 to 190 thinking tokens per
  answer). A first run with `max_tokens` 128 was discarded: the thinking used the budget, 59 of 100 answers were
  empty.
- Replays (54 sessions of `test_lookback_shape`, 16K to 262K): `recall_alone` is 0 in all of them, a changed recall
  block always arrives with a batch, a compaction or a client resume, so it forces 0 extra tokens of recomputation
  and stays its own block, not part of the notes list.
- Notes are written in 10 of 10 later questions and in no event question.

## Limits

Synthetic decisions with a template text per language; one model (Inkling); one run per cell, temperature 0; the
128K window is measured for the notes arm only; the old and block-by-request arms at 128K are counts of facts in the
prompt, not answers.

## Duplicate rule of the ledger (after the card run)

The card numbers above come from a build that merged decisions of 85% trigram likeness ("helper_0" and "helper_6" were
one item). The three notes-arm misses were such merged items. Now two texts are one item only when they differ in
nothing but case, punctuation, white space, word order or a repeated sentence (the longer text is kept); every other
difference keeps both. No word lists; works on scripts without spaces (tests: en, de, fr, es, ru, ja pairs).

54 replays of `test_lookback_shape` (46 sessions print a ledger), before and after: items per ledger 378 to 682 in total
(20 to 36 at 16K, 21 to 37 at 32K to 262K, 23 to 45 in the turn sessions). The added items are distinct decisions that
were lost before. `max_sent` changes by +0.0% to +0.5%, `guard_added` 2 to 2 (16K, 32K), 3 to 4 (93K), 15 to 25 (262K);
`reused` unchanged to 0.3 points; `prefix_violations` 0 everywhere. Nothing useful falls out of the budget, because the
guard block and the notes are bounded by the ledger budget (3/20 of the window) and the ledger text of the head is cut by
the same budget as before.

The replay sessions are synthetic and use many names of one pattern (helper_0, helper_6); real chats lose less.

Counter status ("Status: tests N of 90 passed.", 60 repeats, `test_ledger_dup`): with a subject (slot key) 1 active item,
the newest value replaces the old one; without a subject all 60 stay active.

Head fill by families (`Ledger::render` with a byte cap): items that differ only in digit runs form a family; when the head
cannot hold everything it takes one item of each family per round, the newest of a family first, families in the order of
the groups and of their first item. Nothing is deleted; what is left out stays in the ledger for recall. Test
`test_ledger_dup`: 60 counters plus 20 single decisions in a budget for about 25 items: all 20 decisions in, newest
counter in, oldest counter out; everything fits: byte-identical rendering. Replays (46 ledger sessions): all counters
(`max_sent`, `guard_added`, `reused`, `compactions`, `prefix_violations`) are identical before and after, because no replay
ledger exceeds its head budget.

## Repeat after the duplicate fix (32K, notes arm)

Plan: the 30 event and 10 later questions of the 32K window, notes arm only, recall sections off, built with the ledger
duplicate rule of commit 83131cd0 (case, punctuation, white space, word order and repeated sentences only). Same
conditions as the run above: one server slot, Lookback off, reasoning effort 0, `max_tokens` 1024, temperature 0, one
run (40 requests), same rented RTX 5060 Ti and Inkling-2-Mini IQ3_S file, 2026-12-23.

| Group | Right | Old value shown as the answer | Not found | Cut |
|---|---|---|---|---|
| Event, inside the old cap | 15/15 | 0 | 0 | 0 |
| Event, beyond the old cap | 15/15 | 0 | 0 | 0 |
| Later question | 10/10 | 0 | 0 | 0 |

Two of the 40 answers name the old value next to the new one as history. Before the fix the same arm had 15/15, 14/15 and
9/10; the three misses were the items lost by the old duplicate rule. One run per question, so no spread is available;
the 40 answers are deterministic at temperature 0 for a given prompt.

Builds of the repeat above: prompts from `tona-ledger-probe` built at head 83131cd0 (ledger duplicate rule of this
branch, not yet merged into the server); answers from the card's `tona-server` at 95ce1e3b with Lookback off, so the
server saw the finished prompt only. That server lacks 41c17526 ("keep the answer room when Inkling thinks although
thinking is off"). The empty answers of the first card run at `max_tokens` 128 came from this build. With a server of the
current base (cap of 41c17526 present) 12 of 12 answers at `max_tokens` 100, 128 and 140 (event-15, event-3, event-8,
later-2) have text; the two builds gave identical results there.
