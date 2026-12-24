# Recall: search words that are not in the section, written by the model (arm A1b) (#1637)

Date: 2026-12-24

Decision: mixing the words into the normal ranking is dropped (no gain on other words, a loss on role requests). Variant F
(the words as a fallback field) passes on two fact sets and is ready for the product; with Inkling it is acceptable only
when the words come in the answer of the section summary that runs anyway (see the end of the variant F part).

## Plan (written before the run)

- **PROOF:** the first try (arm A, see `2026-12-22-recall-arms.md`) found that 96% of the words the model wrote already
  stood in the section. This run asks only for words that do NOT stand in the section (other names, the general term, the
  words of someone who does not know the project, the same in the other language of the chat), one call per section with
  reasoning off, words matched exactly only, and every word the section holds already dropped by the engine. Fresh fact set 3
  (new facts and names never read before). Pass: at least 25 points more on "other words" (ask and task), false alarms on
  none/general and none/new at most 10%, no loss over 3 points elsewhere, the words line at most 60 tokens.
- **NOT BIGGER:** one fact set (12 sessions of 40 turns, 454 sections, 840 requests of 10 classes) after tuning three
  wordings on 20 sections of fact set 1; the other sets and the language sets only if set 3 passes.
- **STOP:** a self-check of the first three answers (reasoning off), the verdict after set 3; the run ends there.
- **Model:** Ornith 1.5 35B Q4_K_M, because Inkling 2 Mini thinks although thinking is off in the request (the self-check
  stopped the first start: 600 characters of reasoning inside 200 tokens).

## Result (set 3, hit at 3, 84 requests per class; 95% intervals in the bench files)

| Class | Plain | Words | Summary text | Words and summary |
|---|---:|---:|---:|---:|
| other words, ask | 0.0% | 1.2% | 0.0% | 1.2% |
| other words, task | 0.0% | 0.0% | 0.0% | 0.0% |
| English question about a foreign statement, ask (36) | 0.0% | 27.8% | 19.4% | 30.6% |
| English question about a foreign statement, task (36) | 0.0% | 8.3% | 2.8% | 5.6% |
| role, ask | 90.5% | 83.3% | 81.0% | 84.5% |
| role, task | 75.0% | 75.0% | 73.8% | 75.0% |
| false alarms none/general (60) | 1.7% | 1.7% | 1.7% | 1.7% |
| false alarms none/new (60) | 0.0% | 0.0% | 0.0% | 0.0% |

The pass line is +25 points on other words: the result is +1.2 and +0.0, so this is a drop. The words line is 26 tokens
per section (limit 60). Tuning on set 1 (20 sections, three wordings) gave 1 hit at 3 for each wording.

Side result: the words lift an English question about a foreign-language statement by 28 to 31 points (ask), but lose
6 to 9 points on role requests (ask), more than the 3-point rule. A later attempt may keep the words for the other
language only.

## Variant F: the words act only as a fallback

Idea: the words get their own field (marked terms) and are counted only in a second pass, run when the first pass over
the words of the sections finds no hit above the acceptance limit. A request that the plain ranking answers cannot change,
by construction. No language detection and no word lists (`RecallOptions::search_fallback`, probe option
`--search-fallback`; unit test `test_search_words_as_fallback`).

- **PROOF:** the words already generated (set 3, Ornith), CPU ranking only. Pass: the cross-language class gains at least
  20 points on ask; no changed answer in any group that hits today (counted per request against the plain run); false
  alarms not above the plain run. A confirmation on a fresh set 4 (20 new facts in another domain, new words from a new
  generation run) only if set 3 passes. **NOT BIGGER:** no model run for the first test. **STOP:** at the first group that
  breaks its limit.

| Set and arm | English question about a foreign statement, ask | same, task | role, ask | role, task | other words, ask | Answers changed where plain hit | New hits where plain had none | False alarms general / new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Set 3, plain | 0.0% | 0.0% | 90.5% | 75.0% | 0.0% | - | - | 1.7% / 0.0% |
| Set 3, words and summary mixed in (before) | 30.6% | 5.6% | 84.5% | 75.0% | 1.2% | 13 | 22 | 1.7% / 0.0% |
| Set 3, variant F, words | 27.8% | 8.3% | 92.9% | 77.4% | 1.2% | 0 | 18 | 1.7% / 0.0% |
| Set 3, variant F, words and summary | 30.6% | 5.6% | 94.0% | 78.6% | 1.2% | 0 | 22 | 1.7% / 0.0% |
| Set 4 (fresh), plain | 0.0% | 0.0% | 90.5% | 52.4% | 0.0% | - | - | 0.0% / 0.0% |
| Set 4, words mixed in (before) | 38.9% | 19.4% | 81.0% | 58.3% | 1.2% | 13 | 28 | 0.0% / 0.0% |
| Set 4, variant F, words | 38.9% | 19.4% | 90.5% | 59.5% | 1.2% | 0 | 28 | 0.0% / 0.0% |
| Set 4, variant F, words and summary | 38.9% | 16.7% | 90.5% | 59.5% | 1.2% | 0 | 27 | 0.0% / 0.0% |

Result: pass on both sets. The cross-language gain stays (+28 to +39 points on ask), the role loss of the mixed variant
is gone (0 changed answers in 84 plus 84 requests of role and all other groups that hit), and the false alarms are those of
the plain run. The new hits are in groups that missed before: cross-language, role and other words. Other words stay at 1%
and the German question about an English statement at 0% (the words are in the language of the section).

Product state: the engine summary already accepts an optional `search_words` array in the same answer as the section
summary (`ledger_diff.cpp`), so the words need no second call; the instruction that asks for them and a
`search_fallback = true` in `recall_options` are not wired. The cost of a words line in the same answer is about 26
completion tokens per section (0.3 s at 80 tokens per second); the thinking of an Inkling summary is paid once.

## What it costs

| Model | Completion tokens per section | Seconds per section | Cut |
|---|---:|---:|---:|
| Ornith (thinking off honored) | 60 | 0.98 | 0 of 454 |
| Inkling 2 Mini as it is (thinks, 8 sections, 2,000 tokens at most) | 1,263 (725 to 1,588) | 17.0 | 0 of 8 |

A session of 40 turns has about 38 sections: about 11 minutes of idle time with Inkling against 37 seconds with Ornith.

## Test conditions (2026-12-24)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- Counts are hit counts of a fixed probe; the seconds above are for one request at a time while builds ran beside it
- Commit of the bench code: `3c6b7a5e` (branch `test/rc9-recall-bench`)
