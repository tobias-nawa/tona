# Recall: search words that are not in the section, written by the model (arm A1b) (#1637)

Date: 2026-12-24

Decision: dropped for rc.9. The words do not find "other words" requests, and with the loaded Inkling one section costs
about 20 times more than with a model that honors thinking off.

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
