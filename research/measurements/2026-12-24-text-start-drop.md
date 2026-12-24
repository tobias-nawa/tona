# TONA_TEXT_START: answering Inkling without a thinking block (#1640)

Date: 2026-12-24

Decision: not in rc.9, and not as the default for a request with thinking off. It saves time and costs right answers.
The code stays on the branch `feat/rc9-text-start`.

## Plan (written before the run)

- **PROOF:** Inkling 2 Mini thinks although the request switches thinking off (effort none, `enable_thinking` false).
  `TONA_TEXT_START=1` ends the prompt with the header of a text block so that no thinking block can start. Pass: right
  answers not fewer on the same questions, no empty answers, shorter time to the answer.
- **NOT BIGGER:** 30 questions in one pair, paired over the same question, greedy, 1,536 tokens at most, Lookback off, one
  request at a time.
- **STOP:** a check after every request; the tool-call and thinking-on checks (GT2) run only if this pass holds.
- **Expectation:** empty answers 3 to 6 of 30 without the switch (the G1 baseline had 7 of 80 with thinking on request),
  none with it; right answers at least as many; time to the answer at most 0.8 times.

## Result

| Arm | Right | Empty | Cut at the limit | Replies with reasoning text | Mean tokens | Mean time per question |
|---|---:|---:|---:|---:|---:|---:|
| Off (thinking off in the request, as today) | 30 of 30 | 0 | 0 | 30 | 474 | 6.97 s |
| `TONA_TEXT_START=1` | 23 of 30 | 0 | 2 | 12 | 329 | 4.23 s |

Per question the time is 0.58 times. Seven questions are right without the switch and wrong with it (none the other way
round): three answers of 6 tokens (a letter given at once, wrong), two answers that ran to the 1,536-token limit as text
without a thinking block (about 3,700 characters), and two that still opened a thinking block after the text header
(about 4,900 characters of reasoning, cut after 1,168 tokens). All 30 questions are knowledge questions.

## What it shows

- The request with thinking off does not switch Inkling's thinking off: all 30 replies carry reasoning (about 1,500
  characters, 474 tokens on average), and they are right. The time to the answer is the time to think.
- Preventing the thinking block removes the time and the accuracy: the thinking is what makes the answers right.
- The switch does not hold either: in 12 of 30 replies the model opens a thinking block after the text header.

Not covered: tool calls and thinking-on text (GT2 was not run because the first pass failed), math and instruction
questions, other models. A later attempt: let the model think, but cap the thinking at a budget derived from the
question (the think reserve already sets one from `max_tokens`) and show the thinking in the app as it arrives.

## Test conditions (2026-12-24)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- Model: Inkling 2 Mini IQ3_S with its draft model; `TONA_LOOKBACK=off`, `TONA_TEXT_START=1` for the on arm
- Quiet check: exit 1 (desktop VRAM only) before the run; other builds ran beside it, so the times are relative (the ratio
  of paired requests), not absolute
- Commit: `4bddd480` (server of `feat/rc9-text-start`)
