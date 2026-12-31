# Loop guard: how long a periodic run may be before the reply ends (#1640)

Date: 2026-12-24

## Plan (written before the run)

- **Decision served:** the bound at which `TONA_LOOP_GUARD` (default `act`) ends a reply that repeats one unit back to
  back. The earlier design (4 repeats and 96 tokens, tokens held back, a gram rule) is dropped: an array of 100 zeros, a
  table with empty cells, a hex dump or a list of equal test rows is exactly periodic and wanted, and a held-back token
  delays 1 to 2% of the output of every reply (see the earlier file `2026-12-22-loop-guard-offline.md`, which measured
  that cost).
- **Rule:** nothing is held back and nothing is taken back. The reply ends when one unit of at most 256 tokens has
  repeated for `min_span` tokens (the first copy included), plus the longest run of that unit inside the request (copying
  a pasted array or table is wanted).
- **Lower side:** the longest exactly periodic run in wanted text, measured on every text file of the repository (code,
  fixtures, logs, lock files, JSON, minified and generated files) and on the Go 1.27 standard library with its
  tests and generated data (12,331 text files; binary files skipped), tokenized with the vocabulary of the Qwen4 model.
- **Upper side:** what the bound still saves of a usual budget: a loop runs to `max_tokens`, so the saving is
  `1 - bound / max_tokens`.
- **Expectation with tolerance:** hand-written text stays under 500 tokens; generated tests and tables reach a few
  thousand. The bound is the smallest power of two that is at least 2.5 times the longest run of ordinary wanted text.
- **Pass:** at most 0.1% of the files reach the bound, and the bound is at least 2.5 times the longest run outside the
  generated compiler fixtures. **Drop:** a longer run among ordinary files.
- **Active tooling:** none besides the run (CPU only, `tona-loop-scan`, one thread, `nice`); counts are exact.

## Result: longest periodic run per file (unit up to 256 tokens)

| Quantile of the files | Longest run (tokens) |
|---|---:|
| 50% | 6 |
| 90% | 29 |
| 99% | 257 |
| 99.9% | 508 |

Longest runs among the 12,331 files:

| Run (tokens) | Unit (tokens) | What it is |
|---:|---:|---|
| 2,020,001 | 101 | compiler test fixture of the Go tree (one generated line repeated) |
| 5,122 | 5 | generated compiler test (`zero_test.go`) |
| 1,525 | 2 | compression test with generated data |
| 900 | 31 | JSON test table |
| 737 | 6 | generated time zone data |
| 624 | 1 | signature file with a very long line |
| about 500 | 21 and 250 | measurement logs of this repository, compression test |

In the 8,369 tracked text files of this repository the longest run is 119 tokens in source and data files; measurement
logs reach 509 and a signature test file 624.

## Decision

`min_span` = 4,096 tokens: the smallest power of two of at least 2.5 times 1,525 (the longest run that is not a generated
compiler fixture; 3,813). Two of 12,331 files (0.016%) reach it, both generated compiler tests. When the request holds
them, the run is copied and the bound moves up by the length of that run in the request.

| Budget (`max_tokens`) | Share of the budget a loop no longer uses |
|---:|---:|
| 8,192 | 50% |
| 16,384 | 75% |
| 32,768 | 87.5% |

Cost of the check: 76 ns per token in `test_loop_guard` (one core, 200,000 tokens, units up to 256). Decode takes 5 ms or
more per token, so the check costs under 0.002%.

Not covered: other vocabularies (the token count of a run depends on the vocabulary; not measured), and real loops of a
model (see the proof stage below).

Reproduce: `tona-loop-scan MODEL.gguf @LIST`, one path per line.

## Proof stage with a real model (Ornith 1.5 35B Q4_K_M, greedy, `TONA_DETERMINISTIC=1`, Lookback off)

Plan (before the run): the question is whether a real loop ends at the bound and whether normal answers stay equal.
One looping prompt is enough for the first part (first of three candidates that loops), six normal answers of at most
700 tokens for the second (the guard sees only token equality). The run stops at the first looping candidate.

| Check | Result |
|---|---|
| Prompt asking for the word "ha" over and over, guard on | 4,097 tokens, finish reason `length`, log: "a unit of 1 tokens repeated for 4096 tokens, reply ended after 4096 tokens" |
| Same prompt, `TONA_LOOP_GUARD=off` | 6,144 tokens (the limit), finish reason `length` |
| Text with the guard against text without it | a prefix: nothing was taken back |
| Six normal answers, guard on against off | 6 of 6 with the same text, all finished with `stop` |

Speed is not measured here; the check costs 76 ns per token in the unit test. The earlier baseline of limit hits on
80 knowledge and math items found no repeating tail in 19 limit hits (Inkling 2 Mini IQ3_S, Kolibri IQ2_XS), so natural
loops are rare on those models; the guard is for the case that costs a whole budget.
