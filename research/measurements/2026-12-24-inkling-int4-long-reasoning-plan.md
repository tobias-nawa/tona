# Inkling 4-bit cache: long reasoning and several facts (plan, written before the runs)

Date: 2026-12-24. Status: plan; results are appended below per part.

## Question and decision

Inkling starts with the 4-bit cache (int4) on AMD and Mac. The earlier proofs read short answers (up to 1,536 tokens, 240
answers: int4 206, int8 201, F16 204 right), needles at 80K and 160K (240 of 240 and 239 of 240) and the NLL of given text
at 12K. Two failure modes are not covered: error that adds up over a generated answer of 8K to 20K tokens, and a question
that needs several facts from a long text. Decision: int4 stays the default on AMD and Mac only if all three parts pass;
a failed part reopens `TONA_INKLING_KV=int8` as the default on that platform.

## Size arithmetic

Speed of Inkling on this card with the drafter: 69 tok/s at 8K context (measured over 240 answers, `k7b`), 48 tok/s at
80K, so about 60 tok/s for answers of 8K to 20K tokens; assumed mean answer 12K tokens (to be measured by the pilot) is
200 s.

| Design | Answers | Time | What it can show |
|---|---|---|---|
| Accuracy to see a 10-point loss (psi 0.25, 80% power, `bench/needle/README.md` table) | 194 pairs = 388 | 21.6 h | decides, not affordable |
| 30 AIME 2025 problems, both arms | 60 | 3.3 h | an interval of about +-17 points: only a collapse (25 points or more) |
| Chosen: 12 problems, both arms (screen) | 24 | 80 min | a collapse; length and loop rate |
| Chosen: NLL of the 12 int8 answers read with both caches (`tona-check`, context 24,576, `TONA_DETERMINISTIC=1`) | 24 passes of 8K to 20K tokens | about 15 min (prefill about 1,700 tok/s: 12 x 14K x 2 = 340K tokens = 200 s, plus loads) | a loss of 0.01 nats per token, the rule of P3, per position bucket |
| Chosen: multi-fact test at 80K and 160K, 3 texts, 24 questions each, both arms | 144 questions per arm and length, 72 pairs per length | about 35 min (document prefill 1.3 min at 80K, 2.5 min at 160K per text and arm, questions from the prompt cache; 4 server starts) | a loss of 15 to 20 points (72 pairs, psi 0.25: 47 pairs find 20 points) |

Total about 2 h 10 min on the card, in three stages of 15 to 80 minutes (measurement policy, principle 9). The accuracy
of long answers cannot be decided at an affordable size; the NLL part is the sensitive one, because it reads the same
long text with both caches and its spread is a block bootstrap over positions (P3: +-0.005 at 12K).

## Parts, pass rules and stop rules

1. **Pilot (5 problems, int8 only, cap 16,384 tokens, about 17 min):** mean answer length and the share cut at the cap.
   Stop and change: a mean below 4K tokens (the problems do not make long answers: take the 12 longest of the 30 from the
   pilot's neighbours), above 14K or more than 40% cut (cap 20,480 and 8 problems).
2. **A. Screen (12 AIME 2025 problems, `opencompass/AIME2025`, integer answers, sampling seed 11 as the earlier arms, int8
   then int4 on the same binary, thinking on, cap as the pilot):** per problem right or wrong against the key, length,
   cut at the cap, repeated-text loops. Pass: net loss of int4 at most 3 of 12 right, cut answers at most 2 more than int8,
   mean length within +-25% of int8. Fail: more. Stop after 6 problems if int4 has lost 4 or more more than int8.
3. **B. NLL on long reasoning:** the 12 int8 answers (prompt plus reasoning plus answer, 8K to 20K tokens) scored with
   `TONA_KV_FORMAT=int8` and `int4`, same binary, deterministic. Pass: the upper end of the 95% interval of the mean
   difference below 0.01 nats per token for positions 8K to 20K, and no bucket (2K wide) with a mean above 0.02. Stop after
   the first 4 texts if the mean is above 0.03.
4. **C. Several facts (hard mode of `bench/needle`, old revisions and lookalike shelves as decoys; `combine.py`: highest of
   4, lowest of 4, three part numbers at once, which of two is larger; 24 questions per text, texts 0 to 2, thinking off):**
   int8 first, int4 second, 80K then 160K. Expectation: int8 answers 70% to 95% of them (else the test cannot tell; make
   the questions easier before reading int4). Pass: net loss of int4 at most 5 of 72 pairs per length and no question type
   with more than 4 lost. Stop after 80K if the loss is above 8 of 72.

Expectation (tolerance): int4 equal to int8 within the noise in all three parts, as P3, `k7b` and P5 gave for short text.

## Test conditions

Binary: the integrated rc.9 head (commit named in the result). Server: private `TONA_LOOKBACK_CACHE_DIR`, `TONA_LOOKBACK=off`,
`TONA_SEQS=1`, port from 8690 up, started through `work/tmp/ramslot.sh`, `work/tmp/vq.lock` and `scripts/gpu_queue.py`.
`tools/hw_report.py` and `tools/quiet_check.py` before and after each part (quality, not speed: a warning on load does not
change an answer, a stop on "do not measure" does not apply to this file's parts).

## Order and early stops (decided 2026-12-24, replaces the order above)

1. Pilot (5 problems, int8). Then the 12 int8 answers (about 40 min), one stage of at most 40 minutes.
2. Part B first: the likelihood of the 12 int8 answers read with both caches (15 min). It is the sensitive part and can
   end the rest. B clear (upper end of the interval below 0.005 nats and no growth of the difference from 8K to 20K
   positions): the int4 answers are only a check against collapse, 5 problems. B between 0.005 and 0.01 nats or growing
   with the length: all 12 problems with int4.
3. Part C starts with one text per length (24 questions, 24 pairs per length). Both arms equal within 1 question: stop.
   Otherwise the other two texts.
4. Results are given as a sign test (discordant pairs, exact two-sided p), not as a rate. Good case about 1 h 30 min.
5. Stages of at most 40 minutes, the card lock is released between stages.
