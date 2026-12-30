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

## Change of the design after the first stage (2026-12-24), decision rule written before the runs

First stage (int8, 8 AIME 2025 problems): all 8 right, answers of 610, 7,953, 1,045, 1,191, 2,878, 1,257, 5,626 and
2,131 tokens (mean 2.8K, longest 8K; about 90 tok/s). Inkling Mini does not write the 8K to 20K answers the plan assumed,
and with 8 of 8 right the set is at its ceiling: 30 pairs would only show a very large loss. The AIME pairs are dropped;
what stays is a note: *on the answers this model writes (to 8K tokens) int8 solved 8 of 8; int4 was not generated on them.*
The question is whether the 4-bit cache may be the default to give longer contexts, so it is tested where it is used.

1. **Likelihood on the 8 answers:** `tona-check` with `TONA_KV_FORMAT=int8` and `int4` (one prefill pass per format,
   `--prefill 7`, deterministic) on the text of each problem, reasoning and answer (plain text, no chat template; the tool
   scores the first two thirds of the tokens). Mean NLL difference int4 minus int8 per answer and over the answers, with the
   spread over the answers. Top-1 agreement and KL per token are not given by the prefill path of the tool: not reported.
2. **Likelihood on long text:** four documents of 96K to 100K tokens (two of source code of this repository, two of its
   prose in `docs/` and `research/`, shuffled by file with a fixed seed), one pass per format, the NLL difference by
   position in blocks 0 to 8K, 8K to 32K, 32K to 64K (the scored two thirds of a 96K document). Paired block bootstrap
   over positions (blocks of 256 tokens, 2,000 resamples), 95% interval per block and document.
3. **Exact detail from far back:** `bench/needle` hard mode (old revisions and a lookalike shelf as decoys) at 80K, text 0:
   20 single questions and the block of 20, and `combine.py` (24 questions that need two to four facts), int8 and int4,
   paired by question; sign test over discordant pairs. P5 (easy mode, 240 questions per arm) found 240 of 240 and 239 of
   240; this part is the harder variant, not a repeat.

**Yardstick (not a guessed number).** The accepted steps: int8 against F16 (k3, 5.4K to 5.6K tokens): -0.0009
[-0.0051, +0.0035] on code and +0.0019 [-0.0014, +0.0052] on prose; int4 (K4V4) against int8 (p3, 12K): +0.0006
[-0.0047, +0.0056] on code and -0.0002 [-0.0051, +0.0045] on prose; the rule of both was "upper end of the 95% interval
below 0.01 nats". So an interval half-width of 0.004 to 0.005 is the spread of a step already accepted.

**No difference** when, for every document and block: the upper end of the interval of the mean difference is at most
+0.010 nats, and the mean difference of the 32K to 64K block minus that of the 0 to 8K block is at most +0.005 (no growth
with position). In part 1: the mean over the answers at most +0.005 and no answer above +0.02. In part 3: no more
questions lost than won beyond one (sign test p above 0.3, at most 2 net lost of 44 pairs).
**Finding** when a block's mean difference is +0.010 or more, or the 32K to 64K block exceeds the 0 to 8K block by more
than +0.005 with an interval that excludes 0: int4 as default for long contexts is reopened, the position of the growth is
reported.
**Stop:** after the two first documents (one code, one prose): all upper ends at most +0.006 and no growth: documents 3 and
4 are not run. A 32K to 64K mean of +0.020 or more in the first document: stop, report at once. Part 3 only if parts 1 and
2 show no finding or an unclear one. Unclear (upper end between +0.006 and +0.010): all four documents.

The int4 against int8 speed pair at 82K on the NVIDIA card is the yield worker's (speed only, not yet run); no quality
measurement of this kind exists for Inkling int4 on CUDA, so nothing is measured twice here (this run is on the AMD card).
Binary: a1f6fbd0 with the `tona-check` prompt argument `@FILE` (commit 18fe2f45), engine and server code unchanged.

## Result of the first long document and change of the order (2026-12-24, written before the next run)

Tool change: `TONA_CHECK_NLL_ONLY=8192` (tona-check, prefill in segments of 8,192 tokens, nll appended to the file as it
goes; the first attempt with the old path was killed by the memory limit of its scope: one row of logits per prompt token
on the host). A format of a 95.8K-token text takes about 3 minutes.

First document (one code text, 95,789 scored tokens, int4 minus int8, nats per token, 95% interval by block bootstrap):

| Block | n | Difference | Interval |
|---|---|---|---|
| 0 to 8K | 8,191 | +0.00161 | -0.00222 to +0.00546 |
| 8K to 32K | 24,573 | +0.00276 | +0.00064 to +0.00498 |
| 32K to 64K | 32,764 | +0.00359 | +0.00167 to +0.00569 |
| 64K to 96K | 30,261 | +0.00554 | +0.00323 to +0.00785 |

By the rule above this is "unclear" (upper end above +0.006, no block mean at +0.010). The difference grows with the
position, about +0.0004 per 8K; a straight line through the blocks reaches +0.010 near 165K, the context that int4 is
for (about 165K on a 16 GB NVIDIA card with the drafter, about 205K planned on the AMD card). The range that decides is
the one this run does not reach.

New order: one text of about 200K tokens (at least 160K), the same blocks continued, int8 and int4. Text: one real code
base in file order (the tracked C++, header, HIP and CUDA files of `engine/` outside third-party code and tests, sorted by
path, each file after a `// ===== path =====` line), cut at 556,000 characters; the first document used the ratio of 2.71
characters per token, so about 205K tokens. It is one continuous document, not repeated text.

Decision rule for the new blocks (same line as above): per block of the new run, mean difference below +0.010 and upper end
of the interval below +0.010 is "no difference"; a block mean of +0.010 or more is a finding (int4 as default at that length
is reopened, the length where it begins is reported). Growth is judged between the last block and the 0 to 8K block of the
same run. Int8 needs the larger context on the card: the planner takes expert slots from the VRAM for it (speed changes,
numbers do not); this is checked on the first 8,192 tokens against the finished run of the 96K text (same positions, same
format): the mean difference of the two runs there must be below 0.001. If int8 cannot reach 160K, the longest length both
reach is used and the arithmetic is reported.
The 3 AIME answers only if the result is still unclear. The needle test moves from 80K to the greatest length that both
formats reach.

### Control run and the length that int8 reaches (2026-12-24, before the long run)

Control: int8, first 14,969 tokens of the code text, `--ctx 205000`. The planner gives 155,780 positions of int8 KV
(160,819 planned, 2,738 MiB; 3,762 MiB free after weights and buffers, 1,024 MiB reserve kept), with 9,399 MiB of weights on
the card instead of 10,002 MiB at ctx 126,000: 603 MiB of experts moved to the host, 34,163 more positions
(2,738 MiB against 2,137 MiB at 17.6 KiB per position). Against the finished int8 run of the same tokens: mean difference
-5.5e-7 per token, mean absolute difference 0.0004, one token off by 0.20 (14,967 tokens compared). The slot count changes
the numbers by noise, not systematically, so the comparison of the formats does not carry it.
The arithmetic for 205K: 205,000 positions of int8 need 3.43 GiB of KV; the card has 3.67 GiB for caches at the plan above
and the planner stops at 160,819 positions, so 205K does not fit; int8 reaches 155,780 positions (the drafter of the real
server takes more, so the server holds less). 160K is not reached. The longest length both formats reach: one code text of
400,000 characters (about 148K tokens at 2.71 characters per token), `--ctx 155000`, blocks 0 to 8K, 8K to 32K, 32K to 64K,
64K to 96K, 96K to 128K, 128K to 148K. The rule above stays.

### Result of the long code text (2026-12-24)

One code base in file order, 155,125 tokens (2.58 characters per token, not the 2.71 of the first text), `--ctx 155000`: the
last segment of 7,669 tokens does not fit and is not scored, so 147,438 tokens are scored (both formats, same positions).
int4 minus int8, nats per token, 95% interval by block bootstrap; mean NLL of int8 0.4403.

| Block | n | Difference | Interval |
|---|---|---|---|
| 0 to 8K | 8,191 | +0.00104 | -0.00239 to +0.00493 |
| 8K to 32K | 24,573 | +0.00535 | +0.00268 to +0.00821 |
| 32K to 64K | 32,764 | +0.00257 | +0.00043 to +0.00478 |
| 64K to 96K | 32,764 | +0.00353 | +0.00146 to +0.00562 |
| 96K to 128K | 32,764 | +0.00249 | +0.00035 to +0.00453 |
| 128K to 147K | 16,382 | +0.00261 | +0.00050 to +0.00486 |

Whole text +0.00315. By the rule: every block mean is below +0.010 and every upper end is at most +0.00821, so no
finding up to 147K. There is no growth with the position: the last block exceeds the first by +0.00156 (interval of the
first block includes 0), and the blocks after 8K stay between +0.0025 and +0.0054. The growth seen in the first code text
(+0.0016 to +0.0055 up to 96K) does not continue: in this text the blocks at 96K to 147K are not higher than those at 32K to
64K. Prose (101K tokens): +0.0040, +0.0047, +0.0059, +0.0036, no growth. Taken together the loss of int4 against int8 is
about +0.003 to +0.005 nats per token (0.7% to 1% of the mean NLL of 0.44 for code and 0.3% of 1.53 for prose) at every
position up to 147K. Not covered: lengths above 147K (int8 does not reach them on this card), reasoning output, and a
test that needs one exact detail from far back (needle test), which a mean over all tokens can hide.

## Needle test with int4 at about 150K and at the longest length int4 gives (plan, 2026-12-24, before the runs)

Question: does int4 lose a detail from far back that the mean NLL over all tokens hides? Expected: no more misses than the
model has without a cache loss; the hard mode of `bench/needle` has decoys (old revisions, lookalike shelves), so misses are
expected even at full precision. Tolerance: none claimed for a single text; a miss is only a finding if int8 answers the same
question right.
Order (the coordinator's): int4 alone first. All questions found: stop, no int8 run. Misses: int8 runs exactly those
questions (same document, same server settings) and the pairs are listed (int4 miss and int8 hit = a loss of int4; both miss =
the model's own error).
Stage A, length 150,000 tokens (the fit of the first request, within 0.3%), text 0 of seed 0, `--hard`: 40 single needles, one
block of 20, then `combine.py` (24 multi-fact questions on the same document: highest of 4, lowest of 4, three numbers at
once, which of two is larger). Size: prefill of 150K tokens about 7 min (the NLL run took 7 min per format for 155K), 40
singles about 10 s each (400 s), block of 20 up to 2 min, 24 combine questions about 10 s each (240 s), server start 1 min:
about 22 min, stage limit 40 min. Stage B, the longest length int4 gives with the drafter (`--ctx 200000`; the server log says
how many positions it holds, the length is then 0.97 times that): `combine.py` only (24 questions), about 11 min of prefill
plus 4 min; no int8 equivalent exists above 155K on this card, so a miss there is read against Stage A.
Stop: after each stage the card is released. Server: Inkling 2 Mini IQ3_S with the draft model, Lookback off, one sequence,
`TONA_KV_FORMAT=int4`, binary a1f6fbd0 (clean build), port 8694.

### Stage A result (int4 alone, 150K) and the pair test (plan written before the pair runs, 2026-12-24)

Stage A: server with the draft model, Lookback off, `TONA_KV_FORMAT=int4`, `--ctx 205000`; the card holds 198,698 positions
(KV int4 2.85 GB, 110 expert slots per layer). `bench/needle` hard mode, text 0, document of 150,000 tokens (about 150K of
cached prefix per question): 40 of 40 single needles correct; the block of 20 needles in one answer 20 of 20 correct per entry
(8,388 tokens, finish stop; no missing, duplicated or extra name). `combine.py` (24 multi-fact questions, greedy, thinking off,
200 tokens): 5 of 24 correct; two answers are empty because the model started to think and hit the limit (harness cut), the
others are wrong picks among decoy revisions. A score this low cannot separate two formats, so the combine part is repeated
with thinking on and a limit of 1,500 tokens, as a pair.

Pair: 130,000 tokens, both formats, same questions, greedy, thinking on, 1,500 tokens per question (12,000 for the block),
Inkling with the draft model on for both, the server as in stage A. Order: int8 first. Gate: int8 runs the first 8 combine
questions; fewer than 3 right: the questions are too hard to separate anything, the rest is skipped and only the block (20
points) and, if asked, the single needles are the pair. Otherwise int8 runs the other 16 and the block; int4 then runs exactly
the questions int8 ran, and the block. Items: each combine question is one point, each of the 20 block entries one point (at
most 44 points).
Rule, before the run: count only items where the two formats differ. Before counting, each differing question is read for a
harness cut (finish length with an empty or cut answer): a cut item is dropped from both. int4 stays the default unless int8
wins at least 6 more items than it loses (sign test of the differing items, about 5%). Fewer than 6 net: no finding, int4
stays. The size: prefill of 130K tokens about 6 min, 24 questions with up to 1,500 tokens (about 40 s each) 16 min, block about
4 min: about 27 min a format, one stage each (limit 40 min).
Stage B (after the pair, int4 alone): the longest length the server gives, about 190K tokens, singles and block of 20; about
30 min; no int8 equivalent exists at that length on this card.

### Result of the gate and the single run that can decide (plan, 2026-12-24, before the run)

Gate of the pair: int8 at 130K (the server with the drafter holds 148,946 positions of int8 KV, 3.36 GB, 102 expert slots per
layer), thinking on, 1,500 tokens, first 8 combine questions: 2 right, 5 cut at the limit (finish length), 1 wrong. The
questions were cut by the token limit, not answered wrong, so the gate says nothing about the format. The int8 block of 20
(thinking on, 7,257 tokens): 20 of 20 correct per entry. int4 at 150K: 60 of 60 (40 singles, 20 block entries), so int8
cannot win 6 net on the singles and the block, and those two runs at 130K are not made.
The run: int4 alone at 130,000 tokens, thinking on, the same first 8 combine questions (hi0, lo0, tri0, cmp0, hi1, lo1,
tri1, cmp1), limit 6,000 tokens each, greedy, drafter on. Time from the measured speed (50 tokens per second with the drafter,
1,500 tokens in 30 s): at most 120 s per answer, 16 min for 8 answers at the limit, 2 min for the prefill, 1 min for the start:
at most 19 min. After each answer: 7 right (of the 8): int4 loses nothing this test can show, done, int4 stays, no int8 run;
4 or more of the first 6 finished answers wrong (a cut answer counts as wrong and is named): the questions are too hard for
the model, the test says nothing about the format, recorded so, done. Only between those: int8 on the same 8 questions and
the items that differ are compared (cut items dropped from both, rule as above: int4 stays unless int8 wins 6 more than it
loses, which 8 questions cannot show, so the comparison would be reported as a list of items).
The paired likelihood beyond 64K is in the record above: the 147,438-token code text gives 64K to 96K +0.00353, 96K to 128K
+0.00249, 128K to 147K +0.00261 (95% intervals all above 0 and below +0.0057); the prose text 65K to 101K +0.00360.

### Result of the int4 run on the combine questions (2026-12-24)

int4, 130,000 tokens, thinking on, 6,000 tokens per answer, greedy, drafter on, first 6 of the 8 planned questions: lo0 right
(4,506 tokens), cmp0 right (1,592 tokens); hi0, tri0, hi1 and lo1 were cut at 6,000 tokens (finish length), the model was still
thinking. 4 of the first 6 answers wrong: by the rule written above the test stops as "too hard": it says nothing about the
format (the same questions were cut at 1,500 tokens with int8 as well). The remaining 2 questions were not run and int8 was
not run on them. Decision: the combine questions do not separate the formats; the single needles (int4 at 150K: 40 of 40), the
block of 20 (int4 at 150K and int8 at 130K: 20 of 20 each) and the paired likelihood up to 147K are the record.

### Reading the reasoning of the cut answers (plan, 2026-12-24, before the run)

The cut answers of the combine run (finish length, empty content) left no reasoning text: it was not saved. One stage
(int4, 130,000 tokens, thinking on, 6,000 tokens, greedy, drafter on) answers hi0 and hi1 again and saves the reasoning to
files; the second question uses the cached prompt. A script judges each reasoning: (1) the share of the numbers of six or more
digits in it that stand in the document (quoted values), (2) windows of 50 words that occur again later in the reasoning
(repeated passages), (3) how many of the four shelf names of the question the reasoning mentions (entries visited). int4 is
orderly if the share of quoted values in the document is 1.0 (or within one number) in both and there is no repeated window of
50 words; then int8 is not needed and the question is closed. If int4 misquotes or loops, int8 answers the same two questions
the same way, and int4 counts as worse only if it misquotes or loops where int8 does not. Two questions cannot show a small
difference; the paired likelihood is the measure of that.

## Plan for the Lookback agent run (P21), written before the run

Question: does Lookback keep the rules an agent was given at the start of a long task, once the context window is exceeded?

Size: 9 tasks and 18 rule checks per session (tag and type hints on every function). Both agents (Claude Code and pi) are pooled: 3 pairs per agent at a 130% window (12 sessions), 1 pair per agent at 100% (4 sessions), then project memory (PM1). About 200 minutes. Three pairs of one agent cannot show a one-task difference (standard error about 1 task), so rules kept is the measure and tasks solved only counts if it collapses.

Two results, stated in advance:
- Lookback helps: on keeps more rules than off in the pooled 130% pairs, one-sided sign test over the pairs that differ (ties are dropped). Needs all 6 pairs; no early stop for a gain.
- Lookback does no harm: rules kept in off but lost in on at most 2 of 108, seconds on/off at most 1.10, no turn with a nonzero exit code, `head_changes_without_batch` 0.

Tie check: if the first pair keeps 18 of 18 in both arms, the run shows no gain, only no harm. Stop, then make the task harder before any further pair (rules given once at the very start, more tasks between, window really exceeded). Also check that the off arm compacted (`compactions` above 0 in `session.jsonl`) and lost its first messages; if it did not, the window was not exceeded and the pair does not count.

Stop rule: stop only for harm (two pairs with on more than 25% slower, a rule lost in on and kept in off, a turn with a nonzero exit code) or a hung session (turn limit 1,200 s, killed by pid, counted as lost). Read the pair table after each pair.

## Result of the reasoning check (130K, thinking on, 6,000 tokens, questions hi0 and hi1)

| Format | Question | Finish | Tokens | Quoted numbers in the document | Repeated 50-word windows | Answer |
|---|---|---|---|---|---|---|
| int4 | hi0 | stop | 5,598 | 191 of 191 | 0 | right |
| int4 | hi1 | length | 6,000 | 242 of 242 | 14 | none |
| int8 | hi0 | stop | 5,829 | 208 of 208 | 13 | right |
| int8 | hi1 | length | 6,000 | 304 of 304 | 1,893 | none |

No misquote in either format, and all four shelves were visited in both. hi1 is cut at the limit in both formats, so the question is hard at this length, not the format. int4 repeats less than int8 on both questions, so int4 is not worse on reasoning output at 130K.

Build for the Lookback agent run (P21), the low-RAM run (P16) and the soak (P20): joined HIP build at commit de9c9aaf, the nine minis identical 9 of 9. All pairs of a run use this one binary and it does not change in the middle.

First pair of the Lookback agent run (Claude Code, 130% window, 3 files read per turn): a tie. Both arms solved 9 of 9 tasks and kept 18 of 18 rules; on 361 s, off 333 s. The largest prompt was 207K tokens against a server context of 262K, so neither arm compacted and the window was not exceeded; the pair does not count. By the rule above the task is made harder before any further pair: 6 files read per turn (about 415K tokens over the 9 turns), the rule still given once at the start, same build. The first pair is kept as the checkpoint-count input (synthetic task).

## Corrections to the Lookback agent run (P21), written before the next pair

1. The first set-up did not match an installation: Claude Code was not given the compact window (the launcher sets `CLAUDE_CODE_AUTO_COMPACT_WINDOW` to 128k) and its window was 130% of the server context. The 130% stage is dropped; both arms run with the window of the server context and the compact window, as the launchers set them. The tied first pair and the 130% pair do not count.
2. Pair 1 at 100% (Claude Code, 6 files per turn): on 18 of 18 rules, off 17 of 18, 9 of 9 tasks in both; seconds on/off 1.10. The seconds are not a measure of Lookback: the on arm read the six files of a turn in one message (9 of 24 tool-call messages had two or more calls, off 0 of 82), so it made 40 requests against 96, and the client's estimate for six results arriving at once triggered its own compaction at 70K to 89K prompt tokens (7 compactions) where the off arm reached 100K to 105K (4 compactions). All recompute at those requests came from the client replacing its own history, not from Lookback placing text behind the head (no recall change line, no other request lost its cache). Pair 1 counts for the rules only.
3. Change for the next pairs: both arms get the line "one file per message (one Read call in a message, never several at once)" in the task, to remove the reading style as a chance factor. Check after the first two turns of the next arm: requests per turn in both arms within about 20%; if the model ignores the line, it is noted and the run goes on. `pair_time.py` prints the parallel-call messages of both arms beside the seconds.
4. Order: P16, P20, then P21 pairs in the order pi 1, claude 2, pi 2, claude 3, pi 3 on build de9c9aaf (engine/context and engine/server/context are unchanged since it except one test file).
