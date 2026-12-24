# Displaced chat on HIP: does another stream wait for the SSD write? (#1644)

## Question

When a new chat takes the slot of an idle chat and the RAM stash refuses the old one, the old chat is written to the SSD
before its rows are overwritten. Before the change, a stream that decodes in the other slot stands still for that write.
After it, the write goes in pieces between decode passes. How long does the displacing request wait, and how long does the
other stream stand still, on the RX 9060 XT with Ornith?

## Result

The write happens, in the old and in the new engine. The new engine writes in pieces and the other stream keeps decoding;
the displacing chat waits for its file in both.

| Step, seconds after C is sent (one start each) | old `4777002a` | new `6c3e5856` |
|---|---|---|
| C reaches the slot choice, the file of A starts | 0.08 | 0.10 |
| File of A (0.84 GB) complete | 0.57 | 0.70 |
| Time spent writing the file | 0.49 | 0.61 |
| C's first token | 0.72 | 0.85 |
| After the file: prompt of 20 tokens and first pass | 0.15 | 0.15 |
| Longest gap between two tokens of stream S during the write | 0.72 s (S stood still) | 0.17 s |
| Gaps of S inside the window (S passes) | 10 | 35 |
| Median gap of S, before / during | 23 / 27 ms | 23 / 25 ms |

- C waits for A's file in the new version, 0.61 s of its 0.85 s to the first token (72 %); in the old version the
  blocking write was 0.49 s of 0.72 s (68 %). The wait is 0.12 s longer (+18 % on C's first token), the cost of S passes
  between the pieces. It is the designed wait: the request that needs the slot waits, the others do not.
- Stream S: the longest gap falls from 0.72 s to 0.17 s, and it makes 35 instead of 10 passes in the window.
- A's next turn reuses all 59,773 tokens from the file and the answer is equal in both versions.
- The share of waiting for S inside the new 0.61 s is the difference to the old write, about 0.12 s (the pieces take
  turns with S passes); the server has no separate time stamp for it.

## What the earlier runs showed

- Series with `TONA_DETERMINISTIC=1`, beside builds and tests: the 57K-token chat was already covered by its prefill
  checkpoint (`not saved: writing it costs more than computing the 36 tokens no file holds`), C's first token 0.13 s in
  both versions. When a file already covers the chat, nobody waits, old or new. Not used for a speed statement.
- First probe (no `TONA_DETERMINISTIC`, A plus a 2,643-token second turn): the same case as above; the 0.98 s of C's
  first token was this write. An earlier version of this file called it a server checkpoint that covered A and said no
  write happens; the time stamps of the second probe show the file begins after C is sent, so that was wrong.

## Why the server wrote no file for the 2,643 open tokens

- Checkpoints are written inside a prefill (`write_checkpoints`): at a fork with another conversation, at the start of
  the last message, at a hint, or as a tail. None is written at the end of a turn.
- The second turn computed 2,644 tokens, all inside the last message, and no other conversation shares its start. The
  last-message checkpoint needs `last_msg_min` computed tokens before that message, here none, so none was written.
- The thresholds were not at their floor of 256 either: no stash was ever measured (the RAM stash is always refused),
  so the stash time keeps its prior of 0.12 s and `tail_min` follows 6 x prefill rate x 0.12 s. The comment in
  `checkpoint_policy.h` now says so, and `test_continuation_gets_no_checkpoint` pins the rule.

Decision: no file after every turn, because it would write 0.84 GB to the SSD per turn to save 0.6 s of a request that
waits for the displacement of a chat with about 2,600 open tokens, a case that occurs only when the RAM stash refuses.

## Setup

RX 9060 XT 16 GB (`gfx1200`), Ryzen 9 9950X, 60 GiB RAM; Ornith 1.5 Q4_K_M, no drafter, `TONA_SEQS=2`, `--ctx 73728`,
`TONA_TEST_STASH_RESERVE_GB=100` (RAM stash always refused), production thresholds, private `HOME`, cache and Lookback
directories. Stream S decodes 6,000 tokens; chat A is 57,101 tokens, then a turn of 2,643 tokens; C (20 tokens) is sent
1 s after A's answer. The file of A is watched by polling the cache directory every 5 ms (size and rename). Old binary
`4777002a`, new binary `6c3e5856` (same tree plus the change); one start each, new then old, not repeated.
`quiet_check` before: warning (1.1 GiB VRAM held by the desktop, load average 12.15 from the preceding job, 1 swap
page); after: warning (the same VRAM, swap 0 to 1 pages). Test conditions: `python3 tools/hw_report.py` block of this run.

## Not measured

- Repetitions: one start per version, so the 0.12 s difference has no spread.
- The moment of the slot choice: the server logs no time stamp for it.
- A slower disk, where the bound (the recompute time of the open tokens) decides.

## Which models run two sequences by default

Only a model with a second sequence has another stream to protect (`docs/use/environment.md`, `TONA_SEQS`).

| Backend | Models | Default sequences |
|---|---|---|
| HIP, Mega runtime | Ornith, Qwen4, Coder (no drafter) | 2 |
| HIP, Mega runtime | the same with `--mtp` or `--dflash`, Bolt/Bienenelfe (drafter), `TONA_STATE_HOST` | 1 |
| HIP | Inkling, Ministral | 1 |
| CUDA | Inkling, Ministral | 1; the other models take `TONA_SEQS`, default 1, at most 4 |
| Metal | `TONA_SEQS` as given, Inkling clamped to 1 only with a drafter | 1 by default, at most 4 |

## Setup

RX 9060 XT 16 GB (`gfx1200`), Ryzen 9 9950X, 60 GiB RAM; Ornith 1.5 Q4_K_M, no drafter, `TONA_SEQS=2`, `--ctx 73728`,
`TONA_TEST_STASH_RESERVE_GB=100` (RAM stash always refused), private `HOME`, cache and Lookback directories. Old binary
`4777002a`, new binary `6c3e5856` (same tree plus the change). One probe with the new binary (production thresholds,
no `TONA_DETERMINISTIC`); the three earlier series ran with `TONA_DETERMINISTIC=1` beside a build and test suites and
are not used for any statement. Load before the probe: `quiet_check` "do not measure" (the GPU 33 % busy, 1.1 GiB VRAM
held by others), after: "do not measure, disturbed" (27 % CPU from other programs). The probe is a log check, not a speed
claim. Test conditions: `python3 tools/hw_report.py` block of this run (GPU, RAM, kernel, driver as above).

## Not measured

- The wait of a displacing request with a real SSD write on this card (no case produced it).
- ms per pass of the other stream while C waits against that stream alone: in the probe 22 ms before, 26 ms during
  (median, one run, disturbed machine).
