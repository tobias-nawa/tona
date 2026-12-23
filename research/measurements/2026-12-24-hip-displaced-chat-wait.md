# Displaced chat on HIP: does another stream wait for the SSD write? (#1644)

## Question

When a new chat takes the slot of an idle chat and the RAM stash refuses the old one, `keep_current()` writes it to the
SSD. Before the change, a stream that decodes in the other slot stands still for that write. After it, the write goes in
pieces between decode passes. Does this happen on the RX 9060 XT with Ornith, and what does the change gain there?

## Result

On this card and model the displacement write does not occur in the tested setting, so there is no AMD number for it.
Every run found the displaced chat already covered by a file, in the old and the new engine alike. The proof that the
other stream keeps decoding is `test_displace_interleaved` (fails on `4777002a`, passes on the change) and the Mac
numbers, not a measurement on this card.

| Case (57K-token chat A, a second stream S decoding, new chat C arrives) | Log line | C first token |
|---|---|---|
| A's first prefill, then C | `Checkpoint of 57101 tokens written to the SSD in pieces`, then `not saved: writing it costs more than computing the 36 tokens no file holds` | 0.13 s, old and new |
| A plus a 2,643-token second turn, then C | `Checkpoint of 59773 tokens written to the SSD in pieces` (the server wrote it itself) | 0.98 s, new only (probe, one run) |

Neither case printed `saved to the SSD instead in N ms`, the line that marks a displacement write.

## Why no write happens (computed, not measured on its own)

- The server writes a checkpoint itself once at least `tail_min` tokens are open. With the rates measured in these
  runs the threshold sits at its floor, 256 tokens (`CheckpointThresholds`, `cache/checkpoint_policy.h`).
- `write_pays` writes a displaced chat only if the write is cheaper than recomputing the open tokens: state of 0.84 GB at
  about 3 GB/s (the shutdown save in the logs) is about 0.28 s, which is 450 to 1,000 open tokens at 1.6 to 3.7K tok/s
  prefill.
- Both ranges do not overlap: below 256 open tokens nothing pays, from 256 up the server has already written the file.
  A write at displacement time needs a chat that grew without a checkpoint, for example one whose checkpoint was
  dropped by the budget rule beside a decoding stream (seen once: `after 4 pieces ... the file would take 51.1 s`,
  disturbed run) or a slow disk. A slower disk or an artificial setup for a speed claim was not used.
- After a long answer the slot holds only the prompt plus a few tokens (the reasoning is not kept), so a long first
  answer does not leave open tokens either.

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
