# Saving a growing chat to the SSD, 2026-12-24

Plan (written before the run).

**Question.** A chat of about 60K tokens grows by about 1K tokens per turn. Each turn the server writes the conversation to
the SSD again. How many of the written bytes were already in the file of the turn before, how long does the save take, and
how long does the next request wait for it?

**Scope.** Inkling 2 Mini (IQ3_S) and Ornith 1.5 35B (Q4_K_M) on the RX 9060 XT, one start per model with the server as it
ships (build of `5c8c38b2`, no drafter, `TONA_LOOKBACK=off` so that the file holds the whole chat, `TONA_SEQS=1`, SSD prompt
cache in an empty folder). One first request of about 60K tokens (corpus text, 100 tokens out), then three turns of about 900
tokens of new text each with 100 tokens out. The next request follows 0.2 s after the previous answer, the worst case for a
save that is still running.

**Measured.**
- Bytes written per turn: size of every file that appears in the cache folder after the request was sent and before the next
  one (polled every 5 ms, each file hard-linked on first sight so a later prune cannot remove it), cross-checked with the
  kernel's write_bytes of the server process.
- Repeated share: the files of a turn are cut into content-defined chunks (about 16 KiB, gear hash); the share of their bytes
  in chunks that occur in the files of all earlier turns. Shared segment files count as files of the turn that wrote them.
- Save time per file: from the first sight of `name.tmp` to the first sight of `name`.
- Wait of a request: wall time minus the prompt and decode time that the server reports for it.

**Expectation.** If every turn writes the whole chat as one file, the repeated share is 60K / 61K = 98%. If shared prefix
segments are used (`write_segments`, `promote_suffix_to_segment`), the repeated share is far lower and the written bytes
follow the new tokens. Tolerance: the share within 5 points of the file-size ratio.

**Stop.** After turn 3, or earlier when turn 2 and 3 agree within 5% on written bytes and wait. A user who never waits (wait
below 5% of the request time) and a repeated share below 20% means there is nothing to gain.

## Result

Build `5c8c38b2` (HIP), RX 9060 XT 15.9 GiB, Ryzen 9 9950X, 60 GiB RAM, SSD under `/var/tmp`. Hardware report and quiet check
ran before and after (before: 0.97 GiB VRAM held by others, other programs at 9.6% of CPU threads in the second run; after:
the same VRAM warning only). One start per model and condition; each condition has three growth turns after the first
request. Three conditions, because the first two write nothing:

| Condition | Inkling bytes written | Ornith bytes written |
|---|---|---|
| A. One chat, next request 0.2 s after each answer | 0 (kernel write_bytes 0.19 MB for the whole run) | 0 (0.11 MB) |
| B. Same, and a short other conversation (about 1.5K tokens) takes the only slot between the turns; default RAM budget | 0 (the displaced chat goes to the RAM stash: 1.1 GB in 0.09 s) | 0 (0.84 GB in 0.12 s) |
| C. As B, with `TONA_PROMPT_RAM_GB=0` (the chat does not fit the RAM stash) | per turn: chat file 1,120 / 1,130 / 1,140 MB, other chat 523 MB | per turn: chat file 840 / 854 / 866 MB, other chat 108 MB |

Only in C the server writes to the SSD between turns. In A the only write is the stop-save when the server ends (Inkling 1.1
GB in 0.4 s, Ornith 0.9 GB in 0.4 s, Ornith as a 792 MB shared segment plus an 87 MB file).

### Condition C, per turn

The chat of turn k is written when the other conversation takes the slot after the answer of turn k; the file holds the
whole conversation.

| | Inkling | Ornith |
|---|---|---|
| Chat file, tokens | 59,736 / 60,698 / 61,690 | 59,436 / 60,506 / 61,505 |
| Chat file, MB | 1,120 / 1,130 / 1,140 | 840 / 854 / 866 |
| Share of the file already in the file of the turn before (content chunks) | 84.5% (turn 2), 84.2% (turn 3) | 88.5% (turn 2), 88.8% (turn 3) |
| New bytes per turn | about 175 MB | about 98 MB |
| Save time of the chat file | 312 / 332 / 327 ms | 289 / 234 / 260 ms |
| Write rate | 3.4 GB/s | 3.3 GB/s |
| Wait of the other conversation's request (it waits for the save) | 312 / 332 / 327 ms | 289 / 235 / 260 ms |
| Extra time of the next chat request (side file saved, chat read back from the SSD) | 149 + 197 ms; computing 1.4 s instead of 0.9 s with the RAM stash | 44 + 158 ms; 1.0 to 1.1 s instead of 0.7 to 0.8 s |

Turn 2 and 3 agree within 1 point (repeated share) and 4 ms (save time of Inkling), so the series ends after turn 3.

What the new bytes are: Inkling's file is 507 MB state and about 10.3 KB per token of KV; one turn adds about 10 MB of KV
rows, the other 165 MB of the new bytes are in the state block. Ornith's file is 86 MB state and about 12.7 KB per token; one
turn adds about 13 MB of KV rows plus the 86 MB state block, which changes completely. The expectation of 98% repeated was
too high because the state block is written again each turn.

The other conversation's file (523 MB for Inkling, 108 MB for Ornith) is written each turn as well, and 49% of it equals the
file of the turn before.

### Reading

- On this machine's default RAM budget, a 60K chat is never written during its turns (conditions A and B). The SSD is written
  at stop, and in the displacement path when the RAM stash is refused (C).
- In C, the save is in the request path, not in the background writer: the request that displaces the chat waits for the whole
  write (0.23 to 0.33 s), and the chat's own next request reads the file back (0.16 to 0.20 s).
- About 85% (Inkling) and 89% (Ornith) of the bytes of each turn's file were in the file of the turn before; the write time
  of those bytes is about 0.28 s (Inkling) and 0.23 s (Ornith) per turn.

Conditions: no drafter, `TONA_LOOKBACK=off`, one slot, context 80,000; the next request follows the answer after 0.2 s, so
the numbers are the worst case for a save still running. Not measured: a longer gap, other chat sizes, other cards.

## Decision

Not built now. Writing only the new pieces of a displaced chat saves 0.2 to 0.3 s per turn, and only when the RAM stash
refuses the chat. The price is that a chat depends on two files (a shared prefix segment and a suffix file); a lost or
invalid segment costs a recompute of the whole chat (about 17 to 33 s at 60K tokens) instead of a read of 0.2 s.

Reopen when machines with 16 GB RAM (stash budget 3.2 GB) turn out to refuse the stash often: logged lines "not stashed,
saved to the SSD instead" in the field, or a measured chat length and conversation count at which the budget is full.
No run at 130K tokens was made.
