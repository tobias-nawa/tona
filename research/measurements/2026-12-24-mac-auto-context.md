# Automatic context on the Mac: trial builds instead of a formula (2026-12-24)

Plan: with `TONA_CTX_AUTO=1` a Metal start builds its runner at 4,096 and 8,192 positions, reads the bytes
(`MTLDevice.currentAllocatedSize` for what stays, the engine's count for the rest), frees both and builds the largest
context of whole K that fits beside other programs (`backends/metal/auto_ctx.h`). Proof: one start each of Ornith, Bolt
and Inkling with a helper process holding 3 GB of shared Metal buffers (10 GB for Inkling, which fits at 3 GB), with
the context the setup plans on 32 GB, auto on and off, `tona-bench -p 512 -d 64 -r 1`. Expectation: auto lowers the
context so that the start fits and decodes at its normal rate (Ornith about 55 to 65 tok/s); without it the start
warns and decodes several times slower (2026-12-24-mac-gpu-working-set-cliff.md). Kolibri: no model file on this
machine, not started. The runs are starts, not speed claims: one round each.

## Trial builds

| Model | Mapped weights | Fixed bytes of a build | Bytes per position | Trial time |
|---|---|---|---|---|
| Ornith 1.5 Q4_K_M | 21.70 GB | 0.97 GB | 22,528 | 195 ms |
| Bolt 74B-A9B | 22.01 GB | 1.41 GB | 8,192 | 232 to 324 ms |

The peak of a trial is its 8,192-position build over the mapped weights: 1.16 GB for Ornith, 1.47 GB for Bolt. Each is
freed before the next (live bytes back to 21.70 GB after each). The first try without an autorelease pool per build
did not free them, so the start saw its own trial as other memory and planned 1,024 positions.

## Starts

| Model, held by another process | Asked | Auto: context, decode | Asked as is: decode |
|---|---|---|---|
| Ornith, 3 GB | 143,360 | 10,240, 65.4 tok/s, no warning | 21.7 tok/s (warmup 6.7), warning, "18,100 would fit" |
| Bolt, 3 GB | 262,144 | 1,024, 24.1 tok/s, warning 0.46 GB over | 10.6 to 10.9 tok/s, warning 2.67 GB over |
| Bolt, nothing | 262,144 | 262,144, 24.2 tok/s | 23.8 tok/s |
| Inkling, 3 GB and 10 GB | 262,144 | 262,144, 26.6 tok/s | 26.6 tok/s |

- Ornith: the start fits and decodes at its rate. The warning's hint (18,100) counts the cache per position from
  `kv_bytes` and no fixed part, so it is about 0.18 GB more hopeful than the trial.
- Bolt beside 3.6 GB of others: its weights and fixed buffers alone are over, so auto goes to one grain; it still
  warns, but decodes at its rate because the cache is small.
- Inkling's cache is small enough that 262,144 fits beside 10 GB held; nothing to lower.
- On an idle desktop the start leaves the setup's context as it is: Ornith fits 144,384 against the 143,360 the setup
  plans on 32 GB, Bolt about 376,000 against 262,144.

Decision: the automatic context goes into Ornith, Bolt, Kolibri and Inkling through `start_ctx`; a context set by hand
stays as asked, with the warning.

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- Load average (1, 5, 15 min): 2.34, 3.52, 4.38
- CPU use by other programs over 0.5 s: 10.0 % of all threads
- Commit: `88f06451a` with the change
- Quiet check after the starts: warning, other programs 6.2% of the CPU threads

## Start terms (TONA_DIAG=1, 32 GB M1 Max, --ctx 262144)

The log line of `auto_ctx.h` (`log_ctx_terms`), in bytes. The setup counts with these terms
(`installer/core/setup/unified_second_chat.cpp`), at the usable bytes the start logged.

| Start | Fixed | Per position | Held (slot 0) | Taken | Others in use | Usable | Context | Lone | Step |
|---|---|---|---|---|---|---|---|---|---|
| Ornith alone | 971,487,836 | 12,672 | - | 21,702,508,544 | 557,563,904 | 25,962,167,680 | 258,048 | - | - |
| Ornith, two chats | 971,487,836 | 12,672 | 309,427,200 | 21,702,508,544 | 602,046,464 | 25,930,121,216 | 231,424 | 254,976 | 8,192 |
| Bolt alone | 1,405,626,324 | 4,608 | - | 22,010,429,440 | 557,563,904 | - | 262,144 | - | - |
| Bolt, two chats | 1,405,626,324 | 4,608 | 579,567,616 | 22,010,429,440 | - | - | 262,144 | - | 16,384 |

- Working set 26,800,603,136 bytes; the memory other programs hold moved by 44 MB (3,500 positions of Ornith) between
  the two Ornith starts, so the same plan gives different contexts on different days.
- State of a further chat: Ornith `held - 8,192 * per_pos` = 205,618,176 bytes, which is the layout's 205,516,800 plus
  8 slack cells of the planes (101,376); Bolt 541,818,880, equal to the layout without the drafter ring.
- The setup at the same usable bytes gives 258,048, 231,424 (lone 254,976, step 8,192) and 262,144 (step 16,384),
  the start's values.
