# Saving conversations at a stop and restoring below the transient floor, HIP (#1644)

Question: does a conversation that was alive at a graceful stop come back after the restart without a prefill, and does a
matching SSD file still restore when the free RAM is below the transient floor?

## Plan (written before the runs)

- Per model one run: two turns of a long conversation, `SIGTERM`, restart on the same cache folder, a third turn that
  extends the conversation. Control: the same three turns on a server that was not stopped. A cold run (empty folder) is
  the second control. Expectation: the tokens of the first two turns are reused (about 8.4K to 11K), the first token comes
  in well under the cold time, and the answer equals the no-stop answer (end-of-prompt states are not canonical, so the
  cold answer is not the reference).
- Low RAM: write at normal RAM and stop; start the second server with the free RAM forced (`TONA_TEST_FREE_RAM_GB`) to
  0.2 GB (floor 1.9 GB) and send the request that shares the system part. Expectation: a file whose copied state fits in
  half of the free RAM restores; one that does not is refused with a log line that names the copy and the room.
- Setup: `work/tmp/proof_stop.sh`, `work/tmp/proof_lowram.sh` (not in the repository), RX 9060 XT 15.9 GiB, 60.5 GiB RAM;
  Inkling 2 Mini IQ3_S int4 KV with the DSpark drafter (context 12,288), Ministral 3 14B Q4_K_M, Ornith 1.5 35B Q4_K_M.
- Each number is one run per model, no spread.

## Result

First token of turn 3 (seconds), tokens reused, time of the save and of the stop:

| Model | Run | Commit of the build | Tokens reused | After the restart | No stop | Cold | Save | Stop |
|---|---|---|---|---|---|---|---|---|
| Inkling int4, DSpark | stop5 (default `TONA_INKLING_DET_STEPS`) | `2684b761` tree | 8439 | 0.71 | 0.37 | - | - | - |
| Inkling int4, DSpark | stop7 | `cc832293` tree | 8439 | 0.66 | 0.36 | 4.1 (stop4) | 0.3 s for 0.6 GB | 0.5 s |
| Ministral | stop7 | `cc832293` tree | 10,926 | 0.57 | 0.46 | 6.1 (stop3) | 0.5 s for 1.0 GB | 0.7 s |
| Ornith | stop7 | `cc832293` tree | 10,949 | 0.41 | 0.16 | 2.7 (stop3) | 0.1 s for 0.2 GB | 0.4 s |

Answers equal the no-stop answers in all three (Inkling with the drafter only at the default determinism steps; with
`TONA_INKLING_DET_STEPS=0` the 12th token differs between any two runs, also without a stop).

Restart with the free RAM forced (first token of the request that shares the system part, seconds):

| Model | Free RAM | Copied state | Before the fix (stop1/2, budget = free minus floor) | After (stop6/7) | Cold |
|---|---|---|---|---|---|
| Ministral | 0.2 GB | 0 MB | 0 reused, 5.5 s | 10,893 reused, 0.66 s | 5.99 s |
| Inkling | 1.2 GB | 492 MB | - | 8413 reused, 0.58 s | 141 s (same as request 1 of that run) |
| Inkling | 0.2 GB | 492 MB | 0 reused, 3.9 s | 0 reused, 140 s, refused with the reason | 143 s |
| Ornith | 0.2 GB | segmented file (86 MB plus shared segment files), read whole | 0 reused, 3.1 s | 0 reused, 2.93 s, refused with the reason | 2.86 s |

The commits are the working tree of `fix/rc9-ssd-on-stop` at the time; the code of the stop7 runs is the head
`cc832293`. The runs ran on a machine that other programs also used: `tools/quiet_check.py` after the runs reported
"do not measure" (GPU 100 % busy, 14.3 of 15.9 GiB VRAM held; part of that is the server of the last run). The ratios
(reuse against cold) are far outside the spread of those conditions; absolute seconds are not for comparison.

Reason lines of the refused files (the server log at 0.2 GB free):

- Inkling: `Checkpoint of 8413 tokens on the SSD not restored: copied state 491 MB, room 95 MB (file 636 MB)`
- Ornith: `Checkpoint of 10895 tokens on the SSD not restored: it refers to segment files, which are read whole (file 86 MB)`

The 140 s of the Inkling rows at 1.2 and 0.2 GB are the cold requests of those runs (request 1 took 140 s as well; a
prefill of 8.4K tokens took 4.1 s in stop4). The cause of the slow start is not examined; the runs of that part of the
list are therefore only evidence for the reuse count and the reason line, not for the time.

## Findings

- The lifecycle's `shutdown()` never called the unload hook, so the first version of the save ran nowhere (stop1/2:
  "stop saved no conversation"); the save now runs in `shutdown_server` after the pool is shut down.
- Below the floor the copy room was free RAM minus the floor, which is 0, so a matching file was skipped without a line.
  The room is half of the available RAM now, and every refused file logs why with MB.
- Ornith's file is stored as segments (`0600` `.seg` files) that are read whole, so it cannot be mapped at 0.2 GB: the
  log says "it refers to segment files, which are read whole".

## Hardware and quiet check

`tools/hw_report.py` after the runs: AMD Ryzen 9 9950X, RX 9060 XT (gfx1200), 60.5 GiB RAM, Fedora 44, kernel 7.3.4,
hip 7.1; `tools/quiet_check.py` after the runs: warning other programs 9.9 % of threads, GPU 100 % busy, 14.27 GiB held
by others.
