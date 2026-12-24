# Host memory for a stash: huge pages, fresh pages, parallel first touch (#1644)

Question: a request that waits for a stash pays for the first write into fresh host memory (a fault and a zero fill per
4 KiB page). On CUDA, 1.66 GB in 48 pieces took 1.1 s in `vector::resize` plus first touch against 0.18 s for the PCIe
copy. Which allocation of `HostSnap::kv`, `state` and `pool` is quicker?

## Plan (written before the run)

- Arms: `std::vector` (production, no zero fill), mmap with `MADV_HUGEPAGE`, plain fresh pages from mmap.
- Two measurements: the HIP server (Inkling int4 with DSpark, "stashing N ms" of the log when a new conversation starts,
  16K and 80K tokens, three starts per arm) and a microbenchmark (1.6 GB in 16 MiB copies, `alloc_bench`: 1, 4 and 8
  threads that copy their own part, median of five runs).
- Expectation: huge pages 3 times quicker as on the CUDA host; plain pages close to the vector.
- Rule: build only a change that gains at least a third at 80K tokens; else drop it with a record.

## Result

HIP server, stash time of a conversation of 16K tokens (ms, three starts):

| Arm | Runs | Median |
|---|---|---|
| vector (before) | 121, 124, 127, 117, 122, 122 | 122 |
| huge page hint, THP defrag `madvise` | 829, 957, 872, 805, 748, 825 | 828 |
| plain fresh pages | 110, 129, 125, 121, 130, 113 | 123 |

80K tokens, vector: 235 and 227 ms (one start; the run was stopped for the desktop).

Microbenchmark, 1.6 GB, seconds (median of five; min to max in the log):

| Arm | 1 thread | 4 threads | 8 threads |
|---|---|---|---|
| vector with zero fill | 0.356 | 0.339 | 0.346 |
| mmap, plain pages | 0.242 | 0.093 | 0.082 |
| mmap with `MADV_HUGEPAGE` | 0.457 | 0.107 | 0.109 |
| mmap with `MADV_POPULATE_WRITE` per part | 0.238 | 0.134 | 0.162 |

Rented machine (122 threads, THP defrag `madvise`, a build ran: load average 92, so the spread is large), 1.6 GB, seconds,
median (min to max) of five:

| Arm | 1 thread | 4 threads | 8 threads |
|---|---|---|---|
| vector with zero fill | 2.69 (2.54 to 3.64) | 4.16 (2.36 to 7.75) | 6.37 (5.78 to 23.75) |
| mmap, plain pages | 6.64 (4.50 to 8.64) | 1.82 (1.65 to 2.46) | 1.58 (1.46 to 1.74) |
| mmap with `MADV_HUGEPAGE` | 1.76 (1.42 to 5.88) | 1.26 (1.15 to 1.31) | 0.70 (0.58 to 0.74) |
| mmap with `MADV_POPULATE_WRITE` per part | 4.55 (1.95 to 6.31) | 1.32 (1.07 to 1.61) | 1.75 (1.39 to 2.09) |

Under that load the numbers do not rank the arms for one thread; the rows say that parallel first touch helps there as
well and that the hint helped on a loaded machine with free huge pages. Repeat on a quiet host before a CUDA change.

Rented machine again on a quiet host (122 hardware threads, THP defrag `madvise`, load average 1.6), plain mmap, 1.6 GB, five
runs:

| Threads | Median | Min to max |
|---|---|---|
| 1 | 1.69 s | 1.31 to 2.46 |
| 8 | 0.405 s | 0.389 to 0.441 |
| 16 | 0.331 s | 0.295 to 0.339 |
| 30 (cores / 4) | 0.389 s | 0.323 to 0.432 |
| 61 | 1.26 s | 0.78 to 1.37 |

Beyond about 16 threads the first touch gets slower again (address space lock and memory rate). The knee is 8 on the
32-thread PC and 16 on the 122-thread machine; 1.5 times the square root of the hardware threads gives both.

## Decision

- The huge page hint is dropped. With THP defrag `madvise` (the default here, and on the rented machine) each fault of a
  marked region compacts memory: 7 times slower in the server and 2 to 3 times slower at one thread. It would pay only
  with defrag `never` or `defer`.
- Parallel first touch is the lever (the allocator does it, thread count 1.5 times the square root of the hardware threads): 4 threads cut 0.242 to 0.093 s. The HIP stash already does it: `GuardedCopy::to_host`
  copies the pinned staging buffers into the snapshot with `CopyPool` (up to 6 threads), so each thread faults its own
  part; that is why plain pages gain nothing there (122 against 123 ms). A backend that copies into the snapshot from one
  thread (CUDA pageable `cudaMemcpy`) would gain; that change belongs to its copy path, not to the allocator.
- `core/fresh_pages.h` keeps plain fresh pages for blocks of 64 pages and more: not slower, zero before the first write
  on every system, and a block returns to the system, so nothing of an older chat is reused.

Test conditions: see `python3 tools/hw_report.py` below (before and after, the desktop was in use).

```
- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: gfx1200, 15.9 GiB VRAM
- RAM: 60.5 GiB, 36.9 GiB available before the run; Fedora Linux 44, kernel 7.3.4
- Quiet check: warning, 1.51 GiB of VRAM held by others (the desktop)
```

## Checkpoint in pieces: piece size and budget (Inkling, HIP)

Finding: with tight RAM the job in pieces was dropped on Inkling, Ornith and Coder ("pieces file not written") and in
the agent case (8.4K tokens system part) request 2 recomputed everything (4.12 s). Cause 1: the first piece (start of the
read) set the projected time. Cause 2: each piece pays about 20 ms fixed (device copy and wait, write call), above the
12.5 ms pause, so "pause x mean rate" kept the pieces at one row (about 340 KB, 16 MB/s) and the projection (7.6 s) went
over the time to compute again (5.0 s).

Fix: first piece apart; pieces double until two sizes are seen, then least squares of time = fixed + bytes x per_byte
sets the size (pause or twice the fixed cost, whichever is longer); the budget compares busy time only (the wall clock
is no limit).

Result on the merged state, quiet card, same binary: agent case time to first token of request 2 0.30 s with RAM for the
whole file and 0.39 s with the file mapped from the SSD (free RAM forced to 0.6 GB above the floor), against 4.12 to
4.22 s computing it again. Byte proof of the file in pieces against the whole file: Inkling 4 bit (644696324 B) and
8 bit (718432516 B) and Ministral (1202066452 B) identical; Ornith, Bolt, Coder write a different file kind by design
(transient, one file) and every restart reuses all 13046, 13050 and 13046 tokens from the SSD.
