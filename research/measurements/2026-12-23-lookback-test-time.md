# Lookback compaction work and the time of the Lookback tests, 2026-12-23

Question: what does one compaction cost, where does the time go, and can the product code and the tests take much less
work with the same results (#1637)?

## Plan

- Scope: `test_lookback_shape` (46 sessions that print a ledger line, 4,304 requests in the full grid), `test_lookback_ladder`,
  `test_memory_store`; product code in `engine/context/` (HistoryIndex, ledger duplicate check, project memory add).
- Expectation: the compaction work over the replay sessions falls to a third or less, because the history sections are
  scanned again on every compaction; the add loops fall by the tokenizing of every old text per add; all prompts stay
  byte for byte the same.
- Tooling: a sampled stack (`gdb -batch`) of the shape run to find the hot spots (no `perf`: `perf_event_paranoid` is 2);
  timers around `observe`, `compact` and fresh compactions in `shape_session.h` (kept as `observe_ms`, `compact_ms`,
  `fresh_ms` in the report line). `tools/hw_report.py` and `tools/quiet_check.py` ran at the end: the machine was not
  quiet (other programs 29% of the CPU threads, GPU 100% busy, load average 11.7), so absolute times are upper bounds;
  local runs used `nice -n 15`. The sanitized runs ran on a shared rented machine (load average 50 to 110), so CPU
  seconds are given next to wall seconds. One run per cell, no spread.

## Product changes

| Change | Where |
|---|---|
| Scan of a section (anchors, lower-casing) kept by the content hash of the section, shared by the sessions | `features.cpp`, `session.cpp`, `compact_head.cpp` |
| Newest section that reversed or passed a statement found by one map, not by a loop over all sections | `features.cpp` (`stale_of`, `open_of`) |
| Duplicate check of the ledger compares sorted word hashes first (one text must hold the other's words) | `ledger_dup.cpp` |
| An entry of the project memory keeps the hashed words of its text; an add reads each old entry once | `memory_overlap.cpp`, `memory_store.cpp` |

## Results (local, Ryzen 9 9950X, normal build)

| What | Before | After |
|---|---|---|
| Compaction work over the 46 replay sessions (observe plus compact) | 49.3 s (7.1 + 42.2) | 14.7 s for compact (fresh 38.5 s to 11.2 s) |
| One fresh compaction | 24 ms (window 262,144) to 80 ms (window 32,768, 35 to 46 compactions in 60 requests) | about a third of that |
| `test_lookback_shape`, default grid | 51.2 s | 7.3 s |
| `test_lookback_shape`, `TONA_TEST_GRID=full` | 51.2 s | 22.5 s |
| `test_lookback_ladder` | 7.4 s | 0.61 s (the add loop of 2,000 items 4.26 s, now 0.3 ms to price and 0.1 ms to enforce) |
| `test_memory_store` | 1.35 s | 0.36 s |

Debug build with AddressSanitizer on the rented machine (CPU seconds, user time):

| Test | Before (wall) | After (CPU, wall) |
|---|---|---|
| `test_lookback_shape` | 382 s | 59 s, 63 s |
| `test_lookback_ladder` | 420 s (1,156 s on the CI runner) | 17 s, 19 s |
| `test_memory_store` | 501 s (232 s on the CI runner) | 27 s, 324 s (waits on disk syncs while the machine is loaded) |

The default grid of the normal build and the sanitized grid run fewer sessions than the full set (one small variant of each
kind, shorter sessions, windows up to 32,768 under the sanitizer); `TONA_TEST_GRID=full|normal|sanitized` picks a grid by
hand and the full one runs every session.

## Prompts are byte for byte the same

The sent messages of every request of the full grid (role, content, reasoning, call id, tool call id, name and arguments
of each message, folded into one 64-bit hash per request, printed by a temporary line in `check_verbatim`) were compared
between the code before the scan cache (`d7b50f7d^`) and this branch: 4,304 request lines, identical in count and
order, `md5sum` of both files `0ee6d9650cecdacd55532346632364d3`. The line was removed again; it is not in the tree. The 40
of 40 result of the ledger card repeat rests on these prompts.
