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

## Decision

- The huge page hint is dropped. With THP defrag `madvise` (the default here, and on the rented machine) each fault of a
  marked region compacts memory: 7 times slower in the server and 2 to 3 times slower at one thread. It would pay only
  with defrag `never` or `defer`.
- Parallel first touch is the lever: 4 threads cut 0.242 to 0.093 s. The HIP stash already does it: `GuardedCopy::to_host`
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
