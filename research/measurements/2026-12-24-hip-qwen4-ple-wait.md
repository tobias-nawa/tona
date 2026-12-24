# HIP Qwen4: does the prefill wait for the per-layer embedding rows of a chunk? (2026-12-24)

Question (open item 18): the Mac reads the rows of chunk n+1 ahead (`TONA_PLE_PREFETCH`). On HIP the rows of the next
chunk are gathered by a thread through io_uring while the GPU runs the current chunk (`EmbedAhead` in
`engine/backends/hip/runtime/prefill_entry.cpp`). Does the GPU wait for that thread, and is the wait big enough to take
the Mac's read-ahead into shared code?

## Plan

- Scope: one run, Qwen4 35B-A3B Q4_K_M, the shard that holds `per_layer_token_embd.weight` dropped from the page cache
  first (`posix_fadvise(DONTNEED)` on that file only), then `tona-hip-gen --mega --prefill --ctx 16384 --teacher
  scripts/bench-long-code.txt --max 8192` with `TONA_DIAG=1`.
- Counter: time the prefill spends inside `EmbedAhead::get` (join of the look-ahead thread, or the embedding done in line
  when no look-ahead matched), split into the first chunk (nothing can precede it) and the later chunks. One line per
  prefill: `PLE wait: ...`.
- Expectation: the later chunks wait less than 2% of the prefill (the look-ahead of 4,224 tokens takes about 200 ms
  cold, a chunk about 1.3 s). Decision: below 2% record and stop; otherwise move `TONA_PLE_PREFETCH` into shared code.

## Result

```
PLE wait: 8193 tokens, 2 chunks, first chunk 280.4 ms, later chunks 42.6 ms (1.55% of the 2741 ms prefill)
prefill (chunks of 4224, layer by layer): 8192 tokens, NLL 0.795940095, perplexity 2.217 (2988.5 tok/s prefill)
```

The first chunk waits 280 ms because its rows are read cold in line. The one later chunk waits 42.6 ms, 1.55% of the
prefill: below the 2% line. Decision: no read-ahead on HIP; the existing thread hides the reads. Limits: one run, one
later chunk (8K prompt, chunk 4,224); a 100K prompt has 20 later chunks and the same per-chunk wait would give about
the same share. The machine was not quiet (below), so the share is an upper bound for a quiet machine only if the wait
is CPU-bound; the number is a share of one run, not a speed claim.

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.7 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 45.0 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.1.52802-9999
- Load average (1, 5, 15 min): 7.37, 13.72, 20.4
- CPU use by other programs over 0.5 s: 16.4 % of all threads, swap in use 7.27 GiB
- Quiet check (after the run): warning: other programs use 16.8 % of all CPU threads; 1.7 GiB of 15.9 GiB VRAM are held
  by others; the system is swapping (9 pages in 1 s)
