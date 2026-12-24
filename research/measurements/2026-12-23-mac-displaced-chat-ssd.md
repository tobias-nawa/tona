# Mac: a displaced conversation reaches the SSD when the RAM stash refuses it, 2026-12-23

Apple M1 Max, 32 GiB, Inkling 2 Mini IQ3_S with the DSpark drafter (`--dflash`), Metal backend, `--ctx 262144`,
`TONA_DETERMINISTIC=1`, `TONA_PROMPT_CACHE` set. A long conversation is followed by a short new one, which takes its
slot; then the long one continues. Two parts: the stash of the long conversation with a lowered reserve (does the copy
disturb the machine), and the default reserve, where the stash is refused and the conversation has to reach the SSD.

## Plan (sent before the runs)

- Question 1: with the stash reserve at 2 GB (`TONA_TEST_STASH_RESERVE_GB=2`), does every build stash at 16K and 80K,
  how long does the copy take, and does the system compress or swap during and after it? Limit: swapouts +0, memory
  pressure level unchanged, the next turn of the stashed conversation not slower than without a stash.
- Question 2: with the default reserve (min(8 GB, 20% of the RAM) = 6.9 GB on 32 GiB), is the refused conversation
  written to the SSD and read back on its next turn?
- Size: one start per build and size. The copy time is deterministic (16K: 67 against 68 ms in two builds), vm_stat
  counters are exact counts. Builds: `3e3401ca` (before), `c5da67ed` (heap), `c5da67ed` with `6e3cc745` (after);
  question 2 again on `649d5ef2` (`fix/rc9-ssd-displaced`).
- Stop: at the first exception; a rising swap counter would have meant one repeat of that case.
- Active tooling: `TONA_DETERMINISTIC=1`, `TONA_PROMPT_CACHE`, `TONA_TEST_STASH_RESERVE_GB=2` (part 1 only).

## Part 1: the stash at reserve 2 GB

Prompt 15,191 tokens (16K) or 79,316 tokens (80K); then a 23-token new conversation; then the next turn of the long
one (13 tokens computed, 61 to 63 decoded). Compressions are pages of 16 KB during the copy (between the first and the
second request).

| Size | Build | Stash | Next turn from RAM | Next turn decode | Compressions during the copy |
|---|---|---:|---:|---:|---:|
| 16K | before | 64 ms | 37 ms | 18.2 tok/s | +1,657 |
| 16K | heap | 69 ms | 36 ms | 18.2 tok/s | +0 |
| 16K | after | 99 ms | 13 ms | 18.3 tok/s | +0 |
| 80K | before | 248 ms | 388 ms | 9.8 tok/s | +54,483 (0.87 GB) |
| 80K | heap | 228 ms | 344 ms | 9.8 tok/s | +11,874 (0.19 GB) |
| 80K | after | 248 ms | 293 ms | 9.8 tok/s | +23,720 (0.38 GB) |

- Swapouts +0 in every case; memory pressure level 1 (normal) before, after the copy and after the next turn.
- The next turn decodes as fast as the run without a RAM stash below (18.2 and 9.4 tok/s).
- After the next turn the compressor also grows in the run without any stash (+386,561 pages at 80K): that part comes
  from the computation, not from the copy.

## Part 2: the default reserve

The stash is refused as expected ("Conversation of 15191 tokens not stashed: needs 0.4 GB (0.4 GB peak), budget 6.9
GB (TONA_PROMPT_RAM_GB), free RAM 7.3 GB"; 80K: free RAM 6.1 GB). The log line does not name the reserve.

| Build | Size | What the next turn finds | Next turn prompt |
|---|---|---|---|
| `c5da67ed` + `6e3cc745` | 16K | nothing: no file was written | 0 reused, 15,204 computed in 125.9 s |
| `c5da67ed` + `6e3cc745` | 80K | nothing: no file was written | 0 reused, 79,329 computed in 1,793.7 s |
| `649d5ef2` | 16K | the file in pieces | 15,191 reused, 13 computed, from the SSD in 193 ms |

- Cause before the fix: the exits where the running conversation leaves its slot called the stash only; a refusal
  ended there and the state was overwritten (engine/server/prefill.cpp, prompt_cache.cpp). It concerns every backend.
- With the fix the log reads "Checkpoint of 15191 tokens written to the SSD in pieces" and "Conversation of 15191
  tokens not stashed, saved to the SSD instead in 350 ms"; the new conversation waited those 350 ms. Swapouts +0,
  pressure level 1, 13,705 pages compressed during the write.
- The 1,793.7 s at 80K are deterministic prefill (normal mode prefills about 190 tok/s at that length).

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- TONA_* variables of the shell: none set; of the servers: as in the plan
- Quiet check part 1: before warning (other programs 9.4% of all threads, load average 8.69), after warning (13.7%,
  3.5). Part 2 with the fix: before warning (6.0%, 7.49), after ok. Times are copy and restore times, not rates
  compared across builds; the load does not decide them.
