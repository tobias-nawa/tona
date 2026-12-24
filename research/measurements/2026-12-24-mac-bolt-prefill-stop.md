# Mac: Bolt stops a prompt inside a chunk on Metal, 2026-12-24

Question: a client that leaves during a long prompt freed the GPU only at the end of the running 2,048-token chunk
(about 10 s at 207 tok/s). Does the stop between command buffers of Ministral and Inkling
([2026-12-24-mac-ministral-prefill-stop.md](2026-12-24-mac-ministral-prefill-stop.md)) work for Bolt, whose Mamba
layers change their recurrent state in place, and at what prefill price?

## Plan (written before the runs)

- Change: `models/nemotron_h/runner.mm`: `by_layer` commits buffer k + 1 only after k finished and no stop was asked
  (`stop_queue.h`). Before a chunk the recurrent state (`live`) is copied into `backup`, which holds no pass during a
  prompt; on a stop it is copied back and the prompt ends with `PrefillAborted`, so the slot is a prompt that ended
  at the last whole chunk. K and V rows behind the position are never read; the DFlash inject runs only after a whole
  chunk.
- Correctness: `test_bolt_stop` on the mini Bolt model (`tools/make_mini_model.py --arch nemotron_h_moe`, a ctest
  fixture): every stop question over a 96-token prompt (chunks of 32) leaves the state of the last whole chunk byte for
  byte (save_state and stash) and continues to the fresh logits. Red without the copy back.
- Stop time: the client leaves 5 s into a 33,276-token prompt (ctx 40,960, `TONA_DETERMINISTIC=1`), 3 rounds base
  `bd7dfe54` against the branch; the next small request is timed from the closed socket and compared with a fresh
  answer. Expected: base about 5 s plus its own time, branch its own time (about 1.2 s) plus at most 0.5 s.
- Price: `scripts/ab.py --workload server`, 8,000:32 at ctx 16,384, Bolt without drafter, 3 to 6 pairs, prefill
  primary. Expected prefill -1% to +0.5% (one wait per layer buffer as on Ministral, -0.36% [-0.95, +0.23], plus one
  blit of the recurrent state per chunk), decode -0.5% to +0.5% (unchanged path).
- Tooling: no profiler; no TONA_* variable except `TONA_DETERMINISTIC=1` in the stop runs.

## Results

### 1. Correctness

`test_bolt_stop`: 42 stop questions over 96 tokens, 0 wrong; a stop inside chunk 2 lands at 32. With the copy back
removed: 36 of 42 wrong (the Mamba layers that ran before the stop leave the state advanced).

### 2. Stop time

| Build | Next answer after the client left (s) | Own time of a fresh answer (s) | Stopped after |
|---|---|---|---|
| `bd7dfe54` | 10.85 / 10.72 / 10.72 | 1.22 / 1.23 (first start 9.23, cold) | 2,048 of 33,276 prompt tokens |
| branch | 1.05 / 1.14 / 1.18 | 1.24 / 1.22 / 1.22 | 0 of 33,276 prompt tokens |

Waiting fell from about 9.5 s to 0. All 6 answers equal the fresh one. The wait before is longer than planned (9.5
instead of 5 s): the first chunk of 2,048 tokens takes about 15 s at the start of a 33K prompt.

### 3. Price

| Metric | A (`bd7dfe54`), per round | B (branch), per round | B vs A, mean [CI] | Expected | Verdict |
|---|---|---|---|---|---|
| prefill@8000 tok/s | 207.5 / 207.7 / 207.6 / 207.1 / 207.6 / 207.6 | 206.4 / 206.5 / 206.6 / 206.4 / 206.5 / 206.4 | -0.50% [-1.01, +0.00] | -1 to +0.5% | within |
| decode@8000 tok/s | 24.3 / 24.1 / 24.0 / 24.6 / 24.3 / 24.1 | 24.2 / 24.5 / 24.2 / 24.3 / 24.2 / 24.1 | +0.07% [-1.23, +1.38] | -0.5 to +0.5% | within |

Every round puts the branch's prefill 0.31 to 0.56% lower: the price of the stop is about 0.5% of Bolt's prefill,
one CPU wait per layer buffer. Load per start: other programs 7.8 to 34.1% of one core, GPU of other programs 2.7 to
4.0% (`scripts/ab.py --load-log`).

## Test conditions

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.77, 2.5, 3.32
- CPU use by other programs over 0.5 s: 6.5 % of all threads
- sandbox: no
- Commit: `5d6822e2d` 

Stop runs: Quiet check (2026-12-24 03:32:05): do not measure; Quiet check (2026-12-24 03:33:36): warning. Price run: quiet check ok after it.
