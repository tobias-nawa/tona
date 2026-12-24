# Mac: Ministral 3 stops a prompt inside a chunk on Metal, 2026-12-24

Question: a client that leaves during a long prompt freed the GPU only at the end of the running 2,048-token chunk
(about 12 s at 170 tok/s). Does the stop between command buffers that Inkling got
([2026-12-24-mac-inkling-prefill-stop.md](2026-12-24-mac-inkling-prefill-stop.md)) bring Ministral's next answer
within about 0.5 s of its own time, without a prefill price?

## Plan (written before the runs)

- Change: `engine/backends/metal/stop_queue.h` (the queue Inkling's `runner_stop.mm` now uses too) in
  `models/ministral3/runner.mm`: one command buffer per layer, buffer k + 1 committed only after k finished and the
  stop was not asked; on a stop the prompt ends with `PrefillAborted` and the slot stays at the chunk's start. Ministral
  keeps no local rings, so nothing is copied back.
- Correctness: `test_ministral3_stop` on the mini model: every stop question over a 96-token prompt leaves the state
  of a prompt that ended at the last whole chunk, and the rest of the prompt gives the fresh logits.
- Stop time: the client leaves 5 s into a 33,263-token prompt (ctx 40,960, `TONA_DETERMINISTIC=1`), 3 rounds base
  against branch; the next small request (13 prompt tokens, 5 answer tokens) is timed from the moment the socket is
  closed, and its answer is compared with a fresh one. Expected: base about 7 s (the rest of chunk 1), branch its own
  time (about 1.2 s) plus at most 0.5 s.
- Price: `scripts/ab.py --workload server`, 8,000:32 at ctx 16,384, 3 pairs, base `0b762b21` against the branch,
  prefill primary. Expected prefill -1% to +0.5% (about 42 waits of 0.1 to 0.2 ms per 11 s chunk), decode -0.5% to
  +0.5% (unchanged path).
- Tooling: no profiler; no TONA_* variable except `TONA_DETERMINISTIC=1` in the stop runs.

## Results

### 1. Correctness

`test_ministral3_stop`: 18 stop questions over 96 tokens, 0 wrong; a stop inside chunk 2 lands at 32. With the
runner before the change the test gets 3 questions and the stop lands at 64 (red).

### 2. Stop time

| Build | Next answer after the client left (s) | Own time of a fresh answer (s) | Stopped after |
|---|---|---|---|
| `0b762b21` | 7.31 / 7.32 / 7.32 | 1.28 / 1.24 / 1.23 | 2,048 of 33,263 prompt tokens |
| branch | 1.36 / 1.16 / 1.29 | 1.30 / 1.19 / 1.22 | 0 of 33,263 prompt tokens |

Waiting fell from about 6.1 s to 0.0 to 0.1 s. All 6 answers equal the fresh one.

### 3. Price

| Metric | A (`0b762b21`), per round | B (branch), per round | B vs A, mean [CI] | Expected | Verdict |
|---|---|---|---|---|---|
| prefill@8000 tok/s | 161.0 / 161.4 / 161.5 | 160.7 / 160.7 / 160.7 | -0.36% [-0.95, +0.23] | -1 to +0.5% | within |
| decode@8000 tok/s | 23.7 / 23.7 / 23.6 | 24.0 / 23.8 / 24.0 | +0.94% [+0.22, +1.67] | -0.5 to +0.5% | outside: finding |

The decode path is the same code in both builds; the base is the older `0b762b21` (two commits earlier), so the
+0.94% stays unexplained and is not counted as a gain. One round was discarded and repeated (a system backup ran in
it). Texts byte-identical (SHA). Load per start: other programs 7.5 to 22.3% of one core, GPU of other programs 5.6 to
21.7% (`scripts/ab.py --load-log`).

## Test conditions

### Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- Driver and toolkit: no toolkit found
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.88, 4.48, 4.93
- CPU use by other programs over 0.5 s: 22.0 % of all threads
- sandbox: no
- Commit: `786904da6` 

Stop runs: Quiet check (2026-12-24 03:15:54): warning; Quiet check (2026-12-24 03:17:06): warning.
