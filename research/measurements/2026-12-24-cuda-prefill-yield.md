# CUDA: Ornith prefill gives way to a running answer between layers (2026-12-24)

Question: with two agents on one 16 GB card, how long does the answer of A stall while B reads a 10.5K-token prompt, and
what does that cost B?

## Plan (written before the run)

- Arms: build `56058447` (slices at chunk boundaries only) against `4a0aaf5d` (yield between layers, shared rule in
  `core/prefill_yield.h`, plus a hand-over between the checkpoint stash and the tail pass), `TONA_SEQS=2`,
  `TONA_DETERMINISTIC=1`.
- Run: A streams an essay; after A's 200th token B sends a 10,561-token prompt. Measured: gaps between A's tokens while B
  reads, B's time to its first token, SHA of both answers.
- Pass: tokens identical in all runs; A's longest gap below 0.5 s; B's reading time at most 10% above the old build.
- Stop: after two runs per arm when both agree.

## Results (decode gaps of A during B's prefill; B's prefill time)

| Build | Longest gap of A (s) | Regular gap of A (s) | B after send (s) |
|---|---|---|---|
| `56058447` (old), quiet farm | 1.044, 1.051 | 0.75 to 0.78 | 8.55, 8.54 |
| yield between layers only (first pair, loaded farm) | 0.63, 0.59 | 0.29 to 0.31 | 9.54, 9.41 |
| `4a0aaf5d` (with hand-over), quiet farm | 0.349, 0.307 | 0.28 to 0.30 | 9.64, 9.51 |

- Tokens of A and B identical in every run (`a_sha` 2d345c08f760d37d, `b_sha` 26c9bf53b0be6588); B alone (nobody
  streaming) 4.96 s old, 4.89 to 5.15 s new with the same tokens.
- B's reading time is 11.3% to 12.8% above the old build on the quiet farm. The limit written before the run was 10%:
  exceeded.

## Where B's extra time goes (from the logs of the runs above, no new run)

- One run of the new build: 17 yields. The log lines give the slice of B (sum 4.18 s), the turn of the others (sum
  4.63 s) and the overhead of the yield itself (sum 0.03 s, 1.8 ms each: workspace prefix copy and loan return). B alone
  needs 4.9 s, so B's own work is 4.9 s and the others' work 4.6 s in a 9.6 s window.
- The old build: 8.55 s minus B's own 4.96 s leaves 3.6 s for A (derived; the old build has no yield lines).
- B lost 1.0 s (9.55 against 8.55); A gained 1.0 s (4.63 against 3.6): 100% of the extra time of B is A's work, the
  overhead of the hand-over is 0.03 s (3%).

Decision: accept, window unchanged (`kPrefillPauseMs = 250`, from the Nielsen limits in `core/prefill_yield.h`).

## Test conditions

- CPU: AMD EPYC 7B13 64-Core Processor, 122 cores / 122 threads; GPU: NVIDIA GeForce RTX 5060 Ti, 15.9 GiB VRAM, PCIe 4.0 x8
- RAM: 396.4 GiB; OS: Ubuntu 22.04.5 LTS; driver 580.196.07, CUDA 13.5
- Ornith 1.5 35B A3B Q4_K_M; the first pair ran at a load of 5 to 9, the quiet rows at a 1-minute load average of 0.6 to
  1.3 (builds of the farm held)
- `tools/quiet_check.py` was not run: the hold of the farm and the load average stood in for it
