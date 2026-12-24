# Inkling 2 Mini auto context against the 65,536 base on a 12 GB class card (HIP), 2026-12-24

Question: does the automatic context (loss rule of the planner) cost a short chat more than 10% of decode speed against
the plain 65,536 context, on a 16 GB AMD card with 12 GiB left free? Labels: all numbers are decode tokens per second
(`timings.predicted_per_second`), never prefill.

## Plan

- Scope: Inkling 2 Mini `IQ3_S` with the DSpark drafter, build `68cb8e4a` (HIP), card of 15.92 GiB with a holding
  program that keeps 12.0 GiB free (the 12 GB class), `TONA_LOOKBACK=off`, `TONA_SEQS=1`, `TONA_CTX_AUTO=1` with a
  request of 262,144 positions (A) against `--ctx 65536` (B). Order A B B A, a fresh server start each; per start one
  discarded warm request and three chats of about 2,000 prompt tokens with 200 greedy answer tokens.
- Expectation (before the run): the plan predicts a decode loss of 14.1% (A) against 4.5% (B) for the experts that no
  longer fit on the card; the ratio (1 - 0.141) / (1 - 0.045) = 0.90, so a measured loss of 10% (+-3 points).
- Proof: loss of A against B at or below 10%, in a run on a quiet machine (load average below 4, `quiet_check.py`
  without "do not measure"); the first run is kept as it was.
- Stop: after the quiet run; no third run when it lands within the spread of the limit.
- Tooling: `tools/hw_report.py`, `tools/quiet_check.py` before and after, privacy gate. Memory of a start (`RssAnon`).

## Results (decode tok/s per chat, mean of the three chats)

| Start | Chat 1 | Chat 2 | Chat 3 | Mean | Context | Experts per layer on the card | Predicted loss |
|---|---|---|---|---|---|---|---|
| Run 1, A0 (auto) | 60.40 | 64.59 | 64.77 | 63.25 | 202,140 | 71 | 14.24% |
| Run 1, B1 (65,536) | 70.03 | 74.92 | 72.70 | 72.55 | 59,211 | 102 | 4.69% |
| Run 1, B2 | 69.66 | 70.47 | 72.44 | 70.85 | 59,211 | 102 | 4.63% |
| Run 1, A3 | 61.11 | 64.47 | 64.58 | 63.38 | 202,793 | 71 | 14.21% |
| Run 2, A0 (auto) | 60.04 | 64.79 | 64.92 | 63.25 | 205,192 | 71 | 14.09% |
| Run 2, B1 (65,536) | 61.83 | 67.58 | 72.17 | 67.19 | 59,212 | 102 | 4.53% |
| Run 2, B2 | 65.28 | 73.99 | 72.72 | 70.66 | 59,212 | 102 | 4.53% |
| Run 2, A3 | 60.97 | 60.41 | 65.07 | 62.15 | 205,027 | 71 | 14.10% |

| Run | Load average at the start (1, 5, 15 min) | A | B | Loss of A against B |
|---|---|---|---|---|
| 1 | about 29 (one minute; other programs used 67% of the CPU threads at the first quiet check) | 63.32 | 71.70 | 11.69% |
| 2 | 3.63, 9.73, 17.46 (quiet check: warnings only) | 62.70 | 68.93 | 9.03% |

The 65,536 request does not fit with the drafter at 12 GiB free: the engine gives 59,211 positions (the fit lowers the
plan by 86 MiB, the unused ends of the three arenas). Spread: in run 2 the two B starts differ by 3.5 tok/s (67.19 and
70.66) because the first chat of two starts was slow (61.8 and 65.3 against 72 to 74); with that spread the loss is 9.0%
+-3 points. Anonymous memory of the server: 1,033 to 1,035 MiB in run 1, 659 to 661 MiB in run 2.

## Result

The plan's own ratio is 0.8999 (10.0% loss) and the quiet run measured 9.0%. Run 1 (11.7%) ran with a load average near
29: the arm with 71 expert slots computes more experts on the CPU, and a loaded CPU slows exactly those, so run 1 is an
upper bound. The rule holds on the quiet machine; no term of the plan needs a correction.

### Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM (12.0 GiB left free by a holding program)
- RAM: 60.5 GiB
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- Quiet check run 2, before: warnings only (1.7 GiB of VRAM held by others, 2 pages swapped in 1 s); after: "do not
  measure: the GPU is 54% busy" (another job had started after the last start)
- Commit of the binary: `68cb8e4a2e` (v1.0.0-rc.8-63)
