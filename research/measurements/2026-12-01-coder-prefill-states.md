# Coder prefill after a 2K prompt: the two states (#153)

## Question

Prefill@2000 of the Coder (IQ1_M, MTP drafter, ctx 262144, `ab.py` workload `server`) sits at 1,083 to 1,212 tok/s
in most starts and at 1,435 to 1,490 tok/s in some (about +25 %), in both arms and in A/A. Decode in the same
starts is stable. What is the fast state, and can the engine stay in it?

## Evidence so far (read-only, R5 runs of 2026-11-30/12-01)

Per-start server logs of `r5-server` (13 starts), `r5s` (9), `r5k` (17) under `work/ab/` of the Coder vision work:

- The start configuration is identical in fast and slow starts: 81 or 83 expert slots per layer, 3.6 GB of the pinned
  experts registered as userptr, 25.1 GB pinned, VRAM 13.50 or 13.69 GB, 8.25 GB of page cache released. So slot count
  and pinned memory (the fast mode of 2026-11-12 had 83 slots and 0.7 GB userptr, see
  `2026-11-12-prefill-bimodal.md`) do not separate the states here.
- The share of the userptr memory on huge pages differs from start to start (1.5 to 3.5 of 3.6 GB) but does not
  separate them either: fast starts have 2.2 to 2.3 GB in `r5-server` and 3.5 GB in `r5s`.
- The server's own timing is 1.3 s (fast) against 1.6 to 1.8 s (slow) for the same 1,934 tokens: the prompt computes
  0.4 s faster, there is no difference in the lines the server writes.
- The deterministic expert counters of the 2K request are equal in all starts (hits 133,631, misses 19,218 over the
  request), so the expert cache and the profile are not the difference (as in 2026-11-12).
- Fast starts come in runs (`r5-server`: starts 2, 9, 10, 12, 13 of 13; `r5s`: start 2 of 9; `r5k`: starts 3 and 5), and in
  four of the six fast starts the decode rate of the same start is lower (68.2 to 72.0 against 75.6 to 76.8 tok/s).
- 2026-11-12 found (result 2) that the first prefill after 0.5 s of idle runs about 550 ms at 1.8 GHz and 80 W
  before the clock is at 3.1 GHz: about 190 ms, 0.19 s of the 0.4 s here. Result 3 found that the number of HIP queues
  moves the prefill by 7 to 9 %; the engine now creates two spacer streams by default (`TONA_QUEUE_SPACERS=2`).

## Hypotheses

- H1, clock: in fast starts the GPU clock is already high when the prefill begins (or ramps earlier), because something
  else (the desktop, the previous server's shutdown, the page-cache release) kept the GPU busy until just before the
  request. Prediction: the clock trace of the 1 s before the request differs between fast and slow starts (high at
  the request start in fast starts), and the whole difference of 0.4 s is in the first 0.5 to 1 s.
- H2, queues: the firmware assigns the HW queues differently per start (result 3). Prediction: the clock traces are
  equal in fast and slow starts; the difference is a constant factor over the whole prefill.

## Plan (written before the run)

- Scope: `ab.py --workload server --targets 2000:200 --ctx 262144`, build `work/build/engine` of the Coder vision work
  as both arms (A/A), 12 rounds fixed, so 24 starts, exclusive, through the queue. A sampler (outside the engine,
  20 ms) writes GPU clock, power, busy percentage, VRAM and GTT use to a CSV with the epoch time; the request time of
  each start is the `Request:` line of its server log minus decode and prefill seconds.
- Size: one start is about 11 s load, 1.5 s prefill, 200 decode tokens at about 70 tok/s (3 s), stop about 5 s: 25 s;
  24 starts plus the discarded warm-up start: about 11 minutes. 22 % of 36 earlier starts were fast (8 of 36); with
  24 starts P(no fast start) = 0.78^24 = 0.3 %, and the expected number is 5 (a trace for each state; no
  significance claim, the question is which of H1 and H2 the traces fit).
- Expectation: prefill@2000 1,100 to 1,200 tok/s in slow and 1,430 to 1,490 in fast starts, fast share 10 to 35 % of
  the starts, decode 70 to 77 tok/s, expert counters equal in every start. A start outside those numbers is a finding.
- Decision: H1 holds if the clock at request start separates fast from slow starts: next step is a test of
  `TONA_CLOCK_HOLD` on the first request (the hold exists, `server/hold_controller.h`). H2 holds if the traces are
  equal: next step is `rocprofv3` of a fast and a slow start (kernel time and gaps), then the queue assignment. Neither:
  the cause is outside GPU clock and queues (CPU expert path: thread placement, page cache), and the next run logs those.
- Active tooling: `TONA_EXPERT_PROFILE` and `ROCR_VISIBLE_DEVICES=0` as `ab.py` sets them; no other `TONA_*`; the sampler
  reads sysfs only.
