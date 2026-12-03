# Prefill slices sized by time (#175): plan

Status: plan written before any run (AGENTS.md rule 2). Results are added below the plan, read against it.

## Question and decision

Does a prefill slice sized by time (about the yield window of 1000 ms, at the rate measured on the previous slice) bound
the stall of a decoding conversation better than the fixed 4096 tokens, at every depth, without costing the prefill
time of the long prompt and without changing a token?

- Stall of a decoding conversation A = the longest gap between its tokens while conversation B prefills. A slice takes
  the time `tokens / rate(depth)`, and the rate falls with depth, so 4096 tokens stall longer the deeper B is.
- Keep: the longest gap of A at 64K is lower than with 4096 and the gap at 16K is not higher by more than the spread; the
  prefill time of B is not longer by more than 2 % (AGENTS.md: gains from about 2 % count); tokens identical.
- Not met: record the cause (measure per-slice time and rate), attack it, search again, drop-record before dropping
  ([measurement.md](../../docs/contribute/measurement.md#before-a-gain-is-dropped)).

## Change (scheduling only)

`server/prefill_slice.h`: `SlicePlan` sizes each slice as `rate x budget`, rounded down to whole kernel chunks, at least
one chunk, the first slice one chunk (it measures). Budget = the window the others get between two slices
(`TONA_PREFILL_YIELD_MS`, default 1000 = `kPrefillYieldMs`): prefill and the others share the time evenly; no new
setting. `TONA_PREFILL_SLICE` > 0 still fixes the tokens (arm "fixed 4096" below). Slices are whole chunks, so a backend
sees the chunks of a prefill in one go; the tokens reach it in the same order.

## Why the budget is not machine-specific (rule of #185)

The slice is a time, not a token count: `tokens = rate x budget`, with the rate measured on the machine in use, at the
depth in use. The machine enters only through the measured rate (a Mac at 120 tok/s gets 2 chunks of 2048 at most per
slice, a faster GPU gets more); no tuned token count remains. The budget itself is the window the others get between two
slices (`TONA_PREFILL_YIELD_MS`, 1000 ms): a wall time that bounds the stall a person sees and shares the time evenly
(prefill 1 : others 1). It is a latency, so it is the same on every hardware class; it is not derived from a rate, and
it stays one knob. The kernel chunk (granule) comes from the backend (`prefill_chunk()`). A backend whose chunk takes
longer than the budget (slow machine, big chunk) gets one chunk per slice: the floor is physical, not a setting.

Check on more than one hardware class: the reference (gfx1200) in this run. The unit tests are machine-free (own clock,
rates 1 to 4 tok/ms). The stall script is backend-neutral (HTTP only): follow-up on the Mac class (Metal, prefill 360 to
120 tok/s) and on a CUDA VM, as exclusive jobs after this run; the same two arms, 2 depths, 3 rounds.

## Expectation

- Stall with the new slices: about the budget at every depth, 1.0 s +- 0.3 s (budget, plus the overshoot of the first
  slice after a rate change); source: the arithmetic of the slice, the audit
  (research/90-adaptive-parameters-audit.md: Mac 360 to 120 tok/s from 15K to 64K, not re-checked here).
- Stall with 4096 tokens: `4096 / rate(depth)`. The rate at 16K and 64K on the reference is unknown and measured in this
  run (the prefill time and the input tokens of B give it). If the rate stays above 4096 tok/s the old slice is shorter than
  1 s and the new slices are larger than 4096 (fewer yields); then the stall of the new slices is longer, not shorter, at
  that depth, and the result decides whether the budget should be smaller (a finding, not noise).
- Prefill time of B: equal within +- 2 % (the yield windows are the same; slices differ in number).
- Tokens: identical with `TONA_DETERMINISTIC=1`.
- Short request C (sent 2 s after B): unchanged, it is admitted after B's prefill (`Engine::loop` admits between
  jobs, not at a slice boundary). The run shows it; a change would be a surprise.

## Proof that tokens do not change

1. Unit test `test_sliced_prefill_by_time` (preempt backend with chunk 64, own clock): the slices are whole chunks, in
   order, cover the prompt exactly, and the final slot state (hash chain over every token) equals that of one go.
2. `test_prefill_slice`: sizes from rate, budget, chunk and remaining tokens.
3. On the GPU with `TONA_DETERMINISTIC=1`: `scripts/cut-invariance.sh` (random cuts of the prefill leave byte-equal
   states; the property the cut points of any slicing rest on) and the SHA of B's 16-token greedy answer from
   `scripts/slice_stall.py` equal between the arms and between rounds with the same salt.

## Recipe

`scripts/slice_stall.py PORT --rounds 5 --long-chars C --salt s1 --out research/measurements/<date>-prefill-slice-time.jsonl`
against `tona-server` (Ornith 35B Q4_K_M, no drafter, `TONA_SEQS=3`, `--ctx 81920`; a drafter forces `TONA_SEQS=1`, so
the Coder with MTP cannot run three conversations at once). `scripts/slice-ab.sh` starts the server per arm and runs the script. Arms by environment of the server start: `fixed` = `TONA_PREFILL_SLICE=4096`, `time` = nothing set (new default). Depths by `--long-chars`: 48000
(about 16K tokens) and 192000 (about 64K tokens); input tokens are recorded. Order A B B A across two server starts per
arm (two stages), exclusive queue jobs.

## Active tooling

`TONA_PF_DEBUG` off; no profiler; `TONA_DETERMINISTIC` unset for the speed arms, `=1` only in the identity runs; no
diagnostics. Test conditions: `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` before and after each
stage (pasted below at the run).

## Size

- Question: does the stall at 64K fall; decision: keep or drop the time slice.
- Smallest size: the effect at 64K is expected to be larger than 0.5 s; the gap is a scheduling quantity with a small
  spread (a slice repeats its time within a few percent), so 5 rounds per arm and depth give +- 2*s/sqrt(5) = 0.9 s for
  s = 0.5 s, which would not resolve 0.3 s; the stage reads the first 3 rounds and stops when the arms differ by more
  than twice the spread, else continues to 5.
- Cost: B at 64K takes (64K / rate) s per round; with 5 rounds, 2 depths, 2 arms, 2 orders: about 20 server-minutes
  per stage plus two model loads; each stage under 30 minutes, queued exclusive.

## Stages

1. Unit tests and build on the CPU queue (done when green).
2. Identity: `cut-invariance.sh` and the SHA of B's answer, 2 rounds per arm, `TONA_DETERMINISTIC=1`, mini model first.
3. Stall A/B, order `fixed`, `time` (stage 3), then `time`, `fixed` (stage 4). Read after each; adjust only the budget
   rule, never the kernel chunk.
