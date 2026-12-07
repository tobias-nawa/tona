# Time-budgeted prefill slices and slice-boundary admission (#175, #184)

Status: plan written before any GPU run (AGENTS.md rule 2). Results are appended below the plan and read against it.

## Question and decision

Does combining time-budgeted prefill slices (`#175`, `SlicePlan` with matched 1:1 yield windows) with slice-boundary
request admission (`#184`, admitting eligible short, cache-hit, or higher-priority requests into free slots between
slices) cut both:

1. Active decoding stall (`a_gap_max_s`, `a_gap_p95_s`) under concurrent 16K and 64K prefill compared to fixed
   4096-token slices (`TONA_PREFILL_SLICE=4096`), and
2. Time to first token (`c_ttft_s`) of a short request C arriving during a long prefill B,

without regressing single-client solo 16K prefill throughput beyond 1.0% and with 100% bit-identical outputs under
`TONA_DETERMINISTIC=1`?

- Keep: `a_gap_max_s` drops at 16K and 64K (staying near or below the 1.0 s budget instead of growing with depth),
  `c_ttft_s` drops from full-prefill wait (6 s to 30 s) to roughly one slice (~0.6 s to 1.5 s), solo 16K prefill
  throughput stays within +/-1.0%, and deterministic greedy SHA-256 hashes match 100% between arms.
- If solo 16K prefill regresses more than 1.0% (for example because an unmeasured first slice of 2048 tokens drops out
  of layered prefill on HIP when no other stream is active), measure the cause, refine the solo slice rule, and
  re-measure before keeping or dropping.

## Scope and arms

Model: Ornith 1.5 35B Q4_K_M (`work/models/ornith-1.5-35b-a3b/Ornith-1.5-35B-Q4_K_M.gguf`), no drafter, `TONA_SEQS=3`,
`--ctx 81920`, `TONA_WARMUP=1`. Harness: `scripts/slice_stall.py` against `work/build/engine/tona-server` queued
exclusively via `scripts/gpu_queue.py`.

Arms (same binary, toggled strictly by environment variables):
- `base`: `TONA_PREFILL_SLICE=4096 TONA_PREFILL_SLICE_ADMIT=0` (fixed 4096-token slices, fixed 1000 ms decode yield,
  admission only after prefill finishes, unsliced solo prefill).
- `new`: defaults (`TONA_PREFILL_SLICE=0 TONA_PREFILL_YIELD_MS=1000 TONA_PREFILL_SLICE_ADMIT=1`: time-budgeted whole
  chunks, matched yield duration, slice-boundary admission).

Order: interleaved `base`, `new`, `new`, `base` (2 server starts per arm):
1. Solo 16K counter-check (`--solo --long-chars 48000`, 3 rounds per start = 6 rounds/arm).
2. Concurrent 16K (`--long-chars 48000 --c-delay 1.0`, 3 rounds per start = 6 rounds/arm).
3. Concurrent 64K (`--long-chars 192000 --c-delay 1.0`, 1 round per start = 2 rounds/arm, plus extra round if spread > 0.2 s).
4. Deterministic identity check (`TONA_DETERMINISTIC=1`, 1 server start per arm: 2 solo 16K + 2 concurrent 16K rounds
   with identical salts; compare `b_text_sha` and `c_text_sha`).

## Expectation

- Concurrent 16K (~17.8K tokens):
  - `base`: `a_gap_max_s` ~1.1 s (from `2026-12-01-prefill-slice-time` diagnostic run: 1.11 s), `c_ttft_s` ~7.5 s
    (waits for remaining 16K prefill after `c_delay=1.0 s`).
  - `new`: `a_gap_max_s` ~0.65 s +/- 0.15 s (one 2048-token chunk ~0.6 s), `c_ttft_s` ~0.5 s to 1.2 s (admitted at the
    very next slice boundary after arrival; > 6x reduction).
- Concurrent 64K (~69K tokens):
  - `base`: `a_gap_max_s` rises above 1.3 s to 2.0 s as prefill rate drops at depth; `c_ttft_s` ~30 s to 45 s.
  - `new`: `a_gap_max_s` stays <= 1.1 s (time-budgeted 2048-token chunks), `c_ttft_s` ~0.5 s to 1.5 s (> 20x reduction).
- Solo 16K counter-check:
  - Expectation: within +/-1.0% of `base` (~3900-4400 tok/s). Risk: if solo slicing forces 2048-token non-layered chunks
    on an idle server, solo prefill may drop 5%-15%; this run directly checks that risk.
- Deterministic identity: 100% identical `b_text_sha` and `c_text_sha` across arms.

## Size and cost

- Decision: verify latency wins (`#175`, `#184`) and verify solo 16K prefill stays within +/-1.0%.
- Smallest size: solo 16K spread on a quiet GPU is typically < 0.5% (~0.02 s on ~4.0 s), so n = 6 rounds/arm (2
  interleaved starts x 3 rounds) resolves a 1.0% shift at > 3x standard error. Concurrent 16K gap and C TTFT effects are
  > 0.4 s and > 5.0 s against < 0.05 s spread, so n = 6 rounds/arm (16K) and n = 2-4 rounds/arm (64K) cleanly separate
  the arms.
- Cost: ~4 model loads (~25 s each) + ~6 solo rounds (~25 s/arm) + ~6 concurrent 16K rounds (~65 s/arm) + 2 concurrent
  64K rounds (~80 s/arm) + deterministic check (~40 s/arm) = ~8 minutes total GPU time.

## Active tooling

- `TONA_PF_DEBUG`, `TONA_DECODE_DIAG`, and all profilers off.
- `TONA_DETERMINISTIC` unset during speed runs; `TONA_DETERMINISTIC=1` only during the separate identity run.
- `python3 tools/hw_report.py` and `python3 tools/quiet_check.py` recorded before and after the run.

### Test conditions (before run)

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.97 GiB held by others before the run, 0 % busy before the run
- RAM: 60.5 GiB, 50.2 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: none set
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.75, 4.88, 6.77
- CPU use by other programs over 0.5 s: 0.1 % of all threads, swap in use 6.02 GiB
- sandbox: no
- Commit: `d17e0198` (dirty tree)
- Quiet check (2026-12-07 02:56:57): warning (1.97 GiB of 15.9 GiB VRAM held by desktop session; GPU 0% busy, CPU 0.1% busy)

## Preliminary solo-slicing finding (caught and fixed before final run)

An initial 2-round probe unconditionally enabled `SlicePlan` on solo prefills (`act_.empty()`) whenever `seqs() > 1`.
On Ornith 1.5 35B Q4_K_M, that dropped steady-state solo 16K prefill from 4,981.0 tok/s (3.570 s, single 16K layered
sweep) to 4,459.2 tok/s (3.988 s, -10.5%) because the unmeasured first slice of 2,048 tokens falls back to
chunk-by-chunk prefill and splits the remaining tokens across four smaller layered sweeps instead of one.

Fix: `Engine::install_yield` slices when another stream is active (`!act_.empty()`) or when another non-warm request is
already queued in `q_` on a multi-slot server, leaving truly solo single-client prefills unsliced. The full A/B/B/A
run below verifies this fix.

## Results (final interleaved A/B/B/A)

Raw per-round data: [2026-12-07-server-slice-admit.jsonl](2026-12-07-server-slice-admit.jsonl).

### Solo 16K prefill counter-check (17,782 prompt tokens)

| Metric | `base` (mean +/- sd) | `new` (mean +/- sd) | Delta |
|---|---|---|---|
| All rounds (n = 8) prefill rate | 4,888.6 +/- 97.4 tok/s | 4,884.6 +/- 98.3 tok/s | -0.08% |
| All rounds (n = 8) prefill time | 3.639 +/- 0.074 s | 3.642 +/- 0.074 s | +0.08% |
| Steady-state r1-r3 (n = 6) prefill rate | 4,938.5 +/- 36.5 tok/s | 4,934.8 +/- 37.9 tok/s | -0.08% |
| Steady-state r1-r3 (n = 6) prefill time | 3.601 +/- 0.027 s | 3.603 +/- 0.028 s | +0.06% |

Result against plan: within +/-1.0% tolerance (-0.08%, noise). Truly solo single-client prefill throughput is preserved.

### Concurrent 16K prefill + active decode A + arriving short C (17,783 tokens, n = 6/arm)

| Metric | `base` (mean +/- sd) | `new` (mean +/- sd) | Delta |
|---|---|---|---|
| New request `C` TTFT (`#184`) | 7.165 +/- 0.075 s | 0.858 +/- 0.088 s | -88.0% (8.35x faster) |
| Active decode `A` max gap (`#175`) | 0.980 +/- 0.012 s | 0.954 +/- 0.009 s | -2.7% |
| Active decode `A` p95 gap | 0.020 +/- 0.001 s | 0.020 +/- 0.001 s | 0.0% |
| Concurrent `B` prefill wall time | 8.165 +/- 0.074 s | 7.291 +/- 0.080 s | -10.7% faster |
| `A` tokens during `B` prefill | 414.3 +/- 6.8 | 324.8 +/- 10.5 | -21.6% (matched 1:1 share) |

Result against plan: `C` TTFT dropped 8.35x (7.165 s -> 0.858 s). Matching the decode yield window to the measured
slice time (`yield_(took)`) also cut `B`'s concurrent prefill time by 10.7% because 4,096-token slices took ~0.86 s
rather than 1.0 s.

### Concurrent 64K prefill + active decode A + arriving short C (71,302 tokens, n = 2/arm)

| Metric | `base` (mean +/- sd) | `new` (mean +/- sd) | Delta |
|---|---|---|---|
| New request `C` TTFT (`#184`) | 38.822 +/- 0.015 s | 0.811 +/- 0.008 s | -97.9% (47.9x faster) |
| Active decode `A` max gap (`#175`) | 1.757 +/- 0.001 s | 1.012 +/- 0.009 s | -42.4% |
| Active decode `A` p95 / mean gap | 0.021 / 0.021 s | 0.021 / 0.019 s | 0.0% / -9.5% |
| `A` tokens during `B` prefill | 1,819.0 +/- 53.7 | 2,486.5 +/- 50.2 | +36.7% |
| Concurrent `B` prefill wall time | 39.822 +/- 0.015 s | 47.841 +/- 0.049 s | +20.1% (1:1 share + 2K deep chunks) |

Result against plan: under fixed 4,096-token slices, `A`'s stall grew steadily with depth (1.58 s -> 1.64 s -> 1.70 s
-> 1.76 s) and `A` received only ~37% of GPU time while `C` stalled 38.8 s. With `SlicePlan` + slice-boundary
admission, `A`'s max gap stayed pinned at 1.012 s (-42.4%), `A` decoded 36.7% more tokens during `B`'s prefill (true
1:1 GPU share), and `C`'s TTFT fell 47.9x to 0.811 s. The +20.1% longer `B` wall time at 71K depth is the direct
consequence of giving `A` a full 50% share instead of 37% and stepping down from 4,096 to 2,048 tokens once prefill
rate falls below 4,096 tok/s.

### Deterministic bit-identity (`TONA_DETERMINISTIC=1`)

| Scenario | `base` SHA-256 prefix | `new` SHA-256 prefix | Match |
|---|---|---|---|
| Solo 16K round 0 (`B`) | `6b86b273ff34fce1` | `6b86b273ff34fce1` | exact |
| Solo 16K round 1 (`B`) | `6b86b273ff34fce1` | `6b86b273ff34fce1` | exact |
| Concurrent 16K round 0 (`B` / `C`) | `8bcbb4c131df56f7` / `3639efcd08abb273` | `8bcbb4c131df56f7` / `3639efcd08abb273` | exact |
| Concurrent 16K round 1 (`B` / `C`) | `8bcbb4c131df56f7` / `3639efcd08abb273` | `8bcbb4c131df56f7` / `3639efcd08abb273` | exact |

6/6 greedy output hashes are 100% bit-identical between `base` and `new`.

### Test conditions (after run)

- Quiet check (2026-12-07 03:17:37): warning (1.99 GiB of 15.9 GiB VRAM held by desktop session; steady vs 1.97 GiB before run)

## Decision

Keep both `#175` (time-budgeted `SlicePlan` with matched 1:1 yield windows) and `#184` (slice-boundary admission of
eligible waiting requests), with truly solo single-client prefills remaining unsliced.
