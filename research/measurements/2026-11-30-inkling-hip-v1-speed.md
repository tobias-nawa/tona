# Inkling-2-Mini on the reference GPU, version 1 forward pass: decode and prefill rates (2026-11-30)

Issue #49. The first rates of `gpu::inkling::Forward` (one kernel per step, F32 activations and KV, weights resident),
the baseline for the speed work. Written before the run; the result section stays empty until the run has happened.

## Plan

- Decision it serves: where the version 1 stands against the 65 to 90 tok/s decode of research/76 section 5, to choose
  the next step (graph capture of the per-visit program or a megakernel, fused convolutions, a split over the context
  in the attention).
- Scope: `scripts/ab.py` with both arms the same build (A/A; the tona-server of commit `c483dd03` (the newest feat/inkling-hip, the Inkling GPU code is that of `f02c9029`) under `work/build/base-c483`, so that later builds do not change it), model IQ3_S file, no drafter, no expert profile, server
  workload `--targets 512:200,4096:200` at `--ctx 8192`, 4 rounds fixed. Per round and arm a fresh server; the rates are
  read from the server's timings (prefill and decode tok/s per target). The A/A pair gives the spread of one build.
  Duration: per start about 40 s (load 2 s from a warm page cache, 4096 prompt tokens, 400 decoded), 8 starts and the
  warm-up start: about 10 minutes, one stage.
- Size: the smallest that gives a rate with its spread. Two prompt sizes (512 for decode with a short context, 4096 for
  the attention cost of the four global layers per visit and for the prefill rate), 200 decoded tokens each (the
  server's rate of 200 tokens settles within 3 %), 4 rounds of 2 arms = 8 values per metric.
- Expectation (tolerance 20 %):
  - decode at 512 tokens: 29 tok/s. Source: the server log of two unmeasured test requests (28.6 and 29.4 tok/s for 51
    and 96 tokens, 2026-11-30).
  - decode at 4096 tokens: 25 tok/s, no source beyond the same log plus the cost of the attention (one block per
    head, 24 blocks, over 4096 keys on 8 global visits); outside 20 to 30 tok/s is a finding.
  - prefill at 4096 tokens: no estimate. Bound only: each chunk of 128 tokens reads the experts of every visit once,
    about 10.5 GB at 315 GB/s is 33 ms per chunk, so at most about 3800 tok/s; the first measurement sets the number.
  - A against B (same build): equal within the spread of the pairs.
- Active tooling: none (`TONA_DIAG` off, no `TONA_*` variable set), no profiler, no desktop guard override.
- Test conditions: `python3 tools/hw_report.py --model <file>` and `python3 tools/quiet_check.py` before and after the
  run, pasted below by the run.
- Command (queued as `exclusive` after the speed runs of W65 on the same night):

```sh
scripts/ab.py --a base-c483 --b base-c483 --drafter none --model work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --workload server --targets 512:200,4096:200 --ctx 8192 --no-expert-profile --fixed-rounds --max-rounds 4 \
  --why-size "baseline rates with their spread: two prompt sizes, 200 decoded tokens, 4 A/A rounds" \
  --expect decode:-5..+5% --expect-source "A/A of one build: both arms are the same program"
```

## Test conditions

(to be filled by the run)

## Result

(to be filled by the run)
