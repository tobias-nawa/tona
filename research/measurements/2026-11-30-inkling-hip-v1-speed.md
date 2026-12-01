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

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.36 GiB held by others before the run, 1 % busy before the run
- RAM: 60.5 GiB, 51.4 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: `TONA_GPU_LOCK=~/Projects/inference-engine/work/gpu.lock` `TONA_GPU_LOCK_HELD=1`
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 3.73, 6.8, 5.45
- CPU use by other programs over 0.5 s: 0.4 % of all threads, swap in use 6.8 GiB
- sandbox: no
- Commit: `ed185f6f` (clean tree)
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB (unknown model, run with --hash)

Before the run:

- Quiet check (2026-12-01 02:13:27): warning
  - warning: 1.36 GiB of 15.9 GiB VRAM are held by others
  - warning: the system is swapping (1 pages in 1 s)

After the run:

- Quiet check (2026-12-01 02:20:07): warning
  - warning: 1.4 GiB of 15.9 GiB VRAM are held by others
  - warning: the system is swapping (6 pages in 1 s)

The first start of this plan (same day, 00:17) ran with a drafter argument that this model refuses and with a load
average of 40 from builds; it stopped before round 1. The run below is the second try with `--drafter none`; it ran
alone (`exclusive`), the warnings are 1.4 GiB of VRAM held by the desktop and a swap rate of a few pages per second.

## Result

Both arms the build of commit `c483dd03`; 4 rounds (AB, BA, AB, BA), 200 decoded tokens, `--ctx 8192`, no drafter. The
Inkling GPU code is that of version 1 (host loop: about 45 launches per visit, a read-back of the router's picks per
visit).

| Rate | Decode at 512 prompt tokens | Decode at 4096 | Prefill at 512 | Prefill at 4096 |
|---|---|---|---|---|
| tok/s, median of 8 values (range) | 26.8 (26.8 to 26.9) | 21.9 (21.9 to 22.0) | 335.2 (287.3 to 335.6) | 161.1 (161.0 to 161.3) |
| B against A (same build), mean and 95 % interval | +0.01 % [-0.76, +0.77] | +0.03 % [-0.66, +0.72] | +0.52 % [-14.28, +15.32] | +0.04 % [-0.66, +0.74] |

Against the plan: decode at 512 tokens 26.8 against 29 expected (the log value of the unmeasured tests was 8 % high,
inside the 20 % tolerance), decode at 4096 21.9 against 25 (inside), prefill at 4096 161 tok/s against the bound of
3,800 (4 % of it: the prefill is far from the weight-read bound, a finding). A against B: equal within the spread. The
prefill rate at 512 tokens has two outlier starts (288 and 287 tok/s, one in each arm), the other six values lie within
0.3 % of 335.3. Decode spread: 0.4 %; prefill at 4096: 0.2 %.

Per token that is 37.3 ms at 512 and 45.7 ms at 4096 against 9.2 ms and 10.1 ms of weight reads at 315 GB/s
(research/76 section 5): the decode runs at 25 % (512) and 22 % (4096) of the bandwidth ceiling. The 4096 prompt's answer
text hashes to the empty string in both arms (the hash of the output of this request is that of zero bytes: the model's
first 200 tokens at this prompt are not visible text); the 512 prompt's output is identical in A and B.
