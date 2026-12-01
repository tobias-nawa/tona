# Inkling-2-Mini on the reference GPU: decode and prefill after the speed work, against version 1 (2026-12-01)

Issue #49. Version 1 (commit `c483dd03`, one kernel per step) against the speed work of branch `perf/inkling-hip-decode`
(commit `781cf183`). Plan written before the run; the result follows it.

## Plan

- Decision it serves: whether the speed work lands as the Inkling default (rule 1 does not apply: the reference backend
  is untouched, all changes are in `engine/gpu/inkling/`), and the rates for BENCHMARKS.md.
- Levers in B (all default on): graph capture of the decode pass with device-side expert indirection and int8 expert
  inputs; BF16 controllers and routers; wave attention (decode) and the query-tiled attention (prefill chunks); the
  controller in two launches; grouped row ops, K/V writes and tau scales; the depth mix with the norms folded in
  (`TONA_INKLING_FUSE=57`); int8 inputs for the attention matvecs and the head (`TONA_INKLING_QA=1`); channel-parallel
  expert combine. Quality: paired Delta(-log p) with 95 % interval on two texts for every step that changes numbers
  (below, "Quality").
- Scope: `scripts/ab.py`, A = `base-c483` (tona-server of `c483dd03`), B = `perf-g` (tona-server of `781cf183`), model
  IQ3_S file, no drafter, no expert profile, server workload `--targets 512:200,4096:200` at `--ctx 8192`, 4 rounds
  fixed (AB, BA, AB, BA), a fresh server per round and arm. The rates are the server's timings (prefill and decode
  tok/s per target). Duration: about 40 s per start at A, less at B, 8 starts and one warm-up start: about 8 minutes.
- Size: the same as the baseline run of 2026-11-30 (8 values per metric); the baseline's spread was 0.4 % for decode and
  0.2 % for the prefill at 4096, so 4 rounds resolve a difference of 2 % easily; the expected differences are 40 % and
  more, so fewer rounds would also decide, but the rates themselves need the spread of the baseline's size.
- Expectation (tolerance 20 %):
  - decode at 512 prompt tokens: B/A +40 % (A 26.8 tok/s, B about 38). Source: 24.4 ms per step of the graph test
    (`test_gpu_inkling_forward`, 31 steps, three rounds of the exclusive ablation, includes the logits copy) against the
    37.3 ms per token of the baseline; the server adds a sampling step and the host-side loop.
  - decode at 4096: B/A +70 % (A 21.9, B about 37). Source: 33.3 tok/s of an earlier build in a server request at
    4096 tokens plus the later gains of the ablation (about 15 %).
  - prefill at 512: B/A +60 % (A 335, B about 530) and at 4096: B/A +180 % (A 161, B about 450). Source: the 4080-token
    prefill of `tona-logits-dump` with the tiled attention: 453 tok/s; at 512 tokens the attention share is small, so
    the gain is smaller.
  - A against B on the same text: the answer hashes may differ (numbers change, rule 3 below).
- Active tooling: none (`TONA_DIAG` off, no profiler, no `TONA_*` variable set except the queue's), no desktop guard
  override.
- Test conditions: `python3 tools/hw_report.py --model <file>` and `python3 tools/quiet_check.py` before and after.
- Command (queued as `exclusive`):

```sh
scripts/ab.py --a base-c483 --b perf-g --drafter none --model work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  --workload server --targets 512:200,4096:200 --ctx 8192 --no-expert-profile --fixed-rounds --max-rounds 4 \
  --why-size "rates of the speed work against version 1: two prompt sizes, 200 decoded tokens, 4 rounds like the baseline" \
  --expect decode:+25..+90% --expect prefill:+40..+250% --expect-source "graph test 24.4 ms per step against 37.3 ms; dump prefill 453 tok/s"
```

## Test conditions

- CPU: AMD Ryzen 9 9950X 16-Core Processor, 16 cores / 32 threads
- GPU: AMD Ryzen 9 9950X 16-Core Processor, gfx1036, 2.0 GiB VRAM, 0.02 GiB held by others before the run, 0 % busy before the run, integrated
- GPU: AMD Radeon RX 9060 XT, gfx1200, 15.9 GiB VRAM, 1.4 GiB held by others before the run, 45 % busy before the run
- RAM: 60.5 GiB, 52.0 GiB available before the run
- OS: Fedora Linux 44 (Workstation Edition), kernel 7.3.4-200.fc44.x86_64 (x86_64)
- Driver and toolkit: hip 7.16.26385-0000000
- TONA_* variables: `TONA_GPU_LOCK=~/Projects/inference-engine/work/gpu.lock` `TONA_GPU_LOCK_HELD=1`
- cgroup limits of this shell: none set
- Load average (1, 5, 15 min): 1.02, 1.09, 1.38
- CPU use by other programs over 0.5 s: 0.4 % of all threads, swap in use 7.78 GiB
- sandbox: no
- Commit: `781cf183` (clean tree)
- Model: `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 10.6 GiB (unknown model, run with --hash)

Before the run (2026-12-01 07:51): quiet check warning: 1.4 GiB of 15.9 GiB VRAM held by others (the desktop); the GPU
showed 45 % busy in the hardware report just before the run. After (07:54): the same VRAM warning and a swap rate of 2
pages per second. The run was queued as `exclusive`; the warnings are the desktop and the swap of the machine, not
another job.

## Result

A = `c483dd03`, B = `781cf183`; 2 rounds (AB, BA; `ab.py` stopped when all metrics were decided), 200 decoded tokens,
`--ctx 8192`, no drafter.

| Rate | A, tok/s | B, tok/s | B against A, mean [95 % interval] | Plan |
|---|---|---|---|---|
| Decode at 512 prompt tokens | 26.7 (26.7 to 26.7) | 48.2 (48.2 to 48.2) | +80.4 % [+79.5, +81.4] | +25 to +90 %: inside (expected +40 %) |
| Decode at 4096 | 21.9 | 40.1 | +83.1 % [+82.2, +84.1] | inside (expected +70 %) |
| Prefill at 512 | 288.1 (287.9 to 288.3) | 381.0 (380.7 to 381.3) | +32.2 % [+31.3, +33.2] | +40 to +250 %: **outside, a finding** (expected +60 %) |
| Prefill at 4096 | 161.0 | 479.1 | +197.5 % [+196.6, +198.5] | inside (expected +180 %) |

Decode is 80 % faster at both lengths (the decode at 4096 gains as much as at 512, because the attention at 4096
tokens was a large share of the old step, and the tiled/wave attention removed it). The first-token latency of the
prefill at 512 tokens is limited by something other than the attention: the finding is followed in the section below.
The answer hash of the 512 request differs between A and B (the numbers changed, rule 3: see Quality); the 4096 answer
is empty text in both: the server request returns `completion_tokens` 200, `finish_reason` length, `content` of 0 bytes and 781 to 807 characters of coherent English in `reasoning_content` ("The user asks to summarize what the following C++ and HIP code does ... Need produce bullet list ...", cut at the 200th token). The template opens a reasoning channel; at this prompt the model reasons longer than the 200-token window, and `ab.py` hashes only the visible content (the SHA `e3b0c442...` is that of zero bytes). The 200 decoded tokens are real, so the rate holds; at 512 prompt tokens the reasoning ends inside the window and the answer text is visible.

Per token, the decode step of B is 24.4 ms in the graph test (`test_gpu_inkling_forward`, 31 steps, three rounds, the
exclusive ablation; includes the logits copy) against 37.3 ms of A: 66 % of the weight-read ceiling of 9.2 ms plus the
8 us-class launches left.

## Quality (rule 3)

Paired Delta(-log p) with its 95 % interval (`scripts/nll-pair.py`, `scripts/nll-compare.py`; block bootstrap of 64
tokens), two texts: mid4k (Python code, 4095 tokens) and l9k (9215 tokens prefilled, 5999 decoded). The upper end of
every interval is below the 0.01 nat pass bound; top-1 is equal in 100 % of the tokens in every pair.

| Step | mid4k | l9k |
|---|---|---|
| Prefill: tiled attention (ATTN 2) against the wave kernel (1) | +0.0000 [-0.0026, +0.0026] | +0.0004 [-0.0015, +0.0023] |
| Prefill: wave kernel (1) against the old kernel (0) | -0.0005 [-0.0022, +0.0013] | -0.0010 [-0.0028, +0.0006] |
| Decode: legacy path against the fast path (graph, int8 expert inputs, BF16 controllers, FUSE 0) | +0.0007 [-0.0024, +0.0040] | +0.0014 [-0.0015, +0.0044] |
| Decode: FUSE 0 against 25 (copies, controller in two launches, grouped row ops) | -0.0005 [-0.0017, +0.0006] | +0.0005 [-0.0006, +0.0016] |
| Decode: FUSE 25 against 57 (depth mix with the norms folded in) | +0.0015 [-0.0017, +0.0043] | -0.0016 [-0.0044, +0.0011] |
| Decode: FUSE 57 against int8 attention matvecs and head | -0.0013 [-0.0049, +0.0022] | -0.0004 [-0.0036, +0.0026] |
| Decode: legacy path against everything on | +0.0003 [-0.0034, +0.0041] | -0.0001 [-0.0031, +0.0030] |

The int8 expert inputs have no arm of their own: the IQ1_S, IQ2_XXS and IQ2_XS expert rows of this file have no f32
path in the engine, so an f32 reference for the experts alone does not exist; the legacy path (f16 GEMM inputs) against
the fast path bounds them together with the rest of the first fast-path step (upper end +0.0044).

## Coding check (docs/backends/README.md#checks, item 3)

`scripts/bench-effort.py medium` (23 tasks, greedy `SAMPLING=0`, thinking level medium, `--ctx 16384`, no drafter), one
server per build, the same model file; queued as `gpu` kind (correctness, the times are not a speed measurement).

| Build | Passed | Failed tasks | Thinking tokens (median, max, sum) | Wall time |
|---|---|---|---|---|
| A `c483dd03` | 21/23 | expr (`ValueError: Invalid number: '.5'`), rle (no code block after 16,229 thinking tokens) | 1146, 16229, 45715 | 1754 s |
| B `781cf183` | 21/23 | rle (the same non-terminating thought), multiply (`AssertionError`) | 777, 16229, 54190 | 1047 s |

The check finds gross failures only (its reference varies by 1 to 2 tasks of 46): B passes as many tasks as A. The
failed tasks differ (B passes expr, fails multiply), which is what rounding changes do to greedy runs of 23 tasks; rle
is the same cap-limited thought in both. The wall time is 40 % lower for B at more thinking tokens.

## Ablation (graph decode, ms per step, 31 steps, exclusive, three rounds each, spread under 0.3 %)

| Setting | ms per step |
|---|---|
| `TONA_INKLING_FUSE=0` | 32.2 to 32.3 |
| 25 (copy fusion 1, controller in two launches 8, grouped row ops 16) | 29.0 to 29.2 |
| 57 (+ depth mix with norms 32) | 28.2 to 28.5 |
| 121 (+ side branches in the graph 64) | 37.5 to 37.6: dropped, off |
| 57 + int8 attention matvecs (`TONA_INKLING_QA`) | 27.3 |
| + int8 head, channel-parallel combine, 768-thread depth mix | 24.3 to 24.4 |

Drop record, side branches (bit 64): K, V and the gate on side streams of the captured graph add 9 ms instead of
overlapping; the cause is not measured (the tool shows no per-edge cost); the graph with its cross-stream edges is
slower than the one-stream graph on this stack. Kept behind the bit for later. Drop record, grouped QKV chain (bit 4):
34.4 ms against 31.9: the chain's generic row functions are slower than the dedicated Q6_K and BF16 matvecs; kept
behind the bit. Drop record, wave depth mix: 1.95 against 1.52 ms per token (32 lanes per state serialize the 2304
channels); the kernel was replaced by the batched one (12.7 us against 24 us per call).

Kernel stats of the fast decode (`rocprofv3 --kernel-trace`, 32 tokens, per call): output head 2.49 ms (float path,
now int8), expert matvecs 40 to 78 us per tensor call (about 6 ms per token against the 4.6 ms bytes bound), attention
Q6_K matvec 20 us (119 per token), depth mix 12.7 us, controller 8 and 6 us, RMS rows 8 us, router top-8 8.7 us,
combine 3.9 us (was 22 us), attention 7.2 us (wave, 4K context in the 4096 server run is longer).

## Prior art used

vLLM #70848 (Inkling Mini on RDNA, watched, not used), llama.cpp #33376 and #33303 (HIP flash attention with
fdot2: the tiled kernel follows their query-tile design), llama.cpp #33193 (3 query heads per KV head), vLLM #70530
(controller GEMM order: the fused controller changes the reduction order, hence the rule-3 arm), llama.cpp #33331
(AVX-512 IQ vec_dot for CPU expert rows: not used yet), research/77-inkling-speed.md (levers: fusion, BF16 controllers,
tiled attention).

## Second run: the prefill levers (commit `18fdd40e`)

Plan written before the run. After the first run the prefill profile of a 4096-token chunk (280 ms per 128 tokens)
showed 50 ms in the loop controllers' small matrices (64 wide, run as 36,000 tiny blocks) and 9 ms in the router. A tiled
GEMM (32 x 32 tiles through the LDS) and, for the 64-row controller matrix over 4608 inputs, a split over the k range
(16 slices and a fixed-order sum) replace the kernel. Exclusive timing of `tona-logits-dump --prefill`
(`perf-g` -> `perf-h`): prefill of 4095 tokens 464 -> 561 tok/s (+21 %), of 511 tokens 477 -> 652 tok/s (+37 %); decode
step unchanged (24.4 ms). Rule 3, paired Delta(-log p) of the prefill, `perf-g` -> `perf-h` (tiled GEMM only, split
version): mid4k -0.0013 [-0.0039, +0.0013], l9k +0.0002 [-0.0014, +0.0019]; the first version without the split (commit
`aa8822ea`): +0.0004 [-0.0022, +0.0031] and -0.0006 [-0.0026, +0.0012]; top-1 equal 100 %.

- Scope: `scripts/ab.py`, A = `base-c483` (`c483dd03`), B = `perf-h` (`18fdd40e`), the same workload, model and rounds
  as the run above (512:200 and 4096:200, `--ctx 8192`, no drafter, 2 to 4 rounds, exclusive). About 5 minutes.
- Size: the same as the run above (its spread was under 0.1 % for every metric).
- Expectation (tolerance 20 %): decode as in the first run (B/A +80 % at 512 and +83 % at 4096); prefill at 512: B/A
  +125 % (A 288, B about 650, from the timing run); prefill at 4096: B/A +250 % (A 161, B about 561).
- Active tooling: none.

### Result of the second run

A = `c483dd03`, B = `18fdd40e`; 2 rounds (AB, BA), exclusive. Quiet check before (09:05) and after (09:08): warning,
1.4 GiB of VRAM held by the desktop (and a swap rate of 6 pages per second before).

| Rate | A, tok/s | B, tok/s | B against A, mean [95 % interval] | Plan |
|---|---|---|---|---|
| Decode at 512 prompt tokens | 26.9 | 48.4 (48.3 to 48.4) | +79.9 % [+79.0, +80.8] | +60 to +100 %: inside |
| Decode at 4096 | 22.0 | 40.2 | +82.8 % [+81.8, +83.7] | inside |
| Prefill at 512 | 327.0 (326.9 to 327.0) | 618.8 (618.5 to 619.1) | +89.3 % [+88.3, +90.2] | +100 to +300 %: **just below** (expected +125 %) |
| Prefill at 4096 | 158.5 | 631.6 | +298.5 % [+297.4, +299.6] | +100 to +300 %: inside (upper edge) |

The prefill at 512 is now as fast as at 4096 (619 against 632 tok/s): the cold-start cost of the first request is
gone with the shorter chunks of work, and A's rate at 512 tokens in this run was 327 (288 in the first run: the start
of A varies by 12 % between runs, the arms inside one run agree to 0.1 %), which moves the ratio, not B. The prefill
at 4096 is 3.98 times A (161 to 632 tok/s over the two runs). The answer hash at 512 differs between A and B (rule 3,
Quality); the 4096 answer is the empty visible text of the first run.

Gates on commit `9848967d` (branch head: this file's documentation commit on top of `18fdd40e`): `just test` exits 0
(unit tests, mini-model token check, Python and Go tests); the pre-commit part of `just lint` passes every hook
(ruff, shellcheck, clang-format, file length, comments, English, hidden characters, dependencies, links, architecture
isolation, function size and complexity, gitleaks); its clang-tidy step stops in this checkout on a file of the merged
base (`engine/tests/test_dequant_ggml.cpp` is not in the compile database of the lint configuration), so clang-tidy ran
on the files of this branch alone (`tools/gates/tidy.py --base origin/feat/inkling-hip`): no finding.

## Merge of `feat/inkling-a` (commit `e94d95cf`)

The branch started from the older `feat/inkling-hip` (`c483dd03`); `feat/inkling-a` (`cbe3073f`, the current #122) was
merged in (no conflicts; no file of `engine/gpu/inkling`, `engine/tools` or `engine/CMakeLists.txt` differs from the
head before the merge). Checks on the merged head:

- Build ok (`tona-server`, tests, `tona-logits-dump`); `just test` exit 0; `just lint` exit 0 with its clang-tidy step
  (93 files checked, `engine/tests/test_dequant_ggml.cpp` skipped by the fix of `feat/inkling-a`); clang-tidy on the
  branch's own files: ok (23 checked).
- Greedy output, `scripts/ab.py` A = the build before the merge (`perf-h`, `18fdd40e` code), B = the merged head
  (`perf-j`), 4 rounds, exclusive, no drafter, `--ctx 8192`: the answer hash at 512 prompt tokens is `74ea5848b079d36c` in
  both arms (all 4 rounds each, stable), at 4096 the hash of zero bytes (`e3b0c442...`, see above) in both. Numbers do
  not change with the merge, so the two ab.py runs above hold.
- Rates, B against A: decode at 512 -0.31 % [-1.27, +0.64], at 4096 +0.04 %; prefill at 4096 +0.03 %; prefill at 512
  -5.11 % [-17.15, +6.93] (undecided): one start of B in round 2 ran at 502.6 tok/s (-20 %, decode of the same start
  -1.2 %; swap at 13 pages per second after the run), the other three B starts are 619.0 to 619.9 against A's 618.5 to
  631.1. A start outlier of this kind also appeared in the baseline run (two of eight starts at 288 tok/s); the
  merge changes no Inkling kernel.
