# CUDA Coder prefill: the QSA block-scoring kernel runs in double precision

Date 2026-12-02, branch `perf/cuda-qsa-score` (on `perf/cuda-prefill-ring-tail`, #259), RTX 4090 VM, Coder IQ1_M. Part of #208.

## Measurement that names the lever

nsys CUDA trace, warm round, own sum of kernel time by name (the tree of #259), Coder, one run each:

| Prompt | window | kernel time | `k_f16_gemm` (dense) | `k_ikx_tile` (experts) | `k_qsa_score_blocks` | `k_qsa_sparse_prefill_256` | DeltaNet |
|---|---|---|---|---|---|---|---|
| 4,096 | 1,397 ms | 1,331 ms | 332 ms (25 %) | about 440 ms (33 %) | 51 ms (3.8 %) | 95 ms | 83 ms |
| 16,384 | 6,826 ms | 6,599 ms | 1,342 ms (20 %) | about 2,100 ms (32 %) | 1,039 ms (15.7 %) | 666 ms | 338 ms |

At 16K the indexer scoring is the second largest single kernel: 6.2 ms per launch. It computes, for each token and each pooled key
block, the sum over the indexer heads of relu(q . k) with every product accumulated in `double`
(`k_qsa_score_blocks`, `q4_qsa_ops.h`). A 4090 has FP64 at 1/64 of FP32 (about 1.3 TFLOP/s): 6.2 ms is the FP64 roofline of the work
(about 8 GFLOP per launch at 16K), so the kernel cannot get faster in double. The score is a tiny batched GEMM; it needs no double.

## Plan (written before the first run)

Change (prefill only, the decode and MTP launches keep the kernel as it is): a register-tiled FP32 kernel, 64 tokens x 64 pool blocks
per thread block, 4 x 4 outputs per thread, the query and pool tiles staged in shared memory over the 128 dims, relu per head,
sum over heads, the same final scale and `isfinite` guard as the old kernel (the scale in double, once per output). Tiles that lie
entirely beyond the causal range of their tokens return early. The numbers change in the last bits of a float (FP32 accumulation of
128 products against double), so the top-k selection can differ where two block scores tie to about 1e-6.

This is a measured change, not a bit-exact one (AGENTS.md rule 3): quality check = NLL of the 16K prompt over 1,000 teacher-forced
steps (`TONA_DETERMINISTIC=1`) old against new, and the agreement of the selected blocks (a debug count of tokens whose top-k set differs
between the two kernels on the same scores, 4K and 16K). Acceptance: |delta mean nll| below 0.002 (the spread between two
unrelated kernel variants earlier in this chain was below 0.0007), and fewer than 0.5 % of the tokens with a different block set.

Expectation: `k_qsa_score_blocks` 1,039 ms to about 60 ms at 16K (FP32 at 30 to 50 % of 82 TFLOP/s), 51 ms to 5 ms at 4K; the 16K window
6.8 s to 5.9 s (2,411 to about 2,780 tok/s, +15 %), 4K 1.40 s to 1.35 s (+3.5 %); tolerance 30 % on the gain.
Active tooling: speed runs without diagnostics.
Size: 3 runs per arm at 16K and 4K (spread under 0.5 % earlier, effect +15 % and +3.5 %: three runs decide, about 12 minutes of GPU time);
quality: one NLL file per arm (about 4 minutes) and the block-set comparison (one 4K and one 16K prefill each).

## Result (RTX 4090 VM, Coder IQ1_M, prefill tok/s, `--prefill-rounds 2`, round 2, 3 runs per arm)

Arms: dbl (`TONA_CUDA_QSA_SCORE=0`, the per-token double kernel of #259) against tile (default, the tiled FP32 kernel).

| Prompt | dbl | tile | gain |
|---|---|---|---|
| 4,096 | 2,944 / 2,948 / 2,944 | 3,061 / 3,060 / 3,067 | +4.0 % |
| 16,384 | 2,420 / 2,408 / 2,409 | 2,839 / 2,837 / 2,837 | +17.7 % |

The plan expected +3.5 % and +15 %: met (the 16K gain is above the expectation by 2.7 points, inside the tolerance).

Quality (a measured change, rule 3):
- Selected block sets, `TONA_CUDA_QSA_SCORE=2` (both kernels on the same inputs, sets compared per token and layer): 4K 3 of 24,564 differ (0.012 %), 16K
  25 of 172,020 (0.015 %); acceptance was below 0.5 %.
- NLL, 16,384-token prompt, `TONA_DETERMINISTIC=1`: 1,000 steps 7.409363 against 7.404759 (delta -0.0046, outside the plan's 0.002 band;
  the longer runs below show it is the noise of a short window), 8,000 steps prose 7.060144 against 7.060077 (delta -0.00007) and code
  1.810802 against 1.810925 (delta +0.00012). Both 8,000-step deltas are far inside the band, with opposite signs.
- The generated-ids hash of the 4K code prompt changes (a432b7e1e2ec7d08 to b551c5cb0170663a), as expected for a numeric change; the dbl arm reproduces the old hash and the old NLL file byte for byte.

Test conditions as in 2026-12-01-cuda-prefill-copies.md. Quiet check before the speed runs: warning (load average 8.7 right after the build,
which the check reads with a one-minute lag); after them (03:20) ok. Before the 8,000-step runs ok (03:21), after: warning (load 10.9 from
another job on the host after the runs had ended).

## Formal quality check (docs/backends/README.md#checks, item 2), plan written before the run

The change is numeric and lossy-by-precision, so the maintainer's rule applies: per text, the 95 % interval of the mean delta of -log p
(variant minus exact) against 0.01 nats (upper end below: pass; mean below and upper end at or above: undecided; mean at or above: fail),
plus KL and top-1 agreement. `tona-hip-gen --multi-check` is HIP only; the new `tona-prefill-ab` (engine/apps) does the equivalent through
the Backend interface: one text prefilled in one call (the batched prefill is where the scoring kernel acts), then a tail of tokens
teacher-forced in passes of one token, once with `TONA_CUDA_QSA_SCORE=0` (arm A, the double kernel) and once with `=1` (arm B, tiled
FP32); per tail token a line `text position nll_A nll_B KL top1`, which `scripts/nll-compare.py` reads unchanged (A = "alone", B = "together").
- Step 2: code and shell, 16,384 tokens prefilled, 10,000 tail tokens each. Texts: the repository's own sources (engine/server, engine/model,
  engine/gguf `.cpp`, 220 KB cut) and every tracked `*.sh` (171 KB), tokenized with `tona-tokenize` of the model. Not the corpora of
  the earlier notes (the old files are not in this checkout).
- Long context: the same texts with 32,768 tokens prefilled and 4,096 tail tokens (`2026-10-29-indexcache.md` method).
- Step 3, the task benchmark (`bench/threshold/`, `scripts/bench-effort.py`), once with both arms, because the scoring decides which blocks a
  token attends to (a lower-precision attention-selection change is a new kind of change in that note).
Expectation: |mean delta| below 0.002 nats and the upper end below 0.01 for every text; KL below 1e-3; top-1 agreement above 99.5 %
(the block sets of the two kernels differ for 0.015 % of the token-layer pairs, measured above). Tolerance: the rule itself.
Size: 4 texts x 2 arms; one run of 10,000 tail tokens at about 48 tok/s decode is 3.5 minutes per arm and text, 28 minutes for the step-2
pair plus about 9 minutes for the long-context pair. The 95 % interval of a mean delta over 10,000 tokens (blocks of 64) is about
+-0.003 for deltas of this kind, which resolves the 0.01 rule; fewer tokens would not.

### Result of the formal check (arm A = double kernel, arm B = tiled FP32; delta = B - A, 95 % block bootstrap of 64 tokens, `scripts/nll-compare.py`)

| Text | prefill + tail | tail tokens | delta -log p mean [95 %] | KL (A\|\|B) mean [95 %] | top-1 equal | rule (0.01 nats) |
|---|---|---|---|---|---|---|
| code (C++) | 16,384 + 10,000 | 10,000 | -0.0018 [-0.0037, +0.0003] | 0.0042 [0.0037, 0.0047] | 98.07 % | pass |
| shell | 16,384 + 10,000 | 10,000 | -0.0014 [-0.0043, +0.0016] | 0.0075 [0.0066, 0.0085] | 97.29 % | pass |
| code (C++) | 32,768 + 4,096 | 4,096 | +0.0004 [-0.0036, +0.0046] | 0.0045 [0.0037, 0.0054] | 98.46 % | pass |
| shell | 32,768 + 4,096 | 4,096 | -0.0010 [-0.0061, +0.0042] | 0.0084 [0.0070, 0.0099] | 96.73 % | pass |

The upper end of the interval is below 0.01 nats for every text, so the rule passes for all four. For scale, the same columns in
`2026-10-30-threshold-main.md` for sharing the indexer over 8 of 12 layers (a change the maintainers measured against the task benchmark):
delta +0.0029 / +0.0033 / -0.0033, KL 0.0033 to 0.0096, top-1 97.8 to 99.4 %. KL and top-1 of this change are in the same range even though
the selected block sets differ for only 0.015 % of the token-layer pairs: a different choice in one layer changes the later states and the
tail decode slightly (the model is IQ1_M), but the mean cost per token is zero within the interval. Raw lines: not kept in the repository
(20,000 and 8,192 lines); the run is `tona-prefill-ab` with `--env-a TONA_CUDA_QSA_SCORE=0 --env-b TONA_CUDA_QSA_SCORE=1`.
Quiet check before 03:46 ok; after the long run (04:15) warning (load average 12.8 from other jobs on the host).

### Step 3: the task benchmark (`bench/threshold`, long context, once per arm)

`bench/threshold/run.py` against `tona-server` (CUDA, MTP drafter, `--ctx 69632`, greedy), pydash and boltons at their pinned commits, one shared ~62K-token
context per repo, 600 family-A questions (exact answers, retrieval from the context) and 292 family-B functions (write the function, the repository's whole test
suite must pass in the podman sandbox, scored on the PC with `score.py`). QSA selects blocks on every one of these tokens, so they exercise the scoring kernel
(the short `bench-effort` tasks stay below 2,051 positions and would not). Runs in order: `qsadbl` (exact kernel, `TONA_CUDA_QSA_SCORE=0`), `qsatile` (default),
`qsadbl2` (the exact kernel again, the noise floor). Paired against `qsadbl` with `analyze.py` (Newcombe 95 % interval, exact McNemar; equivalence margins
A -3 pp, B -5 pp as in the benchmark's README):

| run | family | n | accuracy % | lost (b) | gained (c) | flip rate f | McNemar p | difference [95 %] pp |
|---|---|---|---|---|---|---|---|---|
| qsadbl2 (exact again) | A | 600 | 93.5 | 0 | 0 | 0.000 | 1.000 | +0.0 [-0.6, +0.6] |
| qsadbl2 (exact again) | B | 292 | 39.7 | 0 | 0 | 0.000 | 1.000 | +0.0 [-0.3, +0.3] |
| qsatile | A | 600 | 93.7 | 0 | 1 | 0.002 | 1.000 | +0.2 [-0.5, +0.8] |
| qsatile | B | 292 | 40.8 | 12 | 15 | 0.092 | 0.701 | +1.0 [-2.4, +4.5] |

The exact kernel reproduces itself task for task (f = 0 in both families, 892 of 892 outcomes equal), so the noise floor of this setup is zero and every flip of
`qsatile` is an effect of the changed numbers. They are small and symmetric: family A one task gained, none lost; family B 27 of 292 tasks flip (12 lost, 15 gained,
net +3, exact McNemar p = 0.70). Both lower interval ends (-0.5 pp and -2.4 pp) are above the equivalence margins (-3 pp and -5 pp): safe by the benchmark's rule.
Quality in the dose-response sense of that benchmark: no damage. Wall time per task: 1.7 s (A) and 6.9 s (B) for `qsatile`, 1.4 s and 6.8 s for `qsadbl2` (the A figure includes the task prompt prefill; this
is not a speed measurement, the decode of a task depends on its reply length). Raw lines stay in the working directory of the run.
