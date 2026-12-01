# Split count of the CUDA decode attention on the RTX 4090 VM (#136)

## Plan (written before the runs)

Question: `kAttnSplits` is a constant (128). Does a count derived from the SM count and the context length beat it on the RTX 4090 (128 SMs, sm_89), for Bolt (8 GQA layers, head dim 128),
Ornith (10 GQA layers, head dim 256) and the Coder (12 sparse-cell layers, head dim 256)? The issue states: 64 equals 128 on 36 SMs (RTX 5060 Ti), 128 is better on 170 SMs.
Candidates: 16, 32, 64, 128, 256 splits (`TONA_CUDA_ATTN_SPLITS` on a build with the count as a run-time value; at the default 128 the code is bit-identical to main, checked below).
Setup: `tona-bolt-bench`, teacher-forced widths 1, 4 (and 8 on Bolt), 64 tokens per width, prompt 256 with `--ctx 2048` (short) and prompt 20000 with `--ctx 24000` (long), `TONA_VRAM_GB=14` for
Bolt and Ornith, `TONA_CUDA_CPU_KEEP=-1` (every miss on the CPU) so that the split of the misses and its calibration cannot move the numbers: the attention is the only thing that differs between the arms.
`main` is the unmodified build of origin/main, the second 128 arm. Rounds: 6 (Bolt, Ornith short), 4 (Coder short), 3 (long); the arms rotate through the order every round.
Expectation: 128 within 1 % of the best count on Bolt and Ornith (the issue says 128 is best at 170 SMs, the 4090 has 128); fewer splits help where the KV is short; 256 does not help (2 blocks per SM already);
the Coder (at most about 2,000 cells per token) wants fewer splits than the dense attention at any context. Tolerance: 1 % or the sd, whichever is larger. Change class: a different count changes the
order of the fp32 sums of the combine, so tokens may differ (class C6 with the quality check of rule 3); at the default count nothing changes (class C4).
Active tooling: no diagnostics, no profiler.

## Test conditions

```text
- CPU: Intel(R) Core(TM) i7-14700KF, 26 cores / 26 threads
- GPU: NVIDIA GeForce RTX 4090, 24.0 GiB VRAM, 0.0 GiB held by others before the run
- RAM: 49.1 GiB, 47.4 GiB available before the run
- OS: Ubuntu 22.04.5 LTS, kernel 6.8.0-59-generic (x86_64)
- Driver and toolkit: cuda 13.0, NVIDIA driver 580.95.05
- sandbox: no
```

`tools/quiet_check.py` before and after every sweep: ok -> ok, unchanged. The first Bolt short run of the sweep shows a few outliers (one run each of 64, 128 and 256 splits at 10.5 to 15 ms): a
foreground test of the author ran on the GPU during these minutes; medians are used and the minima agree. Steal time of the VM per run 0.00 to 0.2 %.

## Results: pass time in ms per pass of W tokens, median (min to max) over n rounds, `main` = origin/main

### Bolt, 256 tokens of context

| Splits | W = 1 | W = 4 | W = 8 | n |
|---|---|---|---|---|
| main (128) | 10.04 (10.03 to 10.09) | 15.81 (15.74 to 16.27) | 21.75 (21.62 to 21.94) | 6 |
| 16 | 9.91 (9.91 to 10.20) | 15.55 (15.52 to 16.36) | 21.43 (21.38 to 22.14) | 6 |
| 32 | 9.95 (9.92 to 10.01) | 15.48 (15.38 to 15.88) | 21.19 (20.98 to 22.01) | 6 |
| 64 | 10.43 (9.91 to 11.27) | 15.59 (15.49 to 15.89) | 21.52 (21.46 to 22.01) | 6 |
| 128 | 10.00 (9.95 to 14.88) | 15.73 (15.45 to 15.96) | 21.55 (21.11 to 22.19) | 6 |
| 256 | 10.07 (10.03 to 10.55) | 15.71 (15.64 to 16.03) | 21.50 (21.29 to 37.56) | 6 |

### Bolt, 20,000 tokens of context

| Splits | W = 1 | W = 4 | n |
|---|---|---|---|
| main (128) | 10.63 (10.41 to 10.64) | 17.20 (16.82 to 17.23) | 3 |
| 16 | 11.70 (11.69 to 11.75) | 17.23 (17.22 to 17.33) | 3 |
| 32 | 10.80 (10.79 to 11.03) | 16.67 (16.64 to 16.68) | 3 |
| 64 | 10.36 (10.35 to 10.60) | 16.88 (16.78 to 16.95) | 3 |
| 128 | 10.32 (10.32 to 10.32) | 16.80 (16.70 to 16.88) | 3 |
| 256 | 10.43 (10.42 to 10.46) | 16.95 (16.88 to 16.98) | 3 |

### Ornith, 256 tokens of context

| Splits | W = 1 | W = 4 | n |
|---|---|---|---|
| main (128) | 4.92 (4.92 to 6.15) | 7.63 (7.61 to 9.90) | 6 |
| 16 | 4.91 (4.90 to 6.40) | 7.66 (7.65 to 7.98) | 6 |
| 32 | 4.89 (4.89 to 4.96) | 7.56 (7.54 to 7.60) | 6 |
| 64 | 4.91 (4.90 to 4.94) | 7.61 (7.58 to 10.22) | 6 |
| 128 | 4.94 (4.93 to 4.95) | 7.62 (7.58 to 7.64) | 6 |
| 256 | 4.98 (4.97 to 7.93) | 7.69 (7.66 to 7.83) | 6 |

### Ornith, 20,000 tokens of context

| Splits | W = 1 | W = 4 | n |
|---|---|---|---|
| main (128) | 5.57 (5.56 to 5.58) | 9.49 (9.44 to 9.53) | 3 |
| 16 | 7.50 (7.46 to 7.53) | 16.89 (16.87 to 16.89) | 3 |
| 32 | 6.27 (6.26 to 6.28) | 12.54 (12.52 to 12.59) | 3 |
| 64 | 5.69 (5.69 to 5.70) | 10.25 (10.25 to 10.26) | 3 |
| 128 | 5.57 (5.57 to 5.59) | 9.46 (9.46 to 9.51) | 3 |
| 256 | 5.73 (5.70 to 5.73) | 9.69 (9.66 to 9.69) | 3 |

### Coder (sparse-cell attention), 256 tokens of context

| Splits | W = 1 | W = 4 | n |
|---|---|---|---|
| main (128) | 10.68 (10.68 to 10.70) | 16.04 (15.92 to 16.06) | 4 |
| 16 | 10.55 (10.53 to 11.15) | 15.61 (15.45 to 15.65) | 4 |
| 32 | 10.54 (10.53 to 10.54) | 15.66 (15.56 to 15.72) | 4 |
| 64 | 10.58 (10.58 to 10.59) | 15.83 (15.82 to 15.86) | 4 |
| 128 | 10.70 (10.69 to 11.23) | 16.02 (15.92 to 16.10) | 4 |
| 256 | 10.81 (10.81 to 10.82) | 16.42 (16.31 to 16.43) | 4 |

### Coder (sparse-cell attention), 20,000 tokens of context

| Splits | W = 1 | W = 4 | n |
|---|---|---|---|
| main (128) | 21.36 (21.36 to 21.39) | 28.45 (28.43 to 28.52) | 3 |
| 16 | 21.34 (21.32 to 21.35) | 27.92 (27.80 to 27.97) | 3 |
| 32 | 21.22 (21.21 to 21.25) | 27.95 (27.95 to 28.00) | 3 |
| 64 | 21.26 (21.24 to 21.27) | 28.23 (28.00 to 28.28) | 3 |
| 128 | 21.40 (21.38 to 21.56) | 28.34 (28.32 to 28.49) | 3 |
| 256 | 21.52 (21.52 to 21.57) | 29.00 (28.95 to 29.06) | 3 |

## Default count, run-time value against the constant (bit-identity and cost)

The build with the count as a run-time value at its default of 128 against main, `tona-bolt-bench` as above (AB/BA, 4 to 6 rounds, W = 1 / W = 4): Coder 256 tokens 10.72 / 15.97 against 10.71 / 16.03 ms, Coder 20,000 tokens
21.35 / 28.46 against 21.27 / 28.06 (sd 0.45), Ornith 5.04 / 7.71 against 5.00 / 7.70. `tona-check --backend cuda` with `TONA_DETERMINISTIC=1` (24 steps, same prompt, Bolt and Ornith with `TONA_VRAM_GB=14`): the lines of Bolt and
Ornith are identical between main and the new build; main against main is identical (the check is deterministic). The cost of the run-time value is nil.

## Sparse-cell attention of the Coder: 32 splits against 128

The Coder reads at most about 2,000 cells per token however long the context is. With 32 splits in the sparse kernel (the combine of the 128 splits of the dense kernels is unchanged) against main, 6 rounds (256 tokens) and 3 rounds (20,000
tokens) AB/BA, pass time in ms (W = 1 / W = 4): 256 tokens 10.53 (0.01) / 15.60 (0.10) against 10.71 (0.07) / 16.16 (0.23): 1.7 % and 3.5 % less; 20,000 tokens 21.18 (0.01) / 27.91 (0.02) against 21.36 (0.01) / 28.51 (0.05): 0.8 % and
2.1 % less. Numbers change (order of the fp32 sums of the combine): `tona-check` Coder, 34 steps, `TONA_DETERMINISTIC=1`: steps 0 to 31 identical to main (up to 32 cells the partition is the same), steps 32 and 33 differ in the
deviation from the CPU reference (max |d| 0.3667 and 0.3155 on main, 0.3731 and 0.3850 with 32 splits; relative 1.58e-02, 1.52e-02 against 1.61e-02, 1.85e-02), top-1 equal to the CPU reference in 33 of 34 steps in both, worst relative deviation 1.30e-01 in both
(the one top-1 mismatch is at the same step in both). Not done here: the teacher-forced delta-NLL of rule 3 (upper 95 % bound below 0.01 nats) over a long text, and the check on the 36-SM RTX 5060 Ti.

## Greedy generation compare, Coder, main against 32 sparse splits

`tona-server` (MTP file loaded, `TONA_SPEC_OFF=1`, `TONA_DETERMINISTIC=1`, `--ctx 24000`), temperature 0, 300 tokens per request, one process per build: the first character at which the texts differ: code 131 (of 993 and 1005 characters), prose 155,
2K code review 613, 16K summary 34. Both texts are coherent and say the same thing in other words (the code answers differ in one doc comment). The numbers change from the 33rd cell on, and greedy decoding follows the first near tie:
this is expected for a change of the order of fp32 sums, and it is why the Coder needs the quality check of rule 3 (delta-NLL, upper 95 % bound below 0.01 nats) before this is merged; it was not run here.

## Findings

1. 128 splits is the best or tied count on the 4090 for the dense attention of Bolt and Ornith. At 20,000 tokens Ornith: 64 splits cost +2 % (W = 1) and +8 % (W = 4), 32 splits +12 % and +33 %, 16 splits +35 % and +78 %, 256 splits +3 % and +2 %.
   Bolt at 20,000 tokens: 16 splits +13 % (W = 1), 32 splits +5 %, 64 and 256 equal within 1 %; at 256 tokens every count is within 1.5 % (Bolt) and 1 % (Ornith). On Bolt at 20,000 tokens the build of main differs from the 128-split run
   of the other build by 3 % at W = 1 (10.63 against 10.32), the build-to-build spread: no count differs from 128 by more than this.
2. No count derived from the SM count beats the constant on 128 SMs; with the issue's two points (36 SMs equal, 170 SMs better at 128) the constant 128 holds from 36 to 170 SMs. No rule over the SM count is added; the count stays 128 and
   `TONA_CUDA_ATTN_SPLITS` pins another one for a GPU that is not measured (the playbook for new hardware).
3. A rule over the context length is not possible for the dense kernels: the 4-row kernel (`k_gqa_split_256_multi`) shares one tile loop between rows of different positions, so the count per row would depend on the pass width and break the
   width bit-identity. The sparse kernel of the Coder has a bounded cell count, so a lower constant is safe there: 32 splits (finding above).
4. The 2.7 % at 16 or 32 splits for the Coder at 256 tokens measured in the sweep (W = 4, 4 rounds: 128 splits 16.02, 32 splits 15.66, 16 splits 15.61) is 3.5 % in the A/B against main (main 16.16).

## Rule 3 for 32 sparse splits of the Coder (teacher-forced decode delta-NLL)

Plan (written before the run): `tona-bolt-bench --nll-out` with `TONA_DETERMINISTIC=1`, `TONA_CUDA_CPU_KEEP=-1`, A = origin/main build (128 sparse splits), B = this branch (32); 4,000 teacher-forced
steps one token at a time after a prompt of 20,000 and of 8,000 tokens (ctx = prompt + 4,100); the paired block bootstrap (blocks of 64 steps, 4,000 resamples) of B - A over the same 4,000 steps. Pass:
the upper 95 % bound below 0.01 nats. Text: the ids must be tokenized with the Coder's own tokenizer (`tona-tokenize`); the first pair of runs used the ids file of the other benches (a different
tokenizer: mean NLL 6.7 to 7.4 nats, noise-level text) and is kept below as a record, not as the check. Expectation: |delta| below 0.005 (a change of the order of fp32 sums that leaves 4,000 of 4,000 argmax
decisions mostly intact). Source: the greedy generation compare of the previous section. Size: 4,000 steps with a per-step sd of about 0.1 to 0.3 nats gives an interval of +-0.005 (the bootstrap
below); 2 prompts * 2 builds * about 6 minutes on the VM. Active tooling: none besides the variables named.

| Text (Coder tokens) | Prompt | Mean NLL A | Mean NLL B | Delta (B - A) | 95 % interval | Verdict |
|---|---|---|---|---|---|---|
| source code of the engine | 20,000 | 0.4026 | 0.4011 | -0.0015 | [-0.0047, +0.0017] | pass |
| source code of the engine | 8,000 | 0.5434 | 0.5415 | -0.0020 | [-0.0072, +0.0033] | pass |
| engine documentation | 20,000 | 1.7684 | 1.7720 | +0.0036 | [-0.0008, +0.0081] | pass |
| ids of another tokenizer (record) | 20,000 | 6.7358 | 6.7419 | +0.0061 | [+0.0010, +0.0114] | upper bound 0.0114: not a pass; not the Coder's text |
| ids of another tokenizer (record) | 8,000 | 7.4268 | 7.4322 | +0.0054 | [+0.0003, +0.0104] | upper bound 0.0104: not a pass; not the Coder's text |

Result: on the Coder's own tokens (code and prose) the upper 95 % bound is below 0.01 nats at both prompt lengths: Rule 3 passes for 32 splits. On text the model cannot predict (mean NLL above 6.7) the
bound sits at 0.010 to 0.011 because every step has a large variance: this is the noise of the fp32 reorder at high entropy, not a loss on text the model is used on. Largest single-step difference
2.3 nats at the high-entropy text. Test conditions as in the sweeps above (RTX 4090 VM). `quiet_check` after the Coder-token runs says `warning` (one-minute load average 8 to 13, which is the bench's own 16 to 26 CPU threads of the run that just ended): the values here are NLL, which
`TONA_DETERMINISTIC=1` makes independent of the load; no time is taken from these runs.
