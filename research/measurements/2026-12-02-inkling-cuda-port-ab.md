# Inkling-2-Mini on CUDA: the ported branch against the long branch (#49)

Question: does `perf/inkling-cuda` (the Inkling CUDA path ported onto the neutral layout, on top of the cuBLASLt-free GEMM branch) run as fast as the long branch it replaces (`00fb483d` of perf/inkling-cuda-prefill-w51)?
The speeds in the pull request text were measured on the long branch; this run puts them on the branch that ships.

## Plan (written before the run)

Scope: `tona-ik-dump MODEL IDS /dev/null --time 64 --prefill W --ctx 33000` (`TONA_IK_MAX_PASS` = W): the prompt in wide chunks, then 64 greedy decode steps; prompts of 512 tokens (W = 512), 4,096 and 32,768 tokens (W = 2,048);
Inkling-2-Mini IQ3_S, RTX 5060 Ti VM. Arms: A = tona-ik-dump built from `00fb483d` (long branch), B = built from the head of `perf/inkling-cuda`; both release builds, same compiler and flags. Three rounds; in each round both arms run at the same time, one per GPU,
and the GPUs swap arms from round to round (AB/BA), so a card difference cancels. Rates of the prompt (prefill, tok/s) and of the decode steps after it (decode, tok/s) are read from the last line of each run.
Expectation: B equals A within 1 % in every cell (the kernels are the same files and the wide-logits hash is equal at 512 and 2,048 tokens), tolerance 2 %; the earlier values of the long branch are prefill 1,441 / 1,891 / 1,728 tok/s at 512 / 4K / 32K and decode 73.8 / 71.5 / 60.4.
A cell outside the tolerance is a finding, not noise (cause: the GEMM base or the layout).
Active tooling: none (no profiler, no diagnostics, `TONA_DETERMINISTIC` not set); the only switch is `TONA_IK_MAX_PASS` = W. Quiet check before and after.
Size: the decision is "ship these speed numbers or not" and the threshold is 2 %; the rounds of this tool agree within 0.5 %, so three rounds decide (a 1 % shift is 2 standard spreads); time per pair of runs about 5 s (512), 12 s (4K), 45 s (32K), three rounds about 4 minutes.

## Results

Quiet check ok before and after both runs. Arm A = long branch 00fb483d, arm B = perf/inkling-cuda f2ba3caa.

Run 1 (`--time 64 --prefill W`, 21:33): the `--time` mode feeds the prompt token by token, so its "prompt" rate is not the
batched prefill (76 / 141 / 664 tok/s); only its **decode** column counts. Prefill was measured again in run 2 (`--prefill W`
without `--time`, chunk 2,048, 512 for the short prompt, last of three repeats per run, 21:38 to 21:42).

Prefill (batched), tok/s per round (r1, r2, r3), mean in brackets:

| Prompt | A (long branch) | B (this branch) | B vs A |
|---|---|---|---|
| 512 | 1644.8 / 1617.2 / 1631.2 (1631.1) | 1626.2 / 1631.0 / 1618.6 (1625.3) | -0.4 % |
| 4096 | 2129.1 / 2098.2 / 2121.3 (2116.2) | 2109.6 / 2125.9 / 2100.3 (2111.9) | -0.2 % |
| 32768 | 1922.9 / 1900.0 / 1918.1 (1913.7) | 1902.9 / 1921.0 / 1902.3 (1908.7) | -0.3 % |

Decode (64 tokens after the prompt), tok/s per round, mean in brackets:

| Prompt | A (long branch) | B (this branch) | B vs A |
|---|---|---|---|
| 512 | 74.79 / 73.76 / 74.56 (74.37) | 74.01 / 74.62 / 73.77 (74.13) | -0.3 % |
| 4096 | 72.14 / 71.12 / 71.92 (71.73) | 71.24 / 71.92 / 71.19 (71.45) | -0.4 % |
| 32768 | 60.66 / 60.10 / 60.60 (60.45) | 60.11 / 60.60 / 60.12 (60.28) | -0.3 % |

Reading against the plan (expectation: equal within 1 %, tolerance 2 %): all cells are within 0.4 %. The round-to-round spread
(up to 1.6 %) is larger than the difference and follows the GPU swap (rounds 1 and 3 put arm A on GPU 0, round 2 arm B), so
there is no measurable speed difference between the branches. Decision: the speed numbers hold on the branch the PR ships.
