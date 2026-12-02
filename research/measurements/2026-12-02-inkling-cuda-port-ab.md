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

# Decode levers ported from the W79 branch (plan, written before the run)

Question: do the three decode levers (loads of the small kernels issued together, a shared launch for the loop message and the
attention mix with batched input norms, a warp per state in the depth mix) keep their gain and their bit-exactness after the port
onto this branch? Decision served: they go into the PR only when the logits and the wide hash equal those of the branch without them
and the decode gain is within the tolerance of the numbers measured on their own branch.

| Item | Plan |
|---|---|
| Arms | A = binary of f2ba3caa (this branch before the port), B = the port; both built from clean sources on the VM, same flags |
| Exactness | `TONA_DETERMINISTIC=1`: SHA-256 of the logits of `--last 8` at 4,096 and 32,768 tokens, and `--wide-hash --prefill 2048`, A against B; plus the Inkling unit tests, the CPU oracle logits and the schedule check on B |
| Speed | `tona-ik-dump --time 128 --prefill W` (W = 512 for the short prompt, else 2,048), prompts of 512, 4,096 and 32,768 tokens, 3 rounds, one arm per GPU, GPUs swapped each round (AB/BA); decode tok/s |
| Expectation | +9 % at 512 and 4,096, +8 % at 32,768 (measured on the W79 branch against its head, 4 rounds, other machine); tolerance 2 points; below +6 % is a finding and the cause is measured |
| Size | decision needs the gain to 2 points: spread of one arm in the earlier A/B is up to 1.6 %, effect 8 %, so 3 rounds resolve it; 3 prompts x 3 rounds x 2 min (128 tokens, arms concurrent) about 20 min |
| Active tooling | none (no diagnostics, no profiler) |

## Results: decode levers (quiet check ok before 22:06 and after 22:11)

Exactness (`TONA_DETERMINISTIC=1`, A = binary of f2ba3caa, N = port): SHA-256 prefix of the logits of `--last 8` at 4,096 tokens
fe0a96ba2272a710 for both, at 32,768 tokens c010c838842d778e for both (the values measured on the W79 branch for its own head and tip);
wide hash (`--wide-hash --prefill`) at 512 tokens 3b430034679fbf5e and at 2,048 tokens 4efa1bbaf93c57b5 for both. `test_cuda_ik_conv`,
`attn`, `mix`, `moe`, `head`, `quant`, `gemm`, `expert_gemm`, `test_cuda_dense_gemm` and the plan test ok on N; CPU oracle
against N on 40 tokens: max |dlogit| 0.976, mean KL 6.5e-4, max KL 1.7e-3. `--nll-ab` of the port (wide against narrow path, code prompt, 2,559 tokens, `TONA_DETERMINISTIC=0`): mean d(-log p) wide - narrow
-0.00295, 95 % interval [-0.00792, +0.00202], top-1 equal 98.40 %.

Decode (`--time 128 --prefill W`, tok/s, 3 rounds, one arm per GPU, GPUs swapped each round; mean of the 3 rounds):

| Prompt | A (before) | N (port) | N vs A | Rounds A | Rounds N |
|---|---|---|---|---|---|
| 512 | 74.25 | 82.07 | +10.5 % | 74.54 / 73.70 / 74.52 | 81.88 / 82.61 / 81.71 |
| 4,096 | 71.64 | 78.90 | +10.1 % | 71.93 / 71.10 / 71.90 | 78.60 / 79.40 / 78.70 |
| 32,768 | 60.44 | 65.57 | +8.5 % | 60.60 / 60.03 / 60.68 | 65.38 / 65.93 / 65.39 |

Against the plan (+9 %, +9 %, +8 %, tolerance 2 points): all three within, 0.5 to 1.5 points above. The spread of one arm over the
rounds is up to 1.1 %, so the gain is far outside it. Decision: the levers go into the PR; output is bit-identical.

The merged head (with the #225 merge, dfa23733 plus the port) was rebuilt from clean sources and gives the same hashes (4,096 logits fe0a96ba2272a710, wide 512 3b430034679fbf5e, wide 2,048 4efa1bbaf93c57b5) and the same unit tests ok.
