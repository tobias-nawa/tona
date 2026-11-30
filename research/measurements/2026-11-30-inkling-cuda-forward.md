# Inkling-2-Mini IQ3_S, first CUDA forward: agreement with the CPU oracle and first rates (#49)

Plan: not written before the run (a miss against rule 2). The questions were set by the brief: (1) does the forward
agree with the oracle where it rounds the same way, (2) what are its decode and prefill rates against llama.cpp.
Expectation was not stated; the forward is a first version without graphs, with one host copy of the logits per token.

## Conditions

Rented machine, EPYC 7742, 2x RTX 5060 Ti 16 GB (`sm_120`), CUDA 13.2, driver 595. Rates on GPU 0, dumps on GPU 1.
`quiet_check.py`: ok after the runs; load average 8.9 (1 min) at the start of the rate run, 5.8 at the end (the machine
had built a binary just before). Sources: the commit that holds this file (`feat/inkling-cuda-w51`, forward 6e29df8d
plus the `--time` option and the oracle switches below). Active tooling: none for the rates; the dumps used
`TONA_REF_Q8ACT=1` and `TONA_REF_F16KV=1` (oracle rounds as the kernels do) and `TONA_REF_JITTER` (below).

## Agreement with the oracle (40 prompt tokens, last 4 logits, traces at positions 5 and 39)

| Pair | top-1 equal | mean KL | max KL |
|---|---|---|---|
| CUDA forward vs oracle, F32 activations | 100 % | 6.5e-4 | 8.5e-4 |
| Oracle with q8 activations and F16 KV vs oracle with F32 activations | 100 % | 8.0e-4 | 1.4e-3 |
| CUDA forward vs oracle with q8 and F16 KV | 100 % | 8.7e-4 | 2.1e-3 |
| Oracle with q8, F16 KV and 1e-7 relative noise on the embedding vs the same without | 100 % | 5.9e-4 | 9.4e-4 |

- The schedule check on the real model: 48 visits, 0 mismatches.
- With the oracle rounding as the kernels do (q8 per 32 for every quantized matvec input, F16 K and V), visit 0
  agrees: Qcur, Kcur, Vcur 1e-7, attn_out 1e-7 (position 5), ffn_out 9e-6. Without the q8 rounding in the oracle,
  Qcur-0 is 7e-3 off; with it 9e-8. Rcur uses a BF16 weight (float path), so it was 6e-8 either way.
- From visit 1 on the difference grows to 1e-3 (l_out-1 2.6e-3) and about 1e-2 at the end. An oracle perturbed by one
  float rounding on the embedding grows the same way (l_out-1 2.6e-3, l_out-12 1.4e-2; ffn_out-0 9.27e-6 against
  9.27e-6 of the GPU). The forward is as far from the oracle as the oracle is from itself under a one-ulp
  change: a quantization step flips at some input element, and the router changes some experts. This is a proof by
  sensitivity, not by bit equality; it does not exclude a small error that stays below this noise.
- The activation arm "F16 instead of q8" is not built: the CUDA matvec has only the int8 path for quantized weights.
  The quality cost of q8 and F16 KV is the second row (KL 8e-4 on this prompt, top-1 unchanged).

## Rates (3 rounds, interleaved with `llama-bench`, one repetition each, 512-token prompt, 128 decode tokens)

| Round | llama.cpp prefill | llama.cpp decode | Tona prefill (sequential) | Tona decode |
|---|---|---|---|---|
| 1 | 1911.3 | 77.34 | 29.70 | 29.22 |
| 2 | 1909.4 | 77.31 | 29.70 | 29.21 |
| 3 | 1909.3 | 77.33 | 29.84 | 29.35 |

Tona has no batched prefill: the prompt runs one token per step, so its prefill rate equals a decode step and is not
comparable to llama.cpp's batched prefill. Each Tona step ends with the 200,058 logits copied to the host; the rate
includes it. Decode is 0.38 of llama.cpp. Not yet analysed where the time goes (no profile on the rented containers);
the forward launches many small kernels per visit without graphs, which is the first suspect, unverified.

## Run 2: rates after the graph and the fused kernels (plan written before the run)

| Item | Value |
|---|---|
| Question | Does the CUDA forward reach llama.cpp's decode rate on the 16 GB class? |
| Scope | 3 rounds interleaved: `llama-bench -p 512 -n 128 -r 1`, then `tona-ik-dump --time 128` on a 512-token prompt (sequential prompt pass, then 128 greedy decode steps), GPU 0, nothing else of the project running |
| Expectation | Tona decode 70 to 76 tok/s: 77.4 tok/s measured at a 16-token prompt and 64 decode steps (commit cdd42e47), minus 1 to 9 % for the longer attention (4 global layers read all keys, 20 local layers up to 512); sequential prompt pass: the same rate as decode, no batching. llama.cpp: decode 77.3, prefill 1910 (run 1) |
| Tolerance | Tona decode below 65 or above 80 is a finding; llama.cpp within 1 % of run 1 |
| Active tooling | none (no `TONA_IK_PROF`, `TONA_IK_SKIP`, `TONA_IK_GRAPH_OFF`; the graph is on) |
| Method for where the time goes | per-part GPU time with CUDA events (`TONA_IK_PROF=1` or `2`), then ablation in the graph (`TONA_IK_SKIP`, a bit mask that left the work of a part out; the output was garbage, only the time counted; the switch was in commit cdd42e47 and is removed from the code); these runs are for diagnosis, their numbers are in the table below, not in the rates |

### Result of run 2 (commit cdd42e47)

Conditions: `quiet_check.py` ok before and after; load average 1.8 (1 min) at the start, 1.5 at the end; same host and
GPU 0 as run 1; `llama-bench` b12828.

| Round | llama.cpp prefill (512) | llama.cpp decode | Tona prompt pass (sequential, 512) | Tona decode (128) |
|---|---|---|---|---|
| 1 | 1910.7 | 77.29 | 76.72 | 73.65 |
| 2 | 1905.7 | 77.30 | 76.76 | 73.75 |
| 3 | 1905.6 | 77.32 | 76.70 | 73.73 |

Tona decode is 0.954 of llama.cpp, inside the expected 70 to 76 tok/s. The prompt pass is one decode step per token (no
batched prefill yet), so it is 25 times slower than llama.cpp's prefill. Logits against the oracle with F32
activations: top-1 100 %, mean KL 6.5e-4 on 40 tokens (unchanged by the speed work).

### Where the time went (diagnosis runs, 16-token prompt, 32 to 64 decode steps, not rates)

Start of the work: 29.3 tok/s (34 ms per token). Per-part GPU time with events, then the marginal cost of each part
with the work left out inside the graph:

| Part | Before | After |
|---|---|---|
| Router (one block of double sums, 128 logits in series) | 15.3 ms (45 % of a token) | 0.8 ms (logits over all SMs, float lane sums, warp pick) |
| Controllers (q, k, v, ffn) | 3.6 ms (single block norm, thread per channel with a stride of 64) | 1.7 ms |
| Depth mix | 5.9 ms with the copies | 1.3 ms (one block per query, pointer list instead of copies) |
| RMS norm | 1.5 ms | 0.8 ms (fused into the mix where no controller follows) |
| Weights streamed by the matvecs (attention side 2.6, experts 3.7, head 0.8) | 7.1 ms | 7.1 ms: close to the 3.34 GB per token at peak bandwidth |
| Rest (attention kernels, quantize, clips, copies) | | 1.8 ms |

Findings: double-precision units are scarce on this card (the logits of the router and the depth mix ran as one block
on one SM); the graph alone gave only 3 % because the cost is the dependent chain of small kernels, about 0.6 us per
removed node. What helped: spreading work over SMs, side streams for K, V and the gate, float lane sums with a double
combine, fusing neighbours (clip + KV store, merge + gate + quantize, SITU + quantize, conv + residual + MoE combine,
mix + norm). Fusing the quantize of the mix output was neutral and was dropped. Not done: prefetching the next visit's
controller weights into L2 during the small-kernel phases (the controllers stream 226 MB per token), and the 5.3 ms
that remain between the matvecs.

## Run 3: batched prefill (plan written before the run)

| Item | Value |
|---|---|
| Question | How far is the batched prefill of the CUDA forward from llama.cpp's on the 16 GB class? |
| Scope | 3 rounds interleaved: `llama-bench -p 512 -n 0 -r 1`, then `tona-ik-dump --prefill 512` on a 512-token prompt (three timed passes of one 512-token chunk each, the graph captured in the first), GPU 0, nothing else of the project running; decode once with `--time 64` |
| Expectation | Tona prefill 900 to 1050 tok/s: 978 tok/s measured in the same harness at commit time on this card (ids of 512 tokens), 2.0x below llama.cpp's 1910 to 1930 (run 1, `2026-11-30-inkling-llamacpp-5060ti.md`); decode 73 to 78 tok/s |
| Tolerance | Tona prefill outside 850 to 1100 is a finding; llama.cpp within 1 % of the earlier runs |
| Active tooling | none (no `TONA_IK_PROF`, no `TONA_IK_GRAPH_OFF`) |
| Quality checks | `tona-check --widths 42 --prefill 7 --ref 200` on a 134-token prompt, `tona-ik-dump --width 8` (bit identity), unit tests `test_cuda_ik_*` |
