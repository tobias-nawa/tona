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

### Result of run 3 (commit cbf7ad72)

Conditions as in run 1 (same machine and card); load average 4.0 at the start and 3.5 at the end (`uptime`), nothing of
the project running besides the run.

| Round | llama.cpp prefill (512) | Tona prefill (512-token chunk, graph) |
|---|---|---|
| 1 | 1914.4 | 977.6 |
| 2 | 1913.2 | 975.9 |
| 3 | 1907.8 | 975.3 |

Tona is at 0.51 of llama.cpp (inside the expected 900 to 1050). Decode `--time 64`: 77.1 tok/s (llama.cpp 77.5), unchanged
by the wide path. `tona-server` end to end, chat prompts of 839 and 3,067 tokens, speculation off: 1.18 to 1.28 s and
3.94 s (about 680 and 780 tok/s; the 3,067-token prompt has chunks that run eagerly and a longer attention).

Where the time goes (one 512-token chunk, 524 ms, `TONA_IK_PROF=1` eager, diagnosis only): experts 256 ms (49 %),
attention 76, dense QKV 63, controllers 34, router 28, convolutions and clips 23, o-projection 13. The expert GEMM
(grouped, tiles of 32 tokens) runs at 15 to 16 TFLOPS against 32 to 36 TFLOPS for the dense one (peak of F16 with F32 sums
on this card: 53.9 TFLOPS, `docs/backends/cuda.md`); an ablation of the expert kernel (decode, MMA, activation load
left out one at a time) shows no single dominant part: decode about 1.0 ms of 2.7 ms per layer, MMA and activation
load about 0.4 ms each, loop and epilogue 0.6 ms. Attention is O(n^2) in the chunk and context (at 2,048 tokens 1.3 s).
A chunk of 2,048 tokens cut the expert cost per token by a quarter but the attention outweighed it. Next levers, not
built: int8 tensor-core path with fused scale handling (4x the F16 peak), a tensor-core attention, larger expert tiles.

### Quality of the wide pass (134-token prompt, `tona-check --widths 42 --prefill 7 --ref 200`, `TONA_DETERMINISTIC=1`)

| Check | Result |
|---|---|
| Widths 1 to 8 against single steps | 0 of 322 rows not bit-identical, 66 passes, save point at 47 |
| Prefill against the oracle, mean abs dNLL over 93 tokens | 5.8e-3 (decode against the oracle: 5.4e-2 on this prompt) |
| Prefill against decode, mean abs dNLL | 5.5e-2 (max 0.42); the decode path is itself that far from the oracle |
| Top-1 after the prefill | 47 of 48 steps equal to the CPU oracle; during the 142-step check 139 of 142 |
| Chat on the server, speculation off against on, two requests with prompt reuse | identical texts |

The wide pass rounds the activations to F16 where the narrow passes round to int8 per 32 values; it is closer to the
oracle's own values than the decode path on this prompt, and the difference to decode is the same chaotic spread seen
in run 1 (one changed rounding grows over 48 visits). The F16 GEMM against a double dot product of the dequantized
rows: relative error 5e-5 for every weight type of the file (`test_cuda_ik_gemm`).

### Rule 3 check of the wide pass: teacher-forced d(-log p), wide against narrow (plan before the run)

Plan: scope = two texts of 10,000 tokens each (source code of the CUDA files of the forward, and shell scripts of the
repository), each run twice teacher-forced on GPU 0: narrow arm (passes of 8 tokens, the numbers of decode, baseline) and
wide arm (chunks of 128 tokens, the F16 GEMM path; the 512-token chunk uses the same kernels); `tona-ik-dump --nll-ab`.
Expectation: mean d(-log p) within 0.003 nats of 0 (the prefill-against-oracle check on 93 tokens gave 5.8e-3 absolute
mean); rule of `docs/backends/README.md#checks`: upper end of the 95 % interval below 0.01 passes. Active tooling: none.
The task benchmark is not run (no new kind of change in the model, same weights and a rounding of the activations).

Conditions (`tools/hw_report.py`, `tools/quiet_check.py` before and after, same machine as above): CPU EPYC 7742,
2x RTX 5060 Ti 15.9 GiB (none held by others), 503.5 GiB RAM (371.5 available), CUDA 13.2, driver 595.104.02, load
average 2.9 / 4.3 / 3.9, other programs 0.0 % of the threads, swap 0; quiet check ok before (16:14) and after (16:18).

| Text | Tokens | Mean -log p narrow | Mean -log p wide | Mean d (wide - narrow) | 95 % interval | Mean abs d | Top-1 equal |
|---|---|---|---|---|---|---|---|
| Code | 9,999 | 0.6201 | 0.6183 | -0.00181 | [-0.00436, +0.00074] | 0.0405 | 98.26 % |
| Shell | 9,999 | 0.9045 | 0.9042 | -0.00033 | [-0.00289, +0.00223] | 0.0456 | 97.84 % |
| Code, 512-token chunks (the arm the server runs; `--width 512`) | 9,999 | 0.6201 | 0.6179 | -0.00219 | [-0.00462, +0.00024] | 0.0401 | 98.37 % |

The 512-token run was made afterwards on the same machine (quiet check ok at 16:22 and 16:24); the first two rows use chunks of 128.

Verdict: pass on both texts (upper end 0.0007 and 0.0022, limit 0.01). The wide pass is not worse than the narrow one
on average (the mean is slightly negative on both); single tokens change by 0.04 nats on average, the spread of a
rounding change in this model.

## Run 4: prefill levers (plan, written before any build or run)

Aim: close part of the gap to llama.cpp's prefill (976 against 1912 tok/s at 512 tokens, profile in run 3). Each lever
is built on its own, measured AB/BA against the commit before it (3 rounds each, `tona-ik-dump --prefill 512`, GPU 0,
quiet check before and after), and kept only with a measured gain; a lever that gains less than expected is analysed
(where the time went, what the next step on it is) before it is dropped.

| # | Lever | Why (measured) | Expectation | Check after |
|---|---|---|---|---|
| 1 | int8 tensor-core GEMM with the scales applied per 256 values instead of per 16 | the first int8 kernel scaled every 16-value half in the epilogue and was not faster than F16; int8 peak is 4x F16 (215 against 54 TOPS) | experts 256 ms to 150 ms or less, prefill 1100 to 1300 tok/s | rule 3 (wide against narrow, code and shell, 10,000 tokens each, 512 chunks) because the activations would carry one scale per token and block of 256 |
| 2 | tensor-core attention for wide passes | 76 ms of 524 at 512 tokens, 1.3 s of 2.9 s at 2,048 | 76 ms to 25 ms at 512 tokens; the large win is at 4K and more | rule 3 |
| 3 | larger expert tiles (BN 128, eight warps) | activation loads re-read per 64-row column tile: 0.4 of 2.7 ms per layer | 5 to 10 % of the expert time | bit-identical to the F16 kernel of run 3 on the unit test |
| 4 | prefill chunk chosen per pass from a cost model (weights / chunk + attention(chunk, context), bounded by free VRAM, terms calibrated once at start by short timed passes) | experts per token fall with the chunk, attention grows with chunk and context (run 3: 2,048 chunk) | gain grows with the prompt: measured against fixed 512 at a short prompt, 4K, 16K and 32K | rule 3 again if a chosen size leaves 128 to 512; graphs per size or a short list of sizes (the graph exists for 512 only) |

Lever 1 design: the weights stay in the format of the matvec decoders but the decoder returns the integer group scales
and the scale of the 256 block separately, so that the int32 accumulator sums `group_scale * dot` over the groups of a
256 block and the float scaling happens once per block and tile element. Types with offsets (Q4_K to Q6_K, IQ1_S) need
the sum of the activations per group as a second integer term. Non-integer group scales (NVFP4, Q8_0 blocks of 32) keep
the F16 kernel. Not started.

### Run 4, bound on lever 1 from the expert-kernel ablation (before building it)

The ablation of run 3 (grouped expert GEMM, gate/up of 128 experts, 4,096 pairs, one layer; `test_cuda_ik_gemm --bench`
with parts of the loop left out one at a time) took 2.69 ms with everything, 2.29 ms without the multiplication
(mma), 1.72 ms without the weight decode, 2.29 ms without the activation load, 0.57 ms without all three. The
multiplication is 0.4 ms of 2.7 (15 %). A faster multiply, even an infinitely fast one, therefore takes at most 15 % off
the expert time (49 % of the chunk); the dense matrices (14 % of the chunk) are multiplication bound (32 to 36 of 54
TFLOPS) and could gain at most about half. Bound for lever 1: 0.15 x 49 % + 0.5 x 14 % = 14 % of the chunk, 976 to about
1,100 tok/s, below the 1,100 to 1,300 expected in the plan above, before the cost of a coarser activation scale and of
new decoder contracts for every weight type. The decode of the weights (1.0 ms, 37 %) and the fixed part of the loop
(0.6 ms) are what costs; decode is amortized by more tokens per expert, which is lever 4 (and needs lever 2, because the
attention grows with the chunk). Recommended order from this evidence: 2 (attention), 4 (chunk size), then decode
work for the experts, lever 1 last or not at all.

## Run 4, lever 2: tensor-core attention for wide passes (plan, written before the run)

Change: `k_ik_attn_tc` (`kernels/ik_attn_tc.h`) replaces the SIMT split kernel and the merge for passes of more than 8
tokens. One block per (query head, 64 queries), 32-key tiles, F16 `mma.m16n8k16` for Q.K and P.V, the rank-16 bias as
a second small GEMM per tile (R times the 96 distances the tile spans, read back per score by distance), the sink as the
start of the online softmax, the gate in the epilogue. Narrow passes keep the old kernel (bit-identity of widths 1 to 8).
`TONA_IK_ATTN_SIMT=1` selects the old kernel for wide passes (test switch for A/B runs).

Unit test (`test_cuda_ik_attn`, tensor-core cases against the CPU reference, ring and linear caches, with and without
gate): worst absolute error below 1e-3 required.

| Item | Plan |
|---|---|
| Question | does the tensor-core kernel cut the attention share of a wide pass, and by how much at a longer context |
| Scope | `tona-ik-dump --prefill 512` on a 512-token prompt (one chunk, empty context) and on a 2,048-token prompt (four chunks, context up to 2,048); three internal rounds per run; 3 AB/BA rounds (A = `TONA_IK_ATTN_SIMT=1`, B = default), GPU 0; one profile run per arm (`TONA_IK_PROF=1`, graph off) for the attention part |
| Expectation | attention part 76 ms to about 25 ms per 512-token chunk (from the SIMT kernel's 1 key per warp per step against mma tiles: about 3x, run 3 profile); prefill 976 to about 1,040 tok/s (+6 %, 51 ms of 524); at the 2,048 prompt the gain is larger because the attention grows with the context. Tolerance: gain between 2 and 12 % at 512 |
| Active tooling | `TONA_IK_PROF=1` only in the two profile runs; none in the timed runs |
| Size | 12 timed runs of about 3 to 15 s plus 2 profile runs: about 5 minutes; the smallest size that separates a 5 % effect from the spread of earlier runs (below 1 %) |
| Check after | rule 3: `--nll-ab --width 512` on the code and the shell text, kept only if the upper end of the 95 % interval stays below 0.01 |

### Run 4, lever 2: results

Conditions: same VM, GPU 0 for the runs, GPU 1 for the unit test; 2x RTX 5060 Ti, CUDA 13.2 (details in run 3);
`quiet_check` ok before (17:23) and after (17:25) the timing runs, and before (17:24) and after (17:28) the rule-3 runs.

Unit test: tensor-core kernel against the CPU reference, worst absolute error 1.5e-4 (local ring, 200 tokens), 9.5e-5,
2.3e-4, 9.6e-5, 4.4e-5 on the other four cases; SIMT cases unchanged (below 2.1e-7).

Prefill rate (prefill, tok/s, `--prefill 512`, round 2 and 3 of each run, round 1 is cold; A = SIMT attention, B = tensor
cores; three AB/BA runs, spread in brackets):

| Prompt | A (SIMT) | B (tensor cores) | Gain |
|---|---|---|---|
| 512 tokens, empty context | 974.4 (969.9 to 980.7) | 1111.8 (1103.6 to 1115.4) | +14.1 % |
| 2,048 tokens, context to 2,048 | 763.0 (762.8 to 767.8) | 1096.0 (1092.9 to 1097.7) | +43.6 % |

Profile of one 512-token chunk (`TONA_IK_PROF=1`, graph off): attention 74.0 ms (A) against 8.8 ms (B); the chunk 526.7
against 459.8 ms. Outside the expectation (25 ms, +6 %): the kernel is 8.4 times faster, not 3 times; the SIMT kernel
was bound by its one-key-per-warp step (a 5-step shuffle per key and four dims per lane), which the mma tiles remove
altogether. With it the rate at 2,048 tokens is nearly the rate at 512 (1,096 against 1,112), so the larger chunk of
lever 4 no longer pays for attention growth in this range.

Rule 3 (wide against narrow, 512-token chunks, 10,000 tokens each, teacher-forced):

| Text | Tokens | Mean -log p narrow | Mean -log p wide | Mean d (wide - narrow) | 95 % interval | Mean abs d | Top-1 equal |
|---|---|---|---|---|---|---|---|
| Code | 9,999 | 0.6201 | 0.6176 | -0.00257 | [-0.00507, -0.00007] | 0.0400 | 98.20 % |
| Shell | 9,999 | 0.9045 | 0.9034 | -0.00114 | [-0.00373, +0.00144] | 0.0464 | 97.70 % |

Verdict: pass (upper ends -0.0001 and +0.0014, limit 0.01). Kept.


## Run 4, lever 4: prefill chunk size (plan, written before the run)

Exploration first (single runs, `tona-ik-dump --prefill W`, `TONA_IK_MAX_PASS` raised, prefill tok/s, round 2 of 3), with
the tile rule of run 3 (`nt >= 1024` 128, `nt >= 256` 64, else 32 rows per expert tile):

| Prompt | chunk 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|
| 4,096 | 1,091 | 1,116 | 1,258 | 1,262 |
| 16,384 | 1,036 | 1,058 | 1,194 | 1,198 |
| 32,768 | 979 | 1,002 | 1,127 | 1,130 |

Findings: the rate rises with the chunk at every context up to 32K and is flat from 2,048 to 4,096 (0.4 %): the
decode of the expert weights is amortized, and the attention (now on tensor cores) does not grow enough to turn the
curve. Peak VRAM changes by 0.12 GiB from chunk 512 to 4,096 (13.04 to 13.16 GiB on the device) apart from the longer
ring of the local layers. A cost model with a calibration at start has nothing to choose between: the per-token cost
falls to a floor at 2,048 at every measured context, so the choice is the widest chunk that the VRAM allows.

Second finding, the expert tile (`TONA_IK_BM`, 4,096-token prompt, chunk x rows per tile, tok/s):

| chunk | 32 rows | 64 rows | 128 rows |
|---|---|---|---|
| 512 | 1,185 | 1,091 | 865 |
| 1,024 | 1,286 | 1,260 | 1,112 |
| 2,048 | 1,297 | 1,311 | 1,255 |

The rule of run 3 (128 rows from 1,024 tokens, 64 from 256) was wrong for every chunk but 2,048 (an expert gets
`nt / 16` tokens on average, a taller tile is padded). New rule: 32 rows below 2,048 tokens, 64 from 2,048.

Change under test: `IkForward` takes the widest pass as a parameter (graphs per size on the list 128, 256, 512, ...,
the ring of the local layers is window + widest pass); the backend picks the chunk: with a requested context the widest of
2,048 / 1,024 / 512 that still fits it, without one the widest that costs at most 5 % of the context (the ring is held
twice, live and saved: +0.25 GiB at 2,048); `TONA_IK_PREFILL_CHUNK` forces it. The expert tile follows the new rule.

| Item | Plan |
|---|---|
| Question | what do the chunk and the tile rule gain over fixed 512 with the old rule, at a short prompt, 4K, 16K and 32K |
| Arms | A = commit fbceee35 behaviour (`TONA_IK_MAX_PASS=512 TONA_IK_BM=64 --prefill 512`); B = new (`TONA_IK_MAX_PASS=2048`, default rule, `--prefill 2048`); AB/BA, 3 rounds, `--prefill` runs 3 internal rounds (the first is cold and not used) |
| Prompts | 512 (short: one chunk in both arms, shows the tile rule alone), 4,096, 16,384, 32,768 tokens of repository documents (not the code and shell texts of rule 3) |
| Expectation | 512: +8 % (tile rule, 1,091 to 1,185 in the exploration); 4K: +20 % (1,091 to 1,311); 16K: +16 %; 32K: +14 %; tolerance +-4 points |
| Active tooling | none |
| Size | 3 rounds x 2 arms x (3 + 12 + 50 + 100 s) of the three internal rounds: about 40 minutes of GPU 0; the smallest size that shows a 4 % difference at 32K against a spread of 0.1 % in the exploration |
| Check after | rule 3 where the chunk leaves 128 to 512: wide arm at chunk 2,048 against narrow, code and shell; the head returns the logits of the last 512 tokens of each chunk only (`--nll-tail 512`, 2,048 tokens of logits do not fit in VRAM), four offsets (0, 512, 1,024, 1,536) so that every position is covered once; kept only if the upper end of the 95 % interval stays below 0.01 |

### Run 4, lever 4: results

Conditions: same VM and GPU 0 as lever 2; `quiet_check` ok before (17:52) and after (18:08) the timing runs, before
(18:09) and after (18:20) the rule-3 runs.

Prefill rate, `--prefill` (tok/s, mean of rounds 2 and 3 of each of three AB/BA runs; spread of the six values in
brackets). A = fixed chunk 512 with the old tile rule; B = chunk 2,048 (512 for the 512-token prompt) with the new rule:

| Prompt | A | B | Gain | Expectation |
|---|---|---|---|---|
| 512 tokens | 1,106 (1,102 to 1,118) | 1,213 (1,213 to 1,218) | +9.7 % | +8 % |
| 4,096 | 1,086 (1,084 to 1,093) | 1,310 (1,310 to 1,310) | +20.7 % | +20 % |
| 16,384 | 1,035 (1,034 to 1,040) | 1,243 (1,243 to 1,244) | +20.1 % | +16 % |
| 32,768 | 979 (979 to 980) | 1,169 (1,169 to 1,170) | +19.4 % | +14 % |

All within or above the plan; the long prompts gain more than expected because the tensor-core attention keeps the
cost of a wide chunk at long context low. The first (cold) round of each run is 1 to 8 % lower and not used.

Rule 3 (wide at chunk 2,048 against narrow, logits of the last 512 tokens of each chunk, four chunk offsets so that every
position is covered once; pooled from the four runs per text, 9,996 tokens each):

| Text | Mean d (wide - narrow) | 95 % interval | Per run (mean d) |
|---|---|---|---|
| Code | -0.00093 | [-0.00365, +0.00180] | -0.0058, -0.0033, +0.0016, +0.0042 |
| Shell | -0.00010 | [-0.00268, +0.00249] | 0.0000, -0.0020, -0.0014, +0.0034 |

Verdict: pass (upper ends 0.0018 and 0.0025, limit 0.01). The mean absolute change per token is 0.04 to 0.05 nats as in
the other checks. Kept.

End-to-end: `tona-server` with `--ctx 20000` chose the larger chunk, loaded (12.16 GB VRAM) and answered both chat
requests correctly at 83.4 and 75.4 tok/s (decode, speculative history drafts on).


## Run 4, expert weight decode and tile (plan, written before the run)

Analysis (grouped expert GEMM, gate/up of 128 experts, IQ2_XXS, one layer, `test_cuda_ik_gemm --bench PAIRS`, pairs 16,384
= a 2,048-token chunk; parts of the loop left out one at a time by a macro in a scratch copy, 8.1 ms with everything):

| Left out | ms | Share of the 8.1 ms |
|---|---|---|
| weight decode | 5.5 (32 rows), 6.0 (64 rows) | 2.1 to 2.6 ms (26 to 32 %) |
| multiplication (mma) | 7.0 (32), 5.9 (64) | 1.1 to 2.2 ms |
| decode and multiplication | 3.4 | floor: 3.4 ms (42 %) |

The floor is what stays when the decode and the multiplication are gone: the activation tile of a task is read again
for every block of 64 weight rows (2304 / 64 = 36 times: 2.7 GB through L2 per GEMM at 16,384 pairs), the
`__syncthreads` of every K chunk, the epilogue, and the weights from memory (175 MB, 0.4 ms). The decode itself is the
lookup of the IQ grids, not the integer to F16 conversion: replacing the conversion by half2 arithmetic (byte permute
into the exponent of 1024, subtract, multiply by the F16 scale) saved 0.12 ms of 2.64 (4.5 %) in the bench.

Changes under test, in order of the analysis:
1. F16 byte trick for the decode of the signed types without an offset (the experts' gate/up; the F16 scale is rounded
   once more than before: relative error of the test 4.5e-05 to 1.1e-04 of the sum of |terms|, bound 3e-3);
2. 128 weight rows per block (8 warps) for the 64-row expert tile: the activation tile is read half as often;
3. the weight tiles of one task side by side in the grid, so that its activation tile is read from memory once;
4. tile rule: 64 rows with 128 weight rows from 768 tokens (measured at 1,024: 1,351 against 1,298 with 32 rows and
   64 weight rows, at 512 the other way round: 1,177 against 1,199).
Tried and dropped: 32 rows with 128 weight rows (split-K over 8 warps): 8.82 ms against 8.26 ms in the bench.

| Item | Plan |
|---|---|
| Question | what do changes 1 to 4 gain over commit 9097fcc9, at 512, 4K, 16K and 32K |
| Arms | A = the binary of 9097fcc9; B = the working tree; AB/BA, 3 rounds, `--prefill` with chunk 2,048 (512 for the 512-token prompt), `TONA_IK_MAX_PASS=2048`, three internal rounds, the first is cold |
| Expectation | experts 692 to about 600 ms of a 1,560 ms chunk at 2,048 (bench: 8.1 to 7.2 ms of the gate/up GEMM, -11 %), so +6 to +10 % at 4K, 16K and 32K (1,310 to 1,400 to 1,440); 512 prompt: +1 to +2 % (decode only) |
| Active tooling | none |
| Size | as run 4 lever 4: 3 rounds x 2 arms x about 6 minutes: about 40 minutes of GPU 0 |
| Check after | rule 3 at chunk 2,048 as in lever 4 (code and shell, `--nll-tail 512`, four offsets); the activation and the multiplication are unchanged, the weights get one more F16 rounding of the scale |

### Run 4, expert weight decode and tile: results

Conditions: same VM and GPU 0; `quiet_check` ok before (18:51) and after (19:06) the timing runs, before (19:07) and
after (19:19) the rule-3 runs.

Prefill rate (tok/s, mean of rounds 2 and 3 of three AB/BA runs; spread of the six values in brackets). A = commit
9097fcc9, B = changes 1 to 4:

| Prompt | A | B | Gain | Expectation |
|---|---|---|---|---|
| 512 tokens (chunk 512) | 1,214 (1,208 to 1,227) | 1,224 (1,217 to 1,231) | +0.8 % | +1 to +2 % |
| 4,096 (chunk 2,048) | 1,310 (1,309 to 1,316) | 1,447 (1,446 to 1,448) | +10.5 % | +6 to +10 % |
| 16,384 | 1,244 (1,243 to 1,247) | 1,366 (1,365 to 1,367) | +9.8 % | +6 to +10 % |
| 32,768 | 1,170 (1,169 to 1,171) | 1,278 (1,277 to 1,279) | +9.2 % | +6 to +10 % |

The short prompt moves by less than the spread of its own runs (1,208 to 1,227): it uses the 32-row tile, which only
got the faster decode. Per change (4,096 prompt, single runs, chunk 2,048): decode trick +1.8 % (1,310 to 1,334; 1,360
in the run after the load stride was generalized), 128 weight rows +5.7 % (1,360 to 1,438), grid order +0.8 % (1,438 to
1,450). Expert tile at chunk 1,024 with the new kernel: 1,351 (64 rows) against 1,298 (32 rows).

Why the rest stays: after the changes the gate/up GEMM at 16,384 pairs takes 7.1 ms (IQ2_XXS) of which the ablation floor
(activation reads, synchronization, epilogue, weights from memory) was 3.4 ms and the grid-order change moved nothing in
the bench; the multiplication is 1.1 to 2.2 ms. The remaining expert time is therefore not multiplication bound, and an
int8 multiplication (lever 1) can take at most the 1.1 to 2.2 ms of 7.1: the bound stays at about 15 % of the expert
time, 7 % of a chunk. Lever 1 is not built.

Rule 3 at chunk 2,048 (same method as lever 4; pooled, 9,996 tokens per text):

| Text | Mean d (wide - narrow) | 95 % interval | Per run (mean d) |
|---|---|---|---|
| Code | -0.00123 | [-0.00390, +0.00145] | -0.0062, -0.0038, -0.0001, +0.0058 |
| Shell | +0.00041 | [-0.00214, +0.00296] | +0.0009, -0.0003, -0.0033, +0.0048 |

Verdict: pass (upper ends 0.0015 and 0.0030, limit 0.01). Kept.


## Run 4, glue of the wide pass: router, small projections, controllers, clips (plan, written before the run)

Profile of one 2,048-token chunk at c325a0b9 (`TONA_IK_PROF=1`, graph off, 1,382 ms; the part table counts the time
between events, so the parts add up to the chunk):

| Part | ms | Share |
|---|---|---|
| experts (gate/up, SITU, down, combine) | 541 | 39 % |
| dense Q, K, V, R, sink, gate, conv projections | 261 | 19 % |
| controllers (loop passes) | 137 | 10 % |
| router | 110 | 8 % |
| K and V clips | 90 | 6.5 % |
| attention | 69 | 5 % |
| o-proj, residual and mix, FFN conv, rest | about 175 | 12.5 % |

A per-tensor timing of the dense part (events around each matrix, 2,048 tokens) showed the small BF16 tensors as the
largest single cost inside it: R (384 rows) 52.6 ms, sink (24 rows) 21.7, the K and V convolution gates about 10 ms,
together 85 ms of 261: they ran as one launch per 8 tokens of a float matvec (256 launches per matrix and visit). The
router (128 experts) reads every row once per token (262,144 blocks per visit) and sums over the block in double (1/64
rate on this GPU). The controllers (down, gain, forget) and the clips (one block per row, double block sums) do the same
with the same cost. All four are bandwidth or double-rate bound, not multiplication bound.

Changes under test (wide passes only; the narrow passes keep their kernels and stay bit-identical):
1. `k_ik_rowgemm` (`kernels/ik_rowgemm.h`): float SIMT GEMM, 128 rows x 8 tokens per block (64 x 16 for matrices of at
   most 64 rows), the weights read once per 8 tokens, BF16 or float weights, float sums; used for the router logits, the
   BF16 projections (R, sink, convolution gates) and the three matrices of a controller;
2. controllers in wide passes: the norm of the state and the message into one buffer, the gate as a GEMM of 4,608 values,
   gain and forget as GEMMs of 64, the blend elementwise;
3. float block sums of squares in the clips of wide passes.

| Item | Plan |
|---|---|
| Question | what do changes 1 to 3 gain over c325a0b9 at 512, 4K, 16K and 32K |
| Arms | A = the binary of c325a0b9, B = the working tree; AB/BA over 4 rounds, **the two GPUs run the two arms at the same time** (same environment for both) and swap every round, `--prefill` chunk 2,048 (512 for the 512-token prompt), `TONA_IK_MAX_PASS=2048`, 3 internal rounds, the first is cold |
| Expectation | router 110 to about 20 ms, R/sink/gates 85 to about 10 ms, controllers 137 to about 60 ms, clips 90 to about 40 ms: 1,382 to about 1,050 ms per chunk, so 1,447 to about 1,850 tok/s at 4K (+28 %); 512 prompt +20 % (the share of these parts is larger there); tolerance 5 points |
| Active tooling | none; both GPUs busy at once (the quiet check is taken before and after) |
| Size | 4 rounds x 4 prompts, 2 arms in parallel: about 25 minutes |
| Check after | rule 3 at chunk 2,048 as before (code on GPU 0, shell on GPU 1 in parallel): the router logits and the controllers change in the last float bits, the clips sum in float |

### Run 4, glue of the wide pass: results

Conditions: same VM; the timing runs used both GPUs at once (one arm on each, swapped every round); `quiet_check` ok
before (21:07) and after (21:17); rule-3 runs on both GPUs (code on GPU 0, shell on GPU 1), quiet check ok before
(21:17) and after (21:23).

Prefill rate (tok/s, mean of rounds 2 and 3 of the four runs; the GPUs differ by 1 to 2 %, each arm ran twice on each):

| Prompt | A (c325a0b9) | B | Gain | Expectation |
|---|---|---|---|---|
| 512 tokens (chunk 512) | 1,223 (1,208 to 1,243) | 1,408 (1,390 to 1,421) | +15.1 % | +20 % |
| 4,096 (chunk 2,048) | 1,440 (1,427 to 1,457) | 1,813 (1,798 to 1,825) | +25.9 % | +28 % |
| 16,384 | 1,357 (1,344 to 1,371) | 1,687 (1,674 to 1,699) | +24.3 % | +28 % |
| 32,768 | 1,268 (1,256 to 1,279) | 1,555 (1,542 to 1,566) | +22.6 % | +28 % |

Within the 5-point tolerance except the short prompt (-5 points: it spends relatively less in the router and the
clips). Profile of one 2,048-token chunk after the changes (graph off): 1,090 ms (from 1,382): experts 542 (50 %),
dense projections 184, controllers 75, attention 70, o-proj 55, clips 45 (from 90), residual and mix 37, router 22
(from 110), FFN conv 24. Per change on the 4,096 prompt (single runs, chunk 2,048): router and BF16 projections
1,447 to 1,630 tok/s (+12.7 %), controllers 1,630 to 1,690 (+3.7 %), clips and the 16-token variant of the row GEMM
1,690 to 1,833 (+8.5 %).

Rule 3 at chunk 2,048 (pooled from four offsets, 9,996 tokens per text):

| Text | Mean d (wide - narrow) | 95 % interval | Per run (mean d) |
|---|---|---|---|
| Code | -0.00173 | [-0.00442, +0.00096] | -0.0056, -0.0049, -0.0001, +0.0041 |
| Shell | -0.00178 | [-0.00432, +0.00077] | -0.0001, -0.0017, -0.0060, +0.0010 |

Verdict: pass (upper ends 0.0010 and 0.0008, limit 0.01). Kept.


## Dropped experiments and the 32K chunk profile

Dropped, each measured on the 4,096-token prompt at chunk 2,048 against 1,844 tok/s for the committed tiles:

| Experiment | Result | Why it lost |
|---|---|---|
| 128-row expert tile with 128 columns (dynamic shared memory) | 1,522 tok/s | one block per SM, no overlap of decode and MMA |
| 128-row expert tile with 64 columns | 1,758 tok/s | weights decoded once per 128 rows, but fewer blocks per SM |
| Dense GEMM with 128 columns | 1,460 tok/s | same occupancy loss |
| IQ2_XXS grid staged in shared memory for the GEMM decode | IQ2_XXS grouped GEMM 7.2 to 9.8 ms; 4K prompt 1,844 to 1,810 tok/s | 2 KiB more shared memory per block lowers occupancy; the global grid reads hit the L1 already |

Ablation of the grouped IQ2_XXS GEMM (16,384 pairs, 64 x 128 tile, scratch copy with parts of the work removed):
the full kernel takes 7.18 ms (24 TFLOPS useful); removing parts of the decode and loads step by step gives 5.55,
6.49, 4.57 and 3.72 ms; with the decode skipped it takes 1.41 ms (123 TFLOPS). The decode, not the MMA, is the cost.

Profile of one 2,048-token chunk at 32K depth (graph off, 1,297 ms): experts 544 ms (41.9 %), attention 274 (21.1 %),
qkv matvec 184 (14.2 %), controllers 75 (5.8 %), o-proj 55 (4.2 %), clips 45 (3.5 %), residual and mix 37 (2.9 %),
FFN conv 24, router 22. Attention is the second share at depth; the next lever is 3 query heads per KV head in one
block.

## Gap to llama.cpp at the same prompt lengths

llama.cpp b12828 measured on the same VM and GPU (`llama-bench`, 3 rounds): 1,899.7 (512), 1,698.9 (4,096), 1,488.0
(16,384), 1,285.8 tok/s (32,768). Ours is the final head, prefill rate, 3 runs each:

| Prompt | Ours (tok/s) | llama.cpp (tok/s) | Ours / llama.cpp |
|---|---|---|---|
| 512 (chunk 512) | 1,410 | 1,899.7 | 0.74 |
| 4,096 (chunk 2,048) | 1,804 | 1,698.9 | 1.06 |
| 16,384 | 1,674 | 1,488.0 | 1.13 |
| 32,768 | 1,542 | 1,285.8 | 1.20 |

## Attention for the wide passes: 3 query heads per KV head and asynchronous K/V tiles

Plan (written before the AB/BA run). Scope: `tona-ik-dump --prefill`, 5177fdb7 (A) against the working tree (B), AB/BA over 4
rounds, one arm per GPU of the RTX 5060 Ti VM swapped every round, prompts of 512 (chunk 512), 4,096, 16,384 and 32,768
tokens (chunk 2,048); about 25 min. Change: a block takes the 3 query heads of one KV head and 32 queries (K, V and
the bias rows loaded once for the three heads, Q in registers), and K and V of a tile are copied with `cp.async`
while the other half of the previous tile computes (2 barriers per tile instead of 4). Expectation: attention was 21 %
of a chunk at 32K depth and 6 % at 2,048 tokens; single runs gave 1,542 to 1,690 tok/s at 32K (+9.6 %) and 1,804 to
1,851 at 4K (+2.6 %), so I expect +9 % at 32K, +5 % at 16K, +2 % at 4K and 0 to +1 % at 512 (tolerance 3 points). Rule 3
follows if the per-token output differs from A beyond bit-identity. Active tooling: none (no `TONA_IK_PROF`, no switches).

Result. Conditions: same VM; one arm per GPU, swapped every round; `quiet_check` ok before (22:48) and after (22:56).
Prefill rate (tok/s, mean of the last round of the four runs; each run's rounds agree within 1 %):

| Prompt | A (5177fdb7) | B | Gain | Expectation |
|---|---|---|---|---|
| 512 tokens (chunk 512) | 1,415 | 1,423 | +0.6 % | 0 to +1 % |
| 4,096 (chunk 2,048) | 1,814 | 1,863 | +2.7 % | +2 % |
| 16,384 | 1,686 | 1,788 | +6.0 % | +5 % |
| 32,768 | 1,553 | 1,703 | +9.6 % | +9 % |

All within the tolerance. A first variant without the asynchronous copies (3 heads per block, Q in registers) gave +1.6 %
at 4K and +4.8 % at 32K; with a Q tile in shared memory it lost 40 % of the attention speed (one block per SM: the SM
holds 100 KiB). Rule 3: the pooled numbers of the rule-3 run are those of the run before this change to the digit (code
-0.0056, -0.0049, -0.0001, +0.0041; shell -0.0001, -0.0017, -0.0060, +0.0010 mean d per offset), so the kernel gives
the same results as before (same operations per score, only other scheduling) and the earlier verdict (upper ends
+0.0010 and +0.0008 nats, limit 0.01) stands. Kept.

Bit-exactness check of the attention change (`tona-ik-dump --wide-hash --width 2048 --nll-tail 512`, FNV-1a over the
bytes of the logits of the last 512 tokens of every 2,048-token chunk, `TONA_DETERMINISTIC=1`; A = 5177fdb7 and B =
cb805e19, both with the hash option of the tool added; binary SHA-256 A be0498a0..., B 6ce1c732...; A ran on GPU 0, B on GPU 1):

| Prompt | A | B |
|---|---|---|
| 4,096 tokens | 4de89b6fac29acf1 | 4de89b6fac29acf1 |
| 32,768 tokens | 398316899b841726 | 398316899b841726 |

Identical bytes: the new attention kernel is bit-exact against the previous one (it performs the same operations per
score and key tile; only the scheduling and the loads changed), so the rule-3 numbers of the earlier run apply
unchanged. A second run of A at 4,096 tokens gives the same hash (deterministic).

## Decode against llama.cpp at depth

Plan (written before the run). Scope: decode rate after a prompt of 512, 4,096 and 32,768 tokens on one GPU of the RTX 5060 Ti
VM: `tona-ik-dump --time 128 --prefill 2048` (wide-chunk prompt, then 128 greedy steps; 3 runs per depth) and
`llama-bench -p 0 -n 128 -d 512,4096,32768 -r 3 -ngl 99` (b12828), run one after the other on the same GPU; about 15 min.
Expectation: ours 77 tok/s at short depth (earlier measurement), falling to about 60 at 32K; llama.cpp about 80 to 90
at short depth (decode is bandwidth-bound for both), so a ratio of 0.85 to 1.0. Active tooling: none.

Result (quiet check ok before 23:06 and after 23:12; ours 3 runs per depth, spread under 0.1 tok/s; llama.cpp mean of 3
rounds with its deviation). Decode rate in tok/s:

| Depth | Ours | llama.cpp | Ours / llama.cpp | Expectation (ratio) |
|---|---|---|---|---|
| 512 | 73.4 | 75.6 (+-1.0) | 0.97 | 0.85 to 1.0 |
| 4,096 | 70.1 | 72.3 (+-0.6) | 0.97 | 0.85 to 1.0 |
| 32,768 | 56.8 | 61.9 (+-0.5) | 0.92 | 0.85 to 1.0 |

Inside the expectation. The gap widens with depth (0.97 to 0.92), which points at the decode attention (the SIMT
split-K kernel of the narrow path), not at the weights; 3 query heads per KV head in that kernel is the first candidate.

## Prefill of a 512-token prompt: profile

One 512-token chunk (graph off, `TONA_IK_PROF=1`, 353 ms): experts 211 ms (60.0 %), qkv matvec 50 (14.1 %), controllers
26 (7.4 %), o-proj 14 (3.8 %), residual and mix 12 (3.5 %), clips 11 (3.2 %), router 8 (2.2 %), FFN conv 5, attention 6
(1.7 %). Per kernel kind (`TONA_IK_PROF=2`): GEMMs 283 ms (77.7 %), controller 35, depth mix 9.5, short conv 9.
The expert GEMM is the gap: its ablation (above) puts about 80 % of its time into the weight decode, which a 512-token
chunk cannot amortize (about 32 tokens per expert, one or two row tiles, each decoding the whole weight). llama.cpp
avoids the decode with integer tensor-core products on the quantized weights (mmq). The remaining lever with room is
the same: an int8 `mma.m16n8k32` expert and dense path on activations quantized per 32 values (as the narrow path
already does), which is a lossy change (rule 3) and a rewrite of the GEMM per quantization type.

## Decode attention: 3 query heads per KV head in the split-K kernel

Plan (written before the run). Scope: `k_ik_attn_part` takes the 3 query heads of a KV head in one block, so a key row of K and V is
read once for three heads (the arithmetic per head is unchanged: same products, same order). Check 1 (bit-exactness): the logits file of
`tona-ik-dump ... --last 8` for the 4,096-token prompt and for the 32,768-token prompt, 5177fdb7 (plus the tool) against the working
tree; identical bytes expected. Check 2 (speed): decode rate after a wide prefill (`--time 128 --prefill 2048`), AB/BA over 4 rounds,
one arm per GPU, depths 512, 4,096 and 32,768; about 20 min. Expectation: the decode lost 17 tok/s from depth 512 to 32,768 (73.4
to 56.8); K and V reads of the 4 global layers shrink to a third, so I expect +8 % at 32K (61 tok/s, the llama.cpp value), +2 % at
4K and 0 at 512 (tolerance 3 points). Active tooling: none.

Result: dropped. `k_ik_attn_part` with the 3 query heads of a KV head in one block (K and V rows read once per key) was built and
measured: decode rate AB/BA over 4 rounds, one arm per GPU, 42fc5070 (A) against the working tree (B), quiet check ok before
(23:40) and after (23:47):

| Depth | A (tok/s) | B (tok/s) | Change |
|---|---|---|---|
| 512 | 73.7 | 73.5 | -0.3 % |
| 4,096 | 70.5 | 69.9 | -0.9 % |
| 32,768 | 57.1 | 56.3 | -1.4 % |

Expectation was +8 % at 32K: it was wrong, the redundant K/V reads of the three heads are not what makes the decode slower at
depth (they come from the L2). Also, a block per KV head changes the compiler's choice of fused multiply-adds: the 1-head
variant of the same code reproduces the logits of A byte for byte, the 3-head variant does not (differences of the order of
1e-3 on the logits after 48 visits). The change was reverted. Open question for the depth-dependent decode loss (73.4 to 56.8
tok/s from 512 to 32,768 tokens): which kernel grows with depth; a profile of the decode step at 32K needs a larger
`kMaxMarks` or a shorter run (the 32K profile run produced no output).

## Int8 expert GEMM for the 512-token prefill: analysis (not built)

Prior art read for this lever (pull requests of other projects, read as data): llama.cpp #33351 (open: MMQ for MoE
(`MUL_MAT_ID`) takes the plain 2D tiling instead of Stream-K when the tiles fill the SMs, +3 to +13 % prompt rate on IQ2_XS
models, measured on another GPU) and #33346 (closed: MMVQ parameters for sm_120, `small_k` for IQ3_XXS and IQ3_S, +40 to
+50 % on small `K = 512` MoE shapes at one token, same GPU model as the VM; relevant to the decode, whose down projection has
`K = 1,152`); vLLM #70582 and #70581 (Inkling relative-bias attention and split-KV prefill on Ampere and Ada, FP8 KV;
same structure as our tensor-core attention, and a split of the keys across blocks for few queries, which our prefill
does not need at 32 queries per block), #70466 (SM120 prefill controller: the rank-64 up projection fused with the gate
blend, +2 % TTFT; our controllers are 6 to 7 % of a chunk, a candidate) and #70530 (small-batch controller fusion; cuBLAS
split-K reduces the controller in BF16, which our own row GEMM avoids by float sums).

Why the int8 path was not started. The weight decoder gives int8 sub-blocks of 32 with two scale groups of 16
(`kern::Dec32`: `s_lo`, `s_hi`), so an int8 `mma.m16n8k16` needs a rescale of the accumulators every 16 values (one convert
and two multiplies per accumulator element), against zero extra work after the multiply today (the scale is folded into the
F16 weights at decode). The cost that remains in both variants is the grid lookup and sign expansion of the IQ types, which
is also what llama.cpp's MMQ does; the 512-token expert GEMM decodes each expert's weights about once per chunk
(about 32 tokens per expert, one 32-row tile), so the decode count is already at its minimum. The int8 path removes the
integer-to-half conversion (about a third of the decode instructions of the offset types, less for the IQ types) and adds
the accumulator rescale: I expect no gain for the IQ types and a small one for the Q4_K to Q6_K dense projections, at the
price of lossy activations. Measured candidates in this file that were tried against the decode cost: shared-memory
grid (slower), 128-row tiles (slower). Untried and cheaper: an expert-tile choice by measured tokens per expert instead of
the 768-token rule; the controller fusion of vLLM #70466 (about 2 %); the MMQ-style plain tiling is what our grid order
already is (no Stream-K).

## Decode attention at depth: where the time goes, and a lossless fix

Profile of one decode step (eager, `TONA_IK_PROF=1`, `tona-ik-dump --time 16 --prefill 2048`, prof cleared before the decode steps),
512 against 32,768 tokens of depth: attention 1.37 to 5.27 ms (+3.9 ms), every other part unchanged (matvec 10.27 and 10.29 ms,
controllers 1.9, experts 3.97 in both). Global layers 5, 11, 17 and 23 give 8 visits (1 + 3 + 3 + 1); K and V of 32K keys,
8 KV heads, F16: 134 MB per visit, 1.07 GB in all, 2.4 ms at 448 GB/s: the kernel reaches about 61 % of the DRAM bandwidth.

Plan (written before the run). Change: in `k_ik_attn_part` a warp loads the K and V rows of 4 keys before it computes the first (the
loads of the later keys overlap the shuffles and exponentials of the first); the arithmetic per key and the order of the keys are
unchanged. Check 1: logits file of `tona-ik-dump --last 8` at 4,096 tokens with `TONA_DETERMINISTIC=1` byte-identical to
42fc5070 (if not, the cause is the other fusion of multiply-adds and the change goes through rule 3). Check 2: decode AB/BA,
4 rounds, one arm per GPU, depths 512, 4,096, 32,768, A = 42fc5070. Expectation: the attention time at 32K falls from 5.27
to 4.2 ms (loads in flight 4 times higher; about 75 % of the bandwidth), the step from 22.4 to 21.3 ms: decode +5 % at 32K
(56.8 to 59.7 tok/s), +1 % at 4K, 0 at 512 (tolerance 3 points). Active tooling: none.

Result. Check 1: the logits file at 4,096 tokens (`--last 8`, `TONA_DETERMINISTIC=1`) is byte-identical to the one of 42fc5070, so
the change is bit-exact (checked at 4K; the 32K logits were not compared). `test_cuda_ik_attn` ok. Check 2: quiet check ok before
(01:09) and after (01:17); one arm per GPU, swapped every round. Decode rate in tok/s (mean of 4 rounds):

| Depth | A (42fc5070) | B | Gain | Expectation |
|---|---|---|---|---|
| 512 | 73.76 | 74.18 | +0.6 % | 0 |
| 4,096 | 70.48 | 71.48 | +1.4 % | +1 % |
| 32,768 | 57.13 | 60.36 | +5.7 % | +5 % |

Inside the tolerance. Against llama.cpp (61.9 at 32K): 0.92 to 0.98; at 512 and 4K 1.0 and 0.99 of its rate. Kept.
(A first run of this check overlapped with an older job on the GPUs and ran out of memory in half of its arms; it was discarded and
repeated alone.)

Follow-ups of the decode attention (same conditions). 32K logits (`--last 8`, `TONA_DETERMINISTIC=1`, 32,768-token prompt) of the
change are byte-identical to those of 42fc5070 (SHA-256 c010c838...), so the bit-exactness holds at the depth where it matters. Eight keys
ahead instead of four: 60.67 and 60.08 tok/s at 32K on the two GPUs (3 runs each, spread 0.03), the same as four ahead (60.06 to 60.69):
no further gain, four kept. The number of key splits (64) was not varied: a different split changes the order of the partial softmax
sums and so the bits, a rule-3 change; the load of the DRAM is the remaining cost (about 61 % of the bandwidth before, about 66 % now).

## Controller fusion: gain, forget and blend in one kernel (wide passes)

Plan (written before the run). Prior art: vLLM #70466 (the rank-64 up projection fused with the gate blend on SM120, +2 % TTFT).
Change: `k_ik_ctl_up_blend` replaces the two row GEMMs of gain and forget and the blend kernel; it keeps the float sums of
`k_ik_rowgemm` in the same order (fmaf chains over groups of 4 values, the groups in order), so the output must be identical bit for
bit, and the two scratch arrays (n_tok x d floats each) disappear. Check 1: `tona-ik-dump --wide-hash --width 2048 --nll-tail 512`
(`TONA_DETERMINISTIC=1`) at 4,096 tokens identical for 42fc5070 and the working tree (if not, rule 3). Check 2: prefill AB/BA, 4 rounds,
one arm per GPU, 512 (chunk 512), 4,096, 32,768 tokens (chunk 2,048); about 25 min. Expectation: the controllers are 5.8 to 7.4 % of a
chunk; the memory traffic removed is about 4 x 19 MB per controller call at 2,048 tokens, the saving about a third of the controller time:
+2 % at 4K and 32K, +1.5 % at 512 (tolerance 1.5 points). Active tooling: none.

Result (quiet check ok before 01:58 and after 02:04; one arm per GPU, swapped every round; A = 42fc5070, B = working tree). Check 1: the
wide logits hash at 4,096 tokens (`--wide-hash --width 2048 --nll-tail 512`, `TONA_DETERMINISTIC=1`) is 4de89b6fac29acf1 for both: bit-exact.
`test_cuda_ik_mix` ok. Prefill rate in tok/s (mean of the last round of the four runs of each arm):

| Prompt | A | B | Gain | Expectation |
|---|---|---|---|---|
| 512 tokens (chunk 512) | 1,423 | 1,441 | +1.2 % | +1.5 % |
| 4,096 (chunk 2,048) | 1,862 | 1,891 | +1.5 % | +2 % |
| 32,768 | 1,703 | 1,728 | +1.5 % | +2 % |

Within the tolerance. Kept. Two earlier attempts at this check measured the old binary: the build on the VM skips a source whose
modification time is older than its binary, and a copy that keeps the times (rsync -a) of a file edited seconds before the last build
does not trigger a rebuild; a partial rebuild after the struct change of `IkCtlArgs` also gave an illegal memory access from stale
object files. Both were solved by touching the sources before the build (a full rebuild); the numbers above are from the full rebuild.

## Expert tile by pass width (the 768-token rule)

Plan (written before the run). Question: is 768 tokens per pass the right switch from the 32-row split-K expert tile to the 64-row tile
(BN 128), and is the choice per width better than a fixed one? Scope: `TONA_IK_BM=32` against `TONA_IK_BM=64` (forced for every width)
on a 4,096-token prompt at pass widths 256, 512, 768, 1,024, 1,536 and 2,048 (`--prefill W`, `TONA_IK_MAX_PASS` 2,048, 3 rounds
each), BM 32 on one GPU and BM 64 on the other, then swapped (the GPUs differ by 1 to 2 %); about 10 min. Expectation: the rule came
from the 512 and 1,024 widths, so BM 64 loses below 768 (by about 3 to 5 % at 512) and wins above (by 3 to 5 % at 1,024 and
2,048); the crossing between 512 and 1,024 stays within 768 plus or minus 256. A width where the other tile wins by more than 1 %
moves the rule. Active tooling: `TONA_IK_BM`.

## Tooling: stale binaries on the VM (what was affected)

The build on the VM (`ninja`) decides by modification times. `rsync -a` keeps the time of the source file, so a file edited
within seconds before the last build on the VM carries a time older than the binary and is not rebuilt; `rsync --checksum` does not
help when the file was already copied (same content, time unchanged). After a change of a struct in a header (`IkCtlArgs`) a partial
rebuild left object files with the old layout and the engine failed with an illegal memory access in the first controller launch.
Fix: touch the changed sources on the VM before the build, and run a full rebuild (touch every source of the CUDA backend) after a
change of a header struct; the sync script now copies with `-rlpgoDzc` (no times).

Runs that measured an old binary, all of the controller fusion, all discarded: (1) the first controller check (01:35 to 01:40: B was
the binary of the attention commit, timings identical to A), (2) its repetition (01:42 to 01:47), (3) the controller profile
(`TONA_IK_PROF=1`, B equal to A to 0.01 ms), (4) a third attempt with only three files touched crashed with the illegal memory access.
The numbers reported for the controller fusion are from the fifth attempt (01:58 to 02:04) after the full rebuild.
Other results were checked for this: the logits hash of the controller fusion in that run is equal to A, and its speed differs from A.

Check of the decode-attention result on a fresh binary (all sources of the CUDA backend touched, full rebuild; B = head 91d69103, binary
built 02:14:37, SHA-256 149148a8...; A = 42fc5070, binary of 23:31, SHA-256 2be51982...; ik_attn.h md5 873ca0cb...; quiet check ok before
and after): decode 512 depth 73.77 to 74.28 tok/s (+0.7 %), 4,096 70.73 to 71.52 (+1.1 %), 32,768 57.15 to 60.36 (+5.6 %), the same as
the first run (+0.6, +1.4, +5.7 %). The decode-attention number was therefore not a stale-binary result (its first run also differs from
A in speed while the logits are byte-identical, which a stale binary cannot do). The 32K logits of this head against 42fc5070 are
byte-identical (SHA-256 c010c838...), checked on the binary of this full rebuild.

Result (quiet check ok before 02:22 and after 02:24; prefill rate in tok/s of the last round, mean over the two GPUs, each BM ran once on
each GPU; 4,096-token prompt, head 91d69103):

| Pass width | BM 32 | BM 64 | Better | Margin |
|---|---|---|---|---|
| 256 | 1,083 | 978 | 32 | +10.6 % |
| 512 | 1,407 | 1,387 | 32 | +1.4 % |
| 768 | 1,513 | 1,538 | 64 | +1.7 % |
| 1,024 | 1,611 | 1,702 | 64 | +5.6 % |
| 1,536 | 1,666 | 1,794 | 64 | +7.7 % |
| 2,048 | 1,717 | 1,893 | 64 | +10.3 % |

The measured crossing lies between 512 and 768, exactly where the rule sits (64 from 768 tokens): no width is on the wrong side by more
than the 1 % of the plan. The rule stays; the 512-token gap does not come from the tile choice (BM 64 at 512 is 1.4 % slower).

## E4M3 K and V cache (experiment, off by default)

Plan (written before the run). Prior art: vLLM #70581 and #70582 (E4M3 KV cache for Inkling 2 on Ampere and Ada). Decode attention at 32K
depth reads 1.07 GB of F16 K and V per token (8 global visits, 134 MB each) and runs at about 66 % of the DRAM bandwidth; E4M3 bytes halve that.
Change: `TONA_IK_KV_FP8=1` stores the cache as E4M3 bytes (saturating round to nearest even, no scale: K is clipped to the L2 ball
and V is RMS-normalized, both of order 1), the readers (split-K decode kernel, tensor-core attention) convert to F16 in registers;
the cache buffers keep their size (half used). Lossy: rule 3. Check 1 (quality): `--nll-ab --width 2048 --nll-tail 512` on the code and
the shell text (offsets 0 and 1,024) and on the 32,768-token prompt, same binary with the switch off (A) and on (B), per-token -log p of
both arms (`TONA_NLL_DUMP`), paired difference B - A per arm with its 95 % interval; limit: upper end below 0.01 nats on every text.
Check 2 (speed): decode rate (`--time 128 --prefill 2048`) at 512, 4,096 and 32,768 tokens and prefill rate at 4,096 and 32,768, switch
off against on, AB/BA 4 rounds, one arm per GPU, same binary after a full rebuild. Expectation: quality difference of about 0.01 nats
or less (3 mantissa bits: about 2 % rms error per element, averaged over 128 dimensions and many keys), decode +10 % at 32K (-1.9 ms of
17.7 ms per token), +2 % at 4K, 0 at 512; prefill +0 to +2 % (the tensor-core attention loads K and V through registers instead of
asynchronous copies, which can cost as much as the bytes save). Active tooling: `TONA_IK_KV_FP8`, `TONA_NLL_DUMP`.

Result (quiet check ok before 02:47 and after 02:59; same binary, full rebuild, switch off = A, on = B, one arm per GPU swapped every
round). Check 1, quality, paired difference B - A of -log p per token (95 % interval, `--nll-ab --width 2048 --nll-tail 512`; code and shell:
four offsets each, 9,996 tokens; 32K: 8,191 tokens):

| Text | Arm | Mean d | 95 % interval | Mean abs d |
|---|---|---|---|---|
| Code | narrow | -0.00279 | [-0.00571, +0.00013] | 0.0503 |
| Code | wide | -0.00012 | [-0.00321, +0.00297] | 0.0499 |
| Shell | narrow | +0.00045 | [-0.00238, +0.00329] | 0.0501 |
| Shell | wide | +0.00269 | [-0.00008, +0.00546] | 0.0498 |
| 32K prompt | narrow | +0.00026 | [-0.00303, +0.00356] | 0.0734 |
| 32K prompt | wide | +0.00309 | [-0.00042, +0.00660] | 0.0735 |

Upper ends below 0.0066 nats: the quality limit (0.01) holds, though single tokens move by 0.05 to 0.07 nats on average.
Check 2, speed (mean of 4 rounds): decode 512 depth 74.17 to 73.93 tok/s (-0.3 %), 4,096 71.45 to 71.02 (-0.6 %), 32,768 60.31 to
59.48 (-1.4 %); prefill 4,096 1,889 to 1,876 (-0.7 %), 32,768 1,724 to 1,672 (-3.1 %). Expectation was +10 % decode at 32K: wrong.
Halving the bytes did not make the decode attention faster, so it is not limited by the amount of data read. Candidate cause, to be
tested: the cache is laid out [slot][kv head][dim], so the 256 bytes of one key of one head (128 with E4M3) sit 2 KiB apart and every
DRAM burst is used in small pieces; the time then follows the number of separate pieces, not the bytes. The E4M3 cache is not kept
(off by default, code removed again); the per-token NLL dump of `tona-ik-dump` (`TONA_NLL_DUMP`) stays.

## KV cache layout [kv head][slot][dim]

Plan (written before the run). Cause candidate from the E4M3 result: the K and V of one head and one key are 256 bytes, 2 KiB apart in the
layout [slot][kv head][dim]. Change: [kv head][slot][dim] (all layers; the ring rows per head are `ring_len`, the global ones `max_ctx`): the keys
of one head are contiguous, a 32-key tile of the tensor-core attention is one 8 KiB block, the decode kernel reads a stream. The arithmetic
does not change: the logits must be byte-identical (check 1, 4K and 32K, `TONA_DETERMINISTIC=1`, `--last 8`, against 42fc5070; the
tensor-core path by the wide-logits hash at 4K and the 32K prompt). The host format of `export_kv` and `import_kv` stays
[position][kv head][dim] (strided copies). Check 2: decode and prefill AB/BA, 4 rounds, one arm per GPU, after a full rebuild, depths 512,
4,096 and 32,768. Expectation: if the pieces were the cause, the attention at 32K goes from about 66 % towards 85 % of the bandwidth
(attention 4.5 to about 3.4 ms of 16.6 ms per token): decode +6 % at 32K, +1.5 % at 4K, 0 at 512; prefill +2 % at 32K (the tile loads become
contiguous), 0 at 4K (tolerance 2 points). If the gain is below 2 % at 32K the layout is not the cause (record, search the next one).
Active tooling: none.

Result (quiet check ok before 03:12 and after 03:25; full rebuild, binary built 03:02 UTC, SHA-256 3ee62613...; A = 42fc5070, B = head 91d69103
plus the layout; one arm per GPU, swapped every round). Check 1: narrow logits (`--last 8`) at 4,096 and 32,768 tokens byte-identical, wide logits
hash at 4,096 (4de89b6fac29acf1) and 32,768 tokens (398316899b841726) identical, `test_cuda_ik_attn` ok: the layout is bit-exact. Check 2
(mean of 4 rounds): decode 512 73.70 to 74.22 tok/s (+0.7 %), 4,096 70.47 to 71.49 (+1.4 %), 32,768 57.12 to 60.38 (+5.7 %); prefill 4,096
1,860 to 1,892 (+1.7 %), 32,768 1,704 to 1,730 (+1.6 %). These are the gains of the decode attention and the controller fusion that were
already measured (+0.6, +1.4, +5.7 % decode; +1.5 % prefill): the layout adds nothing, below the 2 % bar of the plan. The layout
was not the cause; it is not kept (code removed again).

Where this leaves the decode attention at depth (one place for the next search): K and V of 32K keys are read at about 66 % of the DRAM
bandwidth after four keys ahead; neither fewer bytes (E4M3: -1.4 %) nor contiguous rows (layout: 0 %) changed the time, so the kernel
is limited by something per key and not by the bytes: the per-key chain of a warp (5 shuffles for the dot, two exponentials and the
dependent update of m, s and o) and the 1,536 blocks of 4 warps per token. Untried: one lane per key with the dimensions in registers
(no shuffles, 4 keys in flight per lane), and fewer, longer splits per block. Both change the order of the sums and go through rule 3.

## Expert GEMM at 512 tokens: nsys of llama.cpp next to ours (plan)

Date 2026-12-01. Question: llama.cpp reaches 1,899.7 tok/s at a 512-token prefill against our 1,410 (0.74). It uses
MMQ (IQ weights to int8, mma). Our earlier estimate said an int8 expert GEMM gains little. Decision this serves: build
the int8 path or not. Scope: one profiled prefill of the same 512-token prompt (`ids512.txt`, one chunk) on each side,
RTX 5060 Ti VM, GPU 0, one run after the other (no overlap), `nsys profile --trace=cuda` and
`nsys stats --report cuda_gpu_kern_sum`. Ours: `tona-ik-dump --prefill 512` with `TONA_IK_GRAPH_OFF=1`. llama.cpp:
`llama-bench -p 512 -n 0 -r 1` b12828. Size: 1 run each is enough for a kernel-time table (kernel times of a
512-token pass vary by well under 2 % between repeated launches; the table is read as a ratio, not a rate).
Expectation: expert GEMM about 60 % of our pass (about 0.22 s of 0.36 s) and llama.cpp's MMQ time for the same experts
lower by the rate ratio or more; tolerance +-15 %. Active tooling: nsys (adds launch overhead, so rates are not
compared, only per-kernel GPU time), no TONA_IK_PROF.

### Result: expert GEMM and the rest of a 512-token pass, nsys, ours next to llama.cpp

Date 2026-12-01, RTX 5060 Ti VM, GPU 0, quiet check ok before and after. Ours: `tona-ik-dump --prefill 512` ran the
pass 5 times (225 = 5 x 45 instances of the largest expert kernel), so ours is divided by 5. llama.cpp b12828: 1 pass
(`llama-bench -p 512 -n 0 -r 1`, 1,912 tok/s). Kernel sum per pass: ours 366 ms (wall 363 ms at 1,410 tok/s),
llama.cpp 261 ms (wall 268 ms). The 105 ms gap splits as follows (ms per pass):

| Part | Ours | llama.cpp | Gap |
|---|---|---|---|
| Expert GEMM (7 weight types, same instance counts) | 176.3 | 123.5 | +52.8 |
| Dense GEMM (Q4/Q5/Q6_K, Q8_0 projections: `k_ik_gemm` / `mul_mat_q` x128) | 53.1 | 26.3 | +26.8 |
| Row/float GEMM (`k_ik_rowgemm`, controllers, router) / magma sgemm | 57.1 | 14.1 | +43.0 |
| Attention | 7.1 | 19.7 | -12.6 |
| Everything else | 72.5 | 77.7 | -5.2 |

Expert GEMM per instance and weight type (type id as in ggml; average over the instances of one pass):

| Type | Instances per pass | Ours ms | llama.cpp ms | Ours / llama.cpp |
|---|---|---|---|---|
| 20 (IQ4_NL) | 45 | 1.20 | 0.835 | 1.44 |
| 18 (IQ3_XXS) | 14 | 2.48 | 1.70 | 1.46 |
| 21 (IQ3_S) | 10 | 2.58 | 1.87 | 1.38 |
| 22 (IQ2_S) | 7 | 2.65 | 1.92 | 1.38 |
| 16 (IQ2_XXS) | 8 | 2.18 | 1.70 | 1.28 |
| 17 (IQ2_XS) | 6 | 2.48 | 1.77 | 1.40 |
| 19 (IQ1_S) | 3 | 2.55 | 1.92 | 1.33 |

Reading against the plan: expert GEMM is 48 % of our pass (plan: 60 %, tolerance +-15 %: inside the lower end), and
llama.cpp's MMQ is 1.28 to 1.46 times faster per expert GEMM at 512 tokens (plan: at least the rate ratio 1.35: inside).
The earlier estimate that an int8 expert GEMM gains little does not hold at this width: matching MMQ saves 53 ms of
363 (1,410 to about 1,650 tok/s, +17 %). The same table shows the larger finding: the dense and the float row GEMMs cost
70 ms more than llama.cpp's (a `k_ik_rowgemm<0,2>` instance takes 197 us for 512 x 4,608 x 64, about 10 times its
memory bound), and our attention is 12.6 ms faster. nsys adds launch overhead, so only the per-kernel GPU times are
compared.

Decision: build the int8 expert path for the 32-row tiles (pass widths below 768) as its own step, env-switched, with
the rule-3 check (activations quantised to int8 per 32 values as in MMQ change the numbers), and attack the float row
GEMMs first because they are the larger part of the gap (43 ms against 53 ms) and need no activation quantisation.

## Lever 1 of the 512-token gap: split-K for the float row GEMMs

Plan (written before the run, 2026-12-01). Source: the nsys table above: float row GEMMs cost 57.1 ms of a 363 ms 512-token pass
against 14.1 ms in llama.cpp. `k_ik_rowgemm<0,2>` (the controller down projection, 96 calls per pass, 197 us each) runs a
grid of 1 x 32 blocks on 36 SMs, each walking all 4,608 values of k with 4 warps per SM: latency bound, about 10 times its memory
bound (9.4 MB of activations). Change: a grid under about two blocks per SM is cut along k (2 to 8 parts of whole 64-value tiles
that divide k evenly, `blockIdx.z`), the parts go to a static device buffer and `k_ik_rowgemm_sum` adds them in a fixed order
(deterministic, but another summation order than before: rule 3). Same code for the controller down projection, the router and
the BF16 projections. Expectation: the controller down projection 197 to about 60 us per call (-13 ms of 19 ms per pass), the
other row GEMMs 0 to -30 %, together -15 to -25 ms per 512-token pass = +4 to +7 % prefill at 512 tokens, +1 to +3 % at 4K and
longer (the share of row GEMMs falls). Tolerance: +-50 % of the gain. Size: 4 AB/BA rounds as before (spread of one arm about 1 %,
gains of 2 % and more seen). Check: rule 3 as for the earlier float GEMM levers (`--nll-ab --width 2048 --nll-tail 512`, code and
shell at offsets 0 and 1,024 and the 32,768-token prompt, wide arm of the previous head A against wide arm of the new binary B,
`TONA_NLL_DUMP`, paired differences with the 95 % interval, limit: upper end below 0.01 nats). Active tooling: `TONA_NLL_DUMP`
for the check only. A = binary of head 8ca3c8c7 (saved on the VM before the change), B = the working tree.

Result (quiet check ok before 03:48 and after 03:55; A = binary of head 8ca3c8c7, B = split-K row GEMMs; AB/BA 4 rounds, one arm
per GPU swapped every round, median of the 3 timed rounds of one run; chunk 2,048, 512 for the short prompt):

| Prompt | A tok/s (4 runs) | B tok/s (4 runs) | Change |
|---|---|---|---|
| 512 tokens | 1,417 to 1,449, mean 1,431.5 | 1,480 to 1,503, mean 1,493.2 | +4.3 % |
| 4,096 | 1,876 to 1,915, mean 1,894.0 | 1,879 to 1,906, mean 1,893.8 | 0.0 % |
| 16,384 | 1,800 to 1,834, mean 1,816.7 | 1,802 to 1,829, mean 1,816.4 | 0.0 % |
| 32,768 | 1,716 to 1,746, mean 1,731.2 | 1,716 to 1,744, mean 1,729.5 | -0.1 % |

Rule 3 (wide arm of A against wide arm of B, `--nll-ab --width 2048 --nll-tail 512`, offsets 0 and 1,024, 5,118 tokens each): code
mean d -0.00034, 95 % [-0.00094, +0.00027]; shell mean d +0.00040, 95 % [-0.00041, +0.00121]; mean |d| 0.0022 and 0.0029. Limit 0.01:
pass. `test_cuda_ik_moe` ok.

Reading against the plan: the gain at 512 tokens (+4.3 %) is inside the expectation (+4 to +7 %); at 4K and longer the plan said +1 to
+3 % and the measurement is 0 (outside): with 2,048-token chunks the row GEMM grids already hold 128 or more blocks, so the split
does not trigger. The 512 pass is the only width below that. Kept: it costs nothing at the long widths and closes about 40 % of the 512
gap to the row GEMM share. The remaining row GEMM time (the BF16 projections of 362 us per call) is next in the nsys table.

## Lever 2 of the 512-token gap: taller or wider dense GEMM tiles (dropped)

Plan (2026-12-01). The nsys table puts the dense F16 GEMMs (`k_ik_gemm`, BM 128 x BN 64, Q4_K to Q6_K and Q8_0 weights) at 53.1 ms per
512-token pass against 26.3 ms for llama.cpp's int8 MMQ. At 512 tokens every weight tile is decoded 4 times (once per 128-token tile)
and each warp reloads the same weight fragments. Test: the shared-memory tile made dynamic (80 and 64 KiB) and `k_ik_gemm` run as
BM 256 x BN 64 (the warp tile grows to 64 x 64: 0.375 instead of 0.625 ldmatrix per mma, half the decodes) and as BM 128 x BN 128
(8 warps, the activation tile read once for twice the rows), on the model-size microbenchmark of `test_cuda_ik_gemm --bench`
(512 tokens x 2,304 rows x 2,304, one GPU, 20 launches). Expectation: +10 to +25 % on the dense GEMMs. Active tooling: none.

Result: the 128 x 64 tile reaches 36.8 (Q8_0), 40.3 (Q4_K), 30.0 (Q6_K) and 39.9 TFLOPS (IQ3_S). BM 256 x 64 reaches 26.0, 25.9, 23.8
and 26.9 TFLOPS (-30 %); BM 128 x 128 reaches 27.8, 30.6, 21.6 and 28.2 TFLOPS (-25 to -28 %). Both correct (worst error 4e-5 to
9e-5 of the sum of |terms|). Cause (read from the build, not measured further): one 64 to 80 KiB block per SM leaves 4 or 8 warps to hide
the latency of the weight loads that the decode waits for, where the 128 x 64 tile runs two blocks per SM. Dropped; the unfinished
ideas for this kernel: load the raw weight bytes two chunks ahead into registers so that the decode does not wait for global memory,
and 3 stages; both change nothing in the numbers. The int8 MMQ route is the only one that changes the arithmetic rate (int8 mma runs at
twice the F16 rate); it needs the activations in int8 (rule 3).

## Lever 3 of the 512-token gap: tensor-core row GEMM with split BF16 inputs

Plan (written before the run, 2026-12-01). After the split-K lever the nsys of the 512-token pass (this file, grids and per-call times)
shows the BF16 row GEMM `k_ik_rowgemm<1,1>` (grid 3 x 64, 48 calls per pass, 372.6 us each = 17.9 ms), the router `<0,1>` (121.5 us x 48 =
5.8 ms), the controller down projection `<0,2>` (72.3 us x 96 = 6.9 ms) and `<1,2>` (42.6 us x 64 = 2.7 ms): 33 ms of 345 ms, SIMT
with 9 shared-memory loads per 32 FMAs. Change (`TONA_IK_ROW_TC=1`, same binary): `k_ik_rowgemm_tc`, a 64-row x 64-token block, BF16
`mma.m16n8k16` with F32 sums; the F32 inputs are split into a high and a low BF16 part (x = xh + xl, the low part carries the 8 mantissa bits
the high one drops) and F32 weights likewise (3 mma per tile, BF16 weights are exact: 2 mma), so the products keep about 16 bits of the F32
operands. Numbers change (summation order and the 16-bit products): rule 3. Expectation: the 33 ms fall to about 10 ms (about 1/3 of the
memory bound is reachable: 9.4 MB of activations per call at 448 GB/s = 21 us against 372 us now), so +6 % prefill at 512 tokens
(23 ms of 345), +1 to +2 % at 4K and longer (the row GEMMs have a smaller share there); tolerance +-50 %. Check 1 (speed): AB/BA, 4 rounds,
same binary, switch 0 (A) against 1 (B), one arm per GPU swapped every round, prompts of 512, 4,096, 16,384 and 32,768 tokens. Check 2
(quality): `--nll-ab --width 2048 --nll-tail 512`, code and shell at offsets 0 and 1,024, wide arm A against wide arm B, paired difference
with its 95 % interval, limit: upper end below 0.01 nats. Active tooling: `TONA_IK_ROW_TC`, `TONA_NLL_DUMP` for check 2.

Results (quiet check ok before and after each run; B is the same binary with the switch on, one arm per GPU swapped every round, median of
3 timed rounds, 4 rounds; `test_cuda_ik_moe` extended with row GEMMs of 288, 32, 384 (1,100 tokens), 64 and 128 rows, bound relaxed from
1e-6 to 2e-6 of the sum of |terms| for the 16-bit-split products: worst 1.1e-6):

1. Tensor-core row GEMM for every matrix (x split in two BF16 parts), speed: 512 tokens +6.2 %, 4K +5.8 %, 16K +5.6 %, 32K +5.4 %. Rule 3
   (code and shell, 5,118 tokens each): mean d +0.204 (95 % [+0.180, +0.227]) and +0.134 ([+0.116, +0.152]): FAIL, limit 0.01.
2. Isolation (same text, offset 0, wide arm against the switch off; mean d / mean |d|): BF16 weights with 64 rows or fewer (per-head
   matrices, 64 calls per pass) +0.185 / 0.323; BF16 weights above 64 rows +0.0023 / 0.030; float weights -0.0005 / 0.030. A third BF16 part
   in x (24 bits, `ik_tc_put_x`) leaves the per-head failure unchanged (+0.18 with all matrices), so it is not the rounding of x: the
   small BF16 matrices are sensitive to something else the tensor core does differently (not identified; unit tests with random
   data pass at 1e-7). They stay on the SIMT kernel.
3. Kept: tensor cores for the float matrices (controller down projection, router) and the BF16 matrices above 64 rows, x split in
   three BF16 parts. Speed (A switch off, B on): 512 tokens 1,492.3 to 1,567.9 tok/s (+5.1 %), 4K 1,892.2 to 1,976.4 (+4.4 %), 16K 1,814.7 to
   1,892.9 (+4.3 %), 32K 1,729.6 to 1,800.3 (+4.1 %). Rule 3: code mean d +0.00269, 95 % [-0.00037, +0.00576]; shell +0.00147,
   [-0.00081, +0.00375]; mean |d| 0.034 and 0.029 (limit 0.01: pass; the interval is wider than for the earlier levers, 0.0006 to 0.0012,
   because the sums now run on 24-bit parts in another order). Expectation was +6 % at 512 and +1 to +2 % at 4K and longer: the gain
   at 512 is a little lower (the small matrices stay), the longer prompts gain more than expected (+4 %: the row GEMM share is
   larger than the nsys table of the 512 pass suggested).

## Cause of the small-matrix failure: a shared split-K buffer (found 2026-12-01)

Plan: the failure of the tensor-core row GEMM on the BF16 matrices of up to 64 rows (+0.19 nats, above) could not be rounding
(unit tests at 1e-7 to 1e-6 of the sum of |terms|, a third BF16 part in x changed nothing). Checks run: an element-wise sweep of
the tensor-core kernel against a double-precision reference on the shapes of a real pass (rows 24, 32, 64, 65, 128, 384; tokens 1, 63,
65, 528; d 64, 2,304, 4,608; with spikes of x of 1,000 times the rest), the shapes the forward calls (printed from the launcher:
BF16 d 2,304 with 24, 32 and 384 rows, float d 2,304 with 128 rows and d 4,608 with 64 rows, 528 tokens), and the streams of the
forward (`ik_visit.cu`: the K, V and gate matrices run on three side streams at the same time as the main stream).

Result: the kernel is right (all BF16 cases 1.5e-7 to 1.1e-6; the float cases are bounded by the two-part split of F32 weights,
7e-6 with spikes). The cause was the scratch of the split-K launches: one static device buffer for the partial sums, used by launches
on four streams at once, so the sums of two matrices overwrote each other. The split-K SIMT version committed earlier (e5668252)
had the same race (rule 3 of that lever passed by timing: its kernels were too short to overlap often). Fix: the partial sums go
to a buffer per stream (`IkRowShape::part`, 4 regions of 1 Mi floats, `IkForward::Impl::row_part`), a launch without one does not
split. With it the small BF16 matrices on the tensor cores move the output by +0.0026 nats (mean |d| 0.0365) against the SIMT
kernel (offset 0, code text), so all matrices run on the tensor cores and the SIMT row GEMM is removed. A second check showed that
the tensor core adds into its accumulator with truncation: each 64-value chunk is summed in a fresh accumulator and added with
rounding (error bound of the sweep fell from 4.5e-6 to under 1.1e-6 for BF16).

Final result, head against the binary of 8ca3c8c7 (before split-K and tensor-core row GEMM), AB/BA 4 rounds, one arm per GPU (run
before the second GPU was given to another job), median of 3 timed rounds, quiet check ok 05:56 and 06:04:

| Prompt | A tok/s (4 runs) | B tok/s (4 runs) | Change |
|---|---|---|---|
| 512 tokens | 1,418 to 1,453, mean 1,433.1 | 1,556 to 1,581, mean 1,570.9 | +9.6 % |
| 4,096 | 1,877 to 1,916, mean 1,894.6 | 1,963 to 1,996, mean 1,981.8 | +4.6 % |
| 16,384 | 1,801 to 1,837, mean 1,817.6 | 1,880 to 1,913, mean 1,898.3 | +4.4 % |
| 32,768 | 1,717 to 1,747, mean 1,732.0 | 1,788 to 1,820, mean 1,805.2 | +4.2 % |

Rule 3 (wide arm of A against wide arm of B, `--nll-ab --width 2048 --nll-tail 512`, offsets 0 and 1,024, 5,118 tokens per text, both arms
in turn on GPU 0): code mean d +0.00234, 95 % [-0.00057, +0.00524]; shell +0.00079, [-0.00158, +0.00315]; mean |d| 0.033 and 0.028;
limit 0.01: pass. `test_cuda_ik_moe` (row GEMM sweep, 165 checks) ok. The earlier rows of this section that report the split-K and
the first tensor-core result were measured with the shared buffer; the numbers of the table above supersede them.

Clean timing rerun (2026-12-01, after the coordinator's request): the speed table above ran with both GPUs busy at once (one arm each).
Rerun with one arm at a time on GPU 0, every arm under `flock /root/timing.lock`, order AB in odd and BA in even rounds, 4 rounds,
median of 3 timed rounds, same two binaries (8ca3c8c7 against the head 0dc499c8):

| Prompt | A tok/s (4 runs) | B tok/s (4 runs) | Change |
|---|---|---|---|
| 512 tokens | 1,440 to 1,453, mean 1,445.6 | 1,579 to 1,591, mean 1,585.3 | +9.7 % |
| 4,096 | 1,908 to 1,916, mean 1,912.4 | 1,995 to 2,004, mean 2,001.1 | +4.6 % |
| 16,384 | 1,831 to 1,836, mean 1,833.8 | 1,912 to 1,916, mean 1,913.7 | +4.4 % |
| 32,768 | 1,746 to 1,751, mean 1,747.8 | 1,814 to 1,822, mean 1,819.2 | +4.1 % |

The spread of one arm falls from about 2 % to 0.3 %. `quiet_check.py` says "do not measure" before (06:30) and after (06:53) because
another job holds 11.7 and 6.2 GiB of VRAM on the second GPU (another worker, scheduled on GPU 1 by the coordinator); GPU 0 was free
and the timing lock was held for every arm. The earlier numbers of this section (both GPUs busy) are superseded by this table.

## Where the time of the 32-row expert GEMM goes, and 128 weight rows per block

Ablation of `k_ik_gemm_split` (microbenchmark `test_cuda_ik_gemm --bench 4096`: 128 experts of 2,304 rows x 2,304, 4,096 pairs = one 512-token pass,
BM 32 BN 64, IQ2_XXS and Q8_0 weights; variants edit the kernel on the VM and make the result wrong; one GPU, the timing lock held for the
second series; 2026-12-01). Time per grouped GEMM, IQ2_XXS / Q8_0:

| Variant | IQ2_XXS ms | Q8_0 ms |
|---|---|---|
| kernel as it is | 2.532 | 3.170 |
| no mma | 2.146 (-15 %) | 2.957 (-7 %) |
| decode without the F16 conversion store | 2.446 (-3 %) | 3.112 (-2 %) |
| no weight load and no decode | 1.736 (-31 %) | 2.519 (-21 %) |
| no activation load (cp.async) | 2.048 (-19 %) | 2.743 (-13 %) |
| no epilogue (reduction and store) | 2.430 (-4 %) | 3.042 (-4 %) |

The parts overlap, so they do not add up; reading: even with no weight stream and no decode the kernel takes 1.74 ms (llama.cpp's whole
MMQ takes 1.7 ms for the same GEMM), the activation reads cost 19 % (each block re-reads the 147 KB activation tile of its task, 36 blocks per
task: 1.4 GB of L2 traffic per GEMM), the F16 conversion (what an int8 path would drop) costs 3 %, and the mma 15 %. The int8 expert path
would therefore take at most the conversion share and part of the mma share (about 10 to 15 % of this GEMM at best) while it adds one float
conversion per output and 16 values (the weights carry a scale per 16 values: 2.5 G conversions per pass at 16 per clock and SM, as
much as the whole GEMM). Decision: do not build the int8 path now; attack the activation reads and the serial chunk structure first.

Plan (written before the run): `k_ik_gemm_split<T, BN>` with BN = 128 (eight warps: warps 4 to 7 take the second 64 weight rows; the
four-warp sums per column are unchanged, so the numbers are identical to BN = 64). Switch `TONA_IK_BN32=128` (default 64). Expectation: the
activation share halves, expert GEMM -9 % (-16 ms of 176 ms per 512-token pass), prefill +4 % at 512 tokens, 0 from 768 tokens (those use
the 64-row tile); tolerance +-50 %. Check 1: unit test of `check_half<32, 128>`; check 2 (bit-exactness): wide hash of the 4K prompt
equal for BN 64 and 128; check 3 (speed): AB/BA, 4 rounds, same binary, one arm at a time on GPU 0 under the timing lock, 512-token prompt
and 4,096 (the 4K prompt runs 2,048-token chunks: no change expected, control). Active tooling: `TONA_IK_BN32`.

Result (2026-12-01, quiet check says do not measure because another job holds VRAM on the second GPU; GPU 0 free, timing lock held,
one arm at a time, order 64 / 128 in odd rounds and 128 / 64 in even rounds, 4 rounds, `TONA_IK_BN32` 64 against 128, same binary):

| Prompt | BN 64 tok/s (4 runs) | BN 128 tok/s (4 runs) | Change |
|---|---|---|---|
| 512 tokens | 1,613.0 to 1,613.1, mean 1,612.9 | 1,523.7 to 1,527.6, mean 1,524.8 | -5.5 % |
| 4,096 (chunks of 2,048, control) | 2,006.6 to 2,007.2 | 2,005.7 to 2,006.7 | 0.0 % |

Bit-exactness: wide logits hash `efdcc1bf1bc14625` for both widths (4,096 tokens, chunks of 512, `TONA_DETERMINISTIC=1`); unit test
`check_half<32, 128>` ok for all 13 types. The expectation (-9 % expert GEMM, +4 % prefill) is wrong in sign: halving the grid per task (18
instead of 36 blocks) and the 40 KiB of shared memory per block (24 KiB before: fewer blocks per SM) cost more than the saved activation
reads. Cause not measured further (no register or occupancy readout on the VM); the activation traffic of the 24 KiB tile stays the
largest single lever of the ablation above (19 %), with the one-lane-per-load structure of the chunk loop (a wait and a barrier every 64
values of k) the other. Dropped; the kernel change is not kept. Untried: a deeper cp.async pipeline (3 stages) and 128 values of k
per chunk at BN 64, which keep the block size and halve the barriers.

## Occupancy of the 32-row expert kernel: single-buffered weights, five blocks per SM

Cause of the BN 128 slowdown (ptxas and arithmetic, no counters: `ncu` is not available on the VM): BN 128 uses 122 registers and 40 KiB of shared
memory per block (256 threads), BN 64 uses 120 registers and 24 KiB (128 threads): both give 16 warps per SM (two blocks of eight against
four blocks of four), no spills. Per column the shared-memory traffic is the same, so only the activation reads shrink and they are
not on the critical path. What differs is the number of independent blocks per SM: a padding experiment on the BN 64 kernel (same code, a
dead-looking but read shared array added; `test_cuda_ik_gemm --bench 4096`, IQ2_XXS / Q8_0, GPU 0 under the lock) gives 2.53 / 3.18 ms at four
blocks per SM (24 KiB), 2.98 / 3.66 ms at three (32 KiB, +17 % time) and 3.70 / 4.54 ms at two (48 KiB, +46 %). Fewer, larger blocks hide the
barrier and load stalls worse; BN 128 went from four blocks to two. That completes the drop record of BN 128.

Plan (written before the run): more blocks per SM instead. The weights of a chunk are decoded into registers while the chunk before is
multiplied and stored to shared memory after a barrier, so one 8 KiB weight buffer is enough: 16 KiB per block (a: two 4 KiB buffers, w: 8 KiB),
`__launch_bounds__(128, 5)` for five blocks per SM (the limit of the 100 KiB per SM with 1 KiB reserved per block). Cost: a second barrier per chunk.
Same arithmetic: wide hash must be identical, the unit tests of all types pass. Expectation: from the padding trend (+17 % per lost block)
about -10 % on the 32-row expert GEMM (-17 ms of 176 ms per 512-token pass), prefill +3 to +4 % at 512 tokens, 0 at 4,096 (2,048-token chunks
use the 64-row tile); tolerance +-50 %. Check: AB/BA 4 rounds, one arm at a time on GPU 0 under the timing lock, binaries of the head 257d2d16 (A)
and the working tree (B), prompts of 512 and 4,096 tokens. Active tooling: none.

Result (quiet check "do not measure" before 07:33 and "warning" after 07:36 (another job's VRAM on GPU 1, as before); GPU 0 free, timing lock held,
one arm at a time, AB in odd and BA in even rounds, 4 rounds, median of 3 timed rounds):

| Prompt | A tok/s (4 runs) | B tok/s (4 runs) | Change |
|---|---|---|---|
| 512 tokens | 1,582 to 1,590, mean 1,586.8 | 1,617 to 1,627, mean 1,622.5 | +2.2 % |
| 4,096 (control, 2,048-token chunks) | 1,960 to 2,005, mean 1,990.9 | 1,995 to 2,003, mean 1,999.2 | +0.4 % (within the spread of A) |

Bit-exact: wide hash `efdcc1bf1bc14625` as before (4,096 tokens, chunks of 512, `TONA_DETERMINISTIC=1`); unit tests of all 13 types ok. Microbenchmark
(grouped, IQ2_XXS / Q8_0): 2.531 / 3.170 ms to 2.449 / 3.090 ms (-3.2 % / -2.5 %). The gain at 512 tokens (+2.2 %) is below the plan (+3 to +4 %), inside
the tolerance. Kept. Five blocks per SM is the limit with 16 KiB of shared memory; six need under 16,042 bytes (1 KiB of the 102,400 per SM is
reserved per block), i.e. a smaller tile.

## Single-buffered weights in the 64-row expert kernels (BM 64, widths from 768)

Plan (written before the run). Question: does the single-buffered weight tile that gave +2.2 % at 512 tokens also speed up the BM 64 / BN 128 kernel
that serves the 2,048-token chunks? Shared memory per block drops from 49,152 to 40,960 bytes (BN 128), 32,768 to 28,672 (BN 64); blocks per SM
from 2 to 2 (BN 128, 256 threads) and the register limit stays the same, so the gain would come from fewer stalls, not occupancy.
Unit tests and wide hash first (done: all types ok, hash `efdcc1bf1bc14625` identical, 4,096 tokens). Microbenchmark (grouped, 4,096 rows, before to after):
BM 64 BN 128 IQ2_XXS 2.607 to 2.348 ms (-9.9 %), Q8_0 3.097 to 2.898 ms (-6.4 %); BM 64 BN 64 2.784 to 2.356 and 3.256 to 2.892 ms.
Expectation: the expert GEMM is about 45 % of a 2,048-token chunk, so -8 % there gives +3 to +4 % at the 4,096-token prompt (tolerance +2 to +6 %), 0 at
512 tokens (control; it does not use the kernel). Scope: AB/BA, 4 rounds, prompts 512 and 4,096, one arm at a time on GPU 0 under the timing lock.
Decision: keep when the 4,096-token mean gains at least 2 % and the control stays within the spread. Size: 4 rounds x 2 prompts x 2 arms, about 12 minutes.

Result (AB/BA, 4 rounds, one arm at a time on GPU 0 under the timing lock; median of 3 timed rounds per run):

| Prompt | A (e98d239e) tok/s | B (single-buffered BM 64) tok/s | Change |
|---|---|---|---|
| 4,096 tokens (2,048-token chunks) | 2,004 (runs 2,003 to 2,005) | 2,154 (runs 2,154 to 2,155) | +7.5 % |
| 512 tokens (control) | 1,627 | 1,640 to 1,641 | +0.8 % (control does not use this kernel; the spread of the first rounds is 1,595 to 1,598 against 1,610 to 1,612) |

Above the plan (+3 to +4 %, tolerance up to +6 %): the kernel is more latency-bound at BM 64 than estimated. Bit-exact (hash `efdcc1bf1bc14625`). Kept.

Bit-exact check of the formatted head (829e5eaa), `TONA_DETERMINISTIC=1`, 4,096 tokens, `--wide-hash`: width 512 (32-row kernel) `efdcc1bf1bc14625`, unchanged; width 2048 (64-row kernel, the width the earlier check did not cover) `f4be8cadb567480b` for 257d2d16, e98d239e and the working tree alike. Unit tests of the grouped GEMM: no failures.

## 3-stage cp.async activations in the 32-row expert kernel

Plan (written before the run). Question: does fetching the activation tile two chunks ahead (three buffers) hide more latency in `k_ik_gemm_split`?
Cost: shared memory 16,384 to 20,480 bytes per block, which allows 4 blocks per SM instead of 5 (limit 19,456 bytes for five, 1 KiB reserved per block);
the occupancy section shows 5 to 4 blocks costs about 17 % when stalls are not hidden otherwise. Expectation: slower than the 2-stage kernel by 5 to 15 %
in the grouped microbenchmark (2.449 ms IQ2_XXS, 3.09 ms Q8_0) because the activation tile (4 KiB per chunk, L2 resident) is not the stall.
Test: unit tests, then the microbenchmark only; the end-to-end AB/BA runs only if the microbenchmark gains 2 % or more. Cost: 5 minutes.

Result (microbenchmark, grouped BM 32 BN 64, 4,096 rows, timing lock, GPU 0; unit tests: no failures): IQ2_XXS 2.449 to 2.548 ms (+4.0 %), Q8_0 3.090 to 3.198 ms (+3.5 %).
Slower, as expected, inside the plan's range only at the low end (plan: +5 to +15 %). Cause: the third activation buffer (4 KiB) pushes the block from 16,384 to
20,480 bytes of shared memory, past the 19,456 bytes that five blocks per SM allow, so four blocks fit. The fetch of the activations was not the stall (L2 resident,
fetched one chunk ahead already); the extra distance gains less than the lost block costs. No end-to-end run (decision rule: microbenchmark must gain 2 %).
Drop record: three-stage cp.async activations, `k_ik_gemm_split` at 128 threads, launch bounds (128, 4). Revisit only if the weight tile shrinks below
15 KiB in total (then three activation buffers fit five blocks).

## 128 columns of k per chunk in the 32-row expert kernel

Plan (written before the run). Question: do half as many barriers (two 64-wide sub-chunks per step, 128 k) and twice the loads in flight beat the
extra shared memory? Cost: shared memory 16,384 to 32,768 + 1 KiB reserved = 3 blocks per SM instead of 5, and two decoded fragments in registers at once
(launch bounds (128, 3)). The occupancy section measured 4 to 3 blocks at +17 % and 5 to 4 at about the size of the gain of single buffering, so the
expectation is slower by 10 to 25 % in the grouped microbenchmark (2.449 ms IQ2_XXS, 3.09 ms Q8_0). Test: unit tests and the microbenchmark only; end-to-end
only on a gain of 2 % or more. Size: 5 minutes.

Result (microbenchmark, grouped BM 32 BN 64, 4,096 rows, timing lock, GPU 0; unit tests: no failures): IQ2_XXS 2.449 to 2.608 ms (+6.5 %), Q8_0 3.090 to 3.359 ms (+8.7 %).
Slower, less than the plan's 10 to 25 %: halving the barriers recovers part of the occupancy loss (five to three blocks per SM). Decision rule (2 % gain) not met, no
end-to-end run. Drop record: 128 k columns per chunk at BN 64. Cause measured in the occupancy section (blocks per SM); the barrier saving is real but smaller than the loss.
Next lever (profiled bound): the weight decode itself, which the ablation put at the largest share (-31 % when removed); needs fewer registers per decoded fragment to
keep five blocks.

## Chunk width of the Inkling CUDA prefill: what is fixed today and the cost model (#185)

Today (read from `ik_backend.cu`): the chunk is chosen once at start, by `ik_choose_pass`: 2,048 if the requested context still fits with it (else 1,024,
else the smallest); `TONA_IK_PREFILL_CHUNK` forces it. The choice came from one measurement on a 4,096-token prompt (512 / 1,024 / 2,048 tokens). It does not
depend on the depth of the chunk, the card or a time budget.

Plan (written before the run). Question: do the cost t(T, d) = F + (p0 + a d) T of W77's HIP model and its physical bound for a hold on CUDA, on two
hardware classes (RTX 5060 Ti 16 GB, 448 GB/s; RTX 4090 24 GB, 1,008 GB/s; datasheet bandwidth)? Probe: new mode `tona-ik-dump --chunk-probe` times chunks of
128, 256, 512, 1,024 and 2,048 tokens after depths of about 0, 1,024, 4,096, 8,192, 16,384 and 24,000 positions (30 samples per round, 2 rounds, prompt of
32,768 tokens, the widest pass set to 2,048 with `TONA_IK_MAX_PASS`, no logits), then the least-squares fit of F, p0, a (same normal equations as `fit_chunk_cost`, done offline). Bound for a
(CUDA): the K and V of the global layers (`ik_kv_row_bytes`) are read once per block of 32 queries (`kIkTcQ`), so a_bound = kv_bytes_per_position / 32 /
bandwidth (HIP: 8 queries per tile). Expectation: F is the weight decode of the experts, about 5 to 15 ms per chunk at the 32-row tile and more at 64 rows
(tolerance a factor 2; source: the ablation, 2,048-token chunk about 0.95 s total at 2,150 tok/s means p0 around 0.4 ms); a within 1 to 4 times the bound as on HIP
(2.1 times). Timing arms under the VM-wide lock on GPU 0. Size: 60 chunks per card, about 4 minutes of GPU time per round.

## Prefill with and without cuBLASLt on CUDA (decision for the Windows release)

Plan (written before the run). Question: how much prefill and decode speed does cuBLASLt give the Coder (IQ1_M) and Inkling-2-Mini on CUDA, so that the Windows
release can decide whether to ship the cuBLASLt DLL? Without the library `engine/backend/cuda/cublaslt.h` does not load (`available()` is false) and the
prefill paths of the other models fall back (`prefill.h`, `nh_prefill.h`, `q4_prefill.h`).
Switch: there is none in the code (`TONA_CUDA_LT_CANON` only picks the algorithm rule). The library is in the default path (ldconfig), so an empty
`LD_LIBRARY_PATH` does not hide it. The arm without it preloads a shim (`LD_PRELOAD=nolt.so`, 10 lines of C, built on the VM, not in the repository) whose `dlopen`
returns null for any name containing `cublasLt`: the engine sees the library as not installed. Check: the arm prints the `available()` fallback behaviour; an
Inkling process is checked for loading the library at all (`IkForward` has its own tensor-core kernels; `cublaslt.h` is included only by the three headers above),
which would make the Inkling cells equal by construction.
Cells: model (Coder IQ1_M, Inkling-2-Mini IQ3_S) x prompt (4,096 and 16,384 tokens) x arm (cuBLASLt on, off) x 3 rounds, AB/BA by round, one arm at a time
(`tona-bolt-bench MODEL IDS --prompt N --gen 128 --ctx 18000 --prefill-rounds 1`, 2 prefills per process, the second (warm) one counts; decode is the width-1
line). Both cards: RTX 5060 Ti (under the timing lock) and RTX 4090. Rates named in every cell: prefill tok/s and decode tok/s of one sequence.
Expectation: Inkling 0 % (no cuBLASLt in its path); Coder prefill -5 to -25 % without the library (the dense GEMMs of the chunked prefill fall back to the
engine's own kernels; tolerance wide, no earlier number), decode 0 % (decode does not use it). Size: Coder 5060 Ti prefill about 650 tok/s (cold) so a 16K prompt
takes about 30 s, 2 prefills + decode 128 tokens ~ 90 s per process; 2 prompts x 2 arms x 3 rounds = 12 Coder processes = 18 min, Inkling 12 processes of
about 40 s = 8 min; per card about 26 min, both cards run in parallel on different VMs. Decision rule: ship the DLL if Coder prefill gains 10 % or more.
Smallest size that decides: 3 rounds because the spread of earlier AB runs is below 1 % (the decision threshold of 10 % is far above it).

Result of the chunk-cost probe (`tona-ik-dump --chunk-probe`, 2 rounds of 30 chunks, widths 128 to 2,048 at depths 0 to 25,920, no logits, quiet check ok before and
after on both cards; 5060 Ti under the timing lock, GPU 0; the 4090 alone on its VM; source and copy of the model have the same SHA-256, no pinned hash exists).
Least squares of ms = F + p0 T + a (d T), the normal equations of `fit_chunk_cost`, done offline (numpy). K and V of the global visits: 32,768 bytes per position
(8 global visits x 2 x 8 KV heads x 128 x 2 bytes, printed by the probe); one block of `kIkTcQ` = 32 queries shares a K/V tile, so
a_bound = 32,768 / 32 / bandwidth (datasheet).

| Card | F (ms) | p0 (ms per token) | a (ms per token per position) | a bound | fit / bound | rms residual | rounds agree (same chunk) |
|---|---|---|---|---|---|---|---|
| RTX 5060 Ti (448 GB/s) | 90.9 (90.3 / 91.5) | 0.4205 (0.4177 / 0.4234) | 3.16e-6 (3.37e-6 / 2.94e-6) | 2.29e-6 | 1.38 | 7 ms | mean 1.0 %, max 8.2 % |
| RTX 4090 (1,008 GB/s) | 78.2 (78.0 / 78.4) | 0.1452 (0.1438 / 0.1466) | 9.6e-7 (1.05e-6 / 8.8e-7) | 1.02e-6 | 0.95 | 12 ms | mean 0.7 %, max 4.4 % |

Values in brackets: round 1 / round 0. A chunk of 2,048 tokens takes 977 ms at depth 1,920 and 1,119 ms at depth 25,920 on the 5060 Ti (over the 1,000 ms slice
from about depth 7,400), but 393 to about 430 ms on the 4090. At depth 0 a 1,000 ms slice fits about 2,160 tokens on the 5060 Ti (1,820 at depth 25,000) and
about 6,300 on the 4090. The 4090 fit is at the bound (0.95: the L2 of the 4090 holds part of the K/V tiles), the 5060 Ti fit is 1.38 times it, closer than on
HIP (2.1 times). F is 78 to 91 ms on both cards although the weights are decoded at very different speeds: it is the decode of 128 experts per layer visit, a
bandwidth-and-ALU cost that does not scale with the card the way p0 does.

Plan for the CUDA chunk width (no PR yet): (1) the cost model and `chunk_time_cap` come from the shared header of W77 once it is committed as shared code
(`engine/model/chunk_width.h`, the attend tile as a parameter: 8 on HIP, 32 = `kIkTcQ` on CUDA); (2) `fit_chunk_cost` runs on the warm-up chunks of the CUDA backend
(the warm-up before the first request already runs the widest pass, `IkForward::warm`); (3) `ik_choose_pass` keeps the memory limit and the rule-3 cap (2,048
passes rule 3; wider chunks need their own paired NLL check), and the per-chunk width = `chunk_time_cap(cost, kPrefillYieldMs, step, cap, depth)`. Effect: on
the 5060 Ti the width falls from 2,048 to about 1,800 at depth 25,000 (a 100 ms shorter stall at the deepest chunks); on the 4090 a 4,096-token chunk (the cap of
rule 3 after a paired check) would fit the budget at every depth and 2,048 stays far under it. The gain is in latency to other conversations, not in speed.

## Wider prefill chunks on the RTX 4090 (3,072, 4,096 and 6,144 tokens)

Plan (written before the run). Question: does a wider chunk raise Inkling prefill on the 4090, where the time cap allows about 6,300 tokens? The fit
(F = 78.2 ms, p0 = 0.1452 ms per token, a = 9.6e-7) predicts the time per token t/T = F/T + p0 + a d: at depth 0, 2,048 tokens 0.1833 ms, 3,072 0.1707 (+7.4 % tok/s),
4,096 0.1643 (+11.6 %), 6,144 0.1579 (+16.1 %); the depth term adds a d (about 0.008 ms per token at a mean depth of 8,000 positions for a 16K prompt, 0.016 at 32K),
which dilutes the gain a little (4,096 vs 2,048 at 16K: about +10 %). Expectation with tolerance: +6 to +12 % at 4,096 tokens per chunk against 2,048 for 4K, 16K and
32K prompts (a 4K prompt is one chunk of 4,096 against two of 2,048, the limit case); the earlier measurement on the 5060 Ti (4,096 gained 0.4 % over 2,048, F = 91 ms,
p0 = 0.42 ms there) predicts a much smaller gain, +4 % by the fit, so a result below the fit would point at costs the fit does not have (larger attention scratch, the
cache of the activations of a wider pass).
Test: `tona-ik-dump --prefill W` (`TONA_IK_MAX_PASS` = W, no logits, whole prompt, three rounds per process) for W = 2,048 (baseline), 3,072, 4,096, 6,144 and prompts of
4,096, 16,384 and 32,768 tokens; two process rounds in opposite order (AB/BA), one arm at a time, the 4090 alone on its VM. `kIkWidestPass` is raised from 4,096 to 6,144
in the test build only (the switch clamps to it). Rule 3 (paired NLL of the wide path at those widths) follows only if the gain is 2 % or more. Size: 4 widths x 3 prompts x
2 process rounds x about 40 s = 16 minutes; smallest that decides, because the decision threshold (2 %) is far above the spread of the rounds (below 0.5 % on this card).

Result of the cuBLASLt cells (`tona-bolt-bench MODEL IDS --prompt N --gen 64 --ctx 18000 --prefill-rounds 1`: the second, warm prefill counts, decode is the width-1
line; A = library, B = `LD_PRELOAD` shim that makes `dlopen` of cublasLt fail; AB/BA by round; the 5060 Ti under the timing lock, the 4090 alone; quiet check ok before, on the
4090 a warning after, with host-steal stalls of the CPU experts in the Coder logs). Three rounds each; prefill and decode tok/s, rounds in order r1 / r2 / r3:

| Card, model, prompt | Prefill A | Prefill B | Decode A | Decode B |
|---|---|---|---|---|
| 4090, Coder, 4K | 1,386 / 1,524 / 1,512 | 333 / 324 / 333 | 30.8 / 34.2 / 43.3 | 61.7 / 60.5 / 61.0 |
| 4090, Coder, 16K | 1,332 / 1,332 / 1,330 | 275 / 275 / 275 | 18.4 / 39.9 / 37.5 | 51.0 / 51.3 / 51.2 |
| 4090, Inkling, 4K | 5,521 / 5,493 / 5,499 | 5,517 / 5,496 / 5,501 | 114.4 / 114.1 / 111.5 | 114.6 / 111.3 / 114.4 |
| 4090, Inkling, 16K | 5,335 / 5,321 / 5,317 | 5,331 / 5,320 / 5,321 | 108.9 / 108.8 / 108.8 | 108.6 / 108.6 / 108.8 |
| 5060 Ti, Coder, 4K | 663 / 663 / 662 | 108 / 108 / 108 | 33.7 / 33.7 / 33.6 | 39.2 / 39.3 / 39.3 |
| 5060 Ti, Coder, 16K | 565 / 566 / 566 | 92 / 92 / 92 | 26.4 / 26.5 / 26.4 | 30.1 / 30.1 / 30.1 |
| 5060 Ti, Inkling, 4K | 2,156 / 2,144 / 2,143 | 2,155 / 2,143 / 2,145 | 71.3 / 71.1 / 71.2 | 71.3 / 71.1 / 71.2 |
| 5060 Ti, Inkling, 16K | 2,052 / 2,046 / 2,045 | 2,048 / 2,046 / 2,043 | 65.9 / 65.8 / 65.8 | 65.9 / 65.4 / 65.8 |

Findings. (1) Coder prefill without the library is 4.3 to 4.8 times slower on the 4090 and 6.1 to 6.2 times on the 5060 Ti, because `prefill_chunk()` returns 0
without it and the batched prefill is off. (2) Inkling does not load the library (`LD_DEBUG` shows no load) and is equal in every cell. (3) The Coder decode differs by arm
(B higher by 16 % on the 5060 Ti, up to 2x on the 4090 where the rounds also differ among themselves): cuBLASLt is not used in decode, the difference comes from the state of the
expert cache after the prefill (CPU-computed experts per token) and, on the 4090, host steal. It is noted separately and not counted as a gain or loss of the library.
Decision: no cell is below 2 % of a loss, so the library stays until step 3 of [the replacement plan](2026-12-01-cublaslt-replacement.md) has its own kernels at the same speed.

Result of the wider-chunk test on the 4090 (`tona-ik-dump --prefill W`, `TONA_IK_MAX_PASS` = W, `kIkWidestPass` raised to 6,144 in the test build; tok/s of the warm rounds,
two process rounds in opposite order; the rounds agree within 0.5 %):

| Prompt | 2,048 | 3,072 | 4,096 | 6,144 |
|---|---|---|---|---|
| 4,096 tokens | 5,350 | 5,303 (-0.9 %) | 5,530 (+3.4 %) | 5,525 (+3.3 %, one chunk of 4,096) |
| 16,384 tokens | 5,175 | 5,237 (+1.2 %) | 5,340 (+3.2 %) | 5,378 (+3.9 %) |
| 32,768 tokens | 4,968 | 5,055 (+1.8 %) | 5,117 (+3.0 %) | 5,149 (+3.6 %) |

The fit predicted +10 % at 4,096 and +16 % at 6,144 (above, plan of this section). Measured: 4,096 against 2,048 saves 25 ms per chunk saved (4K: one chunk, 25 ms; 16K: 8 chunks to 4,
98 ms; 32K: 16 to 8, 192 ms), so the effective fixed cost per chunk between these widths is about 25 ms, not the 78 ms of the fit. Cause of the bias: the fit was made over widths 128 to
2,048, where the cost is not a straight line in T (a narrow chunk gives the expert tiles few tokens each, so the per-token cost p0 is higher at small T); the intercept F of the line
absorbs that and overstates the cost of one more chunk beyond 2,048. Consequences: the model t = F + (p0 + a d) T is good as a bound of the time of the chunks it was fitted on
(residual 7 to 12 ms) and wrong for the saving of wider chunks; a width rule that uses F to pick a wider chunk must fit over the widths it chooses between (samples at 2,048 and 4,096), or
use the time cap alone and take the measured gain as a separate rule-3-limited step. Rule 3 for 4,096 and 6,144 (paired NLL against 2,048) runs next; the commit that raises
`kIkWidestPass` (64a7ace9) stays out of any pull request until it passes.

Rule 3 for the chunk widths 4,096 and 6,144 (RTX 4090, `tona-ik-dump --nll-ab --width W --nll-tail 512`, `TONA_NLL_DUMP`, two segments of 24,576 tokens (the first and
the last 24,576 tokens of the 32,768-token prompt; 24,576 is a multiple of 2,048, 4,096 and 6,144), the last 512 positions of every chunk scored; the pairs are the
positions that the width W and the width 2,048 both score (block j of the 4,096 run is block 2j+1 of the 2,048 run, block j of the 6,144 run is block 3j+2): paired difference
of the negative log-likelihood per token, wide W minus wide 2,048, mean and 95 % interval of the mean):

| Width | pairs | mean d (nats) | 95 % interval | upper end against 0.01 |
|---|---|---|---|---|
| 4,096 | 6,142 | +0.00082 | -0.00146 to +0.00310 | pass |
| 6,144 | 4,094 | -0.00202 | -0.00478 to +0.00074 | pass |

Against the narrow arm (passes of 8 tokens) each width differs by +0.0002 to +0.0025 (4,096) and -0.0023 to -0.0005 (6,144) nats per segment, the size of the noise of the earlier
rule-3 runs. Rule 3 passes at 4,096 and 6,144; the mean absolute difference of single tokens is 0.04 nats (the sum order differs between cuts). The gain of these widths on the 4090
(+3.0 to +3.9 %) is therefore allowed; the width rule that uses it follows with the shared chunk-width header, so the commit that raises `kIkWidestPass` (64a7ace9) stays out of
any pull request until then.
