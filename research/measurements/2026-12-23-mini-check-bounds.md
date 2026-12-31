# Bounds of the mini model checks against the CPU oracle, 2026-12-23

Question: `tools/backend_mini_check.py` compares each mini model on a card with the CPU oracle in f32. The first
CUDA run was red on nearly every mini at a bound of 1e-3. Which part of the difference is the rounding that every
decode kernel applies (int8 activations, quantized KV), which part is a defect, and which bound follows?

Decision rule: where card against oracle is no larger than the rounded oracle against the exact oracle, the difference
is noise and the bound comes from that number. Where the card is clearly larger, it is a finding and a layer-wise
check with the card's own inputs finds the site.

## Test conditions

Accuracy counts only, no timing. The machine was not quiet (builds of this work ran beside the checks), which does not
change counts.

- CPU: AMD Ryzen 9 9950X (16 cores / 32 threads), GPU: AMD Radeon RX 9060 XT (gfx1200, 15.9 GiB), RAM 60.5 GiB
- Prompt: the first prompt of `mini_token_check.PROMPTS`, 297 steps, greedy on the exact oracle
- `tona-check --noise 1|forced`: exact oracle against the oracle with int8 activation rounding (`TONA_REF_Q8ACT`); with
  `forced` the second oracle runs the experts that the first chose (`RouteTape`, test code only)

## Exact oracle against rounded oracle, CPU

Top-1 of 297, worst relative deviation of the logits, worst |d| of the logits, max |d nll| of the greedy token.

| Model | Mode | Top-1 | Worst relative | Max \|d logit\| | Max \|d nll\| |
|---|---|---|---|---|---|
| Ministral | rounded, f32 KV | 279 | 4.02e-2 | 2.84 | 1.19 |
| Ministral | rounded, int8 KV | 268 | 4.69e-2 | 3.43 | 0.93 |
| Coder | free | 273 | 8.37e-2 | 3.08 | 0.84 |
| Coder | forced experts | 271 | 5.93e-2 | 1.96 | 0.67 |
| Coder (ties) | free | 274 | 8.93e-2 | 3.05 | 0.63 |
| Coder (ties) | forced experts | 276 | 4.40e-2 | 1.55 | 0.43 |
| Qwen4 | free | 257 | 1.54e-1 | 5.05 | 1.09 |
| Qwen4 | forced experts | 278 | 6.84e-2 | 2.15 | 0.60 |
| Qwen4 (ties) | free | 262 | 1.10e-1 | 3.93 | 0.93 |
| Qwen4 (ties) | forced experts | 276 | 3.90e-2 | 1.38 | 0.42 |
| Ornith | free | 221 | 6.13e-1 | 42.7 | 16.8 |
| Ornith | forced experts | 225 | 5.98e-1 | 42.7 | 11.3 |
| Bolt | free | 263 | 1.09 | 68.9 | 44.0 |
| Inkling | free | 6 | 1.90 | 56.5 | 49.7 |
| Inkling | forced experts | 237 | 5.62e-1 | 16.6 | 0.32 |
| Kolibri | free | 204 | 5.56e-1 | 37.6 | 21.3 |

Bolt and Kolibri have no router hook in the oracle (forced runs equal free runs). KV rounding is in the int8 row of
Ministral only; the Coder, Ornith, Qwen4, Bolt and Kolibri oracles do not read `TONA_REF_KV8`.

## Cards

| Model | Top-1 | Worst relative | CPU rounded oracle, same model |
|---|---|---|---|
| Ministral, HIP, f16 KV, 5 prompts | - | 5.36e-2 (|d| 3.82) | 4.02e-2 (|d| 2.84) |
| Ministral, CUDA, f16 KV | 278 | 4.7e-2 | 4.02e-2 |
| Coder, CUDA | 267 | 1.33e-1 | 8.37e-2 |
| Ornith, CUDA | 216 | 4.62e-1 | 6.13e-1 |
| Bolt, CUDA | 252 | 1.16 | 1.09 |
| Qwen4, CUDA | 259 | 1.24e-1 | 1.54e-1 |
| Coder (ties), CUDA | 268 | 7.96e-2 | 8.93e-2 |
| Qwen4 (ties), CUDA | 250 | 1.07e-1 | 1.10e-1 |

Reading: every card value is of the size of the oracle noise (Coder is 1.6 times the oracle; the two cards Ministral on
HIP and CUDA agree within 14%). The mini models amplify rounding: random weights, near-tie routers, looped trunks. The
bound of 1e-3 was set before any recorded run and does not describe these models.

## Inkling mini on HIP

Fast path (device routing, int8 inputs) against the oracle with the card's experts forced, 24 tokens, 432 expert
visits per run:

| Configuration | Flips | GPU vs exact | Rounded oracle vs exact | GPU vs rounded oracle |
|---|---|---|---|---|
| KV int4, prompt 1 | 59 | 0.360 | 0.321 | 0.379 |
| KV int4, prompt 2 | 43 | 0.343 | 0.382 | 0.503 |
| KV int8, prompt 1 | 46 | 0.423 | 0.411 | 0.400 |
| KV int8, prompt 2 | 48 | 0.330 | 0.379 | 0.376 |
| Slow path (host routing), prompt 1 | 3 | 1.53e-2 | 0.360 | 0.362 |

The fast path cannot carry a logits bound on this mini: the rounded oracle alone is 0.32 to 0.41 away from the exact
one with identical experts. The slow path (host routing, same kernels otherwise) follows the exact oracle at 1.5e-2.
Calibration over five prompts: 1.764e-2 (`INKLING_RESIDUAL["hip"]`), bound 2 x 1.764e-2 = 3.5e-2.

Faults on the slow path, logits relative to the exact oracle (clean 1.5e-2): 1% of the MoE output of layer 3 gives
4.6e-2, of layer 8 3.8e-2 (both above the bound); 3% gives 1.2e-1 and 1.0e-1. A wrong expert at one visit gives 1.6 and
19 decisive flips. On the fast path a 1% fault is invisible in the rounding noise, which is why the fast path has the
kernel test below.

Per-kernel test of the fast MoE chain (`test_gpu_inkling_moe`, random input, quantize, expert matvec, SiLU-gate with
int8 rounding, down, weighted combine; mini shape and the shape of Inkling-2-Mini; gate/up types 16, 18, 19 and down
types 20, 42): every stage agrees with a double-precision reference to 6e-8 to 1.4e-7 of the largest value; a 1% error
in one expert and a wrong expert in a combine slot show at 7e-3 to 3.3e-1. Input and activation rounding stays within
0.5 of a step.

Tap test bounds (slow path, forced routing, 24 tokens): per tensor 1e-2 of its largest value plus, with a quantized
KV cache, one grid step 1 / (2^bits - 1) for the projections and two steps behind the attention. `attn_out` worst:
f16 6.4e-3, int8 1.1e-2, int4 7.5e-2 against bounds 1e-2, 1.8e-2, 1.4e-1.

## Ministral layer by layer

`test_gpu_ministral3_layers`: each layer of the oracle runs on the residual that the card had before it, deviation =
2-norm of the difference over the 2-norm of the change the layer made. 64 tokens, six layers.

| Part | Result |
|---|---|
| Attention, clean | 2.6e-3 to 3.0e-3 of the layer's attention change |
| Attention, 1% injected in the same layer | 1.04e-2 to 1.06e-2 (caught, 3.5 times the clean value) |
| Gate, up, down of the feed-forward on the card's own inputs | 1.0e-7 to 1.9e-7 (f32 accumulation error of the dot products) |

A first reading of the whole-layer feed-forward share (difference of the layer output over the change the feed-forward
makes) gave 1.0e-2 to 1.2e-2 in every layer. That number contains the attention error of the same layer: the feed-forward
changes the residual less than the attention does, so the attention noise divided by the smaller change looks like 1e-2.
Taps after gate, up and down show the feed-forward itself is exact to the accumulation error, with the same oracle
activation rounding. The whole-layer number is printed by the test but not judged.

## Ministral prefill against decode

Mini, 198 positions, five runs per setting with identical results inside each: FP8 prefill on (the default) max
|d nll| 6.88, mean |d nll| 1.20, mean nll 37.960 prefill against 37.631 decode; `TONA_M3_FP8=0` max 1.30, mean |d| 0.294,
mean nll 37.664 against 37.631. The mini has random weights (nll about 37 per token), so FP8 is 3.2% of the nll there
and FP8 off 0.8%. The variable is `TONA_M3_FP8` (and `TONA_M3_FP8_OUT` for the output projections).

Real Ministral 3 14B Q4_K_M, repository text, the prompt prefilled in one call against the same tokens decoded one by
one, |d nll| per token:

| Text | Tokens | FP8 | Median | 95th pct | 99th pct | Max | Mean nll prefill / decode | Mean difference |
|---|---|---|---|---|---|---|---|---|
| Code | 2,869 | on | 6.4e-3 | 0.170 | 0.348 | 0.609 | 1.08509 / 1.08081 | +0.0043 |
| Code | 2,869 | off | 1.8e-3 | 5.7e-2 | 0.103 | 0.365 | 1.08053 / 1.08081 | -0.0003 |
| Prose | 2,530 | on | 3.0e-2 | 0.210 | 0.431 | 1.218 | 2.39795 / 2.39718 | +0.0008 |
| Prose | 2,530 | off | 9.1e-3 | 5.9e-2 | 0.105 | 0.446 | 2.39633 / 2.39718 | -0.0008 [-0.0021, +0.0004] |

The per-token noise of FP8 is 3.3% of the nll on code (1.1% with FP8 off), the same share as on the mini; its mean is
within the accepted band of `2026-12-05-hip-prefill-all-models-9060xt.md` (+0.00253, 95% interval [-0.00019, +0.00540]).
A bound on the maximum per-token difference (0.01 nat) cannot hold for FP8 prefill, so the prefill verdict of the mini
check is the interval of the mean difference over blocks of 64 tokens within 1% of the mean nll, with FP8 off for
Ministral.

Prose, 8,452 tokens (same card, wide prefill against the same tokens one by one): FP8 on mean +0.00090, 95% interval over
blocks of 64 tokens [-0.00141, +0.00327]; FP8 off mean -0.00026, [-0.00089, +0.00037].

Code, 7,338 tokens, 95% interval of the mean difference over blocks of 64 tokens: FP8 on mean +0.00275, [-0.00011,
+0.00578] (upper limit below 0.01, the accepted rule); FP8 off mean -0.00062, [-0.00138, +0.00015]. With only the output
projections in F16 (`TONA_M3_FP8_OUT=0`), code 2,869 tokens: mean +0.00342, [-0.00009, +0.00641], mean |d nll| 0.030
against 0.036 (all FP8) and 0.012 (FP8 off); prose 2,530 tokens: mean -0.00315, [-0.00706, +0.00082], mean |d nll|
0.047 against 0.061 and 0.018. The output projections carry about 17% of the per-token noise, not most of it.

Prefill speed, Ministral 3 14B Q4_K_M, 4,095 prompt tokens, warm rounds (prefill rate in tokens per second of the whole
prompt in one call, `tona-hip-bench`, one start): FP8 on 2,365 (2,366 / 2,362 / 2,365), FP8 off 1,653 (3 equal rounds).

Real Inkling-2-Mini (IQ3_S) on HIP, default settings (int4 KV, wide pass), the same method: code 3,380 tokens mean
-0.00260, 95% interval over blocks of 64 tokens [-0.01104, +0.00606]; prose 2,979 tokens mean +0.00038, [-0.00625,
+0.00648]. No one-sided shift. The Inkling mini shows prefill minus decode +4.23 [+1.28, +6.73] on the same card; the CPU
oracle alone (int8 rounding against exact, `tona-check --noise 1`, same prompt and positions) moves the mini by +5.78
[+2.38, +8.78] at a mean nll of 15.4, so that shift is the mini's amplification of rounding and the check gives it no
prefill verdict, by the rule that no verdict follows where the oracle alone moves the mean nll by more than the limit.

Wide pass (64 tokens in one prefill pass), layer by layer on the card's own inputs, oracle without activation rounding
(the wide pass takes F16 or FP8 inputs): FP8 off, attention clean 5.9e-4 to 1.0e-3, with 1% in the attention output 1.0e-2
(caught in all six layers, 10 times the clean value); FP8 on, clean 3.2e-2 to 5.2e-2, a 1% fault is not visible per
layer (that path is judged by the mean nll over real text).

FP8 path, faults of the card's own rows (test hook `set_fp8_fault`: the scale of one FP8 input row of the attention
projections multiplied by 2, or the row zeroed, in one layer at a time), attention deviation per layer, bound 2^-3
(one E4M3 step of the value) against the clean 3.2e-2 to 5.2e-2:

| Layer | Clean | Row scale x2 | Row skipped |
|---|---|---|---|
| 0 | 5.2e-2 | 0.67 | 0.70 |
| 1 | 4.1e-2 | 0.76 | 0.57 |
| 2 | 3.2e-2 | 0.45 | 0.49 |
| 3 | 4.1e-2 | 0.61 | 0.44 |
| 4 | 4.1e-2 | 0.59 | 0.70 |
| 5 | 3.7e-2 | 0.60 | 0.49 |

Every fault is 3.5 to 6 times the bound, every clean value is below it. A 1% error is not seen on this path.

## Granite Docling

Mini fixture, 440 decode steps plus a 300-token prefill with 20 decode steps, the build before and after the KV row
format change (`00ceb99f`), card runs: the dumped logits are byte-identical (118,272 bytes each, two runs per build).

## Hyper-connection weights of the Coder: eleven forms and the two-plane step

Question: where does the error of the Q8_0 hyper-connection weights (`hc8`) come from, and does a cheaper change than bf16
weights bring the paired loss below 0.01 nat? Method: the streams of the real Coder tapped on a 60-token prompt (every
third layer, 8 positions), the down+inject and the up product recomputed on the CPU against BF16 weights with float32
activations. Error is the relative L2 of the two outputs; the loss estimate assumed loss = 0.006 x (error ratio)^2.

| Form (weights, activations in blocks of 32) | Error | Ratio to hc8 | Predicted loss (nat) |
|---|---|---|---|
| Q8_0, one int8 plane (hc8) | 6.6e-3 | 1.00 | 0.0060 |
| Q8_0, exact | 3.9e-3 | 0.59 | 0.0021 |
| exact, one int8 plane | 5.3e-3 | 0.80 | 0.0038 |
| exact, one int8 plane per 16 | 4.1e-3 | 0.62 | 0.0023 |
| exact, one int8 plane per 8 | 3.0e-3 | 0.46 | 0.0013 |
| exact, two int8 planes | 2.0e-5 | 0.00 | 0 |
| Q8_0, one int8 plane per 16 | 5.7e-3 | 0.86 | 0.0044 |
| Q8_0, two int8 planes | 3.9e-3 | 0.59 | 0.0021 |
| 12-bit, one int8 plane | 5.3e-3 | 0.80 | 0.0038 |
| 10-bit, two int8 planes | 9.6e-4 | 0.15 | 0.0001 |
| 12-bit, two int8 planes | 2.4e-4 | 0.04 | 0 |

The rounding error of the weights alone: 5.6e-3 to 9.2e-3 over all 290 Coder tensors (median 6.4e-3), no outlier tensor.
Weights and activations carry about equal shares and add in quadrature, so the form that keeps the weight bytes and
rounds the activations twice (the Q8_0 weights with two planes) is the candidate.

Result (real Coder IQ1_M, 3,300 code tokens, 52 blocks of 64, both arms 84 expert slots, decode nll, bf16 minus form):

| Form | Cost against bf16 (nat) |
|---|---|
| hc8, one plane | +0.0071 [+0.0008, +0.0136] |
| Q8_0 weights, two planes | +0.0002 [-0.0052, +0.0054] |

The prediction held in direction and order: the error ratio is 0.59, the predicted loss falls from 0.0060 to 0.0021 and
the measured one from 0.0071 to 0.0002 (inside the interval of zero). The loss is not smaller than the square law
predicts; that the point estimate lies below the prediction is within the interval.

Kernel unit test (`test_gpu_hc_planes`, real `k_mega` with a test-only profile, Coder shapes, 1 to 4 tokens): activation
error 5.7e-3 (one plane) to 2.2e-5 (two planes); down product 6e-3 to 2.3e-5, inject rows 1.8e-2 to 4.7e-5, up product
with mix 1.2e-3 to 4.4e-6; the device output is within 1e-7 of float64 on the planes it wrote. This test is the proof
of the sign handling, not the instruction text: the planes use `V_DOT4_I32_IU8` with both NEG bits set (signed times
signed, sum into a signed 32-bit accumulator; AMD RDNA4 ISA reference guide, section 16.10 VOP3P instructions,
PDF p. 403, opcode 22; the instruction ignores the clamp bit, PDF p. 83). Four signed 8-bit products of at most 127 x
127 sum to at most 64,516 per instruction and cannot overflow.

Price (decode, width 1, ms per pass, four ABBA blocks on the loaded machine): median 23.84 (hc8) against 24.03 (two
planes), +0.8%; the block interval is wide because of one foreign outlier. Widths 2, 3 and 4 give 0 of 16 differing
positions against width 1.

### Price of the two planes on the real Coder

Decode, 92 slots, width 1, ms per pass, ABBA blocks on a quiet machine (hc8, planes, planes, hc8):

| Block | hc8 | Two planes | Planes slower by |
|---|---|---|---|
| 1 | 23.32, 23.26 | 23.55, 23.67 | +1.37% |
| 2 | 23.35, 23.30 | 23.45, 23.49 | +0.62% |

Mean +1.00% [-3.78, +5.78] over two blocks (t interval, 1 degree of freedom, t = 12.7). Two blocks cannot decide by
the interval. The decision rests on both blocks lying below 2% (+1.37% and +0.62%) with a spread below 0.4% inside a
block.
Widths 2, 3 and 4 give 0 differing positions against passes of one token. The earlier four blocks under foreign load
(median +0.8%) agree.

## Qwen4 mini on HIP: layer check and the real model

The layer check of the Qwen4 mini (random weights, 113 steps, the card's own residual forced into the oracle) gives a
median deviation of 1e-2 in every layer, where the Coder mini stays at 2e-7 in the linear layers. Causes ruled out, each
with its median after the change:

| Change | Worst median |
|---|---|
| none | 1.1e-2 |
| split tensors instead of merged ones | 1.1e-2 |
| router in BF16 | 1.1e-2 |
| every Q8_0 matrix as BF16 | 1.0e-2 |

Layer 1 falls from 6.3e-3 to 2.4e-3 and layer 5 from 1.1e-2 to 4.6e-3 with the Q8_0 matrices as BF16, so the rounding
of the matrix inputs explains about half of the first layers. The rest lies in the mini: the router gap (oracle, 76
steps of 12 layers, relative to the largest logit) is below 1e-2 in 27.5% of the cases (median 2.2e-2), so a rounding
difference flips expert picks, and random weights have no structure that damps a flip. A third implementation (llama.cpp on the CPU, F32 KV, split-tensor mini, 176 tokens) differs from the oracle by
a mean |d logit| of 0.33 (top-1 equal in 83%, KL 0.068), from the oracle with its Q8_0 activation rounding on by 0.36
(KL 0.070) and from the ggml-style rounding by 0.41 (KL 0.106). Two independent exact-ish implementations part by as much
as the card and the oracle do, so the sensitivity belongs to the mini and not to a defect of the card.

The real Qwen4-35B-A3B Q4_K_M matches the reference: hc8 against bf16 on 7,559 code tokens +0.0004 [-0.0040, +0.0050],
on 8,471 prose tokens +0.0009 [-0.0040, +0.0061]; the card against the CPU oracle on three stretches of 293 to 333 code
tokens (below 5 blocks each, no interval) lies within the noise of the oracle. The long pair passed, so the stretches need no verdict.
Decision: the mini of Qwen4 keeps its layer check as a record only; the model passes on the real weights.

## Prefill against decode on the real Coder

Real Coder IQ1_M, HIP, two planes as shipped, `TONA_DETERMINISTIC=1`, prefill in passes of random cuts, the same card
decoding the same tokens; mean nll difference prefill minus decode, 95% interval over blocks of 64 tokens:

| Tokens | Blocks | Prefill minus decode (nat) | Decision |
|---|---|---|---|
| 3,300 code | 52 | +0.0052 [-0.0020, +0.0128] | not decided (upper end above 0.01) |
| 7,559 code | 118 | +0.0029 [-0.0026, +0.0084] | passes (upper end below 0.01) |

The 3,300-token run set the length of the second: block sd 0.027, so 121 blocks give half width 0.0048, enough for an
upper end below 0.01 at a mean of 0.005. The prefill takes the same Q8_0 hyper-connection weights as the decode with
float16 activations; the decode with two planes now has the same activations to 2e-5 (one plane: 5.3e-3), so the two
paths are closer than before the planes.

The Coder mini gives +0.240 [+0.140, +0.313] on a mean nll of 19.3 (limit 1% = 0.193), and +0.364 [+0.209, +0.610] with
the hyper-connection weights in bf16, so the planes are not its cause (hd_all 1024 is below the 2048 of the fast path).
The recorded upper end 0.313 is the floor of the mini's rule (2 x recorded = 0.626): the mini's random weights amplify
the 8-bit prefill rounding, the real model stays 0.0084 below its limit.

### Does the prefill check find a prefill-only fault

Scratch hook (not committed): the softmax scale of the prefill attention times a factor, decode untouched. Coder mini,
rule with the floor (limit 0.626 nat):

| Factor | Prefill minus decode (nat) | Verdict |
|---|---|---|
| 1 (none) | +0.240 [+0.140, +0.313] | pass |
| 1.01 | +0.227 [+0.140, +0.293] | pass |
| 1.1 | +0.236 [+0.068, +0.343] | pass |
| 2 | +0.434 [-0.236, +1.044] | red |
| 4 | +1.172 [-0.472, +2.921] | red |

Real Coder, 3,300 tokens, factor 1.1: +0.0059 [-0.0043, +0.0161] against +0.0052 [-0.0020, +0.0128] without the fault,
so the interval of the mean nll does not turn red there either. The per-token deviation moves, though: median
2.7e-3 to 3.7e-3, 95th percentile 0.435 to 0.562. The mean-nll rule therefore finds gross prefill faults (a factor of 2
or more on the mini) and misses a 10% error in one term; a bound on the per-token deviation of the real model would
catch it and is not recorded yet.

## Layer checks of Ornith and Bolt on the card

`tona-check --layers` (the oracle starts every layer from the card's residual of that layer, `TONA_TAP_OUT`) now runs on
Ornith and Bolt. The first Ornith run read about 1.0 in every layer because the oracle ignored `forced_residual` and the
card taps twice per layer; the oracle takes it now, the check takes the last of the slots of each layer. Median
deviation per layer on the mini models, bound sqrt(256) x 2^-24 = 9.5e-7:

| Model | Layer kind | Layers | Median |
|---|---|---|---|
| Ornith | DeltaNet | 1, 2, 4, 5, 6 | 2.5e-7 to 2.8e-7 |
| Ornith | attention | 3, 7 | 8.4e-3, 7.8e-3 |
| Bolt | Mamba-2 | 2, 5, 7 | 4.0e-7, 5.9e-7, 4.7e-7 |
| Bolt | expert block | 1, 3, 6 | 1.9e-3, 2.2e-3, 2.4e-3 |
| Bolt | attention | 4 | 7.5e-3 |
| Coder | linear mixer | 8 layers | at most 3.1e-7 |
| Coder | QSA | 3 layers | 9.4e-3, 1.1e-2, 9.3e-3 |

A 1% fault in one linear mixer reads 9.5e-3 on Ornith (layer 5), 9.9e-3 on Bolt (layer 5) and 1.1e-2 on the Coder
(layer 6), four orders above the bound. The attention layers of all three read about 1e-2 on the mini; with the oracle rounding its KV rows as well
(`TONA_LAYERS_KV8=1`) Ornith falls from 8.4e-3 to 5.4e-3, so the KV rounding is part of it and the rest is not measured.
The real models pass their nll checks; the attention layers keep no bound.

## Decisions

- Bounds of the mini checks come from the recorded residual of a healthy build times two, not from a fixed 1e-3.
- Router models are checked on the slow path with the experts of the card forced onto the oracle; the fast path is
  checked per kernel.
- Ministral needs the layer-wise test beside the logits bound: the recorded residual (5.36e-2) is above the effect of a
  1% fault (1.1e-2 to 5.1e-2). The layer-wise test judges the attention (1% fault caught) and the three feed-forward
  projections (accumulation error).
- Prefill against decode on a mini: for the models with a prefill layer check (Coder, Ornith, Bolt, Qwen4 and the two
  minis with ties) that check is the verdict and the free-running interval is only printed. The recorded floor of 0.626
  nat for the Coder is gone: the table above shows that a 10% fault of the attention scale passes under it, while the
  layer check lifts the attention layers by more than 1.3 times on all four minis tried (Coder, Qwen4, both with ties).
- Qwen4 on HIP has no layer verdict for decode: its decode rounds the activations to int8 in every layer (1.1e-2 relative
  in linear layers too). The widths run and the likelihood interval of the real model cover it.
