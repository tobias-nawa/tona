# 76: Inkling-2-Mini in Tona: architecture, mapping, plan (2026-11-29)

Scope: Phase A of issue #49. Read-only research and arithmetic; nothing was run on the GPU, no speed was measured.
Marks: [V] read in the source named, [E] estimate with its derivation, [K] not re-checked.

## Summary

| Question | Answer |
|---|---|
| What is it | 24 stored layers, 48 layer visits per token, 128 experts (8 used, no shared expert), 20 sliding-window and 4 global attention layers, no RoPE, attention residuals over 6-layer blocks, short convolutions, a loop with learned message gates [V] |
| Does it fit 16 GB | Yes: 9.77 GiB of weights on the GPU, 0.88 GiB BF16 embedding in RAM [V GGUF directory]. KV for the global layers decides the context: about 73K tokens at f16, 146K at int8 [E] |
| Decode ceiling at 315 GB/s | 109 passes/s from weight bytes alone (2.89 GB per token), 99 at 4K context, 76 at 32K context (f16 KV) [E]. The 130 tok/s of the model record was too high: it assumed 3.5 bit everywhere |
| What is new for Tona | Short convolutions, relative-position bias attention with sink, L2 clipping, log-scaled positions, depth attention over blocks, loop controllers, SITU activation, fused gate-up experts, IQ1_S and IQ2_XS kernels, tokenizer `inkling2`, chat family, per-visit KV and state |
| Reference for the check | llama.cpp `inkling2_loop` (merged in master); no second implementation is needed [V] |

## 1. Sources

| Source | Mark | Used for |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` `config.json`, `model.safetensors.index.json`, `README.md`, `chat_template.jinja`, `generation_config.json` | [V] | hyperparameters, tensor names, sampling, chat format |
| Vendor blog `thinkingmachines.ai/news/inkling-2-mini` | [V] | loop design, attention residuals, expert pruning |
| llama.cpp `src/models/inkling2.cpp`, `inkling2-loop.cpp`, `conversion/inkling2.py`, `llama-graph.cpp` (last changed by #33186) | [V] | the exact graph (read, not run) |
| `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` IQ3_S, header and tensor directory read with `tools/gguf_info.py` | [V] | tensor list, quant types, sizes |

Files: `<repo>/work/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, 11,425,259,648 bytes, SHA-256
`8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb` (equals the repository's file list). The mmproj is
not downloaded (text only).

Licence: both repositories have no licence file. The cards and the GGUF header name Apache-2.0 and link the text of
Apache-2.0; a Model Acceptable Use Policy is linked and applies. The policy text is not read. Nothing from the
repositories was executed.

llama.cpp state (GitHub, 2026-11-29): the architecture is merged. #32217 (Inkling 2 text and vision), #32694 (Inkling 2 Mini),
#32704 (shared loop slots after the scale pass), #32855, #32940, #32948, #33053, #33060 (CUDA fusions), #33062 (NVFP4
pass-through), #33186 (tau after the embedding), #32218 and #33073 (DSpark drafters) are merged. Still open and not needed
for the reference: #32695 (a second looped-arch patch), #32268 (per-expert NVFP4 scales, embedding norm for tokens only,
chat parser), #33198, #33058, #32777, #33130 (placement and cache of looped layers).

Reference pin for the logit check: release b12828 (commit 2881150433e3, 2026-11-28), the first release with #33186. It is
a yardstick built under `work/`, not a dependency of the product build.

## 2. Architecture

All dimensions from `config.json` and the GGUF header [V]. `d` = 2304, vocabulary 201,024 padded (200,058 real), 24 stored
layers, hidden 2304, per layer 24 Q heads, 8 KV heads, head dim 128, expert width 1152, 128 experts, 8 used.

| Part | What it does |
|---|---|
| Layer pattern | `sliding_window_pattern`: layers 5, 11, 17, 23 are global, the other 20 use a window of 1024. Positions come from a bias, not from RoPE (`rope.dimension_count` 0) |
| Embedding | `token_embd` BF16, then an RMS norm with weight (`token_embd_norm`) for token rows only, not for image rows |
| Loop | Layers 0-5 (prelude) run once, layers 6-17 (core) run 3 times, layers 18-23 once: 6 + 36 + 6 = 48 visits. Every pass starts from the prelude output. Passes 2 and 3 get a message: a depth-attention mix of the previous pass's block states and output, queried by `loop_msg_query` [V] |
| Controller | Four per core layer (inputs of Q, K, V and the FFN): `out = cur - tanh(forget) * cur + tanh(gain) * message`, where gate = down(rmsnorm([cur; message])), down is 4608 to 64 (F32), gain and forget are 64 to 2304 (F32). Only in passes 2 and 3 |
| Weights and state | Weights belong to the physical layer; every visit has its own KV cache and convolution state (llama.cpp: 48 cache slots) |
| Depth attention ("attention residuals", arXiv 2603.15031 as cited by the vendor) | Blocks of 6 visits. At the first visit of a block the layer input is pushed to a list. Before attention (SWA: one mix, global: three, one each for Q, K, V) and before the MoE (and at the output) the layer input and all listed block states are RMS-normed (no weight), scored against a learned query (`attn_res_query`, `ffn_res_query`, `output_res_query`), softmax with scale 1/sqrt(d), weighted sum |
| Attention input | SWA layers: one `attn_norm`. Global layers: separate `q/k/v_inp_norm` and input-dependent convolution taps (`attn_k_conv_proj`, `attn_v_conv_proj`: 2304 to 4 x 8 heads) |
| Attention | Q, K, V projections (GQA 24/8, scale 1/sqrt(128)); K and V pass a causal depthwise convolution (4 taps, residual, scaled by 1/sqrt(taps+1); global layers add per-head dynamic taps, scale 1/sqrt(2 taps+1)); Q and K are L2-clipped to norm 22.63 (Q with a per-channel scale), V is RMS-normed without weight |
| Position bias | `R = clip8(attn_rel x)` per head, 16 values; logit bias = `R . attn_rel_bias[:, distance]`, a 16 x 1024 F32 table per layer, distance clamped to 1024 (the clamped row is zero). Global layers multiply Q and R by `tau = 1 + 0.1 ln(max(1, (pos+1)/8192))` |
| Sink | `attn_sink_proj` gives a per-query, per-head logit; the softmax denominator gets `exp(sink)` and no value (equal to a zero-valued extra key) |
| Output | `attn * sigmoid(attn_gate x)`, then `attn_output`, then a convolution (kernel 4, residual) over the output; added to the residual stream except at the first visit of a block (the block state is the pushed input) |
| MoE | Router F32 `[2304, 128]`, sigmoid scores, bias (`exp_probs_b`) for the choice only, weights normalized (eps 1e-20), times 8.0; no shared expert. Fused `gate_up` tensor (gate rows then up rows, 2 x 1152). Activation SITU: `4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)`. Then a convolution over the MoE output (kernel 4, residual) |
| Output | Depth mix, RMS norm with weight, LM head Q5_K, `30 tanh(x/30)`, first 200,058 logits |
| Vision | ViT with 23 layers, hidden 1024, patch merge, projector 4096; `mmproj` GGUF 0.64 GB. Out of scope until a later ticket |
| Drafter | DSpark: 3 layers, block size 8, target features from visits 5, 23, 41, 48; GGUF 0.40 GB (Q8_0). Out of scope until a later ticket |
| Chat | Tokens `<|message_user|>`, `<|content_text|>`, `<|end_message|>`; thinking in `<|content_thinking|>`; a system message `Thinking effort level: <0..0.99>` (default 0.9); tools as `tool_declare<|content_xml|>` JSON; calls as `<|message_model|>NAME<|content_invoke_tool_json|>{...}`; images as `<|content_image|>`. Sampling in the GGUF: temperature 1.0, top-k 50, top-p 1.0, min-p 0. EOS 200006 |
| Tokenizer | GPT-2 BPE with 424,413 merges, pre-type `inkling2` = llama.cpp `GPT4O` regex with `ignore_merges` |

Quantization of the IQ3_S file [V, directory]: the types vary per tensor and per layer (the search assigns them).

| Tensor | Types in the file |
|---|---|
| `ffn_gate_up_exps` (4.86 GiB) | IQ1_S (layers 0-2), IQ2_XXS (3-5, 7, 18, 19), IQ2_XS (12, 14), IQ2_S (6, 16, 23), IQ3_XXS (8, 11, 13, 17, 20, 22), IQ3_S (9, 10, 15, 21) |
| `ffn_down_exps` (4.00 GiB) | IQ4_NL (21 layers), Q2_0 (layers 0, 1, 3) |
| attention projections | Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, mixed per layer |
| `output` | Q5_K (0.30 GiB); `token_embd` BF16 (0.88 GiB, host) |
| small tensors | F32 or BF16 (`attn_rel` BF16, loop controllers F32: 217 MiB in total) |

## 3. Mapping onto Tona

Tona has one model module per architecture, one HIP arch directory per architecture, no switch in existing paths
([model-architectures](../docs/architecture/model-architectures.md)). Inkling gets `engine/model/inkling2_loop.*` and
`engine/gpu/arch/inkling2_loop/`.

| Block | Status | Note |
|---|---|---|
| GGUF reader, binder, `MoeWeights` (router, bias, no shared) | exists | `gate_up` is one tensor: bind it as gate and up by row offset; expert layout per tensor is new for the binder |
| Quant kernels IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0, Q4_K, Q5_K, Q6_K, Q8_0, BF16 | exists | dequantization supports them all except the two below |
| IQ1_S, IQ2_XS | **new** | in the file's type table only (`gguf.cpp`), no dequantization, no CPU expert row function, no GPU matvec or GEMM. Needed for 5 expert tensors (layers 0-2, 12, 14) |
| MoE routing: sigmoid, bias for the choice, normalized, scale | exists (Bolt) | scale 8.0 and eps 1e-20 are parameters; router F32 |
| SITU activation | **new** | an activation policy of the MoE op; also in the prefill path |
| GQA attention over the KV | partly | Bolt has head dim 128; new: no RoPE, per-(query, distance) bias lookup, per-query sink, window 1024 on 20 layers (ring cache), Q/K/R clipping, tau, output gate |
| Full attention at long context | partly | Ornith and Bolt have it; N2 check at 262,144 positions applies to the 4 global layers (8 slots) |
| Short convolution (K, V, attention output, MoE output) | **new** | depthwise, 4 taps, residual; state is the last 3 inputs per channel; dynamic taps on global layers |
| Depth attention (block mix) | **new** | up to 9 normalized states, one query per use; small, but 3 uses in global layers and one per MoE |
| Loop controller | **new** | F32 matvecs 4608 to 64 and 64 to 2304 (twice), tanh, per core layer and pass |
| Final logit soft cap, padded vocabulary | **new** | trivial in the head epilogue; output rows beyond 200,058 are skipped |
| Embedding norm on the host row | **new** | the embedding stays in RAM; the norm is applied on the host (one row per token) |
| Multi-visit program | **new** | the builder's layer loops are data; a visit list (layer, pass, slot) with weights per physical layer and KV, convolution state and block states per slot |
| Speculative commit | **new** | commit(m) must roll back the convolution history (3 inputs per channel and slot) and the block-state list; store the last 8 inputs per slot |
| Tokenizer `inkling2`, chat family, tool parser | **new** | `tokenizer.cpp` knows `qwen35` and `pixtral`; N6 gates apply |
| DSpark drafter, vision tower | later | separate tickets |

## 4. Memory plan, 16 GB

| Item | Size | Mark |
|---|---|---|
| Weights on the GPU (all tensors except the embedding) | 9.77 GiB (10.49 GB) | [V] directory sum |
| Embedding BF16 (host RAM) | 0.88 GiB | [V] |
| Budget (16 GB, desktop 1.4 GB, reserve 1.0 GB) | 13.6 GB, 3.1 GB left after weights | [K] `docs/hardware/README.md` |
| Local KV, 40 slots x 1024 x 4096 B (f16) | 0.17 GB per sequence | [E] |
| Convolution state, 48 slots x 6656 channels x 3 x 4 B | 3.8 MB | [E] |
| Global KV, 8 slots (visits of layers 5, 23, and 11, 17 each three times), K and V, 8 x 128 | 32 KiB per token at f16, 16 KiB at int8 | [E] |
| Program buffers, scratch, mixes | assumed 0.5 GB; the real value comes from the first program | [E] |
| Left for global KV | about 2.4 GB: 73K tokens at f16, 146K at int8 | [E] |

1M context (the native one) needs 16 GiB at int8; it is not reachable on this class. The KV could spill to RAM like
the experts of the other models; that is a later decision, not part of Phase B.

Per-visit KV is mandatory: llama.cpp keeps a cache per visit and no reuse across passes is valid, because the inputs of the
passes differ (messages) [V].

## 5. Expected rates

Method: `docs/hardware/README.md`, "How the files estimate". Bytes per token from the GGUF directory: every visit reads its
layer's attention, controller and router weights, 8/128 of its expert tensors (the expert sizes per layer differ: 218 to
461 MiB), plus the LM head and the 216 MiB of F32 controllers in passes 2 and 3. Experts of different visits are
different (inputs differ), so no reuse across passes is assumed.

| Term | Bytes per token |
|---|---|
| Attention, router, small tensors (48 visits) | 1.10 GB |
| Experts (48 visits x 8/128) | 1.25 GB |
| Loop controllers (passes 2 and 3) | 0.23 GB |
| LM head Q5_K | 0.32 GB |
| Weights in total | **2.89 GB** |
| Local KV read (40 slots, window full) | 0.17 GB |

| Context | KV | Bytes per pass | Passes/s at 315 GB/s |
|---|---|---|---|
| short (under 1K) | any | 2.89 GB | 109 [E] |
| 4K | f16 | 3.19 GB | 99 [E] |
| 32K | f16 / int8 | 4.13 / 3.60 GB | 76 / 88 [E] |
| 128K | f16 / int8 | 7.36 / 5.20 GB | 43 / 61 [E] |

Decode tok/s = passes/s x factor. The reference calibration for the Coder is 0.58 and includes MTP acceptance
(`docs/hardware/README.md`, step 5), so it does not transfer. Without a drafter I expect **65 to 90 tok/s decode at 4K
context** (factor 0.65 to 0.9 of the 99 passes/s) [E, unmeasured]. The upper end needs the many small ops (48 visits,
about 25 ops each) to cost under 1 ms in total beyond the bandwidth time; the lower end is a megakernel with the Coder's
barrier cost. With DSpark (block size 8) the number is unknown until acceptance is measured. Prefill is compute-bound
(all experts resident, no streaming); not estimated here, the first block measurements of Phase B set it. The vendor
numbers for quality are vendor claims and are not repeated.

## 6. Order of work (Phase B, after the go)

1. Model module `inkling2_loop` with binder and shape checks, a synthetic mini-model generator for the unit tests, registry
   entry (refused by every backend until the kernels exist).
2. IQ1_S and IQ2_XS: dequantization against ggml (bit-exact test), CPU expert row functions.
3. Tokenizer `inkling2` and chat family (N6: `tests/tokenizer_vs_llamacpp.py`, `tests/chat_vs_jinja.py`).
4. CPU oracle (`ref::Oracle`): all new ops in `cpu/ref_ops`, one function per block, each tested at real layer
   dimensions. Then N7: top-1 and logits against llama.cpp (HIP build at b12828),
   one code prompt, one prose prompt, 64 teacher-forced steps, one 32K prompt.
5. GPU blocks one at a time (N1 to N5): convolution, bias attention with sink and window, depth mix, controller, SITU MoE
   with the new quants, head with soft cap. Each block alone against the CPU primitive, then wired.
6. Program builder `arch/inkling2_loop`: visit list, per-visit state, decode for 1 to 8 tokens, commit contract (N4).
7. Prefill path.
8. Guards: C1 (isa-diff), C2, C3 goldens of the reference models unchanged; then N8 measurement with the plan first, on a
   quiet machine, after the coordinator's go for speed runs.
9. Later, separate tickets: DSpark, vision tower, int8 KV with the quality check (rule 3), KV spill beyond the VRAM.

## 7. Risks

| Risk | Effect | Handling |
|---|---|---|
| Many small ops per visit (about 25, 48 visits) | the megakernel's barrier cost may take the factor towards 0.6 | measure the first program with the profiler; fuse convolution into the matvec epilogue and the mixes into one op, as llama.cpp's CUDA backend did in #33060 |
| `exp(sink)` and the bias lookup change the flash-decoding merge | partial buffers need the sink once, not per chunk | N2 against the CPU primitive including 262,144 positions |
| Numerical order of the clip, tau and convolution chains | top-1 flips near ties | CPU oracle bit-exact to the graph order first (llama.cpp keeps the unfused order and says so for its fusions) |
| Loop state and rollback | wrong tokens after a rejected draft | N4: 20 passes of random width, prefill in one piece against random pieces |
| IQ1_S, IQ2_XS int8 path | quality loss in the matvec | N5 against the dequantization oracle on real tensors |
| Router in F32 with sigmoid and 1e-20 eps | different expert at ties | CPU and GPU share one routing policy definition, as for Bolt |
| llama.cpp is young and still changing (open #32268 changes the NVFP4 scales and the embedding norm rule) | the reference moves | pin one commit, write it in the measurement files |
| Reasoning loops (card) | long generations | output limit in the server; evaluation per the checklist in `research/71-agentic-eval-methodology.md` |
| Vendor numbers only | the model may not beat Ornith on Rust and Go | quality evaluation stays a separate ticket (plan in the model watch) |

## 8. Prior art

| Work | Relation |
|---|---|
| llama.cpp `inkling2_loop` (#32694, #32704, #32948, #33060, #33186) | the reference for the check; the graph above is read from it [V]. Ideas taken: fused convolution chain, per-visit cache slots, tau after the embedding. Not taken: ggml graph, per-tensor `.scale` handling for NVFP4 (the GGUF here has none) |
| Attention Residuals (arXiv 2603.15031) and Universal Transformers (arXiv 1807.03819) | cited by the vendor blog for the depth mix and the loop; the papers themselves were not opened |
| GSQ (arXiv 2604.18556) and RCO (arXiv 2605.00649) | method of the GGUF's per-tensor types; the files are standard GGUF types, so no method code is needed |
| vLLM, SGLang, Transformers | named by the card as supported; not opened, their code is not needed for the check |
| llama.cpp #33130, #33058, #32777 (open) | expert bank sharing and splitting of looped layers; relevant for a later spill ticket, not read in detail |

## 9. Decisions (coordinator, 2026-11-29)

| # | Question | Decision |
|---|---|---|
| 1 | Reference for the logit check | llama.cpp HIP build at b12828 under `work/` for the logits; a CPU-only build for the first small prompt |
| 2 | KV format | f16 first; int8 as its own step with the rule-3 quality check |
| 3 | First GPU program | no drafter |
| 4 | Missing kernels | IQ1_S and IQ2_XS: CPU dequantization first (done, bit-exact with ggml b11822), then HIP |

## 10. Progress

| Step | State |
|---|---|
| 1 Model module `inkling2_loop`, registry entry | done: binds all 704 tensors of the IQ3_S file, visit list, weight plan (2.89 GB per token, 108.9 passes/s ceiling, as estimated in section 5) |
| 2 IQ1_S and IQ2_XS, CPU | done: bit-exact with ggml on random blocks and on 2816 real rows of all 704 tensors (`test_dequant_ggml` with the model); HIP kernels still to do |
| 3 Tokenizer `inkling2`, chat format `Inkling`, tool-call parser | done: 0 token differences against the model's `tokenizer.json` on 4487 texts (449,809 tokens) and on the stdlib corpus; 0 against llama.cpp b12828 on 140 texts; chat render byte-identical to the GGUF template on 23 cases. Open: thinking-budget counter (`engine/server/engine.cpp`) and forced `tool_choice` prefix (`engine/server/api.cpp`) still assume Qwen tags |
| 2b HIP IQ1_S, IQ2_XS | done: types 17 and 19 in their own units (`gemm_q_inkling.hip`, `gemm_dequant_inkling.hip`), `isa-diff` against `eca4a0ea`: nothing removed, 13 kernels added, every existing kernel identical; bit-equal GPU against CPU on random blocks and the file's tensors |
| 4 CPU oracle | done: `ref::Inkling2Oracle` with all new ops (`cpu/ref_inkling_ops.h`, unit tests); against llama.cpp b12828 (CPU) on 2 prompts x 64 positions: top-1 equal 96.9 % and 100 %, KL mean 0.0024 and 0.0012 ([measurement](measurements/2026-11-29-inkling-oracle-logits.md)). Run 2 (noise floor, ties, block-wise, 4096 tokens): the oracle's distance equals llama.cpp's own spread between CPU modes on short prompts, both prose top-1 differences are ties, layer 0 Q/K/V/R match to 1e-7 once llama.cpp's activation rounding is emulated, no visit beyond 2.6 times the floor; at 4096 tokens KL is 0.0034 to 0.0050 (3 to 5 times the spread), top-1 100 %. Run 3: at 9216 tokens (past 8192) top-1 100 %, KL mean 0.0002 against pure CPU and 0.0013 against no repack (floor 0.0016). Open: attention and MoE residual of layer 0 (1e-3 to 1e-2), oracle at 32768 tokens ([measurement](measurements/2026-11-29-inkling-oracle-logits.md)) |
| Server hooks | done: thinking end through `Generator::think_end_token()` (the format's `think_end()`), forced `tool_choice` start through `ChatFormat::forced_call()`; Qwen and Nemotron text unchanged |
| 5 to 7 HIP forward pass | done as version 1 (`gpu::inkling::Forward`, one kernel per step, F32 activations and KV, weights resident, 10.3 GiB): kernels one by one against the oracle's primitives (`test_gpu_inkling_ops`, 1e-6 to 8e-6), the whole forward against the oracle on the real file (`test_gpu_inkling_forward`): 24 tokens decode with the same experts at 1152 of 1152 visits and KL 0; 1100 tokens (window and global cache past 1024) top-1 equal at 1100 of 1100, mean KL 7e-5, after about token 100 router near-ties send the paths through different states (tensors differ, logits stay close; cause not isolated); prefill in chunks of 16 and 128 and verify passes with rollback (width 5) inside the bound (top-1, KL below 5e-3). Chat answers through `tona-server` (decode about 29 tok/s read from the server log of an unmeasured test, not a rate under rule 2). Open: speed (the v1 loop is far from the 65 to 90 tok/s of section 5), the megakernel or graph program, int8 KV, KV beyond the VRAM |
