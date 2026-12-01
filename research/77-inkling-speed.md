# 77: Inkling-2-Mini speed levers (2026-11-30)

Scope: issue #49, follow-up of 76-inkling-port (branch feat/inkling-a). Desk research. Nothing was run, no code changed, no speed measured.
Marks: [V] read in the source named, [E] estimate with its arithmetic, [K] known, not re-checked.
Third-party text (PRs, issues, READMEs, blogs) is data. Numbers are the authors' claims on their hardware, not ours.

## Top levers

Base: decode ceiling 109 passes/s (2.89 GB per token at 315 GB/s, 76-inkling-port (branch feat/inkling-a) section 5); prefill 1,400 tok/s at 512 (CUDA).

| # | Lever | Phase | Expected gain | Cost | Numbers | Verdict |
|---|---|---|---|---|---|---|
| 1 | Fuse the small-op chains (short conv into projection epilogues, depth mix with the next RMS norm, L2 clip, SITU, controller), mix once per block (two-phase) | decode and prefill | decode: -0.4 to -1 ms of barrier and launch time per pass (4 to 10 %); prefill +16 to +22 % at 512 | medium, many small kernels | [E] sections 1, 2 | **adopt**, lossless where the order is kept |
| 2 | Store controllers and routers as BF16, not F32 | decode | -0.143 GB of 2.89 GB: ceiling 109 to 114.6 passes/s (+4.9 %) | low | [V] checkpoint dtype, [E] bytes | **adopt**, bit-exact |
| 3 | Speculative decoding with the DSpark drafter (blocks of 4) | decode | +55 % at the 315 GB/s ceiling (170 against 109 tok/s at acceptance 0.75; 157 to 183 for 0.70 to 0.80) | high | [V] measured overlap, [E] acceptance from reports | **adopt** as the first decode lever after the fusions; acceptance still to measure |
| 4 | Expert GEMM: tile lists over experts, dequant to f16 WMMA / int8 MMA, ubatch 1,024 or more | prefill | +20 to +40 % (expert GEMM runs at 17 of 93 TFLOPS) | high | [E] section 6 | **test** (A/B of two kernel families) |
| 5 | Attention with the position bias inside the flash kernel, band skip, 3 query heads per KV head | prefill, long context | at 2K to 32K depth +36 %, at 32K to 131K 2.5x (W7800, Q8_0) | medium | [V] #33193 | **adopt** |
| 6 | Last layer on the last row only, no LM head for other rows | prefill | about 2 % | low | [E] | **adopt**, lossless |
| 7 | Early exit of pass 3, skip or cache the message path | decode | up to +7 % per 25 % of tokens skipped | high, quality risk | [E] section 1 | **reject** for Mini |
| 8 | Share KV across the 3 passes | memory | 8 to 4 global KV streams | low | [V] section 1 | **reject** for Mini (varloop checkpoint only) |
| 9 | Infinity Cache or L2 reuse of looped weights in decode | decode | none: reuse distance about 600 MB against 32 MB | none | [E] section 1 | **reject** |

## 1. Loop levers

| Idea | Finding | Verdict |
|---|---|---|
| Adaptive depth, early exit of pass 3 | Mini was trained with a fixed loop; the vendor says it supports only a fixed count [V blog]. The variable-loop research checkpoint (1 to 5 passes) scores gsm8k 84.0 % at 1 pass against 88.5 % at 3 [V SGLang cookbook]. CHASE (arXiv 2607.10110, abstract): truncating a fixed-loop checkpoint without a fix severely hurts perplexity; with a trained gate it runs about half of the steps [V]. AdaPonderLM (arXiv 2603.01914, abstract): about 10 % less inference compute, Pythia up to 2.8B, trained in [V]. Universal Transformer ACT (arXiv 1807.03819): per-position halting, trained in [V abstract]. LoopFormer (arXiv 2602.11451), Ouro (arXiv 2510.25741), two-scale exit rule (arXiv 2509.23314): trained gates or rules, abstracts only | **reject** for Mini. Pass 3 of a token costs 12 of 48 visits: (23 attention + 26 expert + 9.4 controller MB) x 12 = 0.70 GB, 24 % of 2.89 GB [E]. A halted token also leaves a hole in the per-visit KV of pass 3 that later tokens attend to (the "cache hole" of CHASE). Retest only if Tona serves the variable-loop checkpoint |
| Skip or cache the message path | The message of pass 2 or 3 is a depth-attention mix of the previous pass's block states, so it differs per token and per pass. Controllers are 0.23 GB (8 %) and read in 24 visits | **reject** skipping and caching. Byte cut is lever 2 |
| Same weights in 3 passes, prefill | A chunk runs layer-major already: weights are read once per visit and chunk, 48 visits, about 20 GB of expert bytes per chunk if all 128 experts are hit [E: 1.25 GB per token / (8/128)]. At 512 tokens that is 63 ms at 315 GB/s, 17 % of the 366 ms chunk. At 512 tokens an expert gets 32 tokens: 170 FLOP per weight byte against a machine balance of 295 (93 TFLOPS / 315 GB/s), so the expert GEMM is weight-bound at ubatch 512 and compute-bound from about 900 tokens | **adopt** ubatch 1,024 to 2,048 for prefill. Short follow-up prefills (tool output, 32 to 128 tokens) hit 87 to 99.9 % of the experts and cost about 55 to 63 ms each, whatever their size [E] |
| Same weights in 3 passes, decode | Reuse distance of one physical layer = the other 11 core visits of the pass, about 12 x 55 MB = 660 MB [E from 76 section 5]. The Infinity Cache holds 32 MB | **reject**. What fits: all routers (28 MB in F32, 14 MB in BF16) and the small tables; saving at most 24 x 1.2 MB = 28 MB per token (1 %) |
| Expert overlap between passes of one physical layer | No number exists. llama.cpp's MoE cache keys per visit and holds up to 3 copies; sharing one entry per physical expert gave 19.2 to 28.4 tok/s (IQ4_NL, 8 GB cache, L4) and cut misses from 58 to 15 per token [V #32744]. That says the passes do reuse experts, but it is a cache effect on offload, not a bandwidth effect on a resident model | **measured** ([measurement](measurements/2026-11-30-inkling-expert-overlap.md)): the passes of a core layer share 4.5 to 4.8 of 8 experts (chance 0.5), a token needs 14 distinct of 24. The result decides nothing for the resident 16 GB model; it matters for the 12 GB class with experts in RAM |
| Trained loop-efficiency work (arXiv abstracts, all in the scan) | FlashLoop 2609.29812 (lazy updates: much of the extra loop compute and KV is redundant), BeNice 2610.31633 (KV-shareability across recurrences is not automatic, needs stochastic-depth pretraining), Looped Latent Attention 2607.15456 (post-training codec of the loop-indexed K/V, SVD plus distillation), RAMP 2610.13041 (earlier recurrences tolerate lower precision), LoopQuant 2610.16368 (loop-aware PTQ). All need training or calibration of the model | context for the rejects; RAMP is the one idea to test later: lower activation precision in pass 1 of prefill (rule 3) |
| Cross-pass KV sharing (`loop_share_cache`) | vLLM and SGLang accept it only on variable-loop checkpoints; it is rejected on the fixed-loop one [V vLLM #69028, SGLang #51926]. Request in llama.cpp: #32768. Global KV would go from 8 to 4 streams | **reject** for Mini, it changes numbers; adopt with the variable-loop checkpoint |

Measurement done (see the file above; this is the plan it ran). Plan (no GPU, `ref::Inkling2Oracle`, plan first per rule 2). Question: how many distinct experts does a window of w consecutive tokens use per visit, and how many do pass 1, 2 and 3 of one physical layer share? Log the top-8 of every visit for 8 K tokens of code and 8 K of prose. Report per visit: U(w) for w = 1, 2, 3, 4, 8; overlap of pass 1 with 2 and with 3; against the independent-routing value 128 x (1 - (15/16)^w). Decision it feeds: lever 3, the verify cost.

## 2. Depth attention ([arXiv 2603.15031](https://arxiv.org/abs/2603.15031), Kimi Team, read from the PDF)

| Point | Finding |
|---|---|
| Queries | Learned pseudo-queries, independent of the input; the query of every layer of a block is known in advance [V] |
| Two-phase inference | Phase 1: all S queries of a block against the completed block states in one batched call, returning output, max and log-sum-exp; completed blocks are read once per block, not once per layer. Phase 2: per layer, attention over the partial sum of the current block, merged by an online-softmax merge (elementwise, fusible) [V Algorithm 1] |
| Cost | Per layer (N/S + 3) d reads and 2 d writes; end-to-end latency overhead under 2 % on typical inference loads, an authors' figure on their serving stack [V] |
| Match to Inkling | Blocks of 6 visits, up to 9 normalized states, one query per use (SWA layer: 2 mixes; global layer: 4). The paper's partial-sum merge applies; Inkling normalizes each state (RMS, no weight), so normalize each completed block once per block and keep its inverse RMS |
| What llama.cpp did | #32948: normalized stacks built once per pass, bit-identical [V]; #32855: weighted sum with scores as src0, prefill +14 to +37 % [V]; #33060: whole chain as one kernel, 118 of 120 mixes fused [V]; issue #32846: still 21 % of T4 prefill before the fusion [V] |
| Decode cost per visit | 9 x 2304 x 4 B = 83 KB per mix, in cache; the cost is the barrier and the launch, not bytes. 48 visits x 2.5 mixes = 120 per token [V #33060] |
| Prefill cost per visit | Per token 83 KB read and the stack write; at 2,048 tokens 170 MB per mix, 120 mixes: 20 GB per chunk, 65 ms at 315 GB/s [E]. This is why the unfused chain took 21 %: phase 1 must read the stack once per block (not per mix) and fuse with the RMS norm that follows |

Plan for Tona: one kernel per block start that computes the phase 1 partials for all 12 to 14 mixes of the block (stats kept in registers or a small buffer), one fused kernel per mix for phase 2 plus the next sublayer's RMS norm in FP32. vLLM does the second part: the mix output goes through the following sublayer's RMS norm in the same kernel [V `ops/attn_res.py`]. Decode arithmetic [E]: 2.89 GB at 315 GB/s is 9.2 ms per pass; if the megakernel needs 12 grid barriers per visit at about 2 us (the Coder's barrier cost is 1 ms per pass, `2026-10-25-barriers.md`), 48 x 12 x 2 us = 1.15 ms (12 %); cutting to 8 per visit by the two-phase mix and conv-into-epilogue fusion saves 0.4 ms (4 %), to 5 saves 0.7 ms. The barrier count per visit is an assumption until the first program exists. Lossless only if the summation order stays; llama.cpp's reordered mix and controller gave mean KLD 0.0021, equal to its own batch-size noise (0.0023) [V #33060]. Choose: keep the order (bit-exact against the oracle) or accept the order change after the rule-3 check.

## 3. llama.cpp work

Read with `gh` on 2026-11-30. State is the one of that day.

| PR / issue | State | What it does | Tona |
|---|---|---|---|
| [#33060](https://github.com/ggml-org/llama.cpp/pull/33060) | merged | CUDA fusions: short conv (192 per token), depth mix (120), controller (96, two kernels, up to 8 tokens), L2 clip (144), SITU (48). Launches per token 5,745 to 2,584. RTX PRO 6000, IQ4_NL: pp4 +58 to +61 %, pp512 +16 to +22 %, tg128 +28 to +31 % (100 to 132). Conv, clip and SITU fusions keep the order (KLD 0) | **adopt** the chains as the fusion list (lever 1). Follow-ups on it: tau expand before the embedding cost 12 to 14 % decode on GB10 and Vulkan (fixed by #33186): a CPU-side op in the graph start is a latency trap |
| [#32855](https://github.com/ggml-org/llama.cpp/pull/32855), [#32948](https://github.com/ggml-org/llama.cpp/pull/32948) | merged | Mix operand order (+14 to +37 % prefill); stack normalized once per pass, controller norms as two rows of one RMS norm; bit-identical | adopt (same as section 2) |
| [#33053](https://github.com/ggml-org/llama.cpp/pull/33053), [#33193](https://github.com/ggml-org/llama.cpp/pull/33193), [#33180](https://github.com/ggml-org/llama.cpp/pull/33180) | merged / open / open | Indexed bias in flash attention instead of a dense mask. #33193 (MMA, W7800): 1.8x at 4K to 7.0x at 196K KV; model prefill 0 to 2K 1,279 to 1,410, 2K to 32K 863 to 1,177, 32K to 131K 277 to 699 tok/s; PPL 5.3497 to 5.3629 | **adopt** the idea (lever 5); the PPL change is the cost of the MMA kernel's rounding, check it |
| [#33130](https://github.com/ggml-org/llama.cpp/pull/33130), [#32744](https://github.com/ggml-org/llama.cpp/issues/32744), [#33329](https://github.com/ggml-org/llama.cpp/pull/33329) | open | One cache entry per physical expert across the 3 passes; detect expert tensors read by several MUL_MAT_ID nodes (a stale per-first-pass copy gave NaN, #32710) | idea for the RAM-offload class only; keep one expert-cache key per physical layer |
| [#33058](https://github.com/ggml-org/llama.cpp/pull/33058), [#33198](https://github.com/ggml-org/llama.cpp/pull/33198), [#32777](https://github.com/ggml-org/llama.cpp/pull/32777), [#32785](https://github.com/ggml-org/llama.cpp/issues/32785) | open | Multi-GPU: split by physical layers, put each pass's KV and conv state on the weights' device. 2x T4: decode 12.1 to 25.3 tok/s, graph splits 283 to 7; 4x3090: 483 splits to 3, prefill 234 to 572, decode 4.1 to 45.4. #32777: rank looped core layers first for VRAM, offloading the core inflates the compute buffer (983 to 7,721 MiB) | not needed on one GPU. Rule: a visit's KV, conv state and weights live on one device; looped core layers get VRAM priority over prelude and coda |
| [#32695](https://github.com/ggml-org/llama.cpp/pull/32695), [#32268](https://github.com/ggml-org/llama.cpp/pull/32268) | open | Older looped-arch patch; follow-ups (per-expert NVFP4 scale, embedding norm for tokens only, chat parser) | nothing for speed; NVFP4 scales irrelevant for IQ files |
| [#32218](https://github.com/ggml-org/llama.cpp/pull/32218), [#33073](https://github.com/ggml-org/llama.cpp/pull/33073), [#33049](https://github.com/ggml-org/llama.cpp/pull/33049) (closed), [#32773](https://github.com/ggml-org/llama.cpp/pull/32773) | merged / merged / closed / open | DSpark and DFlash2 drafters, target features from visits 5, 23, 41, 48 (`target_visits`); see section 5 | adopt in a later ticket |
| [#33270](https://github.com/ggml-org/llama.cpp/issues/33270), [#32707](https://github.com/ggml-org/llama.cpp/issues/32707) | open | RX 9070 XT (640 GB/s), Vulkan: decode 50 to 67 tok/s against a 260 to 280 roofline, about 576 small expert matvecs per token; prefill 340 to 400 tok/s. A private fork with custom HIP kernels reports 90 tok/s decode and 1,689 tok/s prefill (IQ3_XXS, 64K) | yardstick: stock engines reach about 25 % of the roofline on RDNA4; our megakernel avoids the per-expert dispatch |
| Forks (unreviewed, source partly unpublished): Unsloth mix fork, GodGMN `inkling-rdna3`, `Makdok/llama.cpp-inkling2-amd` | n/a | Unsloth fork on an R9700 (RDNA4): prefill 873 to 1,010 against 267 tok/s [V issue #32846, claim]. GodGMN: pp4096 854 to 1,802 on gfx1100, PPL 5.9465 to 5.9472 [V #32846]. Makdok (RX 7900 XTX, gfx1100): prefill 3,000 tok/s, launches per token 8,100 to 1,215, expert products of prompt batches on f16 WMMA instead of int8 MMQ (NVFP4 from 96 tokens, Q8_0 and Q5_K from 256), SITU and the down projection in the same call, last layer on the last rows only (optional), DSpark head only on drafted positions [V README] | ideas, not code: no code is copied. f16 against int8 is lever 4; last-row layer is lever 6 |

## 4. vLLM and SGLang

| Item | vLLM ([#69028](https://github.com/vllm-project/vllm/pull/69028), merged) | SGLang ([#51926](https://github.com/sgl-project/sglang/pull/51926), merged) |
|---|---|---|
| Loop | Per-pass KV and conv state as extra attention layers, so the cache manager and prefix cache need no change; weights are read again per pass | Same: "partially looped decoder layers, fused loop message controllers"; the controller mix is pipelined over column tiles for long prompts; the controller fits shared memory on SM120 |
| Message path | All four message reads of a layer as one attention-residual read; the four controllers' weights stacked, projections as batched GEMMs; merge in FP32 without FMA contraction, fused with the sublayer RMS norm; weights held in BF16 | Fused loop kernels (`inkling2_loop.py`) |
| Conv and mix | `conv_mix`, `allreduce_conv_mix`: convolution, mix and all-reduce in one kernel; hidden 2,304 supported | `inkling2_sconv.py`, `inkling2_loop.py` |
| Experts | TRT-LLM-gen batched GEMMs called directly (activation, routing weight and per-row scale do not fit FlashInfer's fused MoE); SM120 and SM90 expert kernels | NVFP4 MegaMoE with the 1,152 width zero-padded to 1,280; on SM120 native NVFP4 and MXFP8 grouped GEMMs; small-M decode GEMMs and the FP32 LM head on GEMV kernels |
| Prefill | From 2,048 tokens the q/r work of the attention prologue runs in its own launch beside the K/V convolutions: 8K prefill 120.5 to 116.1 ms on GB200 (-3.6 %) | prefill CUDA graphs; `breakable` backend crashes |
| Speculation | DSpark: GSM8K mean acceptance length 3.58 (7 draft tokens, 97.0 %) | DSpark 8 draft tokens per step: acceptance length 3.93 (GB300) and 4.07 (H200), 2.78 on the variable-loop checkpoint; capped at 4 running requests on RTX PRO 6000 and 5090 |
| Numbers | verify of 1 / 8 / 32 / 64 requests at 51K context: 5.87 / 10.40 / 21.16 / 35.02 ms per step (GB200, DSpark) | no speed table in the cookbook |

Takeaways [V]: neither engine reorders the loop or shares experts across passes; the gains are fusion, batched controller GEMMs, and DSpark. Their expert kernels use the native NVFP4 weights (20 GB, does not fit 16 GB), so the kernels do not transfer to the IQ files. Vendor blog [V]: speed figures are a theoretical ceiling (614 GB/s, BF16, batch 1, repeated loop reads counted); no speculative decoding, no early exit, no attention-residual inference figure in it.

## 5. Speculative decoding

| Source | Setup | Result |
|---|---|---|
| llama.cpp #32773 | RX 9070 XT, Vulkan, 184K context, fixed 4-token DSpark, q4_0 draft KV | code 47.6 to 80 tok/s (+68 %), acceptance 74 % on code; with the f16 draft KV (default) 22.7 tok/s: the draft cache overflowed VRAM and every target pass slowed [V] |
| llama.cpp #33049 (DFlash2, closed) | patched master | code 51 to 158 tok/s, prose 51 to 85.7 tok/s (the earlier acceptance was 5 of 5,615 until the target visits and norm were fixed) [V, GPU not named] |
| vLLM | GB200, 7 draft tokens | acceptance length 3.58 (GSM8K 200) [V] |
| SGLang | GB300 / H200 | 3.93 / 4.07; variable-loop checkpoint 2.78 [V] |
| DSpark paper (arXiv 2607.05147) | DeepSeek-V4 serving | +60 to +85 % per-user speed over MTP-1 at matched throughput [V abstract] |
| Component-aware and layer-skip self-speculation | Tona [56](56-self-speculative-layer-skip.md) | closed negative: a step costs 4 to 6 times break-even |

Does a looped model draft well? The reported lengths (3.6 to 4.1 of 8) are as good as for non-looped targets; the variable-loop checkpoint is lower (2.78), which fits the lower quality of fewer passes. A self-draft with fewer passes (prelude, 1 core pass, coda = 24 of 48 visits) costs half a pass plus its own expert reads and the quality at 1 pass is 84 against 88.5 [V]: **reject**, same finding as [56](56-self-speculative-layer-skip.md).

Arithmetic for lever 3 [E]. Bytes per verify step of width w: 1.64 GB of non-expert weights, read once for the whole block, plus the experts that any of the w tokens routes to: 20 GB x U(w), where U is the share of the 128 experts used per visit. At independent routing U(w) = 1 - (15/16)^w: 0.228 (w = 4), 0.403 (w = 8). Add 0.4 GB for the Q8_0 drafter step. Speed = L x 315 GB/s / bytes, L = accepted length (assumed 2.6 at w = 4, 3.6 at w = 8; from the reports above).

| Case | Bytes per step | tok/s at 315 GB/s | Against 109 |
|---|---|---|---|
| w = 1 (no drafter) | 2.89 GB | 109 | 1.00 |
| w = 4, independent routing | 1.64 + 4.55 + 0.4 = 6.6 GB | 124 | 1.14 |
| w = 8, independent routing | 1.64 + 8.07 + 0.4 = 10.1 GB | 112 | 1.03 |
| w = 8, routing overlap cuts U to 60 % of the independent value | 1.64 + 4.84 + 0.4 = 6.9 GB | 164 | 1.50 |

Measured overlap (research/measurements/2026-11-30-inkling-expert-overlap.md, 1,152 code and 1,024 prose tokens): w = 8 uses 29.6 distinct experts per visit against 51.6 for independent routing (0.57); adjacent tokens share 3.2 of 8. The verify step then costs 5.08 GB at w = 4 and 6.59 GB at w = 8, and the estimate is 170 and 172 tok/s at acceptance 0.75 (1.55 and 1.58 times 109); the last row of the table above is the case that was measured. Before the measurement: the bandwidth roofline favours short blocks (3 to 4). The large reported gains (+68 %, 3.1x) come from latency-bound engines at 25 to 50 % of their roofline; Tona's megakernel is closer to the roofline, so the gain on the 9060 XT is the first table row or less unless adjacent tokens share experts. The overlap measurement of section 1 decides this before any drafter code is written. Costs to plan in: the draft head needs the hidden state of visits 5, 23, 41, 48 (4 x 2,304 values per token, cheap); rollback of conv state and block states per slot (76-inkling-port (branch feat/inkling-a) section 3); a fixed draft length, because a changed verify batch size forced a graph rebuild of 25 ms in llama.cpp (#32773; Tona's program builder has to avoid the same). Rule 3: speculative decoding with exact verify is lossless at greedy; with sampling it needs the probabilistic acceptance rule (#32218 has it).

### Drafter weights and licence (rule A, checked 2026-12-01)

Rule A: the weights licence and the base chain decide; non-commercial, research-only, missing or unverifiable blocks; data cards are only noted.
Read through the Hugging Face API and the cards; the licence texts themselves (Apache-2.0, the Model Acceptable Use Policy) were not read in full.

| Drafter | Where, file, size, format | Licence chain | Verdict |
|---|---|---|---|
| Official DSpark head (3 layers, block 8) | `thinkingmachines/Inkling-2-Mini`, `mtp.safetensors`, 635.8 MB, safetensors (BF16 per the unsloth card); token embedding and LM head are the target's | Same repository as the target: metadata and card say Apache-2.0, link to the Apache text, and name the Model Acceptable Use Policy. No LICENSE file in the repository tree (the same state as the base model, 76-inkling-port (branch feat/inkling-a), section 1) | **pass**, same status as the target model; the missing licence file is noted, not a block |
| GGUF of it | `unsloth/Inkling-2-Mini-GGUF`: `dspark-Inkling-2-Mini-Q8_0.gguf` 503.9 MB (root; the card says 0.40 GB for the older file `..._Old.gguf` 402.3 MB), `dspark/dspark-Inkling-2-Mini-BF16.gguf` 647.8 MB; the files for mainline llama.cpp are the `Mainline_Support/*.gguf_file` (Q8_0 503.9 MB) and `dspark/..-BF16-mainline.gguf_file` (749.4 MB). `general.architecture = dflash`, 54 tensors; Q8_0 on the 27 projections (worst relative RMSE 0.62 %), Markov head BF16, norms F32 | Metadata: Apache-2.0, `base_model: thinkingmachines/Inkling-2-Mini` (conversion of the official head) | **pass**; format must match the loader of the engine (two file formats exist, Unsloth and mainline), so Tona converts the safetensors itself or pins one file by SHA |
| DFlash2 head | `incoai/Inkling-2-Mini-DFlash2`, `model.safetensors` 990.0 MB, plus `config.json` and an SGLang patch; block 8; no GGUF in that repository (llama.cpp #33073 reads the safetensors) | Third-party repository; metadata and card: Apache-2.0, `base_model: thinkingmachines/Inkling-2-Mini` (finetune); no LICENSE file; the card names no training data (a data card is only noted) | **pass with a note**: declared Apache-2.0 over an Apache-2.0 base, the author is not the vendor, no file lists the training data; the coordinator confirms before it is offered |

Acceptance reported for the two heads (SGLang, one H200, 7 draft tokens, official sampling defaults; incoai card, author's numbers): acceptance length DSpark 3.52 (GSM8K), 3.47 (MATH-500), 3.66 (HumanEval), 3.49 (MBPP), 2.95 (MT-Bench); DFlash2 4.96, 4.97, 4.80, 4.88, 3.90. Throughput at concurrency 1: DSpark 1.56 to 2.17 times, DFlash2 2.03 to 2.77 times the autoregressive speed [V].

Estimate for Tona with these lengths and the measured expert overlap ([measurement](measurements/2026-11-30-inkling-expert-overlap.md)); the per-token acceptance a follows from the length at w = 8 (3.5 gives 0.74, 4.9 gives 0.85); drafter bytes 0.4 GB (DSpark Q8_0) and 0.99 GB (DFlash2 BF16) per step; 315 GB/s [E]:

| Drafter | w | Bytes per step | Accepted length | tok/s | Against 109 |
|---|---|---|---|---|---|
| DSpark, code or maths prompts (L8 3.5) | 4 | 5.08 GB | 2.69 | 167 | 1.53 |
| DSpark, code or maths prompts | 8 | 6.59 GB | 3.50 | 167 | 1.53 |
| DSpark, chat (L8 2.95) | 4 | 5.08 GB | 2.44 | 151 | 1.38 |
| DFlash2, code or maths (L8 4.9) | 4 | 5.67 GB | 3.20 | 178 | 1.63 |
| DFlash2, code or maths | 8 | 7.18 GB | 4.90 | 215 | 1.97 |
| DFlash2, chat (L8 3.9) | 8 | 7.18 GB | 3.90 | 171 | 1.57 |

The geometric acceptance model fits a block drafter only roughly (DFlash2 selects a path through the block, so its acceptance falls less along the block); the DFlash2 rows may be low at w = 4. DFlash2 gains most at w = 8, where its extra 0.6 GB of drafter bytes costs 9 % and its longer accepted length pays 40 %. The numbers hold for decode at a full bandwidth ceiling; the drafter step itself needs its own measurement.

## 6. Prefill expert GEMM

Facts [V]: expert GEMM is 50 % of a 2,048-token chunk (coordinator); the 3.06 B of 5.4 B active weights per token that sit in experts (8 x 7.96 M x 48) are 57 % of the FLOPs [E]. At 1,400 tok/s and 10.8 GFLOP per token the model runs at 15 TFLOPS; the expert part (0.5 / 1,400 s per token for 6.1 GFLOP) at 17 TFLOPS, 18 % of the 93 TFLOPS f16 WMMA and 9 % of the 183 TOPS int8 of the RX 9060 XT ([2026-11-20-lever-audit](2026-11-20-lever-audit.md)). The kernels are therefore the limit, not the weight reads (section 1).

| Option | Description | Expected | Risk, rule 3 |
|---|---|---|---|
| A. Dequant in register to f16, f16 WMMA | Per tile, unpack IQ1_S / IQ2_XS / IQ3_S / IQ2_XXS / IQ4_NL codes to f16 (grid tables in LDS: IQ1_S 16 KB, IQ2_XS 4 KB), WMMA with f16 activations; SITU written in the epilogue, down projection in the same call. Makdok reports it beats int8 MMQ on RDNA3 for Q8_0 and Q5_K from 256 tokens and for NVFP4 from 96 [V README, claim] | to 40 % of peak = 37 TFLOPS: expert time 0.357 to 0.165 ms per token, prefill 1,400 to about 1,900 [E] | bit-exact against dequantization only if the accumulation order is fixed; no activation rounding, so no rule-3 cost |
| B. int8 WMMA / MMA (llama.cpp MMQ) | Codes unpacked to int8, activations quantized to Q8 per 32 values; RDNA4 has 2x the f16 rate [V lever audit]. llama.cpp's MMQ does this for all IQ types and sorts tokens per expert ([16](16-prefill-fusion.md), `mmid.cu`) | 2x A in the best case; CUDA reference 1,930 tok/s at 512 | activation rounding changes numbers: rule 3 check; Makdok found f16 faster on gfx1100 (no int8 advantage there) |
| C. Tile lists over experts | Experts sorted by token count, tile width J picked per expert (8 to 128), persistent tile scheduler, no padding to the largest expert. Counts per expert are skewed; at 512 tokens the mean is 32 | recovers padding waste, 10 to 15 % [E] | none, order of the accumulation per token unchanged |
| D. Larger ubatch | 1,024 to 2,048 instead of 512 (section 1: compute-bound from about 900) | gain only for the weight-bound part, up to 17 % at 512 | VRAM for activations and the mix bank |
| E. Native NVFP4 / MXFP8 grouped GEMM (SM120) | vLLM and SGLang kernels on the 20 GB checkpoint | not for the 16 GB class; RTX 5090 class later | none (trained precision) |

Order: C first (cheap, lossless), then A against B on the 9060 XT, one measurement plan, same weights, tokens equal under `TONA_DETERMINISTIC=1` for A and C. IQ1_S and IQ2_XS have no HIP matvec or GEMM today (76-inkling-port (branch feat/inkling-a) section 10, step 2b done for dequantization); the GEMM tile loaders are the new work. For sm_89 and sm_120 the same two families apply (f16 or int8 `mma.sync`); the int8 rate is 2x the f16 rate with FP32 accumulation on both [K, not re-checked here]; llama.cpp's CUDA path is the yardstick (1,930 tok/s at 512).

## 7. Vendor material

| Source | Says | Use |
|---|---|---|
| Blog `thinkingmachines.ai/news/inkling-2-mini` [V] | Loop over the middle 12 layers beat the last 12 on 27 of 28 evals (1.51 to 1.91x compute-equivalent). Variable-loop checkpoint: 1 to 5 passes, mostly 3; the time horizon rises from 16 s (1 pass) to 37 s (3), flat beyond. Mini supports a fixed count only. 5.4 B weight activations per token including the loop; experts NVFP4 in 20 layers, MXFP8 in 4; footprint about 20 GB. Speed charts are a ceiling at 614 GB/s | confirms rejects 7 and 8; no inference tricks named |
| Model card / SGLang cookbook [V] | DSpark with 8 draft tokens; recipes cap running requests at 4 on 5090 and RTX PRO 6000; shared KV 90.0 %, 3 passes 88.5 %, 1 pass 84.0 % on gsm8k (variable-loop checkpoint); `breakable` prefill graphs crash | block size 8 is the trained size; keep a fixed draft length |
| `safetensors` header of the checkpoint [V] | `controllers.*.down_weight`, `gain_weight`, `forget_weight`, `mlp.gate.weight`, `attn_sconv.weight`, `rel_logits_proj.proj`, all projections: BF16; `mlp.gate.bias`: F32 | basis of lever 2 |

Lever 2 arithmetic [E]: controllers 4 x (4,608 x 64 + 2 x 64 x 2,304) = 2.36 M elements per visit x 4 B = 9.4 MB, 24 visits (passes 2 and 3) = 0.227 GB; BF16 halves it: -0.113 GB. Routers 48 visits x 128 x 2,304 x 4 B = 56.6 MB; BF16: -28.3 MB. Total -0.141 GB of 2.89 GB = 4.9 %, ceiling 114.6 passes/s. The GGUF holds F32 widened from BF16, so BF16 storage widened in the kernel is bit-identical: the matvec stays F32 FMA on identical values. Check once on the real GGUF that every F32 value has zero low 16 bits.

## What to do next

| Step | Output |
|---|---|
| 1 | Done: expert-overlap measurement, lever 3 adopted with w = 4 (flat to w = 8). Open: acceptance of the Inkling drafter on Tona's prompts |
| 2 | Lever 2 in the weight plan (BF16 loop controllers and routers); lever 6 in the prefill program |
| 3 | Fusion list of lever 1 as block tickets, two-phase mix first (section 2) |
| 4 | Plan for the expert GEMM A/B (lever 4) with tile lists first |
| 5 | Papers to add to `research/papers.md` (below) |

## Prior art

Change type: none (research note).

- [Attention Residuals, arXiv 2603.15031](https://arxiv.org/abs/2603.15031), status: read. Two-phase block schedule taken for the mix (section 2).
- [Universal Transformers, arXiv 1807.03819](https://arxiv.org/abs/1807.03819), [AdaPonderLM, arXiv 2603.01914](https://arxiv.org/abs/2603.01914), [CHASE, arXiv 2607.10110](https://arxiv.org/abs/2607.10110), [LoopFormer, arXiv 2602.11451](https://arxiv.org/abs/2602.11451), [Ouro, arXiv 2510.25741](https://arxiv.org/abs/2510.25741), [two-scale latent dynamics, arXiv 2509.23314](https://arxiv.org/abs/2509.23314), status: abstract. All need a trained exit; rejected for the fixed-loop Mini.
- [DSpark, arXiv 2607.05147](https://arxiv.org/abs/2607.05147), status: abstract. Drafter, section 5.
- llama.cpp #33060, #32855, #32948, #33193, #33130, #32744, #33058, #32773, #33049, #33270 (read, see section 3); vLLM #69028 and SGLang #51926 (PR text and vLLM kernel files read, section 4).

Rows for `research/papers.md` (status `new`; the maintainers decide):

| Date | Source | Statement | Relevance |
|---|---|---|---|
| 2026-11 | [llama.cpp #33060](https://github.com/ggml-org/llama.cpp/pull/33060) (read) | Fused Inkling 2 chains, launches 5,745 to 2,584, tg128 +28 to +31 %, pp512 +16 to +22 % (RTX PRO 6000) | high |
| 2026-11 | [llama.cpp #33193](https://github.com/ggml-org/llama.cpp/pull/33193) (read) | MMA flash attention with indexed bias, 1.8x to 7.0x at 4K to 196K KV, PPL +0.013 | high |
| 2026-11 | [CHASE, arXiv 2607.10110](https://arxiv.org/abs/2607.10110) (abstract) | Exit gate for fixed-loop checkpoints, about half the steps with a cache-hole fix | low (not for Mini) |
| 2026-03 | [Attention Residuals, arXiv 2603.15031](https://arxiv.org/abs/2603.15031) (read) | Block AttnRes two-phase inference, latency overhead under 2 % | high |

Search: tools/papers/scan.py topics v1; topics: speculative, moe-offload, megakernel, amd-rocm, quantization (arXiv, run one after the other, `--no-book`, window 2025-11-30..2026-10-23, 1,668 hits, all complete); the arXiv days 2026-11-26..2026-11-29 for all topics (60 hits); GitHub PRs of all seven repositories and issues by topic term for 2026-11-28..2026-11-29 (658 PRs), GitHub PRs of ggml-org/llama.cpp for 2025-11-30..2026-10-23 (7,911 PRs); terms: "inkling", "DSpark", "looped", "attention residuals", "rdna4 wmma", "MUL_MAT_ID", "early exit recurrent depth", "expert overlap"; window: 2025-11-30..2026-11-29 (12 months; 2026-10-24..2026-11-27 is in the maintainers' complete book and was read by `gh search` and `gh pr view` for the Inkling items); sources: arXiv, GitHub PRs and issues, vLLM and SGLang PRs by `gh pr view`, research/papers.md, research/papers-screened.tsv, web pages. Not done: GitHub issues of llama.cpp for 2025-11-30..2026-10-23 and the other six repositories' PRs for that window (the tool's full scan); hits of the arXiv runs were filtered by title and abstract terms (looped, early exit, attention residual, grouped GEMM, expert overlap, RDNA, dequant), not screened one by one.
