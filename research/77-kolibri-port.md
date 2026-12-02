# 77 — Kolibri 1.1 in Tona: architecture, mapping, memory plan, order of work

Status 2026-11-29, issue #50, phase A (reading and planning). Nothing was run on the GPU, nothing was measured. Vendor numbers are
the vendor's. Marks: [V] primary source read in the relevant part on 2026-11-29, [C] code or tensor list of this repository or of the
GGUF read, [E] estimate with its derivation, [K] general knowledge not re-checked.

## 1. Result

| Question | Answer |
|---|---|
| Can Tona hold it? | Yes. IQ2_XS file 21.33 GB: experts 19.25 GB, everything else 2.08 GB incl. the 0.23 GB embedding [C]. Q4_K_M file 45.50 GB: experts 43.75 GB [C]. |
| New or existing blocks? | Existing: SwiGLU experts and shared expert, sigmoid-plus-bias router, expert cache and CPU experts, GQA decode attention, radix top-k, NVFP4 decode. New: sandwich norms, sliding-window attention with a ring cache, token-level sparse attention with shared KV, NVFP4 rounding, three quant types (IQ1_S, IQ1_M, IQ2_XS), one pre-tokenizer variant, one chat family. |
| Cheapest first step | The Q4_K_M file has only F32, Q4_K and Q6_K tensors [C]: the types of Ornith, which have CPU and HIP kernels. Architecture bring-up needs no new quant code. |
| llama.cpp | Kolibri-1 is merged (PR 30673, 2026-10-17). Kolibri-1.1 is **open**: PR 32891 (sparse attention, shared KV, dense prefix, new op `ROUND_NVFP4`). Master cannot load the 1.1 GGUF [V]. Yardstick only. |
| Independent reference | Hugging Face Transformers 5.24.1 contains `kolibri1_1` (PR 51176, merged 2026-11-24, released 2026-11-24) [V]. The full model does not fit as a BF16 module here (about 150 GB), so the check is layer-wise and on a mini model (section 6). |
| Expected decode | 60 to 80 tok/s for IQ2_XS, 50 to 65 tok/s for Q4_K_M, one token per pass, no drafter [E, section 5]. |
| Expected context cost | Flat. Sparse layers read 2,184 keys, windowed layers 513. KV at 262,144 positions: 0.6 GB [E]. |

## 2. Architecture

Sources: `config.json` and `README.md` of Aleph-Alpha/Kolibri-1.1, `modeling_kolibri1_1.py` of Transformers (read as text, not run),
`src/models/kolibri1.cpp` of llama.cpp PR 32891 at head 5f4d222 (read as text), the GGUF tensor list through `tools/gguf_info.py` [V][C].
Licence file: Apache-2.0 text, present in both repositories, copied next to the model file.

### 2.1 Shape

| Item | Value |
|---|---|
| Layers | 50. Layers 0 and 1: dense SwiGLU FFN, ff 3,584. Layers 2 to 49: 48 MoE layers |
| d_model, vocab | 2,560, 128,000 (byte-level BPE) |
| Attention | 48 Q heads, 4 KV heads (group 12), head dim 128, attention scale 128^-0.5, per-head RMSNorm on Q and K (weights, eps 1e-6), no gate, no bias |
| Layer types | 40 sliding-window layers (window 513 = 512 before plus self), 10 indexed layers: 4, 9, 14, 19, 24, 29, 34, 39, 44, 49 |
| RoPE | NeoX half rotation, base 10,000, all 128 dims, **sliding layers only**. Indexed layers are NoPE |
| MoE | 384 routed experts of ff 512, top 6, sigmoid router with selection bias, weights = sigmoid of the unbiased logits, **not renormalized** (`norm_topk_prob` false), scale 1.0. One shared expert, ff 512, no gate. Router logits F32 |
| Block order | `x -> attn_norm -> attention -> post_attention_norm -> +x`, then `ffn_norm -> FFN or MoE+shared -> post_ffw_norm -> +x`. Final RMSNorm, untied LM head |
| Context | 262,144 native; 1,048,576 by changing `max_position_embeddings` only (vendor serving flag). No YaRN: RoPE acts inside the window only [V] |
| Sampling | temperature 1.0, top_p 0.99, top_k 128, min_p 0 (GGUF `general.sampling.*`) |
| EOS | 127,906 `<|im_end|>`; 127,901 `<|endoftext|>` is also an end token in `generation_config.json` |

### 2.2 Indexed attention

All of this holds for the 10 indexed layers; it is the part that is new for Tona.

| Step | Rule |
|---|---|
| KV sharing | `kv_source_layers`: layers 9, 14 and 49 read the K/V of layer 4; 34, 39 and 44 read layer 29; 4, 19, 24 and 29 own theirs. A reading layer has no `attn_k`, `attn_v`, `attn_k_norm` tensors, only `attn_q` and `attn_output` [C] |
| Rounding | K and V of every indexed layer are rounded to NVFP4 (E2M1 values, one E4M3 scale per 16 values, scale = E4M3(clamp(amax/6, 2^-9, 448)), values to nearest even, saturate at 6) before attention. The model was trained that way (`kv_cache_qat`) |
| Routing score | Queries 0 to 11 (the 12 heads of KV head 0), rounded to NVFP4, against **key head 0** of the source layer, rounded to NVFP4. `score = sum over 12 heads of ReLU(q . k) / (12 * sqrt(128))`. No learned indexer weights |
| Selection | A query at position p attends to: the first 8 keys (sinks), the last 128 positions up to itself, and the 2,048 best-scoring keys among the remaining ones. Ties go to the lower position (Transformers `top_k_mask`). A query that sees at most 2,048+128+8 = 2,184 keys attends to all of them |
| Pool (context above 16,384 keys) | Layers 4, 14, 19, 29 (`index_layers`) first pick a pool: keys are grouped in blocks of 16 (`index_compression`), the block summary is the mean of its 16 keys rounded to NVFP4, the 1,024 best blocks by the same score form the pool (16,384 keys). The last block of a query competes with score 0 if incomplete. The other indexed layers reuse the pool of the preceding pool layer: 4 serves 4 and 9; 14 serves 14; 19 serves 19 and 24; 29 serves 29, 34, 39, 44, 49 |
| Mean before rounding | Training averages the raw keys and rounds the mean. The llama.cpp PR rounds first and averages the rounded keys (its comment: negligible in the vendor's evals). Tona can be exact: keep the 16 raw keys of the open block in a staging row per source layer and write the rounded summary when the block completes |
| Sliding layers | Ordinary causal attention over the last 513 positions, unrounded K/V, RoPE on Q and K |

llama.cpp requires a unified KV cache for several sequences with sparse attention; Tona keeps one cache per slot [C], so this does not apply.

### 2.3 Tokenizer and chat

| Item | Kolibri 1.1 | Tona today |
|---|---|---|
| Model | `gpt2` BPE, 127,644 merges, byte fallback, no BOS, `add_space_prefix` false | same loader |
| Pre-tokenizer | GGUF `tokenizer.ggml.pre = "qwen2"`; regex `[^\r\n\p{L}\p{N}]?\p{L}+`, single `\p{N}`, ` ?[^\s\p{L}\p{N}]+[\r\n]*`, newline and whitespace rules as Qwen | `qwen35` (letters and marks `[\p{L}\p{M}]+`), `pixtral`, `tekken`. `qwen2` throws. New row: the `qwen35` splitter with marks handled as symbols |
| Specials | `<|endoftext|>` 127901, `<|im_start|>` 127904, `<|im_end|>` 127906, `<think>` 127907, `</think>` 127908, `<tool_call>` 127909, `</tool_call>` 127910, `<tool_response>` 127911, `</tool_response>` 127912 | ids come from the file |
| Template | ChatML. The system block ends with a `# Reasoning effort` sentence (high by default; `low`, `medium`, `none`). Thinking on: the model opens `<think>` itself. Thinking off: the prompt ends with `<think>\n\n</think>\n\n`. History keeps `<think>` only after the last user turn | `ChatFamily` has Qwen3Coder, Qwen35, Nemotron. New family `Kolibri` |
| Tool calls | `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` (JSON, Hermes form); results come back in a `user` turn inside `<tool_response>` | the Qwen3 parser already reads the JSON form (`chat_qwen3_parser.cpp`); the renderer is new |

## 3. GGUF facts (IQ2_XS file, checksum verified against the repository's LFS hash)

| Item | Value |
|---|---|
| Tensors | 875; `general.architecture = kolibri1`; keys `attention.indexer.{types, top_k, candidate_block_size, candidate_top_k_blocks}`, `attention.kv_source_map`, `attention.sliding_window_pattern`, `leading_dense_block_count`, `expert_shared_*` |
| Types | Q5_K (all dense attention, LM head, embedding, many shared experts), Q6_K, Q8_0, F32 (norms, router, bias); experts **mixed per tensor**: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S. 27 expert tensors are IQ1_S in the first layers, IQ3 only in layers 24 to 49 |
| Expert size per layer | 0.77 to 1.48 MB per expert (gate+up+down), mean 1.044 MB [C] |
| Dense bytes per token | 1.86 GB: attention 1.19 GB, shared experts and dense FFN 0.30 GB, router F32 0.19 GB, LM head 0.23 GB [C] |
| Q4_K_M file | Only F32, Q4_K, Q6_K [C] (header read, 875 tensors). Dense 1.57 GB per token, expert 2.37 MB mean. Q3_K_M and IQ4_XS also use Q5_K only on a few tensors |

## 4. Mapping onto Tona

| Part | Existing block | New or changed | Where |
|---|---|---|---|
| GGUF read, binder | `Binder`, `bind_moe_weights` (router bias, shared expert without gate) | `Kolibri1Model` module, `ArchId::Kolibri1`, one row in `arch.cpp`, `model_registry.cpp`. Layers 0 and 1 have no MoE: `moe_block` and `moe_ordinal` as in Bolt. Attention binder: reading layers without K/V tensors | `engine/model/kolibri1.*`, `blocks.*` |
| Quant types | Q4_K, Q6_K, Q8_0, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S: dequant oracle exists; Q5_K on the GPU for the Coder | IQ1_S (19), IQ1_M (29), IQ2_XS (17): dequant, AVX-512 expert row functions (`expert_type_supported`), HIP loops, grid tables | `model/quant*.cpp`, `cpu/experts*`, `gpu/matvec_q8_*` |
| Router | Bolt: sigmoid, bias for the choice. Policy rows in `backend/route_policy.h` | Policy "sigmoid, bias, no renormalization, scale 1". Router F32 now; BF16 holds the same values exactly if no weight is below the F16 range (check in B2), halves 0.19 GB | `route_policy.h` |
| Sandwich norms | `OP_RES_NORM` (`R' = R + y`, `xn = rmsnorm(R')*w`) | A fused op `y' = rmsnorm(y)*w_post; R' = R + y'; xn = rmsnorm(R')*w_next`, twice per layer | `gpu/arch/kolibri1/` |
| QK norm, RoPE | Ornith: per-head QK norm (head dim 256), partial RoPE with sections | head dim 128, full NeoX RoPE, only on sliding layers | op parameters |
| Windowed attention | Full-context split-K decode (Ornith, Bolt) | Cell range limited to 513; **ring cache** of 513+8 rows (the 8 for verify passes) in f16, 40 layers: 42 MB per slot; windowed causal prefill attention; checkpoint holds the ring (42 MB) | new ops, `alloc_state` |
| Sparse decode | Coder QSA: `OP_IDX_SCORE` (ReLU sum over heads, rsqrt(dim)), `OP_TOPK` (radix), `OP_ATTN_WMMA` (all 12 heads of a group on WMMA, gathered cells) | Token level instead of block level; 12 index heads on key head 0 of the source layer; sinks and recent cells; NVFP4 K/V decode; head dim 128, 4 KV heads; K/V pointers of the source layer; pool select over 16,384 block summaries | `mega_op_idx.h`, `mega_op_topk.h`, `mega_op_attn.h` as templates |
| KV storage | int8, scale per 32 (Ornith, Coder) | Indexed layers: **NVFP4 exactly as the model rounds** (36 bytes per 64 values), so storage adds no error. Sliding layers: f16 ring (no error, 42 MB) | state allocation |
| Prefill | Layer-by-layer expert streaming, WMMA GEMMs, `prefill_attn` | Windowed attention (mask); sparse prefill: per query token selection and gather (new, the risk of section 7); layered prefill keeps working because the attention state is per layer | `arch/kolibri1/prefill_*` |
| CPU oracle | `cpu/ref_*.cpp`, `ref_ops.h` | `ref_kolibri1.cpp`: NumPy-like straightforward scores, no tricks | `engine/cpu/` |
| Expert machinery | Slots, tiers, profiles, planner, prefetch, `MegaMailbox<MaxE>` (496 for Bolt) | 384 experts in all 48 layers fits; expert profile file for Kolibri | `toolchain/profiles/` |
| Server | `ChatFamily`, parser, sampling from `general.sampling.*` | `ChatFamily::Kolibri` renderer; reasoning-effort field; two EOS ids | `engine/server/chat_kolibri_*` |
| Speculation | History drafts (`suffix.*`) for every model | no MTP, no drafter in the file; 1.0 to 1.3 tokens per pass | none |
| Registry | `ArchSupport{arch, types, tier}` | `reference_kolibri_types()`: `{0, 12, 13, 14, 8, 16, 17, 18, 19, 21, 22, 29}`, tier Maintained until measured | `backend/builtin.h` |

Isolation: a `kolibri1` kernel translation unit of its own (rule 1 and `docs/architecture/model-architectures.md` section 3.3), so the
Coder, Ornith and Bolt kernels stay identical (`scripts/isa-diff.py`).

## 5. Memory plan and rates (reference box, 64 GB RAM, 16 GB VRAM) [E]

Method: `docs/hardware/README.md`. Bandwidth 315 GB/s, PCIe 55.7 GB/s, pinned RAM read 58 GB/s, calibration factor 0.44 to 0.58 (Ornith
and Bolt decode as measured against the same method, `BENCHMARKS.md` rows of 2026-11-20).

### 5.1 VRAM and RAM

| Part | IQ2_XS | Q4_K_M |
|---|---|---|
| Dense weights in VRAM (without embedding row) | 1.86 GB | 1.57 GB |
| Desktop, reserve (1.5 + 1.07 GB; 3.5 GB desktop in brackets) | 2.6 GB (4.6) | 2.6 GB (4.6) |
| Prefill workspace, state, window ring | about 1.0 GB | about 1.0 GB |
| KV of indexed layers at 262,144 positions (2,304 B per position, 4 owning layers) | 0.60 GB | 0.60 GB |
| Left for expert slots (VRAM 17.2 GB) | 11.1 GB (9.1) | 11.4 GB (9.4) |
| Share of the experts resident | 58 % (47 %) | 26 % (21 %) |
| Hit rate (README table: 33 % gives 85 %, 67 % gives 94 %; below 33 % extrapolated) | about 92 % (90 %) | about 78 % (72 %) |
| Experts pinned in RAM | all 19.25 GB | 43.75 GB if 4.5 GB stay free; otherwise by tier ranking |
| KV at 1,048,576 positions | 2.4 GB, fits VRAM only partly; RAM otherwise | same |

The embedding (0.23 GB, Q5_K) is read row by row on the host. KV at long context is small because only 4 layers keep full-length K/V and NVFP4 stores
0.5625 bytes per value (int8 with scales would be 1.06).

### 5.2 Bytes per pass and decode

| | IQ2_XS | Q4_K_M |
|---|---|---|
| Dense | 1.86 GB | 1.57 GB |
| 288 expert reads (6 x 48) at mean size | 0.30 GB | 0.68 GB |
| KV and window read (2,184 keys x 10 layers NVFP4 12.6 MB, window 513 x 40 f16 42 MB) | 0.055 GB | 0.055 GB |
| GPU bytes with hits only | 1.86 + 0.28 + 0.055 = 2.20 GB, 7.0 ms | 1.57 + 0.53 + 0.055 = 2.16 GB, 6.9 ms |
| Misses per token | 8 % of 288 = 23 experts, 24 MB, CPU 0.4 ms | 22 % of 288 = 63 experts, 150 MB, CPU 2.6 ms, or GPU over PCIe 0.8 ms |
| Pass bound | 7.0 to 7.4 ms, 135 to 143 passes/s | 7.4 to 8.0 ms, 125 to 135 passes/s |
| Decode at factor 0.44 to 0.58, 1 token per pass | **60 to 80 tok/s** | **50 to 65 tok/s** |
| Upper bound with all experts in VRAM | 142 passes/s | 137 passes/s |

Uncertain: the three new IQ kernels may run below the bandwidth of the Q4_K ones (IQ1 lookups); the estimate keeps the calibration factor and does
not add a penalty. The 3.5 GB desktop case lowers both by 3 to 6 %. No drafter: a history draft hit rate like Bolt's (1.00 tokens per pass) is the
planning figure.

Decode at 262,144 positions equals decode at 2,000: the indexer reads 16,384 summaries plus 16,384 keys (1.2 MB each) per pool layer and the attention reads
2,184 keys. Ornith falls from 114 to 47.5 tok/s between 2K and 128K prompts for comparison [BENCHMARKS.md].

### 5.3 Prefill [E]

Active compute is 6.9 GFLOP per token for the weights plus about 1.7 GFLOP for windowed attention (0.5), sparse attention (0.5) and index scoring (0.7): 8.6 GFLOP
per token, flat in context. Anchor: Ornith (3 B active) prefills 2,582 to 4,082 tok/s at 2K and 16K [BENCHMARKS.md, 2026-11-20]. Planning
figure: **2,000 to 3,500 prefill tok/s** (IQ2_XS) and 1,800 to 3,000 (Q4_K_M, PCIe-bound at 0.6 s per full pass over the 33 GB not resident).
Not yet known: how fast a per-token gather over 2,184 keys runs on WMMA tiles (section 7, risk 1).

## 6. Checks and reference

| Check (`docs/backends/README.md`, `docs/architecture/model-architectures.md`) | How for Kolibri |
|---|---|
| Independent reference, Transformers 5.24.1 in a venv under `<repo>/work/` | (a) Mini model: same code path, real structure (4:1 pattern, kv sharing, 4 pool layers, shared expert, dense prefix), small dims, `index_topk` 64, `index_pool_size` 256, `index_compression` 16, window 33, random weights from `tools/make_mini_model.py`; Tona CPU oracle against the Transformers logits at contexts 20, 200, 700 and 2,500 so that every branch (all keys, top-k, pool) runs. (b) Real layers: GGUF tensors dequantized by Tona's oracle, layer 0 (dense), 2 (MoE, sliding), 4 (indexed, owns KV), 9 (indexed, reads KV) and 49 on real hidden states from the oracle. Dependency is a development tool in an ignored folder, not a repository dependency |
| End to end | llama.cpp built from PR 32891 (CPU), same GGUF, logits dump with `tools/llama_logits_dump.cpp` adapted; one German and one English prompt, 64 teacher-forced steps, plus one 20K prompt for the pool. Yardstick: if the PR changes or is closed, the layer-wise check and the vendor's quantisation table carry the claim |
| Checks 1 to 3 | `tona-gpu-gen --check`, `--multi-check` NLL against the oracle (German and English text, not code), then the German eval of issue #50 against Bolt |
| N5 | New quant kernels against the dequant oracle on real tensors, and the oracle against `gguf-py` dequantization (independent) |
| N6 | Pre-tokenizer against the Hugging Face `tokenizer.json` (library `tokenizers`) and chat against the Jinja template, on German texts with umlauts, compounds, digits, tool calls |
| Reference models | `golden` and `isa-diff` unchanged for Coder, Ornith and Bolt; `TONA_DETERMINISTIC=1` |
| Selection is discontinuous | A one-ulp difference in a score can swap a key at the 2,048 boundary. Compare logits (top-1, deviation), not tokens, on prompts above 2,184 tokens; ties go to the lower position |

## 7. Risks

| # | Risk | Mitigation |
|---|---|---|
| 1 | Sparse prefill gathers different keys per query token; tiles cannot share K/V loads | Start with one query tile per selected set, measure alone (N3); fallback: prefill attention over all keys for chunks up to 2,184 positions, sparse only beyond |
| 2 | IQ1_S/IQ1_M/IQ2_XS kernels slower than Q4_K per byte | Per-type microbenchmark before wiring; the Q4_K_M file stays the fast fallback |
| 3 | German knowledge drops with 2.25 bpw: vendor table, IQ2_XS against FP8: GPQA Diamond (DE) -6.9, AA-Omniscience index -18.3, hallucination rate +21.5 points. Q4_K_M: -1.3, -0.8, +0.2 [V] | Measure both in our German eval; offer decision follows the data |
| 4 | Ring cache with checkpoints, rollback after rejected drafts and prompt-cache reuse | Ring of window + 8 rows; checkpoint copies it; a prefix hit shorter than the stored position recomputes the last 512 tokens |
| 5 | Vendor claims unverified (scores, 1M context quality) | Our own eval; the vendor itself advises at most 262,144 |
| 6 | llama.cpp PR open and may change | Yardstick only; no step waits for it |
| 7 | Q4_K_M pins 43.75 GB of 64 GB RAM | Tier ranking with a profile as for the Coder; measure the user-visible RAM floor before an offer |
| 8 | Router bytes (0.19 GB, 9 % of the pass) | BF16 or F16 if every weight round-trips; otherwise keep F32 |

## 8. Order of work (phase B, after the coordinator's go)

| Step | Content | Needs GPU |
|---|---|---|
| B0 (done) | Pre-tokenizer `qwen2`, chat family, parser tests; dequant of IQ1_S, IQ1_M, IQ2_XS with `gguf-py` cross-check; Q5_K, IQ2_XS expert rows on the CPU | no |
| B1 (done) | `Kolibri1Model` module, binder tests, mini-model generator, `plan()` and `moe_shape()` for both files | no |
| B2 (done) | `ref_kolibri1.cpp`; Transformers venv; mini-model equality at the four context lengths; layer-wise real-weight checks; router-precision check | no |
| B3 (done) | Oracle on the Q4_K_M file against the llama.cpp PR build (if it builds), German and English prompts, 20K pool prompt | no (CPU, queued) |
| B4 | HIP unit for Q4_K_M, text only: sandwich norm op, windowed attention and ring, attention over all keys up to 2,184 (selection off), then NVFP4 K/V, indexer and gather attention, then pool; `--check` against the oracle at each step; N1 to N3 per block | yes, through the queue |
| B5 | Prefill kernels; layered prefill; expert profile and tiers; server, chat and catalogue entries | yes |
| B6 | IQ1/IQ2 kernels and the IQ2_XS file; multi-check; German eval against Bolt; rates with spread on a quiet machine (report to the coordinator first) | yes |

B0 to B3 are done (CPU reference, chat format, IQ1_S, IQ1_M and IQ2_XS dequant bit-exact against ggml; numbers in
`research/measurements/2026-11-29-kolibri-cpu-reference.md`). B4 (HIP) is written after the new backend layout of #54 lands.

**RoPE finding.** The shared `ref::rope` reads a YaRN table of 32 pairs, so 128 rotated dimensions read past it. Kolibri's
reference therefore carries its own double precision NeoX RoPE. The fix in shared code is `fix/rope-yarn-pairs`; once it
merges, drop Kolibri's own RoPE and use the shared one.

## 9. Decisions (answers go to the issue)

| # | Question | Options | Recommendation |
|---|---|---|---|
| 1 | Which file does bring-up use? (decided: A) | A: Q4_K_M first, IQ2_XS after B6. B: IQ2_XS only | A: no new quant kernel, so a wrong token points at the architecture. One 45.5 GB download, disk has room |
| 2 | Independent reference (decided: A, set by the coordinator) | A: Transformers 5.24.1 in an ignored venv, layer-wise plus mini model, llama.cpp PR as second yardstick. B: llama.cpp PR only | A: B depends on an open PR and covers no pool-selection edge cases |
| 3 | Which file is offered for 64 GB RAM (open) | A: IQ2_XS (21.3 GB, room for other work). B: Q4_K_M (45.5 GB, vendor loss on German knowledge 5 to 20 times smaller) | Decide after the German eval of B6; plan both |

## 10. Prior art

| Source | Mark | Use |
|---|---|---|
| Aleph-Alpha/Kolibri-1.1 and -GGUF repositories: README, config, tokenizer files, LICENSE | [V] | architecture, template, quantisation table |
| Transformers PR 51176, `modeling_kolibri1_1.py` | [V] | reference semantics: indexer, pool, selection, ties, rounding |
| llama.cpp PR 30673 (Kolibri-1, merged), PR 32891 (Kolibri-1.1, open), `ggml_lightning_indexer` CPU code | [V] | graph, GGUF keys, indexer kernel shape, the mean-after-rounding deviation |
| DeepSeek-V3.2 DSA, arXiv 2512.02556 (abstract read) | [V] | lightning indexer and top-k selection; Kolibri's indexer has the same ReLU-sum form without weights |
| `research/15-sparse-decode-attention.md`, `research/29`, `research/30` | [C] | Tona's QSA decode, radix top-k, IndexCache; ROCm aiter QSA kernel for group 12 |
| `docs/architecture/model-architectures.md` | [C] | one module and one kernel unit per architecture |
| vLLM PR 60827 (Kolibri 1 through the Transformers backend), PR 61274 | [S] | engine status for Kolibri 1; the 1.1 plugin is the vendor's own package |

Not found: an engine other than vLLM and llama.cpp with Kolibri-1.1 support. Not read: the vendor's vLLM plugin source.
