# 72: Vision input (images in the API): architecture proposal (#46)

Result of Phase A, for decision by the maintainer. Nothing here is implemented. Measured numbers come from the llama.cpp
yardstick on one RTX 5060 Ti (shared cloud host, see [the measurement file](measurements/2026-11-29-vision-yardstick-llamacpp.md));
numbers from other projects are their authors' claims; estimates are marked [E]. Background:
[52-purpose-models.md](52-purpose-models.md) (summary points 3 and 4, "Vision-language for screenshots and UI", open check 1).

## Decisions asked for

| # | Decision | Proposal | Disadvantage |
|---|---|---|---|
| D1 | Weights | the published `mmproj` GGUF as is (BF16, 0.90 GB Ornith, 0.91 GB Coder, 1.73 GB Bolt); no own conversion | file names and tensor names follow llama.cpp's `clip` convention; a change there is our loader's problem. The Coder's `mmproj` sits in the ISTA repository whose card says Apache-2.0 while the base model says `qwen-community-1.0`: the licence line of the entry needs a decision |
| D2 | Residence | tower stays in pinned host RAM and streams layer by layer (about 33 MB per layer) through the prefill workspace while an image is encoded; **no expert slot is given up** | each image pays a PCIe transfer of 0.9 GB (about 40 to 70 ms [E] at the measured link rates, overlapped with compute); on the 32 GB RAM class the 0.9 GB comes from the page cache |
| D3 | Encoder | own HIP kernels (WMMA BF16 GEMM, varlen flash attention, fused LayerNorm and GELU), CPU reference first; one generic ViT module configured per architecture, no `ArchId` in kernel headers (gate `arch_isolation`) | new kernels; llama.cpp's encoder is the yardstick and is slow (see "Measured") so there is room, but the room is unproven on gfx1200 until Phase B |
| D4 | Image tokens in prefill | image tokens enter as embedding rows in the ordinary prefill batch (the text embedding lookup is replaced for the placeholder positions); text-only requests never touch the new code | M-RoPE positions for the image block are needed by the Qwen models (3 position axes); to check against the engine's current RoPE |
| D5 | Token budget | default cap of 1280 tokens per image (about 1.3 megapixels), settable per request through `detail` and server option; minimum 1024 tokens is not forced | the HF processor allows 16.7 MP; a 4K screenshot is downscaled by 3 times in pixels unless the user raises the cap; small text may be lost (measured, below) |
| D6 | Prompt cache and checkpoints | cache keys contain the SHA-256 of the decoded pixels for every image span; checkpoints are allowed only at span boundaries; images are encoded once per request and the embeddings are kept with the stored conversation (small: 1280 x 2048 x 2 B = 5.2 MB) | a conversation with images costs more RAM per checkpoint; old images in a long agent session spend context, so a "shrink old screenshots" policy is needed later |
| D7 | API | OpenAI `image_url` parts and Anthropic `image` blocks, base64 only in the first version; **URL fetching off by default** (see "API") | agents that pass an `http` URL get a clear error until the maintainer decides |
| D8 | Installer | the tower is part of the model entry and is installed with it, no extra choice; the offer table shows "sees images", the extra download and the extra VRAM (zero with D2) | 1.5 % more download for the Coder; a user without need cannot opt out except by a flag |
| D9 | Clients | write `modalities.input = ["text","image"]` and `attachment = true` into the OpenCode config when the server reports vision; Claude Code and Junie have no switch (see "Installer and client") | Junie documents no vision field: unverified whether it sends images at all |
| D10 | Order | CPU reference and API first (no GPU), then HIP encoder, then CUDA; decode speed unaffected is a gate | |

## Facts (verified 2026-11-29)

| Model (Tona entry) | Vision tower | `mmproj` published | Size | Licence | Source |
|---|---|---|---|---|---|
| Ornith 1.5 35B-A3B (`qwen3_5_moe`, offered alternative for coding) | yes: 27-layer ViT, hidden 1152, 16 heads, patch 16, merge 2x2, out 2048, no DeepStack | yes, in `ornith-ai/Ornith-1.5-35B-A3B-GGUF` | 902,822,240 B BF16 (447 M parameters) | MIT per card (LICENSE file missing on the Hub, see its modeldb entry) | repo tree and `config.json` |
| Coder (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`, base Qwen3.8-Flash-Next, `qwen4_exp`) | yes, same ViT shape, out 2560; ISTA kept vision experts on purpose (card, "Vision Capability") | yes, `mmproj-Qwen3.8-Flash-Next-BF16.gguf` in the same repository | 907,543,008 B | card: Apache-2.0; base card: `qwen-community-1.0` | repo tree, base `config.json`, card |
| Bolt 74B-A9B 24GB (Nemotron 3.5, `nemotron_h_moe`, the general model) | yes: C-RADIO v4-H encoder plus MLP projector; also video | yes, `mmproj-NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` | 1,733,692,736 B | OpenMDW-1.1 | card and repo tree |
| Inkling 2 Mini (candidate from the model watch, not in Tona) | yes: own tower, 23 layers, hidden 1024, patch 20, merge 2, 32 x 32 position grid, temporal patch 2, projection 4096 -> 2304 | yes (record: BF16 0.64 GB) | 0.64 GB | Apache-2.0 tag | `config.json` of the base repository, modeldb record `inkling-2-mini` (watch branch) |

The `mmproj` is a GGUF with `general.architecture = clip` and `clip.projector_type = qwen3vl_merger` (Ornith). It holds 334
tensors: per block fused `attn_qkv`, `attn_out`, `ffn_up`, `ffn_down` (BF16) and two LayerNorms with bias (F32), the patch
embedding as two 16 x 16 x 3 convolution kernels (the two temporal slices), a learned position table of 2304 rows, `v.post_ln`
and a two-layer merger `mm.0` (4608 x 4608) and `mm.2` (4608 x 2048). **No conversion is needed**; the "must be converted"
branch of the ticket does not occur. The vision tower is small against the decoder: 0.9 GB against 21.7 GB (Ornith) or 58 GB (Coder).

Image preprocessing in the HF `preprocessor_config.json`: mean and std 0.5, patch 16, merge 2, `shortest_edge` 65,536 px and
`longest_edge` 16,777,216 px; one image token covers 32 x 32 px. llama.cpp b11876 reads its own bounds (min 8,192 px, max 4,194,304 px =
at most 4096 tokens) and warns that Qwen-VL needs at least 1024 image tokens for grounding.

**The vision design must fit more than one architecture.** Inkling 2 Mini has a different tower (hidden 1024, patch 20, 23
layers, `inkling2_vision`), Bolt a third (C-RADIO). One ViT building block set (patch embed as GEMM, pre-LN transformer blocks
with 2D position handling, merge MLP) covers Qwen and Inkling by configuration; C-RADIO needs its own variant (registers,
different position handling). The registry pattern of `engine/backend/` therefore applies: a vision module per tower family
behind one interface (`encode(image) -> rows`), kernels without architecture identifiers. Inkling is not run in Phase A (the
VM has llama.cpp b11876, the model needs b12611 or newer); it is a planned run.

## Measured: the llama.cpp yardstick

[Measurement file](measurements/2026-11-29-vision-yardstick-llamacpp.md); 20 generated screenshots in `bench/vision/`, 3 rounds,
RTX 5060 Ti on a shared cloud host, llama.cpp b11876, spread under 2 % between rounds. The numbers are the floor to beat
and the quality reference, not Tona rates.

| | Ornith 35B Q4_K_M | Coder IQ1_M | Bolt 74B |
|---|---|---|---|
| answers right, per round | 20, 20, 20 of 20 | 20, 20, 20 | 19, 19, 19 (one fixed miss: a line number) |
| image tokens, 1920 x 1080 page | 2042 | 2042 | 2042 |
| encoder, 1080p page (ms, min-max) | 1366 (1356-1372) | 1384 (1370-1409) | 994 (990-1004) |
| encoder, mean over the 20 images (ms) | 144 | 148 | 125 |
| image prefill, 1080p page (ms) | 2621 | 5798 | 3543 |
| image prefill, mean over the 20 images (ms) | 679 | 1523 | 948 |
| image prefill, marginal rate (tokens/s) | 853 | 386 | 628 |

- The encoder reaches 11 to 19 TFLOPS by the flop model (peak of that GPU is several times higher, ours on gfx1200 is 97 TFLOPS BF16
  measured): about 8 to 17 % of the image cost for the MoE models, so the language-model prefill of the image tokens matters more than
  the encoder. That is where Tona's own MoE prefill (1.4 to 4.1 K tokens/s on the reference) beats llama.cpp's offloaded path.
- `--image-max-tokens 1024` kept 20 of 20 and cut the 1080p page to 1010 tokens, 398 ms encoder, 1307 ms image prefill; `--image-min-tokens 1024`
  made the set 2.5 times as expensive for no gain here. Token bounds are the cheapest lever and the basis of D5.
- The set is easy (60 of 60 right twice): it is a smoke gate, not a discriminating test. Phase B needs a harder set first.


## Prior art

| Item | Status (2026-11-29) | What we take, what we do better |
|---|---|---|
| llama.cpp `libmtmd` ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/mtmd/README.md)) | merged, "heavy development" | the file format (published mmproj), the token bounds as per-model values; we run the encoder in the engine's own memory plan instead of a second ggml graph with its own compute buffer (1,134 MiB estimated worst case in the yardstick) |
| [#16842](https://github.com/ggml-org/llama.cpp/issues/16842) Qwen-VL grounding needs `smart_resize` and 1024 minimum tokens | closed, fixed by [#16878](https://github.com/ggml-org/llama.cpp/pull/16878) (min/max pixels) | follow the reference `smart_resize`; test grounding on our own set |
| [#17071](https://github.com/ggml-org/llama.cpp/issues/17071) assert after a context checkpoint with mtmd tokens | closed 2025-11-09 (fix PR #17045, not verified by us) | the trap D6 avoids: image spans are first-class in cache keys |
| [#22582](https://github.com/ggml-org/llama.cpp/issues/22582) 82 s encode in `llama-server` (Qwen3.5-9B, 7900 XTX) | closed, not planned; cause unproven | encoder speed is a real risk on AMD; measure early (Phase B step 1) |
| [#19543](https://github.com/ggml-org/llama.cpp/issues/19543) Qwen3-VL ViT operators missing on SYCL, CPU fallback | status not verified (search snippet) | all operators of the tower are plain GEMM, LayerNorm, GELU, softmax attention: no fallback needed |
| [#17801](https://github.com/ggml-org/llama.cpp/issues/17801) large images with flash attention hit INT_MAX in a copy | status not verified (snippet) | tile the attention over patch blocks from the start |
| [vLLM CUDA graphs for the ViT](https://docs.vllm.ai/en/latest/design/cuda_graphs_multimodal/) | documented; PRs #35963, #38061 merge status not verified | 12 to 20 % lower mean latency on GB200 (their numbers); shape-bucketed graphs help only above small images, relevant for the CUDA side, not first |
| [vLLM encoder cache and prefix hash](https://docs.vllm.ai/en/latest/design/prefix_caching.html) | documented | image hash as part of the block key: adopted as D6 |
| [SGLang ViT CUDA graph](https://docs.sglang.io/advanced_features/cuda_graph_for_multi_modal_encoder.html) | documented | same; keyed by sequence length |
| [vLLM FP8 ViT attention](https://docs.vllm.ai/en/latest/features/quantization/) (page "FP8 ViT Encoder Attention") | documented | ChartQA 0.780 BF16 vs 0.776 FP8 on Qwen3-VL-8B; slower at HD size; gains only at QHD/4K: not first step |
| [Qwen3-VL report, arXiv 2511.21631](https://arxiv.org/abs/2511.21631) | read (abstract and first part) | tower facts; Qwen3.5 variants set `deepstack_visual_indexes` empty, so no DeepStack outputs are needed (verified in the configs above) |
| [FocusUI, arXiv 2601.03928](https://arxiv.org/abs/2601.03928) | read via summary (not verified in full) | trained token selection keeps ScreenSpot-Pro 45.1 vs 48.3 at 30 % of tokens; FastV, HiPrune, VisionZip lose far more on UI grounding; needs training, so not adopted. Lesson adopted: keep original position ids if tokens are ever dropped |
| [Information Horizon, arXiv 2512.07580](https://arxiv.org/abs/2512.07580), [Who Speaks for the Pruned, arXiv 2609.03158](https://arxiv.org/abs/2609.03158) | summary only, unverified | pruning inside the LLM gains little and breaks OCR; so the lever is the pixel cap, not pruning |
| [GUIPruner, arXiv 2602.23235](https://arxiv.org/abs/2602.23235) | summary only | lower the resolution of old screenshots in agent history: candidate for a later policy |
| [POINTS-GUI, arXiv 2602.06391](https://arxiv.org/abs/2602.06391), [ScreenSpot-Pro, arXiv 2504.07981](https://arxiv.org/abs/2504.07981), zoom-and-crop papers (RegionFocus 2505.00684, LASER 2509.04243) | summaries only | small targets need resolution; a two-pass "downscaled full view, then crop" tool is a better use of tokens than one 4K image: later |
| [VLCache, arXiv 2512.12977](https://arxiv.org/abs/2512.12977) | research prototype | reuse of ViT embeddings by pixel hash: our D6 keeps embeddings per stored conversation |

Search: manual, by two research agents (web and GitHub); `tools/papers/topics.toml` v1 has no vision topic, so
`tools/papers/scan.py` was not used and the coverage ledger is not touched. Window: 2025-05 to 2026-11-29. Items marked
"summary only" or "not verified" were read through search snippets or fetch summaries, not in full.

## Memory: where the tower lives next to the expert arena (16 GB VRAM)

Expert slots are allocated last, from what free VRAM leaves after a 1,024 MB reserve ([how-it-works.md](../docs/how-it-works.md#how-the-engine-uses-ram-and-vram)).
A resident BF16 tower of 0.9 GB would take slots from every request, text-only ones included, against rule 1 ("the reference
never gets worse"). Options:

| Option | VRAM cost for text-only | Image cost | Verdict |
|---|---|---|---|
| resident BF16 tower | 0.9 GB of slots (about a tenth of the slot memory [E]) | none | rejected: costs decode for everybody |
| resident FP8 tower | 0.45 GB | none, quality unmeasured | later option |
| **stream layers from pinned RAM into the prefill workspace** | **0** | 0.9 GB over PCIe per image batch, overlapped | **proposal** |
| load on the first image, free after | 0 | seconds per cold image | rejected: slots are not returned cheaply |

The prefill workspace (807 MB) is free between prefills and already holds extra expert slots then. The activations of the
encoder are small with a flash-attention kernel: 4096 patches x 1152 x 2 B = 9.4 MB per tensor, 35 MB for the MLP
intermediate. Weights per layer are 33 MB, so two layer buffers (66 MB) double-buffer the stream. **An image encoder run
therefore needs about 100 MB of workspace and no permanent VRAM.** Several images in one request are encoded one after
the other; encoding one image while a previous conversation decodes is not planned (GPU safety: no second consumer of the
GPU beside the megakernel, see AGENTS.md).

## How image tokens enter prefill

1. Preprocess on the CPU (decode PNG/JPEG/WebP, `smart_resize` to multiples of 32 within the pixel cap, normalise, cut patches);
   the CPU reference encoder is the ground truth for quality.
2. Encoder: patch embedding as a GEMM, learned position table interpolated to the grid, 27 blocks (QKV GEMM, 2D RoPE on Q and
   K, varlen flash attention over one image, output GEMM, MLP with GELU-tanh), post-LN, merge MLP: `P` patches in, `P/4` rows out.
3. The rows replace the embedding lookup at the placeholder positions of the prompt (`<|vision_start|>`, image pad tokens,
   `<|vision_end|>`); the text prefill then runs as today. M-RoPE gives the image block (t, h, w) positions; the text after
   it continues from the largest.
4. Image tokens go through the same chunked prefill as text; the MoE layers see them like text tokens (all experts get hit, so
   an image batch is as expensive as the same number of text tokens: measured below as "image prefill").

Cost model [E]: the encoder is compute-bound, `0.82 GFLOP x P + 4 x P^2 x 1152 x 27 FLOP` for `P` patches (15 TFLOP for a 1080p
screenshot of 8,160 patches), against 97 TFLOPS BF16 measured peak on the reference GPU: about 0.15 s at full speed,
0.3 to 0.5 s at 30 to 50 % efficiency. The language-model prefill of the image tokens is the larger part for the MoE
models when experts stream from RAM (see the yardstick).

## Prompt cache, checkpoints, stored conversations

- A prefix hit is valid only if every image span in the prefix has the same pixel hash; the hash goes into the cache key
  next to the token ids (vLLM does the same, SGLang pads with the hash).
- Checkpoints inside an image span are not taken: a span is atomic. The model state after the last image token is a
  normal checkpoint position.
- The stored conversation keeps the embedding rows of each image (5.2 MB at 1280 tokens x 2048 x 2 B for Ornith, 6.5 MB for
  the Coder), so a restored conversation does not re-encode; the SSD copy hashes them.
- Context budget: an image of 1280 tokens costs 1280 tokens of KV like text. Agents that screenshot after every step fill
  a 64K context in 50 steps; the lever is an age policy for old images (replace by a text note or a smaller version), which
  is a client concern first (OpenCode attachment resizing exists in its config) and a server option later.
- llama.cpp's server had cache and checkpoint bugs with image tokens (#17071, #16391, #22128, see above): the risk is in
  the interaction, so the test plan must include "same image twice", "image then follow-up text", "two conversations".

## API

- OpenAI chat completions: `content` parts `{"type":"image_url","image_url":{"url":"data:image/png;base64,...","detail":"low|high|auto"}}`
  (the current code maps parts to the text `[image omitted]` in `engine/server/api.cpp`, line 20). Anthropic messages:
  `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}`, also inside `tool_result` content
  (Claude Code returns screenshots from its Read tool that way). Formats PNG, JPEG, WebP, non-animated GIF.
- Limits proposed: 10 images per request, 20 MB per decoded image, 40 MP before resize, 64 MB request body; a decode failure
  is HTTP 400 with the OpenAI error shape. A request with images to a model without tower: HTTP 400 `invalid_request_error`
  with a clear message, not silent dropping.
- **URL fetching: do not build, decide.** Risks: SSRF to loopback and link-local services (the server holds the user's other
  local services within reach), redirects to private addresses, DNS rebinding, unbounded downloads, slow-loris. llama.cpp
  blocks private addresses by default (`--media-allow-private-urls` lifts it); vLLM has `--allowed-media-domains`, bans
  redirects with `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` and times fetches out at 5 s for images (docs; not verified in code).
  Proposal if wanted at all: off by default; an allow-list of host names; resolve the name once and pin the address; refuse
  private, loopback, link-local and multicast ranges after resolution; no redirects; 20 MB and 5 s caps; `https` only. Local
  file paths as `image_url` (llama.cpp accepts them) are never accepted.

## Installer and client

Read first: [52](52-purpose-models.md) "Switching" (one recommendation and at most one alternative per class; one model at
a time) and "Local web app" (the control point and `tona` subcommands; agents use the OpenAI/Anthropic routes).

### (1) Installer (`installer/`, `tona setup`)

- Vision is a property of the model, not a purpose of its own in the offer. The offer table gets one more column,
  **Sees images** with `yes` or `no`, and for `yes` the extra download and extra VRAM in the detail line, for example
  "yes, +0.9 GB download, +0 GB VRAM". Source of the facts: the modeldb `modalities.input` field (exists, see
  `data/modeldb/schema.json`) plus a new per-entry catalog file with role `mmproj` in `toolchain/models.toml` (size and SHA-256
  are pinned like every other file, `installer/core/catalog.h` already carries `files[]`).
- It is **on, not a choice**: the tower comes with the model. Reasons: one recommendation plus one alternative per class is
  the product rule; the cost is 1.5 % of the Coder download, 2.4 % of Ornith, 7.9 % of Bolt (1.73 of 22.0 GB); with the
  streaming design it costs no VRAM, only 0.9 to 1.7 GB of host RAM (pinned). Opt-out: `--no-vision` in `tona setup`
  for disk-limited machines, not shown in the table. This follows the "documents and images" row of the offer
  (`data/modeldb/offer.json`, status "coming"): vision input for screenshots can be the first thing that row delivers.
- The "documents and images" task entry in the offer is a different, later purpose (OCR/document models such as the ones in
  the model watch); it does not need the Coder's tower.

### (2) Client side: how each tool learns that images are accepted

What Tona writes today (verified in `engine/client/`): `agent_opencode.cpp` writes the provider as inline config through
`OPENCODE_CONFIG_CONTENT` with `tool_call`, `reasoning`, `interleaved`, `limit`, **no `modalities`, no `attachment`**;
`agent_junie.cpp` writes a profile `tona.json` with `id`, `baseUrl`, `apiType`, `displayName`, `providerName`, `apiKey`,
`extraHeaders`, `extraBody`, `maxContextLength`; `agent_claude.cpp` sets environment variables only (`ANTHROPIC_BASE_URL`,
`ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, custom header).

| Tool | How it learns | What Tona does | Source |
|---|---|---|---|
| OpenCode (installed here: 1.18.35) | per model `modalities.input` (enum `text, audio, image, video, pdf`) and `attachment` (boolean) in the provider model config; a newer `capabilities.input` form exists in the schema for `providers` | add `"modalities":{"input":["text","image"],"output":["text"]}` and `"attachment":true` to the model object, only if `/status` reports vision. Verify against the 1.18 schema and with a screenshot run before shipping | [config schema](https://opencode.ai/config.json) (read here: `ProviderConfig.models.*.modalities`, `.attachment`); [models docs](https://opencode.ai/docs/models/) |
| Claude Code | no per-model switch: `ANTHROPIC_*_SUPPORTED_CAPABILITIES` lists only effort and thinking values and has no effect behind `ANTHROPIC_BASE_URL`; the Read tool returns PNG/JPEG/GIF/WebP as visual content | nothing to configure; the server must accept `image` blocks in `messages` and inside `tool_result`; error clearly otherwise | [model configuration](https://code.claude.com/docs/en/model-config), [LLM gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol), [tools reference](https://code.claude.com/docs/en/tools-reference) (read by the research agent through fetch summaries; the gateway protocol page only in part) |
| Junie | profile keys documented: `id, baseUrl, apiType, apiKey, extraHeaders, extraBody, temperature, maxContextLength, efforts, ...`; **no vision or modality field is documented** | keep the profile; test whether Junie sends images to a custom model at all; if it does not, say so in the docs rather than promise it | [custom models](https://junie.jetbrains.com/docs/custom-llm-models.html) |
| Others reading the server | llama.cpp advertises `/props` `modalities.vision` and `/v1/models` `architecture.input_modalities`; Ollama `/api/show` `capabilities: ["vision"]` | add the same fields to Tona's `/v1/models` and `/status` so autodetecting clients (Continue, Open WebUI, own tools) work; which of them autodetect is **not verified** | [llama.cpp server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), [Ollama API](https://github.com/ollama/ollama/blob/main/docs/api.md) |

The config follows the state of the running server (`n_ctx` already does): the client reads `vision` from `/status` and
writes the fields only when true, so a text-only model never advertises images.

### (3) Status and TUI

Yes, show it, small: `/status` gets `"vision": {"loaded": true, "tokens_max": 1280, "tower_mb": 903}` next to `config`; the
`tona-top` header line gets one word, `vision`, in the model row (the TUI stays as decided in 52: status, model start and stop,
link); a running image request shows the phase `encode` before `prefill` in the conversation state (today `prefill`, `decode`,
`waiting`), because an encode of a large screenshot takes visible time. The load phases list gets "vision tower" with its size.
The web app's control page shows the same fact in the catalogue ("sees images").

## Order of work

1. (no GPU) tower loader for the `clip` GGUF, preprocessing (`smart_resize`, patching), CPU reference encoder, image parts in
   both APIs with the 400 behaviour, cache keys with pixel hashes, `/status` and `/v1/models` fields; text-only path bit-exact
   (`TONA_DETERMINISTIC=1`, mini-model token check) is the gate.
2. HIP encoder on gfx1200 against the CPU reference (cosine similarity of the output rows, then answer checks on the 20-image set
   against the llama.cpp numbers); measure encoder ms and image prefill with spread; decode speed with and without the vision
   code present must be equal.
3. CUDA encoder on `vast` (on the unified `feat/cuda` branch).
4. Installer entry, client config fields, docs; second tower family (Inkling) and C-RADIO (Bolt) after Qwen.
5. Later options: FP8 tower, position-preserving token reduction, age policy for old screenshots, URL fetching if wanted.

## Expected rates [E]

Cost model for a 1 MP screenshot capped at 1010 tokens (4,032 patches): encoder 5.3 TFLOP, so **0.10 to 0.2 s at 25 to 50 % of the
97 TFLOPS BF16 peak** (llama.cpp reached 11 to 19 TFLOPS on a different GPU: our target is 2 to 4 times that); image
prefill 1010 tokens at the reference prefill rates of the offer table (Ornith 2.6 to 4.1 K, Coder 1.85 K, Bolt 1.4 to 1.6 K
tokens/s) is 0.25 to 0.4 s (Ornith), 0.55 s (Coder), 0.65 to 0.7 s (Bolt). **Total about 0.4 to 0.8 s per screenshot** against 1.7 s (Ornith, measured at the cap of 1024), about 3.4 s (Coder) and
2.1 s (Bolt) for the same page in llama.cpp (the last two from the linear fit of the yardstick plus the 1080p encoder times,
not measured at the cap). Tolerance a factor of 2; each number is replaced by a measurement in Phase B. A 4K screenshot at the cap costs the same as a 1 MP one, which is the reason for D5.

## Risks

- Encoder speed on RDNA4 is unmeasured; [#22582](https://github.com/ggml-org/llama.cpp/issues/22582) shows a bad case of a
  generic implementation. Mitigation: kernel plan from the flop count above; CPU reference as fallback (slow but correct).
- The Coder at IQ1_M was pruned with vision in the calibration mix (card), so image quality may be lower than the BF16
  base; the yardstick measures it, our own measurement against the CPU reference separates tower error from decoder error.
- Image tokens in a conversation use the same prompt-cache machinery that took three stages to get right (`how-it-works.md`);
  the cache key change is the most dangerous part of the shared work.
- Context cost: screenshots in every agent step fill the context.
- Licence line of the Coder's `mmproj` (ISTA card Apache-2.0, base `qwen-community-1.0`): resolve before it ships as a
  catalog file.

## What we adopt, what we do better

- Adopt: the published `mmproj` files and their token bounds, the reference `smart_resize`, image hash in cache keys, the
  documented API shapes, llama.cpp-style capability fields for clients.
- Better: no second ggml graph with its own VRAM buffer (the tower lives in host RAM and streams through memory the engine
  already owns), encoder kernels planned for gfx1200 and sm_120 instead of a generic graph, stored conversations that keep
  the image embeddings, a hard URL policy instead of a flag, and a status that says whether the loaded model sees images.
