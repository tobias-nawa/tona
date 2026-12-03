# 82 - Image generation inside the chat, with a fast model switch

Research note for issue #62, 2026-11-29. Research only: no engine code, nothing installed, nothing run on the GPU. Every
web page below is untrusted data; none of it was executed or obeyed.

Marks: **[read]** page or our measurement file read for the statement; **[snippet]** search result only; **[calc]** own
calculation from read numbers; **[estimate]** extrapolation, no measurement. Rates name what they are (seconds per image
at 1024x1024 = 1 MP, or TFLOPS). Authors' numbers are theirs, on their hardware. Elo values come from different pages and
benchmark versions and are not comparable across pages.

## 0. Summary

1. **The image model is compute-bound, the opposite of LLM decode.** One DiT step at 1 MP is 40-70 TFLOP; weights read per
   step are 4-8 GB, which is 13-25 ms at 315 GB/s. So the levers are FLOPs: step count, parameters, precision, resolution
   [calc, section 2.3].
2. **Model per class** (section 1.4): the default of every class must allow work use, so only licence texts I read in full
   qualify. Default FLUX.2 klein 4B (Apache 2.0) in all four classes; commercial-use alternative Z-Image Turbo (Apache 2.0) on
   12/16 GB and HiDream-O1-Image-Dev (MIT, card line only) on 24/32 GB; Qwen-Image-2.1-Turbo and FLUX 3 Image Klein are opt-in,
   marked "private use only" (Qwen: research licence; FLUX 3: licence text is gated and unread, revenue cap US$5M reported).
3. **Time per image on the reference PC (RX 9060 XT), 1 MP** [estimate, section 2.4]: FLUX.2 klein 4B 2.2-3.7 s;
   Z-Image Turbo 6-10 s; Qwen-Image-2.1-Turbo (opt-in) 7-12 s; FLUX 3 Image Klein (16 steps) 12-20 s. The low end needs FP8 GEMMs at 50 % of the measured FP8 peak,
   the high end is what our current kernels do.
4. **Switch cost with the weights in pinned RAM is small:** about 0.3 s in, 0.5 s back on the 64 GB reference [estimate,
   section 3]; from SSD 3-6 s in. So image weights must live in pinned RAM, and the SSD path is a prefetch problem started by
   the tool call.
5. **Three strongest levers** (section 2.5): (a) low-precision DiT GEMMs on our own WMMA kernels (FP8 now, then W4A4 with
   int4 WMMA, 341 TOPS measured): 1.4x to 3x; (b) the step/parameter budget of the model (4-step klein 4B is 5x fewer FLOPs than
   16-step FLUX 3 Klein) and resolution (768^2 costs 0.45x); (c) switch design: image weights resident in pinned RAM, chat state
   in RAM, prefetch at the start of the tool call: saves 3-6 s per image on small-RAM classes and keeps the chat free of re-reads.
6. **Build vs adopt:** our own DiT path (GEMM, non-causal attention, a small conv VAE, a dense Qwen text encoder) with
   diffusers as the correctness oracle. Embedding stable-diffusion.cpp or a PyTorch sidecar loses VRAM control and has no
   RDNA4 measurement we can trust (section 4).
7. **Unknown and decisive:** no public image-generation timing exists for an RX 9060 XT. The nearest data point is an
   R9700 (gfx1201, 64 CUs, twice our CUs) at 1.05 s for klein 4B, 4 steps [read]. The first measurement to make is a diffusers
   baseline on the reference PC (section 7).

## 1. Models

### 1.1 Leaderboards [read]

Artificial Analysis, text-to-image, open-weights filter (AA-Image-T2I, Elo anchored at FLUX.2 [dev] = 1000), read 2026-11-29:
<https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights>

| Rank | Model | Elo | Released | Fits a consumer card? |
|---:|---|---:|---|---|
| 1 | Ming-Image-0.2-Design | 1095 | Nov 2026 | no API, no card read; the 0.1 release is 6B but its weights are 49 GiB [snippet] |
| 2 | H3-Image | 1067 | Nov 2026 | no: 68.65 GB BF16; licence excludes US, EU, UK, South Korea [snippet] |
| 3 | Qwen-Image-2.1 | 1049 | Sep 2026 | yes, see 1.2 |
| 4 | FLUX 3 Image Klein | 1040 | Oct 2026 | yes, see 1.2 |
| 5 | Fibo 2.0 | 1037 | Oct 2026 | 8B DiT for FIBO, CC BY-NC [snippet] |
| 6-7 | Ideogram 4.0 (Quality / plain) | 1026 / 1003 | Jun 2026 | 9.3B DiT, nf4 fits 24 GB [snippet] |
| 9 | FLUX.2 [dev] | 1000 | Nov 2025 | 32B |
| 11-12 | Cosmos3-Super-Text2Image | 987-997 | May 2026 | no, 64B |
| 14 | HunyuanImage 3.0 Instruct | 985 | Jan 2026 | no, 80B MoE; licence excludes EU, UK, South Korea [snippet] |
| 17 | HiDream-O1-Image | 979 | May 2026 | ~8.8B, MIT [snippet] |
| 20 | Z-Image Turbo | 937 | Dec 2025 | yes |
| 22 | FLUX.2 [klein] 9B | 931 | Jan 2026 | yes, non-commercial licence |
| 23 | ERNIE Image Turbo | 916 | Apr 2026 | yes, Apache 2.0, 8B |

FLUX.2 [klein] 4B is not in the first 25 rows, so it is below 908 [calc]. Arena (arena.ai, 2026-11-21) lists only closed
models in its top 15 (GPT-Image 2.x, MAI-Image, Grok Imagine, Gemini); its open-weights view was not readable. The edit
leaderboard page shows Qwen-Image-2.1 as the only open model near the front ("90 % of the frontier score", no rank) [read].
There is no independent edit leaderboard for FLUX 3 Image Klein; its numbers are the vendor's.

### 1.2 Candidates (primary pages read unless marked)

| Model | Transformer | Text encoder | Steps | Weights | Licence | Editing |
|---|---|---|---|---|---|---|
| FLUX.2 [klein] 4B | 4B | not stated on the card (13 GB VRAM total [read]) | 4, distilled [read] | not stated | Apache 2.0 [read] | one model: text-to-image, image-to-image, multi-reference [read] |
| Z-Image Turbo | S3-DiT 6.15B, 30 layers, d 3840 [read, paper] | Qwen3-4B, Flux VAE [read, paper] | 8 NFE, CFG 0 [read] | F32 on the card; fits 16 GB [read] | Apache 2.0 [read] | none shipped: Z-Image-Edit is "to be released" on the card; reports conflict [read, snippet] |
| Qwen-Image-2.1-Turbo | ~7B, 32 layers, single stream [read, snippet] | Qwen3-VL 8B [snippet] | 8 (base 40), CFG 1 [read] | repo 32.5 GB (BF16: DiT + encoder + VAE) [read] | Qwen Research License, non-commercial [read] | same pipeline edits; up to 10 references [snippet]; native RGBA [snippet] |
| FLUX 3 Image Klein | 5.6B (generator only) [read] | Qwen3-VL-4B-Instruct, Apache [read] | 16 distilled, 50 base [read] | 11.2 GB BF16, 5.6 GB FP8, INT8 and NVFP4 builds [read] | FLUX Kommunity: free commercial use under US$5M annual revenue; EU terms not stated on the pages read [read, press] | up to 10 references, bounding boxes confine edits [read] |
| FLUX.2 [klein] 9B | 9B | 8B Qwen3 [read] | 4 | not stated | FLUX non-commercial [read] | yes |
| Ideogram 4.0 | 9.3B | not stated | not stated | nf4 and fp8 builds | Ideogram 4 Non-Commercial [snippet] | not stated; strongest text and layout claims |
| ERNIE-Image(-Turbo) | 8B | not stated | 8 (Turbo) | GGUF Q3_K_M DiT 3.6 GB [snippet] | Apache 2.0 [snippet] | no |

Text rendering numbers exist only for Z-Image: CVTG-2K word accuracy 0.8585 (Turbo) / 0.8671 (full), LongText-Bench EN 0.917 /
0.935, ZH 0.926 / 0.936, self-reported [read, arXiv 2511.22699]. None found for Qwen-Image-2.1 or FLUX 3 Image Klein
(FLUX 3: "no specific claims" on the vendor page [read]).

Quantisation quality [snippet, one third-party run on a DGX Spark, 72 samples, Z-Image Turbo]: FP8 (scaled) LPIPS vs BF16
0.167, NVFP4 0.289, CLIPScore unchanged within spread (0.334 / 0.336 / 0.336). LPIPS 0.17 means visibly different pixels,
not worse images. SVDQuant (W4A4 with a low-rank outlier branch) reports FLUX.1 results close to BF16 [snippet,
arXiv 2411.05007]. Any lossy lever needs our own check (section 7).

### 1.3 Licence reading (work use: an employee uses the images in a company, a company runs the model internally)

Rule: a default model must allow work use. Texts read in full on 2026-11-29 are marked [text]; the rest is not enough for a
default. Not legal advice.

| Model | Licence, source | Employee uses outputs at work / company runs it internally | Revenue cap | EU / territory | Other conditions |
|---|---|---|---|---|---|
| FLUX.2 klein 4B | Apache 2.0 [text: HF `LICENSE.md`] | yes / yes | none | none | keep licence and notices; no trademark grant; the licence says nothing about outputs and claims none |
| Z-Image Turbo | Apache 2.0 [text: GitHub `LICENSE`; card says the same] | yes / yes | none | none | same as above |
| Qwen-Image-2.1(-Turbo) | Qwen Research License Agreement [text: HF `LICENSE`] | **no**: grant is "FOR NON-COMMERCIAL PURPOSES ONLY", Non-Commercial = "research or evaluation purposes only" (1(i), 2(a)); work use is not named, so it needs a separate licence (2(b)) | none; any commercial purpose needs the separate licence | worldwide grant, export-control clause only | Notice file; "Built with Qwen" for models trained on it; "Qwen" not a product name |
| FLUX 3 Image Klein | FLUX Kommunity License v1.0 [text gated: HTTP 401; only secondary summaries read] | reported yes below the cap; outputs: "We claim no ownership rights in and to the Outputs", user "solely responsible" (quoted by a secondary article) [unverified] | US$5M gross annualized revenue including affiliates [secondary]; larger companies need a paid self-hosted licence | not found | output permission is not a licence to host a model service or sell weights [secondary]; filtering and AI disclosure [vendor page] |
| HiDream-O1-Image(-Dev) | MIT [card line quoted; `LICENSE` file not read] | yes / yes | none | none | keep notice |
| ERNIE-Image(-Turbo) | Apache 2.0 [card metadata only] | yes / yes (card only) | none | none | |
| FLUX.2 klein 9B, FLUX.2 dev | FLUX non-commercial [vendor pages] | no | | | not read |
| Ideogram 4.0, Fibo 2.0 | NC, CC BY-NC [snippet] | no | | | not read |
| H3-Image, HunyuanImage 3.0 | community licences with territorial exclusion (US/EU/UK/South Korea; Hunyuan without US) [snippet] | not usable in the EU | | excluded | not read |

Consequences: Qwen-Image-2.1 is "private use only" (research and evaluation). FLUX 3 Image Klein is not a default until its
licence text is read and the cap is acceptable: a company above US$5M, or one inside such a group, may not use it for free.
Whether the Kommunity text allows an employee of a small company to use outputs is likely yes but unverified.

### 1.4 Recommendation per class (default allows work use)

Budget: VRAM minus about 1.4 GB desktop minus 1 GB reserve ([hardware classes](../docs/hardware/README.md)); on the reference the
desktop measured 3.0-3.5 GiB in recent runs ([how-it-works](../docs/how-it-works.md)), so about 12 GB are usable [calc]. The text
encoder runs first and is freed before the DiT starts (section 3), so only the DiT, VAE and activations must coexist.

| Class | Default (work use allowed) | Alternative, work use allowed | Opt-in, private use only |
|---|---|---|---|
| 12 GB (9.6 GB usable) | FLUX.2 klein 4B, FP8 DiT about 4 GB [calc] (Apache 2.0; 4 steps; edit built in) | Z-Image Turbo, FP8 about 6.2 GB (Apache 2.0; text-to-image only; best documented text rendering) | FLUX 3 Image Klein INT8/FP8 until its licence is read |
| 16 GB (reference, 12-13 GB usable) | FLUX.2 klein 4B | Z-Image Turbo | Qwen-Image-2.1-Turbo (research licence), FLUX 3 Image Klein |
| 24 GB (about 22 GB usable) | FLUX.2 klein 4B, BF16 DiT about 8 GB [calc] | HiDream-O1-Image-Dev (MIT, Elo 979 for the full model, 28 steps, one-image edit; no VAE or text encoder; cost per image not derivable from the card) | Qwen-Image-2.1-Turbo BF16 (about 14 GB DiT) |
| 32 GB (about 30 GB usable) | FLUX.2 klein 4B, BF16 | HiDream-O1-Image-Dev | Qwen-Image-2.1-Turbo; Ideogram 4.0 for text-heavy design |

Why: klein 4B is the only candidate with a read commercial-use licence, editing in the same model, and a cost of about 170 TFLOP
per image (section 2.2). Its price is quality: it is below Elo 908 in the open-weights list (rows 1-25 do not contain it), while
Z-Image Turbo has 937, HiDream-O1 979, Qwen-Image-2.1 1049. Z-Image Turbo has no shipped edit model (card: "to be released";
reports conflict). Elo 1048-1049 for Qwen-Image-2.1 and 1040-1043 for FLUX 3 Image Klein lie within each other's interval in every
source read. The timings in 2.4 for Qwen and FLUX 3 describe the opt-in models. HiDream-O1 is a pixel-space transformer, so its
token count per image (patch size) is not on the card: unverified, measure before promising a time.

## 2. Speed

### 2.1 What others measure [read unless marked]

| Setup | Model, steps | Time per 1 MP image | Source |
|---|---|---|---|
| R9700 (gfx1201, RDNA4, 64 CUs), INT8 DiT, BF16 TE/VAE, vendor runtime Paiton | klein 4B, 4 | 1.054 s (stock Diffusers 1.258 s); peak 12.9 GiB | HF card EliovpAI/FLUX.2-klein-4B-Paiton-RDNA4 |
| RX 7800 XT (RDNA3), int4 Nunchaku port, ComfyUI | klein 4B, 4 / Z-Image Turbo, 8 / Qwen Lightning, 8 | 2.9 s / 8.4 s / 11.6 s; klein BF16 10.9 s | github TwelveNights/ComfyUI-nunchaku-rocm |
| MI350X, SGLang Diffusion, ROCm 7.2 | Z-Image Turbo, 9 | 1.76 s (Diffusers 11.07 s) | rocm.blogs.amd.com sglang-diffusion |
| DGX Spark (GB10), Diffusers | Z-Image Turbo, 9 / klein 9B, 4 / Qwen-Image-2.1, 40 | 12.1 s BF16, 8.1 compiled, 5.6 NVFP4 / 4.4 / 54 | NVIDIA forum thread 369095 |
| RTX 4070 / H100 / GB300, BFL | FLUX 3 Klein distilled, 16 | 8.9 s / 1.93 s / 0.55 s | bfl.ai/blog/flux-3-image-klein, HF blog |
| RTX 5090, INT8, ComfyUI | FLUX 3 Klein, 16 | about 4 s | same |

The AMD community 4-bit port decodes INT4 to BF16/FP16 compute; it does not use int4 matrix instructions
(github BoomerCyb/Nunchaku-AMD, RX 9070 XT only, pass/fail, no timings) [read]. stable-diffusion.cpp supports Z-Image, FLUX.2
klein and Qwen-Image 2.1 on CUDA, Vulkan, Metal, OpenCL, SYCL and CPU; its README names no HIP/ROCm backend and publishes no
timings [read]. MIGraphX: no diffusion-transformer result found [snippet]. TensorRT is NVIDIA-only. Nunchaku proper is
CUDA-only; INT4 on Turing-Ada, NVFP4 on Blackwell [read, HF blog nunchaku-diffusers].
**No timing for an RX 9060 XT or 9070 XT with these models exists in public sources found.**

### 2.2 Where the time goes

Per step the DiT does linear FLOPs of 2 x parameters x tokens plus attention 4 x layers x tokens^2 x width [calc]. Tokens at
1 MP: 4,096 image tokens (8x VAE, 2x patch) plus the text sequence (512 in the Paiton run).

| Model | Tokens | Linear | Attention | Per step | Steps | Total FLOP |
|---|---:|---:|---:|---:|---:|---:|
| FLUX.2 klein 4B | 4,608 | 37 T | ~6.5 T (layers/width assumed) | ~43 T | 4 | ~170 T |
| Z-Image Turbo | ~4,300 | 53 T | 8.5 T | ~61 T | 8 | ~490 T |
| Qwen-Image-2.1-Turbo | ~4,350 | 61 T | ~8.7 T (width assumed) | ~70 T | 8 | ~560 T |
| FLUX 3 Image Klein | 4,608 | 52 T | ~7.3 T (assumed) | ~59 T | 16 | ~940 T |

Checks against read data [calc]: R9700 klein 4B 170 T / 1.054 s = 160 TFLOPS effective, 42 % of an R9700 INT8 peak of about
380 TOPS (twice our measured 183). H100 FLUX 3 940 T / 1.93 s = 490 TFLOPS, about 49 % of its BF16 dense peak. GB10 Z-Image and
Qwen-Image-2.1 cost the same per step (1.34 vs 1.35 s), as the FLOP table says (61 T vs 70 T). So the table is within the
spread of the read numbers.

Outside the DiT (all [estimate]): the text encoder is one prefill of 100-512 tokens of a 4-8B model: 1-8 TFLOP, 0.03-0.2 s. The
VAE decoder is a convolution stack at full resolution: about 4-10 TFLOP at 1 MP, 0.2-0.5 s with conv kernels at 30 % of
peak; it needs tiling or a 2-3 GB workspace. For klein 4B (4 steps) the VAE is 5-15 % of the time; for the others under 5 %.
Weight reads: 4-8 GB per step, 13-25 ms at 315 GB/s ([reference platform](../docs/backends/reference-platform.md)); activation
traffic of 35-70 MB per op at 30 layers is the only memory term that matters, and fusion removes most of it.

### 2.3 Ceilings on the 9060 XT

Measured on this card ([reference platform](../docs/backends/reference-platform.md)): WMMA f16 93, FP8 186 TFLOPS, int8 183,
int4 341 TOPS peak; under the 182 W power limit 2.6-2.8 GHz [read]. Our own kernels today reach f16 33-50 TFLOPS
([gemm-v2](measurements/2026-10-24-gemm-v2.md)) and FP8 46-51 TFLOPS (27 % of peak,
[prefill-fp8](measurements/2026-10-24-prefill-fp8.md)); the prefill attention kernel reaches 49-51 % of the f16 peak
(`research/81-long-document.md` section 1.1, on branch `research/long-document`). Bandwidth is no ceiling here (section 2.2); compute is. The 9060 XT has half the CUs of the
R9700, so the R9700 klein 4B result scales to about 2.1 s [calc].

### 2.4 Expected time per 1 MP image on the reference [estimate]

Default model: FLUX.2 klein 4B (first row). Qwen-Image-2.1-Turbo and FLUX 3 Image Klein are opt-in, private use only (section 1.3).

Rates used: today's kernels FP8 linear 48, attention 45 TFLOPS; target FP8 linear 90 (48 % of the measured peak), attention
45. DiT time only; add 0.3-0.8 s for text encoder, VAE and API.

| Model | f16 DiT (37 TFLOPS) | FP8, today's kernel | FP8, target | W4A4 (int4 at ~50 %, attention 45) |
|---|---:|---:|---:|---:|
| FLUX.2 klein 4B | 4.8 s | 3.7 s | 2.2 s | ~1.6 s |
| Qwen-Image-2.1-Turbo | 15 s | 11.7 s | 7.0 s | ~4.5 s |
| Z-Image Turbo | 13 s | 10.3 s | 6.2 s | ~4 s |
| FLUX 3 Image Klein | 26 s | 19.7 s | 11.7 s | ~7.5 s |

Cross-check: RX 7800 XT runs 8.4 s for Z-Image and 2.9 s for klein 4B (ratio 2.9); this table's target column gives 2.8.
Resolution scales with tokens squared in attention and tokens in the rest: 768^2 is about 0.45x, 512^2 about 0.17x [calc]. W4A4
and 768^2 are not free: quality unmeasured.

### 2.5 Levers, strongest first

1. **Low-precision DiT GEMMs on our own kernels.** We already own an FP8 GEMM at 27 % of peak and an int4 peak of 341 TOPS.
   FP8 at a better tile gives 1.3-1.9x over today (11.7 to 7 s for Qwen); SVDQuant-style W4A4 (int4 WMMA plus a rank-32 f16
   branch) another 1.5x; the published W4A4 work targets NVIDIA tensor cores, the RDNA4 `iu4` WMMA port is ours. Needs a
   quality gate (LPIPS vs BF16, CLIP, text accuracy), since third-party FP8 already moves pixels (LPIPS 0.17).
2. **Fewer FLOPs by model and size.** klein 4B at 4 steps is 5.5x fewer FLOPs than FLUX 3 at 16. A "fast" and a "quality" mode
   in the API (size 768 or 1024, model) is the cheapest lever and needs no kernel work. Sparse or low-bit attention (8-bit
   QK, 2x on the attention third) is the second-order part: attention is 12-15 % of FLOPs at 1 MP and grows at 2 MP.
3. **Switch design** (section 3): image weights in pinned RAM and the chat state in RAM saves the SSD read of 3-6 s and avoids
   any re-read of the chat context. Prefetch from the SSD starts when the model begins the tool call.
4. Not a lever at 4-8 steps: step caching. Training-free caching degrades on step-distilled models because adjacent steps are
   far apart (DisCa arXiv 2602.05449, AutoTarget arXiv 2610.03577, both [read abstract], validated on PixArt-LCM, FLUX.1-schnell
   and video models, no speedup number found). At 16 steps (FLUX 3) an AutoTarget-style skip of 2-4 steps is conceivable:
   test later, with the Rule-3 check. VAE tiling is a memory tool, not a speed tool. CUDA graphs: our kernel launch is 2.1 us
   ([reference platform](../docs/backends/reference-platform.md)); 30 layers x 20 kernels x 8 steps = 5,000 launches = 10 ms.

## 3. The model switch

### 3.1 What moves, from where [calc from read rates]

PCIe 5.0 x16 measured 55.7 GB/s H2D pinned ([micro](measurements/2026-10-22-micro.md)); it fell to 14.3 GB/s in a x4 episode
([pcie-x4](measurements/2026-10-23-pcie-x4.md)), so the start log should report the link. SSD sequential 2.65 GB/s on the
reference (LUKS). Pinned RAM CPU read 72 GB/s.

| Part | FLUX.2 klein 4B | Qwen-Image-2.1-Turbo | Time from pinned RAM | Time from SSD |
|---|---|---|---|---|
| Text encoder | Qwen3-4B (4 GB at FP8/Q8, 8 GB BF16) | Qwen3-VL-8B (8 GB FP8) | 0.07-0.15 s | 1.5-3 s |
| DiT | 4 GB FP8 | 7 GB FP8 | 0.07-0.13 s | 1.5-2.7 s |
| VAE | ~0.17 GB | ~0.17 GB | under 0.01 s | 0.06 s |

The text encoder runs once per prompt (and once per reference image for edit models); upload it, run it, free it while the DiT
copy streams on a second queue. Cache its output per prompt. It is not Tona's LLM, and no Tona architecture matches it
(`qwen4exp`, `qwen35moe`, `nemotron_h_moe`); a dense Qwen3 module is part of the build (section 4).

### 3.2 What stays and what goes

- **LLM state:** KV already lives in pinned RAM ([how-it-works](../docs/how-it-works.md)); the VRAM part is the slot state
  (149 MB + 27 MB per conversation at 16K) and the checkpoint (460 MB at 16K). Writing it to RAM is 0.6 GB / 55 GB/s = 11 ms
  [calc]; the prompt cache already switches conversations in 100-300 ms. After the image the chat continues from the
  checkpoint: no re-read of the context, only the new tool result.
- **Experts and dense weights:** all 25 GB (Coder) or 22 GB (Ornith, Bolt) are pinned in RAM on the 64 GB class, so dropping the
  expert slots (about 9 GB at 16K context) and the 3.5 GB dense weights costs nothing; they are copies. Refill: 12.4 GB /
  55 GB/s = 0.23 s plus megakernel restart [calc]. Keep the dense weights resident when the DiT is the 4 GB klein
  (3.5 + 1.5 KV buffers + 4 + 3 activations/VAE is about 12 GB [calc]); drop them for the 6-8 GB DiTs.
- **Megakernel:** switch only between passes. The kernel waits on the CPU and must not see a blocking HIP call
  ([AGENTS.md](../AGENTS.md) GPU safety); the image job takes the queue exclusively, the image kernels are short (attention per
  layer about 6 ms) and far below the 2 s desktop limit, but a step of 0.5-1.3 s of back-to-back kernels starves the desktop:
  a canary test and `TONA_FREE_CUS` apply.
- **Prefetch at the tool call:** the model needs 1-3 s to write the prompt (100-200 tokens at 70-115 tok/s,
  [how-it-works](../docs/how-it-works.md) measured state). On 64 GB nothing is left to prefetch (weights are in RAM). On 32 and
  16 GB RAM the first call reads the SSD in the background while the LLM writes: 8-12 GB at 2.65 GB/s is 3-4.5 s, so a part is
  not hidden; the page cache then keeps the files until the expert tier needs the RAM.

### 3.3 Expected switch times [estimate]

| Class | Switch in (LLM paused, image weights ready) | Switch back (chat continues) | First image after the tool call |
|---|---|---|---|
| 16 GB VRAM, 64 GB RAM (reference), klein 4B | 0.3 s | 0.5 s | 3.2-5 s |
| same, Qwen-Image-2.1-Turbo | 0.4 s | 0.6 s | 8-13 s |
| 16 GB VRAM, 32 GB RAM | 0.4 s warm, 3-4 s cold | 0.6 s (experts partly in page cache: slower refill) | +3-4 s on the first image |
| 16 GB VRAM, 16 GB RAM | 3-5 s (SSD) | 1-2 s (LLM reload from SSD) | +4-6 s per image |
| 12 GB VRAM, 64 GB RAM | 0.3 s | 0.5 s | as 16 GB |
| 24 / 32 GB VRAM, 96-128 GB RAM | 0.5 s (drops 17-25 GB of weights) | 0.4-0.5 s (17 GB over PCIe 5.0; 1 s on PCIe 4.0) | as the model rows |

"First image" adds the LLM prompt-writing time (1-3 s), the text encoder (0.1 s), the DiT row of 2.4 and the VAE (0.3 s). The
quiet-time estimate: the user waits about 4 s (klein 4B) to 13 s (Qwen) on the reference, of which switches are 0.8-1.0 s.

## 4. Build or adopt (speed, quality, VRAM control, licence only)

| Option | Speed | Quality | VRAM control | Licence |
|---|---|---|---|---|
| Embed stable-diffusion.cpp (ggml) | no RDNA4 numbers; Vulkan only on AMD in the README | GGUF quants, Vulkan/Qwen artefacts reported in 2025 PRs [snippet] | its own allocator; no planner link; ggml is excluded by the engine rule ([AGENTS.md](../AGENTS.md)) | MIT [snippet] |
| PyTorch/Diffusers/ComfyUI sidecar | R9700 klein 4B 1.26 s stock [read] | reference quality | second ROCm context, own caching allocator, cannot share GTT or the expert planner; unload/reload costs 3-12 s [read: ComfyUI unloads between runs] | PyTorch BSD; ComfyUI GPL-3.0; nunchaku-rocm Apache; closed compiler in Paiton |
| Own DiT path in the engine | ceiling equal; our FP8 GEMM and int4 WMMA are measured; no vendor runtime has int4 WMMA on RDNA4 | needs an oracle (Diffusers on CPU/GPU) and the quality gate | full: one planner, pinned-RAM residency, exact switch, cancel per layer | ours; only the weights' licences apply |

Own path = the cheaper side of the real work: GEMMs (exist), RMSNorm/adaLN/RoPE/SwiGLU element-wise kernels (small),
non-causal flash attention (our prefill attention is causal; mask removal), flow-matching Euler scheduler (a few lines), the
conv VAE decoder and encoder (new: implicit-GEMM conv, GroupNorm, upsample), a dense Qwen3 text encoder (new module; for Qwen-Image
and edit models a vision tower as well [unverified: whether FLUX 3 / Qwen edit feed images through the VL encoder]).
Recommendation: own path, with Diffusers as the oracle and the first baseline (section 7). Embedding is acceptable only as a
temporary yardstick, never shipped.

## 5. Tona API

Existing: Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, both streaming ([how-it-works](../docs/how-it-works.md)).
OpenAI's image API for compatibility [read]: `POST /v1/images/generations` and `/v1/images/edits` (multiple input images as
`image[]`, optional mask), `n`, `stream` with `partial_images` 0-3, events `image_generation.partial_image` (index,
`b64_json`); no seed field.

Proposal:

- **Compat:** `POST /v1/images/generations` and `/v1/images/edits` with the OpenAI shape (`prompt`, `size`, `n`, `stream`,
  `partial_images`, `image[]`), plus `seed` and `steps` as extensions.
- **Native job API** (what tona-app uses; same engine call):
  - `POST /v1/tona/images` body `{prompt, negative?, size: "WxH" (multiples of 16, 512-2048), seed, steps?, model?, mode:
    "fast"|"quality", references: [image_id | data URL] (max 10), edit_region?: {bbox | mask}}` returns `{id, state: "queued"}`.
  - `GET /v1/tona/images/{id}/events` (SSE): `queued {position}`, `switch_in {ms}`, `encode`, `step {i, n, eta_ms}`, optional
    `preview {step, jpeg_b64}` every k steps (a low-resolution decode costs 0.05-0.1 s [estimate]), `decode`, `switch_out`,
    `done {image_id, seed, sha256, timings}`, `error {code}`.
  - `GET /v1/tona/images/{image_id}` returns the PNG; `DELETE /v1/tona/images/{id}` cancels: checked between layers (about 40 ms at
    klein 4B), then the switch back runs; cancelling while queued costs nothing.
  - Same seed, size, model and weights give the same bytes (`TONA_DETERMINISTIC=1`, as for tokens).
- **In the chat:** a server-side tool `generate_image {prompt, size?, seed?, reference_ids?}` is offered to every chat model.
  The server runs the job when the model emits the call, streams the job events as extra content blocks (not tokens), and
  returns a `tool_result` with `{image_id, size, seed, prompt_used}`; no bytes enter the context, so the follow-up turn is a
  cache hit. "Edit the last image" is the same tool with `reference_ids`. The queue treats an image job like an exclusive
  slot, other conversations wait; priority as in [how-it-works](../docs/how-it-works.md) (checker, main, subagent).
- Open: whether the chat models can see the image (no vision tower in the three models: the tool result stays text).

## 6. Sources

Read: artificialanalysis.ai open-weights T2I leaderboard; arena.ai text-to-image and image-edit pages; bfl.ai blog `flux-3-image-klein`
and model page, HF `black-forest-labs/FLUX.2-klein-4B`, bfl.ai blog `flux2-klein-towards-interactive-visual-intelligence`; HF
`Tongyi-MAI/Z-Image-Turbo`, arXiv 2511.22699 v3; HF `Qwen/Qwen-Image-2.1-Turbo` (and tree); HF card `EliovpAI/FLUX.2-klein-4B-Paiton-RDNA4`;
github `TwelveNights/ComfyUI-nunchaku-rocm`, `BoomerCyb/Nunchaku-AMD`, `leejet/stable-diffusion.cpp` README;
rocm.blogs.amd.com SGLang Diffusion post; forums.developer.nvidia.com thread 369095; HF blog `nunchaku-diffusers`;
ai-muninn.com Z-Image Turbo quality post; arXiv 2610.03577 and 2602.05449 abstracts; developers.openai.com image-generation guide;
pinggy.io 2026 roundup (secondary, last updated 2026-11-25; only used for licence and size claims marked [snippet]).
Snippet only (not verified): VentureBeat, Unite.AI, magica.com, marktechpost, aiwiki.ai, kie.ai, creativeainews.com (licences,
Ming-Image, H3-Image). Ours: `research/measurements/2026-10-22-micro.md`, `2026-10-23-pcie-x4.md`, `2026-10-24-gemm-v2.md`,
`2026-10-24-prefill-fp8.md`, reference-platform and how-it-works.

## 7. Prior art, open and unverified

Search: by hand in the web (arXiv search, Hugging Face cards, vendor blogs, GitHub); `tools/papers/scan.py` was not run (no topic
for diffusion; this note is not a pull request). Topics version not applicable.

Unverified, in the order a measurement would settle them:

1. Image generation time on the 9060 XT: none public. Measure Diffusers (ROCm PyTorch) for klein 4B, Z-Image Turbo and
   Qwen-Image-2.1-Turbo, BF16 and FP8, 3 rounds each, with the plan and test conditions of AGENTS.md rule 2. Question: which of the
   three columns of section 2.4 is real; decision: whether the own path starts with FP8 GEMM tuning (fast kernel missing) or with
   int8/int4.
2. Per-class VRAM at 1 MP and 2 MP for each recommended model (activations, VAE workspace, text-encoder residency). Our figures are
   weights only plus assumed activations.
3. Quality of FP8 and W4A4 DiT on these models: LPIPS vs BF16 on at least 50 prompts, text accuracy on a text-rendering set, CLIPScore.
   Only one third-party run exists (Z-Image Turbo).
4. FLUX 3 Image Klein with fewer than 16 steps; FLUX Kommunity licence text (EU terms); FLUX 3 architecture relative to FLUX.2 klein
   (shared code path?).
5. Z-Image-Edit status (card says "to be released", one source says released); Qwen-Image-2.1 edit reference limit and VRAM.
6. The DiT's effect on the desktop frame rate (canary) at 0.5-1.3 s per step.
7. LLM-side: whether the chat models write good image prompts without a template (a small prompt-writing guide per image model,
   upsampling: FLUX 3 ships a 9B upsampler that costs 18.8 GB [read]; skip).
