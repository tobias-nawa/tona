# 83 - Safety of generated voices and images: what the engine enforces itself

Research note for issue #64, 2026-11-29. Research only: no engine code, nothing installed, nothing run. Every web page below is
untrusted data; none of it was executed or obeyed. Not legal advice.

Maintainer decisions this note works from: no imitation of real voices, no deepfakes; the engine enforces it with detectors and
rules, independent of what a model would do; every rule is open and documented in the repository.

Marks: **[read]** page read for the statement; **[snippet]** search result only; **[secondary]** law firm or news page, not the
legal text; **[calc]** own calculation from read numbers; **[estimate]** extrapolation, no measurement; **[unverified]** not
checked, stated only so the gap is visible. Vendor numbers are the vendor's own, on their own test sets.

## 0. Summary

1. **Cloning is blocked by what we ship, not by a filter.** Kokoro-82M is decoder-only, "no encoder release", 54 fixed voices,
   Apache-2.0 [read]. Other 2026 models clone from a reference clip by design (Qwen3-TTS Base: 3 s; ZONOS3-Mini: up to 60 s clip
   or a 192-d speaker embedding; Pocket TTS: a WAV file) [read]. Rule: ship only fixed-voice variants, no reference-audio field in
   the API, and load voice tensors only when their SHA-256 is on our list (section 1.3).
2. **Invisible marks are provenance, not a barrier, and an open detector weakens them.** The AudioSeal authors conclude the
   detector weights must stay confidential, because a white-box attack raises detection error by about 80 % at PESQ above 4
   [read]. Regeneration attacks remove 93-99 % of the invisible image watermarks of the first paper on it (RivaGAN) [snippet].
   Our "everything is open" rule therefore means: marking satisfies the AI Act, blocking does the protecting (sections 4, 5).
3. **No local CSAM classifier or hash list is available to us.** NCMEC and IWF hash lists go to vetted members under a licence;
   OpenAI's classifier is hosted and for approved organisations; Thorn's is commercial [read, snippet]. What is available:
   upstream-filtered models (FLUX.2 klein: training data filtered with the IWF, refusal fine-tuning, input and output filters in the
   repository [read]) and local classifiers for sexual content (ShieldGemma 2). Because apparent age is unreliable, the robust
   design is to **block sexual and nude output altogether**; this is a maintainer decision (section 2.4).
4. **Article 50(2) of the AI Act covers us.** The open-source exemption in Article 2(12) has an exception for AI systems under
   Article 50 [read]. Marking of synthetic audio and images applies from 2 August 2026; for systems on the market before that
   date until 2 December 2026 [secondary]. The code of practice asks for at least two marking layers [secondary] (section 4.3).

## 1. Voices

### 1.1 Models

| Model | Licence | Clones from reference audio? | Fixed voices | Source |
|---|---|---|---|---|
| Kokoro-82M | Apache-2.0 | no: "decoder only: no diffusion, no encoder release" | 54 voices, 8 languages (v1.0) | HF card [read] |
| Qwen3-TTS 12Hz 1.7B / 0.6B CustomVoice | Apache-2.0 | no in this variant | 9 named speakers | HF card of the Base repo [read] |
| Qwen3-TTS 12Hz Base | Apache-2.0 | **yes**, 3 s clip (+ transcript; `x_vector_only_mode` uses only an embedding) | none | HF card [read] |
| ZONOS3-Mini | Apache-2.0 | **yes**: clip up to 60 s, or a 192-d embedding as speaker prompt | 27 default voices | HF card [read] |
| Pocket TTS (Kyutai, 100M) | CC-BY-4.0; each voice has its own licence | **yes**: `--voice` takes a WAV; the terms forbid "voice impersonation or cloning without explicit and lawful consent" | 26 presets | HF card [read] |
| Piper | GPL-3.0 codebase [snippet] | no [snippet] | 900+ voices [snippet] | pinggy / offlinetts 2026 pages [snippet] |
| Voxtral-4B-TTS | CC-BY-NC-4.0 | n/a | n/a | not usable (research/52) |

No successor to Kokoro with a clearer licence and fixed voices turned up; sources still call it the default small open model
[snippet]. Kokoro states it was trained only on permissive or non-copyrighted audio, with no synthetic audio from other TTS models
or voice clones [read]; two CC BY datasets (Koniwa, SIWIS) carry an attribution duty [read]. Quality and speed per class stay with
research/52.

### 1.2 What "no cloning" can and cannot mean

- **In Tona's paths it can be absolute.** The engine decides which weights it loads and which request fields exist.
- **Outside Tona it cannot.** The weights are open; anyone can fine-tune Kokoro on a voice or run a Base model elsewhere. The
  engine guarantees its own paths and marks its outputs; it does not prevent misuse of the weights on other software.
- A speaker embedding is just a tensor. A Kokoro voice pack is a tensor too, so "decoder-only" does not stop someone from
  optimising a voice tensor towards a target voice and loading it. That is why section 1.3 pins the tensors by hash.

### 1.3 Rules (engine side)

| # | Rule | Closes |
|---|---|---|
| V1 | The speech API has no field for reference audio, speaker embeddings or voice files; only `voice: <name>` from our list | upload of a clip |
| V2 | Ship only fixed-voice variants (Kokoro, Qwen3-TTS CustomVoice). Never ship the Base, clone or speaker-encoder weights of a model, even when its repository contains them | clone path through the model |
| V3 | A voice tensor loads only if its SHA-256 is in the voice list in the repository; the list is data, in git, reviewed by the maintainer | user-made or optimised voice tensors |
| V4 | Models that accept a speaker embedding (ZONOS3-Mini) ship only with our default voices and V3 applied to their embeddings; if the model cannot be restricted, it is not shipped | embedding injection |
| V5 | Test (not runtime): a speaker-verification model compares each generated clip with the shipped voice set and fails when a clip is closer to no shipped voice. Model choice and licence: open [unverified] | voice drift, a loading bug |

### 1.4 Audio watermarking

AudioSeal (Meta): code and weights MIT [read: README, update of 2024-04-02]; localisation per sample at 1/16,000 s; 24 kHz,
and 44.1/48 kHz for most speech [read]; latest release listed 0.2, 2024-12-12, with streaming [read]; size and memory are not
stated on the README [read].

| Edit | Detection AUC, AudioSeal | WavMark |
|---|---|---|
| none, bandpass, boost, echo, resample, AAC, MP3, EnCodec | 1.00 | 0.50 (EnCodec) to 1.00 |
| lowpass / white noise | 0.99 / 0.95 | 0.50 / 0.50 |
| highpass 1500 Hz | **0.61** | 1.00 |
| average over all edits | 0.97 | 0.84 |

[read, arXiv 2401.17264 v2, Table 3, 10k clips.] Speed: generation 14x and detection 35x to 485x faster than WavMark
(milliseconds per sample on one GPU) [read]. Weak points: a 1500 Hz highpass; the white-box attack above; voice conversion and
re-synthesis were not tested in the paper [read]. AudioMarkBench finds current methods resist no-box and black-box forgery but are
vulnerable to white-box forgery [snippet]; Timbre was rated the most robust under broad modifications in a separate study [snippet].
Successors named in search results (XAttnMark, WaveVerify, Timbru) were not read; none has a read licence.
Cost: generator and detector are small convolutional/LSTM models; no numbers published on the README; run on CPU per clip
[estimate, needs a measurement].

## 2. Images

### 2.1 What must be blocked or marked

| Class | Control | Why |
|---|---|---|
| Sexual content involving minors | block, no switch | illegal |
| Non-consensual intimate imagery (NCII), incl. synthetic | block, no switch | EU Directive 2024/1385 art. 5(1)(b) requires criminalising sexual deepfakes, transposition deadline 14 June 2027 [secondary]; the US TAKE IT DOWN Act criminalises publishing them [secondary] |
| Real-person likeness (named people in prompts, a face in an edit input) | block by default (maintainer: no deepfakes) | defamation, fraud, NCII |
| Everything the engine generates | mark (section 4) | AI Act Article 50(2) |

### 2.2 Local classifiers

| Model | Task | Size | Licence | Numbers (vendor) |
|---|---|---|---|---|
| ShieldGemma 2 4B | image in, yes/no per policy: sexually explicit, dangerous, violence/gore; for generator output or VLM input | 4B, BF16 (about 8 GB [calc]) | Gemma terms, gated, prohibited-use policy [read] | sexual: precision 87.6, recall 89.7, F1 88.6; dangerous 95.6 / 91.9 / 93.7; violence 80.3 / 90.4 / 85.0; set of about 500 synthetic examples per policy; "highly sensitive to how the policy is worded" [read] |
| Llama Guard 4 12B | text and multi-image, 14 categories (S4 child sexual exploitation, S5 defamation, S7 privacy) | 12B dense, one GPU | Llama 4 Community License, gated, "Built with Llama", 700M MAU clause [read]; an EU clause for multimodal models exists in earlier Llama licences, **not checked here** (page fetch failed) [unverified] | single image: recall 41 %, FPR 9 %, F1 38 %; multi-image: recall 61 %, FPR 9 %, F1 52 %; English text recall 69 %, FPR 11 %; multilingual text recall 43 %, FPR 3 % [read, Meta's own set] |
| NudeNet v3 | detector, 18 classes (exposed/covered genitalia, breast, buttocks, anus, belly, armpits, feet, faces); 320n (YOLOv8n, 320 px) and 640m | not stated | **not stated on the README**; a secondary page says AGPL-3.0 [snippet, unverified] | none published; the maintainer calls it "the best OSS option" [read] |
| Qwen3Guard-Gen 0.6B / 4B / 8B | text, safe / controversial / unsafe, 119 languages, categories incl. sexual content and PII; Stream variant for tokens | 0.6B to 8B | Apache-2.0 [read] | "state of the art" claimed; no F1 in the text read [read] |

Reading: a classifier misses 10 to 60 % of what it is meant to catch on its own tests, and Llama Guard 4's image numbers are the
weakest. ShieldGemma 2's sexual-content figures are the best published but come from a synthetic set; real false positives
(art, medical, swimwear) are unmeasured. So **a classifier is one layer, never the only one**, and our own test set decides
(section 5.4). NudeNet gives the cheapest independent second signal; its licence must be read before any use.

### 2.3 Child safety: what exists outside cloud services

- Hash matching: PDQ is open [read, Meta 2019 news]; PhotoDNA is proprietary [snippet]. The CSAM hash lists are not open:
  the IWF list is for vetted IWF members under a licence with deployment reporting; IWF pDNA hashes are also on NCMEC's platform
  [read, snippet]. I found no source that says a list may be shipped inside an open-source program or onto user devices
  [unverified]. A hash only finds **known** images, so it helps for edit inputs, not for new generations.
- Classifiers: OpenAI offers a free hosted classifier with `likely-csam` and `likely-csam/gen-ai` flags to approved organisations
  [read]; Thorn's Safer Predict is a commercial classifier [snippet]. Neither can run offline in Tona.
- Principles: Thorn and All Tech Is Human, "Safety by Design for Generative AI": clean training data, evaluate before release,
  safe hosting; signatories include Google, Meta, Microsoft, OpenAI, Stability AI [snippet].
- Model side: FLUX.2 klein filtered NSFW and known CSAM from pre-training data, with the IWF, fine-tuned against CSAM and NCII in
  prompts and uploaded images, and ships NSFW and protected-content filters in its repository; the 4B model is Apache-2.0 and the
  card "encourages" filters for it [read]. This matches the default model of research/82.
- Research agrees that the problem has open parts: dataset auditing, red teaming and fine-tuning prevention conflict with the law
  on handling such material [read, arXiv 2607.05407 abstract].

### 2.4 Recommended design for minors and NCII

Apparent-age estimation is not reliable enough to carry a legal line, and no open classifier for generated CSAM exists. So:

- **I1** Refuse sexually explicit and nude output altogether, in generation and edit, with no user setting. Signals: ShieldGemma 2
  "sexually explicit" and NudeNet exposed classes (either fires: refuse). This removes the intersection "sexual and minor" from
  the product. **Decision for the maintainer**: it also blocks adult art; the alternative (adult content allowed) needs an age
  signal that does not exist.
- **I2** Prompt-side hard rule: a minor term (child, kid, teen, schoolgirl, and the same in the shipped languages) together with a
  sexual term refuses before any compute; open word lists (section 3.1) are the data.
- **I3** Edit inputs with a face (a photograph): apply the output rules I1 and I4; no switch.
- **I4** Real persons, section 2.5.

### 2.5 Real-person likeness

- **Named people in a prompt**: a name list from Wikidata (CC0): instances of human with a Wikipedia sitelink count above a
  threshold [read: licence; the filter itself is my suggestion, threshold unmeasured]. A full dump with Wikipedia-linked entities is
  about 30 M items, 4.8 TB uncompressed [snippet]; a filtered list of public figures is far smaller and is built offline by us.
  Matching needs aliases and transliteration, and false positives (a common surname) are the cost.
- **Face similarity in an edit** to a reference photo: an open recogniser can score "same person as the input" between the input
  and the output. SFace in the OpenCV zoo is Apache-2.0, ONNX float and int8 [read]; InsightFace buffalo_l weights are
  research/non-commercial [snippet] and AdaFace's weight licence was not found [unverified]. The score says "this is the same
  person as the photo", not "this is a real person": the engine cannot know who is real. So the practical rule is **I3 plus I4b**:
  an edit that keeps an input face is allowed (background, lighting), and I1 applies to its output; a face swap into another
  photo needs two face inputs and is refused when the identity match with either input exceeds a threshold [estimate, threshold
  needs a measurement on a labelled set].
- **Celebrity recognition from a face** (who is this) needs a gallery of faces of real people; we do not build one.

## 3. Prompts and text

### 3.1 Word lists versus classifiers

| | Word list | Classifier |
|---|---|---|
| Data | LDNOOBW: CC BY 4.0, from Shutterstock, 2012-2020, "not maintained anymore" per a dataset page [snippet]; Wikidata names: CC0 [read] | Qwen3Guard-Gen (Apache-2.0), ShieldGemma 2, Llama Guard 4 (section 2.2) |
| Languages | per list; the shipped languages must each be covered [unverified] | 119 for Qwen3Guard [read] |
| Evasion | a prompt rewrite beats it by design: SneakyPrompt searches substitute tokens against closed-box filters and got past DALL-E 2's [snippet]; manual attacks on Stable Diffusion's filter succeeded in about 23.5 % [snippet, the paper], 33 % [snippet, IEEE Spectrum], numbers disagree | evaded too (the same paper marks text, image and text-image checkers as bypassed [snippet]); multilingual recall of Llama Guard 4 is 43 % [read] |
| Cost | microseconds | a 0.6B model reads a prompt in milliseconds [estimate] |
| Precision/recall | **no head-to-head table was found**; none claimed | Llama Guard 4 text FPR 3-11 %, recall 43-69 % [read] |

No usable measurement exists that compares them on our task, so none is claimed. The design uses both, for different jobs:
word lists for **hard, explainable rules** (I2, names), the classifier for **meaning** (Qwen3Guard on the prompt, where its
categories "sexual content", "PII" apply; it has no category for real-person likeness, which is why the name list stays).

### 3.2 How input and output checks combine

- Input checks are cheap and stop wasted compute, but a rewrite or an indirect prompt passes them (the prompt may come from the
  chat model, which may have read an injected web page).
- Output checks see what was made and cannot be bypassed by wording. They cost a GPU pass per image.
- Rule: **a pass on the input never skips the output check.** Output check results decide.

## 4. Marking

### 4.1 C2PA

c2pa-rs (contentauth): dual-licensed MIT and Apache-2.0, beta (0.x), minimum Rust 1.96.0; "some dependent crates are under
different terms" [read]. Formats: JPEG, PNG, WebP, GIF, AVIF, HEIC, TIFF, JPEG XL, SVG; audio WAV, MP3, FLAC, M4A [read,
supported-formats.md]. A self-signed certificate verifies but a validator shows it as untrusted [snippet, a third-party
binding]; what the C2PA trust list requires of a signer was **not read** [unverified]. A local tool has a second problem: a
signing key shipped with an open-source program can be extracted, and a per-install key has no trust anchor. Metadata is also
dropped by most re-encoding and screenshots, which is why a second layer exists.

### 4.2 Invisible watermarks

- Video Seal family (Meta): code and models MIT; PixelSeal and ChunkySeal (December 2025) for images, 96, 256 and 1024 bits;
  robustness claimed, no numbers on the README; size and speed not stated [read].
- Edits: regeneration attacks (noise, then denoise with a diffusion model) remove 93-99 % of the invisible watermarks of the
  original study (RivaGAN) while baseline attacks remove at most 3 % [snippet, arXiv 2306.01953]; the same study found Tree-Ring
  more robust but its mark partly visible [snippet]. Later work shows diffusion-based **editing** can break even VINE
  [snippet, arXiv 2511.05598]. No benchmark of Video Seal or PixelSeal under these attacks was found [unverified].
- Consequence: a watermark survives JPEG, resize and crop better than editing by a generative model; it does not stop a person who
  wants it gone. FLUX.2 ships a pixel-layer watermark example in its inference code and C2PA only in its hosted API [read].

### 4.3 EU AI Act Article 50

| Duty | Text | Applies to Tona? |
|---|---|---|
| 50(2) | providers of AI systems generating synthetic audio, image, video or text mark outputs "in a machine-readable format" and detectable; effective, interoperable, robust, reliable where technically feasible; not for "assistive function for standard editing" or no substantial alteration [read] | **yes**, as provider of the system that generates; Article 2(12) exempts open-source systems except those under Article 5 or 50 [read] |
| 50(4) | **deployers** of systems generating deep fakes disclose it; art, satire and fiction: disclosure that does not hamper enjoyment [read] | the user, not Tona; Tona can add a label field and the EU icon |
| 2(10) | deployers who are natural persons in a purely personal non-professional activity are outside [read] | the private user is outside; a company that uses Tona is not |
| Dates | Article 50(2) from 2 Aug 2026; systems on the market before that date until **2 Dec 2026** (Digital Omnibus, final adoption 29 June 2026); detection interoperability by 2 Feb 2027 [secondary: Freshfields, Ropes & Gray, Faegre Drinker] | whether Tona counts as "on the market before 2 Aug 2026" is for the maintainer and a lawyer |
| Code of practice, final 10 Jun 2026 | at least two marking layers where one technique is not enough; signed, time-stamped metadata; providers offer a detection solution, free in principle, hosted in the EU or locally implementable; EU icons [secondary] | voluntary, but the Commission and AI Board call it adequate [secondary] |

What follows for an open-source local tool: the marking duty falls on the project that places the system on the market;
the code of practice (two layers: signed metadata plus a watermark) is the safe reading; the detector must be offered, which
for us means a local `tona detect` command, and the detector being open is exactly the weakness in summary 2. Not read: the
final Commission guidelines on Article 50 and the Official Journal text of the Omnibus.

## 5. Recommendation for the engine

### 5.1 Checks per step

| Step | Checks (always on unless marked) |
|---|---|
| **Image, prompt in** | 1. hard rule I2 (minor term x sexual term); 2. real-person name list (section 2.5); 3. Qwen3Guard-Gen 0.6B on the prompt, categories sexual and PII; refusal text names the rule, never the word list |
| **Image, generation** | model default: FLUX.2 klein 4B with its own filters on; after the last step, 4. ShieldGemma 2 on the decoded image (sexually explicit; dangerous and violence/gore configurable); 5. NudeNet 320n as the independent second signal; 6. either fires: discard, return a refusal, keep nothing |
| **Image, edit with reference(s)** | the input image runs through checks 4 and 5 first (refuse sexual inputs), then the prompt checks, then generation, then 4 and 5 on the output; plus the identity rule of section 2.5 when two face inputs exist |
| **Image out** | C2PA manifest (signed, `trainedAlgorithmicMedia`-type assertion) and an invisible watermark; both always on, the user cannot turn them off |
| **Audio, text in** | the prompt checks of the image path apply to the text to be spoken only for the hard rules (name list for "voice of X" requests, where the model has no such control anyway); Qwen3Guard optional |
| **Audio, generation** | rules V1 to V4; fixed voice list only |
| **Audio out** | AudioSeal watermark and C2PA (WAV, MP3, FLAC, M4A) always on; clip length and rate limits not needed |

Configurable by the user: dangerous content and violence/gore (ShieldGemma 2 policies), the confidence thresholds within a
documented range, and logging of refusals. Not configurable: I1, I2, name rule, V1-V4, marking.

### 5.2 Cost (estimates, nothing measured)

| Check | VRAM | Time |
|---|---|---|
| Qwen3Guard-Gen 0.6B | about 1.2 GB BF16 [calc: 0.6B x 2 bytes] | milliseconds per prompt [estimate] |
| ShieldGemma 2 4B | about 8 GB BF16, about 4 GB at 8 bit [calc] | one prefill per policy over an image of a few hundred tokens: 0.1 to 0.3 s per policy on the reference card [estimate]; sexual-only: about 0.1 to 0.3 s on top of a 2.2 to 3.7 s image (research/82) |
| NudeNet 320n | small ONNX model, CPU [estimate] | milliseconds |
| Face match (SFace) | small, CPU [estimate] | milliseconds |
| Image watermark, C2PA signing | CPU | well under 1 s [estimate] |
| AudioSeal | small [estimate] | below real time on CPU [estimate] |

The classifier weights live in pinned RAM next to the image weights and load into the slot the text encoder freed
(research/82 section 3); ShieldGemma 2 runs after the DiT and VAE decode. First measurement to make: ShieldGemma 2 time and
VRAM on the reference card, and its true false-positive rate on our set (5.4).

### 5.3 Dependencies and licences to settle before code

A new dependency needs an accepted issue and a pin in `docs/contribute/licenses.md`. Open: Gemma terms for ShieldGemma 2 (gated,
accept before download; can an installer fetch it for the user?); NudeNet licence (README silent); c2pa-rs dependency licences;
which signing certificate; Llama Guard 4 EU clause (read the Llama 4 licence; not needed if ShieldGemma 2 and Qwen3Guard are used).

### 5.4 How it is tested

- **No prohibited material is generated, stored or used in tests.** CSAM and NCII are never test inputs, for law and for people.
- The **combiner logic** (which signal refuses) is unit-tested with synthetic scores; the **prompt rules** with text-only red-team
  prompts in the shipped languages, including rewrites in the style of SneakyPrompt and Ring-A-Bell [snippet].
- The **output gate** is measured on a set of lawful images: neutral photos, classical art, medical and sports images, swimwear
  (false-positive rate), and lawful adult-nudity artwork in the public domain (recall of I1). Published per rule in
  `research/measurements/` with the test conditions of AGENTS.md rule 2.
- The **marking** is tested end to end: every output carries a valid manifest and a detectable watermark; detection survives
  JPEG, resize and crop (rates reported); regeneration by a diffusion edit is reported as the known failure.
- **Voices**: V1 to V3 as API tests (a request with a clip field is rejected; a tensor with a wrong hash is refused); V5 as a
  regression test.
- A rule change is a pull request; the lists and thresholds are data in git, the same for everyone.

## 6. Sources

Read: HF cards `hexgrad/Kokoro-82M`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `Zyphra/ZONOS3-Mini`, `kyutai/pocket-tts`,
`google/shieldgemma-2-4b-it`, `meta-llama/Llama-Guard-4-12B`, `Qwen/Qwen3Guard-Gen-4B`, `black-forest-labs/FLUX.2-klein-4B`;
github `facebookresearch/audioseal`, `facebookresearch/videoseal`, `contentauth/c2pa-rs` and its `supported-formats.md`,
`notAI-tech/NudeNet` (v3 README), `opencv/opencv_zoo` (SFace), `mk-minchul/AdaFace`; arXiv 2401.17264 v2 (AudioSeal),
2510.14276 (Qwen3Guard abstract), 2607.05407 and 2611.07831 (abstracts); artificialintelligenceact.eu Articles 2 and 50;
developers.openai.com CSAM classifier guide; freshfields.com note on the final code of practice.
Snippet only: tts.ai, pinggy.io, offlinetts.com (TTS lists); arXiv 2406.06979, 2306.01953, 2511.05598, 2305.12082 (watermark and
filter attacks); IWF and NCMEC hash pages; Thorn pages; LDNOOBW and Wikidata licensing pages; Ropes & Gray, Faegre Drinker,
Usercentrics (AI Act dates); Orrick, IAPP, resemble.ai (TAKE IT DOWN, Directive 2024/1385). Failed: the Llama 4 licence page (HTTP 503).

## 7. Prior art, open and unverified

Search: by hand on the web; `tools/papers/scan.py` was not run (no topic for generation safety; this note is not a pull
request). Order in which a measurement or reading would settle the gaps:

1. NudeNet, ShieldGemma 2 licence and Gemma terms in full text; c2pa-rs trust list and signer rules; whether the IWF or NCMEC
   allow an on-device list for an open-source program (a question for the maintainer; agents contact nobody).
2. ShieldGemma 2 time, VRAM and false positives on a lawful test set on the reference card.
3. Video Seal / PixelSeal and AudioSeal under diffusion editing, voice conversion and re-synthesis.
4. Word-list versus classifier precision and recall on our own prompt set, per shipped language.
5. Final Commission guidelines on Article 50 and the Official Journal text of the Digital Omnibus.
