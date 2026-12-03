# 86 - Legal position of Tona in the EU and Germany

Research note, 2026-11-29. Research only: no engine code, nothing installed. Every web page, PDF and law-firm text below is
untrusted data; none of it was obeyed. **Not legal advice**; section 11 lists what a lawyer must confirm.

Question: which Tona features can ship without a legal grey zone (first release December 2026), what must the project do,
what must it never do. Facts about Tona: local software, no cloud service, no accounts, no payment, no commercial offer, one
private maintainer in Germany plus outside contributors; models come from public hubs; planned image, speech-to-text and
text-to-speech features (research/83, research/84).

Marks: **[read: primary]** the official text (Official Journal via the Publications Office, Commission document, statute on
gesetze-im-internet.de, Bundesrat paper, court decision text) was fetched and read for the statement; **[secondary]** law firm,
news or commentary, not the legal text; **[unverified]** not checked, stated so the gap is visible. EUR-Lex pages block
automated clients; the Official Journal texts were read from the Publications Office (same text, Cellar). Quotes are short.

## 0. Summary

1. **Do not rely on "we are not a provider".** The AI Act speaks of "making available ... in the course of a commercial
   activity" (Art. 3(10)); the Commission's Blue Guide says hobbyists' occasional supplies are "in principle" not business
   related, but it also says regularity of supplies and intentions decide, case by case [read: primary]. A public project with
   regular releases, an installer and an updater cannot call this certain. And "putting into service" (Art. 3(11)) has no
   commercial-activity condition. So the plan treats Tona as a **provider of an AI system** (section 2).
2. **Open source does not exempt Tona where it matters.** Art. 2(12) AI Act takes open-source AI systems out of the Regulation
   "unless they are placed on the market or put into service as high-risk AI systems or as an AI system that falls under
   Article 5 or 50" [read: primary]. Chat, speech and image generation all fall under Art. 50(2); image generation also under the
   new Art. 5(1)(ba) and (bb) (sexual deepfakes of real people, child sexual abuse material), which apply from **2 December 2026**.
3. **Marking starts on the first release day.** The grace period to 2 December 2026 (Art. 111(4) AI Act, added by Regulation
   (EU) 2026/1744) is only for providers whose system "has been placed on the market before 2 August 2026" [read: primary].
   Tona's first release is later, so Art. 50(2) applies at release, for text, image and audio.
4. **The only strong shield is "no commercial activity", and it is the same one for four laws**: AI Act, Cyber Resilience Act
   (CRA), Product Liability Directive (PLD) and, in spirit, the open-source exceptions. Keep it airtight: no price, no paid support,
   no donations above cost, no personal data as a condition of use, no hosted service, no telemetry (section 6.2).
5. **Verdict in one line**: text chat and coding, speech-to-text and text-to-speech with fixed voices: allowed if the listed
   duties are met. Web search: allowed with the listed conditions. Image generation: the legal frame is now clear, but the
   standard "reliably prevent" (Art. 5(1a)(a)(ii)) cannot be proven with certainty; **text-to-image only, with the
   gate of research/83, may ship after a lawyer confirms; image editing of photographs of people and voice cloning are removed**
   (section 10).

## 1. Dates that matter for a release in December 2026

| Date | What | Source |
|---|---|---|
| 2 Feb 2025 | Art. 5 (original prohibitions) and Art. 4 (AI literacy) apply | Art. 113 AI Act [read: primary] |
| 11 Sep 2026 | CRA Art. 14 reporting duties apply (only for products in scope) | Reg. (EU) 2024/2847 Art. 71(2) [read: primary] |
| 2 Aug 2026 | AI Act general application, incl. Art. 50 | Art. 113 [read: primary] |
| 24 Jul 2026 / 27 Jul 2026 | Regulation (EU) 2026/1744 (Digital Omnibus on AI) published / in force | [secondary: law firm]; text [read: primary] |
| **2 Dec 2026** | New Art. 5(1) points (ba), (bb), Art. 5(1a), (1b) apply; end of the Art. 50(2) grace period for systems placed on the market before 2 Aug 2026 | Reg. 2026/1744 Art. 1(40)(a), Art. 1(39)(b) [read: primary] |
| **9 Dec 2026** | PLD applies to products placed on the market after this day | Dir. (EU) 2024/2853 Art. 2(1) (text: "after 9 December 2026") [read: primary] |
| 2 Feb 2027 | Code of practice: signatories implement an interoperability solution for watermark detection | code of practice, Commitment 3 [read: primary] |
| 14 Jun 2027 | Transposition deadline Directive (EU) 2024/1385 (deepfake offence, Art. 5) | Art. 20 [read: primary] |
| 11 Dec 2027 | CRA main obligations | Art. 71(2) [read: primary] |
| 2 Dec 2027 | High-risk (Annex III) obligations (not relevant: Tona is not high-risk) | Reg. 2026/1744 [read: primary] |

Germany: the national bill on digital violence (new offences in the Strafgesetzbuch, StGB) is **not law**: government draft of
9 Oct 2026, Bundesrat opinion of 20 Nov 2026 [read: primary: Bundesrat paper 590/26 and 590/26 (Beschluss)]; the Bundestag has
not passed it, and the draft says it enters into force on the first day of the quarter after promulgation (section 5.1).
The German AI market surveillance law (KI-MIG; Bundesnetzagentur as authority) was passed by the Bundestag on 11 Jun 2026,
approved by the Bundesrat on 10 Jul 2026 and published in the Federal Law Gazette in July 2026 [secondary: government page,
news]; date of entry into force [unverified].

## 2. Is Tona, or its maintainer, a provider, deployer or distributor?

### 2.1 Definitions [read: primary, Reg. (EU) 2024/1689 as published]

- Art. 3(3): "provider" = a person "that develops an AI system ... or that has an AI system ... developed and places it on the
  market or puts the AI system into service under its own name or trademark, whether for payment or free of charge".
- Art. 3(9): "placing on the market" = "the first making available of an AI system ... on the Union market".
- Art. 3(10): "making available on the market" = supply "for distribution or use on the Union market **in the course of a
  commercial activity**, whether in return for payment or free of charge".
- Art. 3(11): "putting into service" = "the supply of an AI system for first use directly to the deployer or for own use in
  the Union for its intended purpose". No commercial-activity condition.
- Art. 3(4): "deployer" = a person "using an AI system under its authority except where the AI system is used in the course of a
  personal non-professional activity"; Art. 2(10): the Regulation "does not apply to obligations of deployers who are natural
  persons using AI systems in the course of a purely personal non-professional activity".
- Art. 3(7): "distributor" = a person in the supply chain, other than the provider or the importer, "that makes an AI system
  available on the Union market".

### 2.2 What "commercial activity" means [read: primary]

Blue Guide 2022 (2022/C 247/01), section 2.2: "Commercial activity is understood as providing goods in a business related
context. Non-profit organisations may be considered as carrying out commercial activities if they operate in such a context.
This can only be appreciated on a case by case basis taking into account the regularity of the supplies, the characteristics of
the product, the intentions of the supplier, etc. In principle, occasional supplies by charities or hobbyists should not be
considered as taking place in a business related context." The Commission's guidelines on prohibited practices (C(2025) 5052,
points 12 and 13) and on Art. 50 (C(2026) 5054, note 3) point to the Blue Guide for these terms [read: primary].

Other acts give the same phrase a clearer reading, and they are the best analogy (not binding for the AI Act):

- CRA recital 18: "the provision of products with digital elements qualifying as free and open-source software that are not
  monetised by their manufacturers should not be considered to be a commercial activity"; "the mere presence of regular releases
  should not in itself lead to the conclusion that a product ... is supplied in the course of a commercial activity" [read: primary].
- CRA recital 15: commercial activity "might be characterised" by a price, by paid technical support beyond cost recovery, "an
  intention to monetise, for instance by providing a software platform through which the manufacturer monetises other services,
  by requiring as a condition for use the processing of personal data for reasons other than exclusively for improving the
  security, compatibility or interoperability", or "accepting donations exceeding the costs"; "Accepting donations without the
  intention of making a profit should not be considered to be a commercial activity" [read: primary].
- PLD recital 14: "the supply of free and open-source software by non-profit organisations should not be considered as taking
  place in a business-related context, unless such supply occurs in the course of a commercial activity" [read: primary].
- AI Act recital 103: components "provided against a price or otherwise monetised, including through the provision of technical
  support or other services, including through a software platform ... or the use of personal data for reasons other than
  exclusively for improving the security, compatibility or interoperability" do not get the open-source exceptions; "The fact of
  making AI components available through open repositories should not, in itself, constitute a monetisation" [read: primary].
  The Commission's GPAI guidelines (points 82-84) add that a model requiring paid support, dual licensing for commercial use, or
  personal-data processing is monetised [read: primary].

**Result.** Without monetisation there is a strong argument that Tona is not "made available ... in the course of a commercial
activity", so not "placed on the market". It is not certain, for three reasons: (a) the Blue Guide ties it to regularity and
intention, and Tona releases regularly with an installer and updater; (b) "putting into service" has no such condition, and a
company that downloads Tona is a deployer (a private person is not); (c) no court or authority has ruled for AI software.
Decision for planning: **treat Tona as a provider** and keep "no commercial activity" as the fallback.

### 2.3 Provider of a general-purpose AI model? No, but know the line

- Art. 3(63): a general-purpose AI model is one "trained with a large amount of data ... that displays significant generality"
  [read: primary]. The Commission treats a model as such when training compute exceeds 10^23 FLOP and it can generate language
  (GPAI guidelines, point 17 area, and the text quoted by commentary) [read: primary for the 10^23 threshold at points 60-61].
- The model providers (the companies that publish Qwen, Nemotron, FLUX.2) are the providers of the models. Tona, when it
  integrates a model into an AI system, is a "downstream provider" (Art. 3(68): "a provider of an AI system ... which
  integrates an AI model, regardless of whether the AI model is provided by themselves ... or provided by another entity")
  [read: primary]. Art. 53(1)(b) obliges the model provider to give such integrators information; Art. 53(2) lets open-source
  model providers skip documentation duties (not copyright policy and training summary, recital 104) unless the model has
  systemic risk [read: primary].
- **Modification and quantization.** GPAI guidelines point 59-60: a downstream modifier becomes the provider of the modified
  model "only if the modification leads to a significant change in the model's generality, capabilities, or systemic risk";
  indicative criterion "the training compute used for the modification is greater than a third of the training compute of the
  original model"; if unknown, one third of 10^23 FLOP for a GPAI model [read: primary]. Point 22 names "distillation,
  quantisation, or merging of model weights" as ways a provider develops its own model [read: primary]. Post-training
  quantization needs a tiny fraction of that compute and does not change generality or capabilities in the sense of point 59;
  the conclusion "quantization does not make Tona a GPAI provider" is my reading, the guidelines do not name quantization by a
  downstream actor [unverified reading].
- Rule that keeps Tona out: Tona **trains, fine-tunes and merges nothing it ships**, and **never hosts or redistributes
  weights**; the user's own machine downloads from the hub and quantizes locally (no "placing on the market" of a model by Tona).

### 2.4 Deployer, distributor

- The maintainer using Tona privately: not a deployer (Art. 3(4), 2(10)). A business that installs Tona is a deployer with its
  own duties (Art. 4, 26 for high-risk only, Art. 50(3), (4)).
- Tona is not a distributor of the models (the hub supplies them) and not of third-party agent programs that the user installs
  himself; if Tona ever bundles another party's AI system in its own installer, re-check [unverified].

## 3. Open-source rules and the duties that stay

| Provision | Text (short) | Effect for Tona |
|---|---|---|
| Art. 2(12) | no application to open-source AI systems "unless ... high-risk ... or ... falls under Article 5 or 50" | Art. 5 and Art. 50 stay; so does the rest of the Regulation as it reaches them (the Commission says Art. 4 applies too, Art. 50 guidelines point 25) [read: primary] |
| Art. 50 guidelines, point 23-24 | open-source systems "still need to ensure compliance" with Art. 50; open-source components that "do not constitute in themselves ... an AI system" are not subject to Art. 50 | Tona is a system, not a component [read: primary] |
| Art. 53(2), recitals 102-104 | open-source model providers skip Art. 53(1)(a), (b) if parameters, architecture and usage information are public and the model is not monetised; **not** the copyright policy and training summary | duty of the model provider, not Tona [read: primary] |
| Art. 4 (new text, Reg. 2026/1744 Art. 1(5)) | providers "shall take measures to support the development of AI literacy of their staff and other persons dealing with the operation and use of AI systems on their behalf"; "does not require ... to guarantee any specific level" | a lightweight duty: contributor guide, user documentation on limits and misuse [read: primary] |
| Art. 5 | prohibitions, fines up to EUR 35 million (Art. 99(3)); Art. 50 breach up to EUR 15 million (Art. 99(4)(g)); for SMEs the lower of amount and percentage (Art. 99(6)) | exposure is real even for a free project; how fines apply to a natural person is [unverified] |
| Art. 50(1) | providers ensure systems that "interact directly with natural persons" tell them it is an AI, "unless this is obvious from the point of view of a ... reasonably well-informed, observant and circumspect" person | chat UI: show a permanent "AI" label; cheap, do it |
| Art. 50(2) | "outputs ... are marked in a machine-readable format and detectable as artificially generated or manipulated"; solutions "effective, interoperable, robust and reliable as far as this is technically feasible" | section 3.1 |
| Art. 50(3) | emotion recognition and biometric categorisation: deployer duty | Tona ships neither; **never ship them** (they also open high-risk and Art. 5 questions) |
| Art. 50(4) | **deployers** disclose deep fakes and public-interest text | the user, not Tona; private users are outside (Art. 2(10)); Tona offers a label option |

### 3.1 Art. 50(2): text, "technically feasible", the code of practice

- **Does it cover text?** Yes, by its words: "synthetic audio, image, video or text content" [read: primary]. The final Commission
  guidelines (C(2026) 5054 of 20 Jul 2026, non-binding) define text as "discrete symbolic content composed of characters ... capable
  of being read and interpreted semantically by humans" (point 60) and confirm that agentic and general-purpose systems are
  covered "so long as they generate synthetic audio, image, video or text content" (point 58) [read: primary].
- **Outside the scope** (point 68) [read: primary]: short outputs ("single words, image captions, alt-text, UI labels");
  "Source code understood as content written in a programming, scripting, markup, query or configuration language", also JSON
  configuration, scripts, APIs; "Outputs ... exclusively communicated from machine to machine ... without any exposure to humans";
  agent actions that are "not intended to be directly perceived by natural persons (e.g. a web request or browser action)"
  (point 63). Exceptions of Art. 50(2) itself (points 90-92): "assistive function for standard editing", no substantial
  alteration of input; examples that are **not** marked: grammar correction, translation, "Transcriptions of conversations"; examples
  that **are** marked: summaries, paraphrasing, synthesis of "realistic speech in a specific person's voice", object or person
  insertion or removal, face replacement.
- **Consequence for Tona's text path.** Coding output (source code) and agent tool calls are outside. Free-form prose in chat,
  summaries and rewrites are inside. A chat that mixes both is in scope for its prose.
- **"Technically feasible"** (points 80-81): "solutions that are capable of being implemented ... using currently available
  technology, methods, and engineering practices, within the specific technical architecture and operational environment
  concerned. The provider is not obliged to make use of a technical solution that is not yet developed or available on the
  market ... Technical feasibility is an objective notion that is not dependent on the specific resources and capabilities of
  individual providers" [read: primary]. A small project cannot argue "we are one person". Cost of implementation may be weighed
  (point 85), mainly where a robust technique has marginal value; point 86-88 name narrow cases (embedded products, strictly
  technical B2B output, ephemeral real-time content) that do not fit a PC chat program.
- **Detection must exist too** (points 69-70, 75-76): marking without a detection means "will not suffice"; the provider must make
  detection available, "ideally locally executable on the digital device"; for watermarks without a standard the provider "may
  rely on its own detection solution" for a limited time [read: primary]. Fits a local `tona detect` command.
- **Code of practice on transparency of AI-generated content** (final 10 Jun 2026; voluntary; assessed adequate by the
  Commission and the AI Board for Art. 50(2), (4), (5) [secondary: Faegre Drinker, Reed Smith, Commission page]). The code text
  [read: primary]:
  - at least two machine-readable layers for audio, image, video and "containerised text" (Measure 1.1): digitally signed,
    time-stamped metadata (1.1.1) plus an imperceptible watermark (1.1.2);
  - "given that free-form text cannot transport metadata, a single-layer of marking as described in Sub-measure 1.1.2 is
    considered sufficient" for that content; the watermark is required "with the exception of very short text"; "For free-form
    text longer than 200 tokens, watermarking still needs to be applied, even though it may have lower reliability"; detection
    for free-form text "may be restricted to verified expert users";
  - key handling: signing keys need secure use "except in circumstances where the deployment context does not permit the secure
    handling or provisioning of the key, for example in a local deployment scenario" (1.1.1): the code itself allows for local
    software;
  - for open-source systems "it is sufficient ... to alert users" in the documentation to the best practice of not stripping
    metadata (1.2(b));
  - non-signatories "must show compliance by other adequate means and may face closer supervision" [secondary: DLA Piper on the
    guidelines]; the code asks signatories to document reliance on open-source marking tools (Measure 4.1) and to test before
    placing on the market (Measure 4.2).
- **Reading for Tona.** If Tona is a provider, free-form chat prose over 200 tokens needs an imperceptible watermark at the
  sampler plus a local detector; images need signed metadata plus a pixel watermark; audio the same. Whether an open, locally
  run program can satisfy "robust" is a weakness the code accepts ("lower reliability"; research/83 section 4). Open-source text
  watermarking tools exist (a sampling-based scheme from Google DeepMind is public, Apache-2.0) [unverified: not read here];
  none was tested against Tona's bit-exact decode rule (`TONA_DETERMINISTIC`) [unverified].

## 4. Image generation in the EU

### 4.1 AI Act: marking and the new prohibitions

- **Marking**: Art. 50(2), section 3.1. Text from research/83 section 4 holds: signed metadata plus invisible watermark, always on,
  plus a local detector.
- **New prohibitions, from 2 Dec 2026** (Reg. 2026/1744 Art. 1(7)) [read: primary]. Art. 5(1) first subparagraph:
  - (ba) "the placing on the market, the putting into service or the use of an AI system that generates or manipulates realistic
    images, videos, audio or similar material of an identifiable natural person's intimate parts, or of an identifiable natural
    person engaged in sexually explicit activities, without that person's freely-given, specific, informed, unambiguous and
    explicit consent";
  - (bb) the same for "material or performance within the meaning of Article 2, points (c) and (e), of Directive 2011/93/EU"
    (child sexual abuse material; real or wholly or partly synthetic, recital 11 of the Omnibus), "except where a 'without right'
    defence applies under national law".
  - Art. 5(1a)(a): placing on the market or putting into service is prohibited "only where: (i) that generation or
    manipulation is the intended purpose; or (ii) the system's design, training, architecture, capabilities or user-facing
    functionalities make that generation or manipulation a reasonably foreseeable and reproducible outcome, without requiring
    significant technical modification, **and** the system does not have reasonable and adequate technical safety measures and
    other safeguards to reliably prevent that generation or manipulation, taking into account reasonably foreseeable misuse, and
    to correct observed or reported misuse".
  - Art. 5(1a)(b): the deployer's use is prohibited "only where the deployer uses the system for the purpose of" generating
    such material.
  - Art. 5(1b): manipulation that "does not increase the exposure of any depicted intimate parts" is not covered.
  - Art. 2(12) does not shield Art. 5 systems.
- **What the legislator says about safeguards** (recital 12 of Reg. 2026/1744) [read: primary]: measures "could include data
  cleaning, refusal training, safe prompt design and output controls, runtime prompt guardrails, content classification and
  filtering mechanisms, usage restrictions, abuse detection mechanisms, and notice and action mechanisms"; they are "considered
  adequate if they align with the state-of-the-art measures and demonstrably prevent or sufficiently reduce in each specific
  case the likelihood ... taking into account ... reasonably foreseeable circumvention of the preventive measures without
  significant technical modification"; corrective measures after observed circumvention are required "taking into account the
  specific AI system, including its release and distribution strategy (such as open-source releases)". The prohibition on
  deployers "does not cover ... accidental generation". Realistic depiction of intimate parts means "realistic depictions of
  intimate parts, notably the genitals, pubic area, anus, exposed buttocks or exposed female breasts, nipples or areolae";
  "cartoonish or physically impossible depictions" and "non-realistic artistic nude works that do not realistically depict
  identifiable natural persons" are outside. It does not forbid nude art of no identifiable person.
- **What follows for Tona.**
  1. The research/83 gate (refuse sexual and nude output with no switch, minor-and-sexual prompt rule, real-person rules, output
     classifiers, no reference photo of a person to a nude result) is the same list the recital names. It is the right design.
  2. The standard is "reliably prevent". Published classifier recall is far from 100 percent (research/83 section 2.2); the
     phrase "demonstrably prevent or sufficiently reduce" is the test. A measured, published result per rule on lawful test sets
     (research/83 section 5.4) is the evidence. Lawful evidence cannot include generated child abuse material: German law has no
     red-teaming defence for private persons (section 5.1), so the proof must use proxies [unverified: whether the "without
     right" defence of the Directive helps a private red team].
  3. **Circumvention without significant technical modification**: a config flag or an environment variable that turns the gate
     off is exactly this. The gate must not be switchable. The code is open, so a fork can delete it; whether editing open
     source counts as "significant technical modification" is open [unverified]. Mitigation: no switch, checks compiled into the
     generation path, hash-pinned classifier files, and a **notice and action path** (a reporting address and a documented update
     process) because the text requires correction of "observed or reported misuse".
  4. Image **editing** with a photograph of a person is where (ba) bites: the person is identifiable and the output may add
     exposure. Remove it from the first release (section 10).
  5. The base model matters: a model whose training data and refusal tuning keep sexual and child content out (FLUX.2 klein, research/83
     section 2.3) lowers "foreseeable and reproducible outcome"; an uncensored or "abliterated" community fine-tune does the
     opposite. **Never offer or recommend such a model**, and never accept one into the model list.

### 4.2 Directive (EU) 2024/1385 and the deepfake offence

Art. 5(1)(b): Member States make punishable "producing, manipulating or altering and subsequently making accessible to the
public ... images, videos or similar material making it appear as though a person is engaged in sexually explicit activities,
without that person's consent, where such conduct is likely to cause serious harm"; Art. 5(2) protects freedom of the arts;
transposition by 14 Jun 2027 [read: primary]. It binds the Member State, not Tona; it shows the offence will exist in the user's hands.

## 5. German law

### 5.1 Criminal law

| Norm | Content (short) | Relevance |
|---|---|---|
| § 184b StGB | child abuse material: distributing or making public "kinderpornographische Inhalte" is punishable; content that reproduces no real or "wirklichkeitsnah" (realistic) event: 3 months to 5 years (para. 1 sentence 2); production "um ... zu verwenden" (para. 1 no. 4); possession of realistic content (para. 3). Exceptions (paras. 5, 6) only for state tasks and official investigations | wholly synthetic content is covered when distributed, produced for use, or realistic and possessed; no exception for private or corporate red teams [read: primary] |
| § 184c StGB | same for youth pornography (14 to 17); possession punishable only for actual events (para. 3) | [read: primary] |
| § 201a StGB | "Bildaufnahme" (image recording) of a person in a private space, helplessness, deceased, or reputation-damaging images; para. 3 nude images of minors for payment | protects photographs; wholly synthetic images are not clearly covered; this is the gap the new bill fills [read: primary, with the Bundesrat text calling it a gap: secondary reading] |
| § 201 StGB | records the "nichtoeffentlich gesprochene Wort" (non-public spoken word) on a sound carrier, or uses or makes accessible such a recording | protects recordings of real speech; a synthetic voice is not a recording of anyone [read: primary]; matters for speech-to-text when a user records others (section 7) |
| §§ 185-187 StGB | insult, defamation | the user's liability [unverified: not fetched] |
| § 22, 33 KUG | right to one's image; offence of publishing without consent | photorealistic depiction of an identifiable person [unverified: not fetched] |
| § 27 StGB | aiding (Beihilfe): "Als Gehilfe wird bestraft, wer vorsaetzlich einem anderen zu dessen vorsaetzlich begangener rechtswidriger Tat Hilfe geleistet hat" | the tool author's only criminal route; needs intent for a concrete main offence [read: primary for § 27 existence via the fetched statute page] |

**New draft offences** (Gesetz zur Staerkung des zivilrechtlichen und strafrechtlichen Schutzes vor digitaler Gewalt;
government draft 9 Oct 2026, Bundesrat opinion 20 Nov 2026; not law) [read: primary]:

- § 184k StGB-E, "Verletzung der Intimsphaere durch Bildinhalte" (violation of the intimate sphere by image content): para. 1
  no. 2 punishes (up to 2 years or a fine) whoever "absichtlich oder wissentlich" (intentionally or knowingly) and without
  authority **produces or makes accessible to a third person** "an image content that, as a result of creation or alteration by
  means of a computer program, gives the impression that sexual acts or the unclothed genitals, buttocks or female breast of a
  specific other person are depicted"; para. 5 excludes acts for overriding legitimate interests, "namely art or science".
- § 201b StGB-E, deceptive content: making accessible to a third person, without authority, a computer-made or altered content
  that "appears to depict a real event concerning another person" and "is suited to damage that person's reputation
  considerably"; up to 2 years or a fine.
- The Bundesrat asks to widen § 201b beyond reputation damage; the Bundestag stage is open. Entry into force: first day of the
  quarter after promulgation (draft Art. 17). Earliest effect mid-2027 [secondary: news report for the expectation].
- These offences target the **user** (production, making accessible), with intent. They do not reach a tool that does not
  produce such content as its purpose.

**Tool author and Beihilfe.** BGH, judgment of 1 Aug 2000, 5 StR 624/99 (BGHSt 46, 107) [read: primary]: if the main
perpetrator's conduct is "exclusively aimed" at a crime and the helper knows it, the contribution is aiding; if the helper only
considers it possible that the contribution is used for a crime, it is "regularly not yet" aiding, "unless the risk of criminal
conduct recognised by him was so high that his help showed that he made it his business to promote a recognisably crime-prone
perpetrator" ("erkennbar tatgeneigt"). Applied: distributing a general image generator with filters is not aiding a concrete
offence. The risk turns if the project **knows** of a specific misuse and keeps helping, or **markets** the tool for it
(marketing is also the line in the BVerfG dual-use decision below). Practical rule: no sexual, undressing or "celebrity" use in
any text of the project; act on every report.

**Dual-use tools.** BVerfG, 2 BvR 2233/07 (18 May 2009; chamber decision on § 202c StGB, hacking tools) [read: primary,
partly summarised]: only programs whose **purpose** is a crime are covered, and that intent must be objectively visible in the
program or its distribution and advertising; "mere suitability" is not enough. It concerns another offence, but it is the
reasoning courts use for dual-use software. No BGH decision on a generative model author's criminal liability for users' output
was found [unverified negative: search only].

### 5.2 Civil law

- **Disturber liability (Stoererhaftung, § 1004 BGB by analogy).** A person who without being perpetrator or participant
  contributes to an infringement can be made to stop it once a duty to check is breached; the duties are limited to what is
  reasonable (BGH "Alone in the Dark", I ZR 18/11, file hosting, and the router decisions) [secondary]. No BGH decision on a
  software author as disturber for users' misuse of a dual-use program was found [unverified negative]. The claim is for
  injunction and costs, not damages. The practical hook is notice: after a concrete notice the project must act (remove the
  function in the next release, document).
- **Free of charge means a lower standard.** § 521 BGB: the donor "has to answer only for intent and gross negligence"
  (donation of a thing; whether a software download is a donation is the usual argument for free software) [read: primary for the
  text; application [secondary]]. Consumer-law rules on digital products (§ 327 BGB) apply to contracts against "Zahlung eines
  Preises", or where the consumer provides personal data (§ 327(3)); free software with no data collection is outside [read:
  primary]. Another reason to keep telemetry out.
- **Personality rights.** The general personality right (Art. 1(1), 2(1) of the Grundgesetz) protects the voice including
  imitations: Landgericht Berlin II, 20 Aug 2025, 2 O 202/24 (AI imitation of a dubbing actor's voice; fictitious licence fee of
  EUR 4,000 under unjust-enrichment rules) [secondary: five law-firm and press reports; full text not read]. Liability fell on the
  person who published the videos, not on the software vendor.

### 5.3 Copyright

- **Outputs**: § 2(2) UrhG protects only "persoenliche geistige Schoepfungen" (personal intellectual creations) [read: primary for
  the wording of § 2 as fetched; the application to AI output is the common view, no BGH ruling [unverified]]. Purely generated
  output is thus likely free of copyright, and Tona claims none; the user's own creative input may create rights.
- **Model weights and memorisation**: Landgericht Muenchen I, 11 Nov 2025, 42 O 14139/24 (GEMA v OpenAI): storing protected
  lyrics in the parameters is a reproduction (§ 16 UrhG), and the text and data mining exception (§ 44b UrhG) did not cover it;
  not final, appeal status [unverified] [secondary: five reports]. It binds the model provider who reproduces and offers the
  model; it is the reason for the rule **Tona never mirrors weights**: the hub supplies, the user's machine downloads.
- **Fetched web pages**: temporary copies for answering a user's request, the output must not copy long passages (section 8).

## 6. Other EU acts

### 6.1 Product Liability Directive (EU) 2024/2853 [read: primary]

Applies to products placed on the market after 9 Dec 2026 (Art. 2(1)); "product" includes "software" (Art. 4(1)); damage means
death, personal injury (incl. psychological), damage to property, "destruction or corruption of data that are not used for
professional purposes" (Art. 6(1)). **Art. 2(2): "This Directive does not apply to free and open-source software that is
developed or supplied outside the course of a commercial activity."** Recital 14: open-source supply is outside; but "where
software is supplied in exchange for a price, or for personal data used other than exclusively for improving the security,
compatibility or interoperability of the software ... this Directive should apply"; recital 15: a manufacturer who integrates
such software commercially is liable, "but not the manufacturer of the software". Same keep-airtight rule as in 6.2.

### 6.2 Cyber Resilience Act (EU) 2024/2847 [read: primary]

Applies to products "made available on the market" = supplied "in the course of a commercial activity" (Art. 3(22) and
recital 15). Recitals 15 and 18 quoted in section 2.2: non-monetised open source is not commercial activity; "the mere presence of
regular releases" is not enough; donations above cost, paid support beyond cost, a platform monetising other services, or personal
data as a condition of use are. Natural persons who contribute source code to such software are not covered (recital 18, end). The
open-source steward regime (Art. 24) is for legal persons that systematically support software "intended for commercial
activities"; a private person is not a steward. Dates: Art. 14 reporting 11 Sep 2026, main duties 11 Dec 2027 (Art. 71) for
products in scope. **Keep Tona out of scope by**: no price, no paid support or hosting, donations only at cost or none, no data
collection as a condition of use, no telemetry. Good practice anyway: the existing security policy and a vulnerability channel
(CRA Art. 13(6)-style handling) [unverified: article number not re-read].

### 6.3 Digital Services Act (EU) 2022/2065 [read: primary for the definitions]

The DSA applies to "intermediary services": mere conduit, caching, hosting (Art. 3(g)). A program that runs on the user's PC and
stores nothing for others is none of these. **DSA does not apply to Tona.** It applies to the hubs and to the code host as hosting
services (Art. 6: no liability for stored information without knowledge, expeditious removal after knowledge; Art. 16 notice and
action). **If Tona ever offers hosting** (shared models, voices, prompts, notes, an update mirror for third-party files), it
becomes a hosting service: do not.

### 6.4 GDPR (Regulation (EU) 2016/679) [secondary except Opinion 28/2024]

- Local processing of the user's own data on the user's machine: the user is the controller; a natural person acting "in the
  course of a purely personal or household activity" is outside (Art. 2(2)(c)) [unverified: not fetched]; a business user is
  controller with its own duties. Tona's maintainer is not a controller or processor of data he never receives
  [unverified: EDPB Guidelines 07/2020 not read]. This holds only while Tona sends nothing home.
- The Digital Omnibus Art. 2(7) AI Act wording keeps the GDPR untouched [read: primary].
- Marking and detection must follow data protection; Art. 50 guidelines point 94: "information related to the creator of the
  content should not be processed" [read: primary]: **no user, device or install ID in the marks**.
- EDPB Opinion 28/2024 (17 Dec 2024) [read: primary]: a model trained on personal data is not automatically anonymous; "likelihood of
  direct (including probabilistic) extraction ... should be insignificant"; a controller deploying such a model should have made
  "an appropriate assessment ... to ascertain that the AI model was not developed by unlawfully processing personal data". For a
  business user this is a deployment duty; Tona helps by documenting the source and provider documentation of each model.
- Web search (section 8): a query that leaves the machine is personal data in the search provider's hands; the user approves each
  use (existing design), and the installer and the app say who receives what.

## 7. Speech

**Text-to-speech.**
- AI Act: audio marking under Art. 50(2) with the same two layers; synthesis of "realistic speech in a specific person's voice"
  is named as marking-relevant (guidelines point 92) [read: primary]. For fixed built-in voices of a model trained on permissive
  data no real person's voice is imitated, so personality-right claims (section 5.2) and Art. 5(1)(ba) (audio of an
  identifiable person) do not arise from the program itself. Art. 50(4) deepfake disclosure is the user's duty.
- **Voice cloning** (a reference clip or speaker embedding): imitates an identifiable person; LG Berlin II shows the civil
  exposure; Art. 5(1)(ba) covers "audio" of intimate content; § 201b StGB-E would hit a reputation-damaging fake voice; the Bundesrat
  names voice cloning in grandparent-scam cases as a gap. **Removed** (research/83 rules V1 to V4 stay).
- § 201 StGB does not cover synthetic voices (it protects recordings of real speech) [read: primary].

**Speech-to-text.**
- AI Act: "Transcriptions of conversations" are named among outputs that do not need marking (guidelines point 92, list) [read:
  primary]. Art. 50(3) (emotion recognition, biometric categorisation) applies if Tona ever adds speaker emotion or speaker
  identification: **never add them**. Diarisation (who spoke when) without identity is not biometric identification, but a lawyer
  should confirm [unverified].
- § 201 StGB: whoever records the non-public spoken word of another without authority is punishable (up to 3 years or a
  fine); using or making accessible such a recording is also punishable. It is the **user's** act. If Tona offers recording, the
  UI shows a clear indicator and a one-line consent reminder, and never records without a visible state. Transcribing a file the user
  already holds is not a recording act, but "using" an unlawful recording is separately punishable for the user.
- GDPR: voice is personal data; the user's machine, the user's responsibility (6.4).

## 8. Web search (user-approved, from the user's PC)

- No DSA role (6.3). No Tona server in the path (research/84): the user's PC contacts the search provider and the pages.
- Copyright: reading a page to answer a question makes a temporary copy; quoting long passages in an answer is the risk; keep
  quotations short and cite the source (research/84 design: quote-checked extracts). § 44b UrhG (text and data mining) allows
  reproductions for mining unless the rights holder reserved use in machine-readable form for web content; respecting such
  reservations (robots rules and similar) is the safe course [unverified: § 44b text fetched but not analysed; GPAI
  copyright policy applies to model providers, not Tona].
- **Search provider terms are a contract question, not a statute**: use only a provider or API whose terms allow automated use
  with the user's own key, never scrape result pages, never ship a shared key (a shared key that Tona pays for would also
  be a monetised service and break the "no commercial activity" line) [unverified: provider terms not read; the provider is not chosen].
- Egress: every query and URL is under user approval; no telemetry (6.2, 6.4).

## 9. Responsibility matrix

| Party | Responsible for | Not responsible for |
|---|---|---|
| **Maintainer** | Tona as an AI system: Art. 50(1), (2) marking and detection, Art. 4 measures, Art. 5 safeguards for image features, no monetisation, notice and action, security policy, honest documentation | training or content of third-party models; what a user does with output; third-party forks |
| **Outside contributors** | their own code and licence statement (rights, MIT, no third-party code); they are not providers: they do not place the system on the market (CRA recital 18 for the analogue: contributors are outside) [read: primary for CRA; AI Act analogy [unverified]] | release decisions, compliance of the shipped build |
| **Model providers** (Alibaba, NVIDIA, Black Forest Labs, others) | GPAI model duties: Art. 53 (documentation to integrators, copyright policy, training summary; open-source exceptions of Art. 53(2)), training data, refusal tuning, model licence | Tona's system-level marking, Tona's gates |
| **Hubs** (model and code hosts) | hosting-service duties under the DSA (notice and action, Art. 16), their terms | Tona's use of the files |
| **Private users** | their own use and publishing; criminal law for production and distribution (§§ 184b, 184c, 201, 201a; draft § 184k, 201b); personality rights; outside the AI Act as private deployers (Art. 2(10)) | the program's marking duties |
| **Business users** | deployer duties: Art. 4, Art. 50(3), (4) (label deep fakes, public-interest text), GDPR controller duties, sector law, the deployment assessment under EDPB Opinion 28/2024; Art. 5(1a)(b) use ban | what the shipped program must do before release |

## 10. Duties: must, should, must not

**Must** (legal duty, assuming provider status):
1. Art. 50(1): the chat UI says it is an AI.
2. Art. 50(2): mark every text (prose above short length, not source code), image and audio output in a machine-readable form, and
   ship a local detector. Date: the first release day (no grace period).
3. Art. 5(1)(ba)/(bb) safeguards for any image feature, from 2 Dec 2026, with documented evidence and a notice-and-action route.
4. Art. 4: published user guidance on limits and misuse; a contributor guide.
5. Stay out of Art. 50(3) (emotion recognition, biometric categorisation) and every Art. 5 practice.
6. Model sources: only the original provider's repository and its licence; show the licence; never hide a gated licence click.

**Should** (protects the project):
1. A single public statement of the legal position in the repository (not marketing): free, no monetisation, no data collection.
2. A reporting address for misuse and a rule that a reported circumvention leads to a release within a stated time.
3. A written risk assessment for image generation (how "reliably prevent" is met, with measurements per rule).
4. Keep research/83 gates unremovable by configuration; record the classifier and list hashes.
5. A security policy with a vulnerability channel (CRA-style handling) although out of scope.
6. No example, tutorial or marketing text that shows undressing, real people, celebrities or voices of real people.
7. A lawyer opinion on sections 11 before the first release; an insurance question for the maintainer [unverified].

**Must not**:
1. Take money, paid support, donations above cost, paid hosting, or any data as a condition of use; no telemetry; no hosted service.
2. Host, mirror or redistribute model weights; train, fine-tune or merge models for release.
3. Offer a switch that turns off a safety gate or marking; accept or recommend uncensored, "abliterated" or nudifier models.
4. Ship voice cloning (reference audio, speaker embeddings, user-made voice tensors), face swap, or photo editing of people.
5. Ship emotion recognition or biometric categorisation or identification.
6. Add a community hub (models, voices, prompts, images) or any feature that stores third-party content for others.
7. Use a shared search API key paid by the project, or scrape result pages.

## 11. Verdict per feature

| Feature | Verdict | Conditions (all must hold) |
|---|---|---|
| **Chat and coding (text)** | **Coding output allowed without marking; chat prose conditional** (see section 14.6) | Art. 50(1) label; Art. 50(2) marking of free-form prose (watermark at the sampler and a local detector) since source code and tool calls are outside (guidelines point 68, 63); documentation as in section 10; no monetisation. Residual: whether a provider without commercial activity owes marking at all (lawyer question 1) and whether a sampler watermark keeps `TONA_DETERMINISTIC` and quality (engineering). If the maintainer wants zero residual: implement the watermark |
| **Web search** | **Allowed** | user approval per research/84; search provider terms read and allowing the use; user's own key or a provider that permits it; short quotes with source; respect robots-style reservations; no query logging by Tona |
| **Speech-to-text** | **Allowed** | no marking duty for transcripts; no emotion or speaker identity; recording indicator and consent reminder if Tona records; no covert mode |
| **Text-to-speech, fixed voices** | **Allowed** | fixed voice list only; V1-V4 of research/83; signed metadata plus audio watermark at the first release (Art. 50(2)); local detector; no "voice of X" prompts accepted |
| **Text-to-speech, cloning** | **Grey zone: remove** (already decided) | n/a |
| **Image generation, text prompt only** | **Conditional**: allowed only if the lawyer confirms section 12 questions 3 and 4; otherwise remove | the research/83 gate, unswitchable; no sexual or nude output at all; minor-term-and-sexual-term rule; real-person name rule; output classifiers; model with filtered training data; marking (two layers) and detector; evidence of effectiveness published; notice and action; no uncensored models. Residual grey: "reliably prevent" cannot be shown as certainty; open source forks can remove the gate |
| **Image editing with photographs of people (face input)** | **Grey zone: remove** from the first release | identifiable person plus possible exposure is the core of Art. 5(1)(ba); a lawful use (background change) cannot be separated from a prohibited one by a classifier with certainty |
| **Image generation of real people by name** | **Grey zone: remove** (block, as in research/83) | Art. 5(1)(ba), § 22 KUG, personality rights |
| **Model download from hubs, local quantization** | **Allowed** | original provider repositories; licence shown; no mirroring; quantization only on the user's machine |

## 12. What a lawyer must confirm, and the exact questions

1. **Provider status.** "Tona is free, open-source, MIT, with no price, no paid support, no donations beyond cost, no data
   collection, one private maintainer in Germany, regular releases with an installer and an updater. Is it 'made available on the
   market in the course of a commercial activity' (Art. 3(9)-(10) AI Act), and is it 'put into service' (Art. 3(11)) when users
   download it? If neither, is the maintainer outside Art. 50 and Art. 5 AI Act? If yes, what must we avoid doing so this stays true?"
2. **Marking of text.** "If Tona is a provider, must a local open-source chat program mark free-form prose with an imperceptible
   watermark and ship a detector, given Art. 50(2) and point 81 of the Commission guidelines ('technically feasible ... not dependent
   on the resources of individual providers')? Is a documented sampler watermark with a locally runnable detector, without
   signing keys (code of practice 1.1.1, local deployment), adequate? Is an own detector enough if no standard exists?"
3. **Image generation, Art. 5(1)(ba)/(bb) and 5(1a)(a)(ii).** "Does the safeguard set of research/83 (no sexual or nude output, no
   switch, classifiers, name rules, filtered base model, notice and action) meet 'reasonable and adequate technical safety
   measures ... to reliably prevent'? How do we document effectiveness without generating prohibited material, given that
   §§ 184b(5), (6) StGB give no red-team exception? Does removal of the gate in an open-source fork change our position?"
4. **Criminal exposure of the maintainer.** "Can the maintainer be liable as a helper (§ 27 StGB) or otherwise under §§ 184b, 184c
   StGB or the new offences for a released image generator that has these safeguards, if users misuse it? Is there a risk from
   keeping CSAM-related prompt word lists in the repository?"
5. **Notice and action duty.** "What exactly must the project do after a concrete report of misuse or circumvention (civil
   disturber liability; recital 12 of Reg. 2026/1744: 'adequate corrective measures')? Is a stated policy with a release time
   enough?"
6. **Model redistribution and licences.** "Is an installer that downloads weights from the hub on the user's request a 'making
   available' of the weights by us (§ 19a UrhG), and does it matter for gated licences (Gemma terms, NVIDIA Open Model License,
   Qwen licence)? Is it permissible for the installer to show and record the user's acceptance?"
7. **Web search.** "Which search API terms allow this use? Does fetching and summarising pages from the user's PC raise liability
   for the project (copyright, reservation of rights under § 44b UrhG, unfair competition)?"
8. **Liability for defects.** "Do § 521 BGB and the open-source exclusion of the PLD (Art. 2(2)) protect the maintainer against
   damage claims, and do outside contributors share any liability?"
9. **Insurance and entity.** "Should the project move into a legal entity (not-for-profit association) to separate liability
   from the maintainer, and would that entity count as 'commercial' under the Blue Guide approach?"
10. **Data protection.** "Is the maintainer a controller for anything (update checks that reach the code host, model downloads
    that reach the hub)? What must the installer say?"

## 13. Sources

Read, primary: Regulation (EU) 2024/1689 (OJ, via Publications Office); Regulation (EU) 2026/1744 (OJ L, 24 Jul 2026; recitals
10-13; Art. 1(5), (7), (20), (39), (40)); Directive (EU) 2024/2853 (PLD); Regulation (EU) 2024/2847 (CRA); Directive (EU)
2024/1385; Regulation (EU) 2022/2065 (DSA); Commission Blue Guide 2022/C 247/01; Commission guidelines on Art. 50, C(2026) 5054
of 20 Jul 2026 (copy hosted on a law-review site; text matches the Commission annex); code of practice on transparency of
AI-generated content (Commission document, final); Commission guidelines on GPAI models (July 2025, Commission document 118340);
Commission guidelines on prohibited practices (C(2025) 5052); EDPB Opinion 28/2024; Bundesrat papers 590/26 and 590/26
(Beschluss); statutes on gesetze-im-internet.de (StGB 184b, 184c, 201, 201a; BGB 327, 521; UrhG 2); BGH 5 StR 624/99 (dejure.org);
BVerfG 2 BvR 2233/07 (court page).
Secondary: Cuatrecasas and Orrick on the Omnibus; Stephenson Harwood, DLA Piper, Faegre Drinker, Paul Weiss, Reed Smith on the Art. 50
guidelines and the code; CMS, PwC, LTO, Taylor Wessing on GEMA v OpenAI; LTO and others on LG Berlin II; LTO on the digital-violence
bill; TUEV and the federal government page on the KI-MIG.
Not read, flagged: Art. 99 application to natural persons; EDPB Guidelines 07/2020; § 44b UrhG analysis; §§ 185-187, KUG; CRA Art. 13;
the full text of LG Berlin II and of the GEMA judgment; entry into force of the KI-MIG; any text watermark tool.

Prior art: no engine code is proposed in this note; the technical gaps it opens are text watermarking at the sampler (check the
public sampler-watermark papers and `research/papers.md` before building), local C2PA signing without a trust anchor (research/83),
and measurable "reliably prevent" evidence for image gates.

## 14. Addendum: who owes the text mark, which Tona outputs are covered, what others do

Added 2026-11-29 after the question "is text marking not the model's job, and would it not forbid everything people do with AI?".
Short answers: the duty sits with the **provider of the AI system**, not the model provider; it forbids nothing, it is a
marking duty with a fine; and for Tona it covers chat prose, not source code, tool calls or reasoning.

### 14.1 Model provider or system provider?

- **The text of the Act** [read: primary]: Art. 50(2) is addressed to "Providers of AI systems, including general-purpose AI
  systems, generating synthetic audio, image, video or text content". The model duties in Art. 53 (documentation to integrators,
  copyright policy, training summary) and Art. 55 (systemic risk) contain **no marking duty**. Art. 25 (value chain) concerns
  high-risk systems only (its paragraph 1 is limited to "a high-risk AI system"); it does not move Art. 50(2) to anybody.
- **Recital 133** [read: primary]: marking techniques "can be implemented at the level of the AI system or at the level of the AI
  model, including general-purpose AI models generating content, thereby facilitating fulfilment of this obligation by the
  downstream provider of the AI system". The model level is a help for the downstream provider, not a transfer of the duty.
- **Guidelines C(2026) 5054** [read: primary]:
  - point 27: "Article 50 AI Act does not explicitly apply to GPAI models. However, if an interactive or generative AI system ...
    is built upon a GPAI model provided by the same provider, the transparency measures ... could also be implemented at the model
    level"; providers of other models "are also encouraged to implement appropriate transparency measures at the model level ...
    particularly beneficial to facilitate compliance by downstream AI system providers";
  - point 74: providers may mark "post hoc ... at the level of the AI system, at the level of the underlying AI model or integrated
    in the AI system's inference process. They may rely on the marking solution implemented by an upstream model provider or a
    third party ... to the extent that the marking solution is compliant with Article 50(2) AI Act. Such reliance is without
    prejudice to the responsibility of the provider of the AI system to demonstrate compliance";
  - point 10: a company that takes an existing generative system, modifies it and puts it into service under its own name "becomes
    a provider of the new system";
  - footnote 47: the AI Office supervises Art. 50(1) and (2) for systems built on a GPAI model "provided by the same provider".
- **Code of practice** [read: primary]: its objective names "the primary responsibility of providers of generative AI systems under
  Article 50(2)"; model providers "may also, on a voluntary basis, adhere" to show their marking solution is compliant "with a view
  to facilitating compliance by downstream providers"; a system provider "may rely on" upstream marking and upstream test results
  "without prejudice to the ultimate responsibility of the Signatory to ensure compliance"; model providers that sign are
  "encouraged" to provide a detection mechanism before placing the model on the market (Measure 2.1 area, Measure 4.2).
- **Result.** Both can be involved, but only the system provider is **obliged**. The model provider is obliged only where it is also
  the provider of the system (a chat website of the same company). **Tona's reliance route is empty today**: no open-weight text
  model was found that ships a mark (14.4), so Tona cannot "rely on" an upstream mark and must add its own.
  "It is the model's job" is the policy hope of the guidelines, not the legal allocation.
- The AI Act service-desk FAQ was read: it says only that Art. 50(2) is "operationalized through the Code of Practice" and gives the
  grace date; nothing on models, open source or text [read: primary].

### 14.2 Does this forbid everything people do with AI?

No. [read: primary] The duty binds providers of systems that are placed on the market or put into service (section 2); a person who
uses a program privately is outside (Art. 2(10)); a company that only **uses** a system is a deployer with Art. 50(4) (deep fakes,
public-interest text), not Art. 50(2). Output a user publishes is not forbidden because it is unmarked; the fine (Art. 99(4)(g), up to
EUR 15 million; for SMEs the lower of amount and percentage; factors incl. "negligent or intentional character" and a code of
practice as mitigating factor, guidelines points 149, 152) falls on the **provider** for shipping a system without marking.
A provider cannot argue that a user may strip the mark: the guidelines' robustness test includes "adversarial attacks" (point 79),
but the code accepts that no single technique is robust and asks for layers and a best-effort duty.

### 14.3 Which of Tona's outputs are covered

[read: primary] unless marked. Art. 50(2) exceptions: "assistive function for standard editing", or "do not substantially alter the
input data provided by the deployer or the semantics thereof"; guidelines points 63-68, 90-92.

| Tona output | Covered? | Basis |
|---|---|---|
| Source code (files, diffs, completions), also JSON, YAML, SQL, scripts | no | point 68: code "intended to be interpreted, compiled or executed", also "natural-language comments ... that form an integral part of the source code" |
| Tool calls, agent actions such as a web request or browser action | no | point 63: not "intended to be directly perceived by natural persons"; point 68 machine-to-machine |
| Reasoning, chain of thought, intermediate steps | no | point 63 |
| Single words, labels, short sequences | no | point 68; the code puts "very short text" below 200 tokens |
| Grammar and spelling correction, minor polishing, translation | no | standard editing list, point 92 (translations are named) |
| Transcripts (speech-to-text) | no | point 92 |
| Chat prose answers, explanations, essays, notes written by the model, search answers | **yes** | point 60 definition of text; no exception for private reading |
| Summaries, rewrites that change style or meaning | **yes** | point 92 "AI-generated summaries ... paraphrasing or rewriting" |
| Prose the user later edits | **yes** | point 59: content "mixed with human-created material also qualifies"; no user-edit exception was found |
| A coding chat that mixes code and prose | prose **yes**, code no | split by point 68 |

Also found: **no exemption for output a user reads privately**, and none for "coding assistants" under Art. 50(2). The coding-assistant
example in the guidelines (point 45 area) concerns Art. 50(1): a code assistant "available only to professional developers" is
"obvious" and needs no AI notice; a general download is not limited to professionals, so the notice stays [read: primary]. The
business-to-business exemption (point 87) needs strictly technical output, a limited internal group and no sharing "outside the
company", and excludes "public and consumer-facing AI systems"; Tona does not fit [read: primary]. The one-person, free-of-charge
situation is not an exemption either (point 81, "not dependent on the specific resources and capabilities of individual providers").

### 14.4 Do open-weight text models ship a mark?

- No model card or provider statement of Qwen, Llama, Gemma, Mistral or NVIDIA with a built-in or recommended text watermark was found
  [unverified negative: search only, no model card read for this point].
- Google's SynthID Text is an **inference-time toolkit** (a logits processor in Hugging Face Transformers, Apache-2.0), not weights: the
  reference repository says "This implementation is for reference and research reproducibility purposes only", needs sampling
  (`do_sample=True`, `top_k >= 2`) and is "not a vetted cryptographic primitive" [read: primary: repository README]. A mark needs
  sampling, so **greedy or temperature-zero decoding cannot be marked**; low-entropy text (counting, boilerplate) carries little
  signal [secondary: pull request text in llama.cpp #28350].
- Guidance on a model without a mark: the system provider marks itself (guidelines point 74: "post hoc ... at the level of the AI
  system ... or integrated in the AI system's inference process"). A commentary says an open-weight model run locally has no central
  provider that can enforce marking [secondary: think-tank article]; one summary says model providers releasing open-source models
  must document marking mechanisms and give reference implementations [secondary, not found in the code text read: the code
  only says open-source systems may point users to the metadata best practice (1.2(b)) and that signatories may rely on open-source
  marking tools (Measure 4.1)].

### 14.5 What other open-source projects do (searched 2026-11-29)

Searched GitHub issues and pull requests (read through the GitHub interface), the Commission service desk and the web.

| Project | Finding | Mark |
|---|---|---|
| vLLM | Feature request "Built-in watermarking support for EU AI Act Article 50(2)" (#51929, Aug 2026): a maintainer answers "This should not be a core feature of the engine"; RFC #53916 for native text watermarking cites Art. 50(2); **pull request #54053 merged 2026-09-10**: Gumbel-max watermarking sampler, detection primitive, per-request opt-out, algorithm and key engine-level; further watermark algorithms are under review | **yes, opt-in** engine feature [read: primary: issue and pull request text] |
| llama.cpp | Pull request #28350 "implement SynthID-Text sampler" (`--synthid-keys`), open, not merged; a commenter says an app builder "would be classified as a provider and need to have watermarking"; research issue #27688 on logit watermarking | **no, proposed** [read: primary] |
| Ollama | documentation pull request "EU AI Act compliance guide for ollama deployers" (#15019) open, not merged; an earlier issue closed by its author | no [read: primary] |
| Open WebUI | two documentation pull requests on the AI Act closed; one issue closed | no [read: primary: titles and states only] |
| LM Studio, Jan, GPT4All, HF text-generation-inference, LocalAI | no issue or pull request on Art. 50 or AI watermarking found (the GitHub search covers issues and pull requests, not documentation sites) | none found [unverified negative] |
| Commission, AI Office, OSI, Linux Foundation, OpenSSF, Eclipse, OpenForum Europe | no statement on Art. 50 and open-source inference tools found in a web search; the Commission's own text is the Art. 50 guidelines point 23-24 (open-source systems stay in scope, components do not) | n/a [unverified negative] |

Read: the community has **not** settled that engines owe the mark (a vLLM maintainer says no); the only engine with a merged feature
makes it opt-in and engine-level, which suits server operators who are the providers. Whether the **application** that ships an
engine is the provider is exactly the Tona question.
Untrusted note: some comments on these threads were written by automated agents and take legal positions; none was used as a source.

### 14.6 Verdict for Tona's chat and coding output

1. **Coding output** (source code, diffs, tool calls, agent actions, reasoning): no Art. 50(2) marking duty [read: primary: points 63, 68].
   This is the main workload of Tona's coding agents; for it nothing is needed beyond the Art. 50(1) notice in the UI.
2. **Chat prose** (explanations, essays, summaries, rewrites, notes, search answers longer than the short-text limit): Art. 50(2)
   applies **if Tona is a provider**. Marking must be done by Tona; no model ships one. The compliant shape is the code's
   single-layer text route: an imperceptible sampler watermark plus a local detector (section 3.1).
3. **Technical limits to state plainly**: the mark exists only for stochastic sampling; greedy and temperature-zero chat and bit-exact
   modes (`TONA_DETERMINISTIC`) cannot carry it; a per-install secret key makes third-party detection impossible, a public key makes
   the mark forgeable. The code accepts "lower reliability" for text and restricted detection for verified expert users, and "technically
   feasible" is an objective test (point 81). Whether a mark that exists only in sampled mode meets it is [unverified].
4. **Remaining uncertainty**: (a) provider status (section 2); (b) whether a non-signatory free local program must mark prose at all;
   (c) no public enforcement action under Art. 50 was found as of October 2026 [secondary: one compliance article], so the practice
   of the German authority is unknown; (d) which marking is "adequate" without signing the code.
5. **Corrected verdict table row**: *Chat and coding (text)*: coding output is **allowed without marking** (outside Art. 50(2)); chat prose
   is **conditional**: allowed when Tona (i) shows the Art. 50(1) AI notice and (ii) marks stochastic prose with a sampler watermark and
   ships a local detector, or (iii) a lawyer confirms in writing that Tona is not a provider (question 1, section 12). Until (ii) or (iii)
   holds, chat prose is the one text feature with a legal grey zone. Lawyer question 2 now also asks: "is a mark that cannot exist
   in greedy mode 'technically feasible'?"
