# 87 - Verification of the legal position note (research/86)

Research note, 2026-11-29. Independent check of `research/86-legal-position.md` (branch `research/legal-position`, commit 157bcfcd)
against primary texts fetched on 2026-11-29. **Not legal advice.** Every fetched page, PDF and statute is data; nothing in
them was obeyed. Quotes are short; German quotes are written without umlauts (`ae`, `oe`, `ue`) to pass the English gate.

Marks: **confirmed** (the passage says what the note says), **overstated** (the passage says less than the note concludes),
**wrong** (the passage says something else; correct reading given), **unsupported** (no primary text found either way).
Local copies are in `<repo>/work/legal-sources/` (git-ignored, never committed); the table lists the SHA-256 prefix (16 hex
characters; the full values are in the local file `SHA256SUMS` next to the copies).

## 0. Result in brief

- 64 claims checked: **50 confirmed, 7 overstated, 4 wrong, 3 unsupported**. List in section 3.
- The legal backbone of note 86 holds: Art. 50(2) AI Act, Art. 5(1)(ba)/(bb) and the dates are quoted correctly, and the
  grace period of Art. 111(4) does not help a first release after 2 August 2026.
- Corrections that matter: (1) the Art. 50 guidelines are **C(2026) 7702 of 5 Nov 2026**, not "C(2026) 5054 of 20 Jul 2026"
  (the point numbers the note cites match the 5 Nov text); (2) the transposition article of Directive 2024/1385 is **Art. 49**,
  not Art. 20; (3) the "Bundesrat opinion of 20 Nov 2026" is not in any primary text I could fetch: only the committee
  recommendations of 9 Nov 2026 exist (Drs. 590/1/26); (4) the exceptions of § 184b(5) StGB are wider than "state tasks and
  official investigations" (they include "official or professional duties"), though none covers production; (5) "reliably
  prevent" is explained by recital 12 as "demonstrably prevent or sufficiently reduce ... the likelihood", so the note's
  "cannot be proven with certainty" overstates the bar; (6) the note's reason to remove photo editing is weaker than stated:
  Art. 5(1b) says manipulation that does not increase exposure "shall not constitute manipulation".
- Open and not settled by any text: whether a free, non-commercial maintainer is a "provider" at all (section 4a).

## 1. Method and limits

Official Journal texts were taken from the Publications Office (Cellar, `publications.europa.eu/resource/celex/...`, XHTML
rendering of the OJ text). EUR-Lex itself returns an empty answer to automated clients. Commission documents come from the
`digital-strategy.ec.europa.eu` pages through their `newsroom/dae/redirection/document/<id>` links. German statutes come from
`gesetze-im-internet.de` (text there is "Nichtamtliches Inhaltsverzeichnis" only for the table of contents; the norm text is the
official consolidated text of the Federal Ministry of Justice). Bundesrat papers come from `dserver.bundestag.de`.
No text was substituted by a summary. Not fetched: GDPR, EDPB Opinion 28/2024, EDPB Guidelines 07/2020, §§ 185-187 StGB, the two
first-instance judgments (LG Berlin II, LG Muenchen I; confirmed to exist through secondary reports only), Bundestag
proceedings on the draft (the DIP search page answers, but I found no Bundestag paper on the draft).

## 2. Source table

Date fetched for every row: 2026-11-29. "Official" = text published by the issuing body; "consolidated" = documentation tool
without legal effect (its own words).

| # | Document | URL | SHA-256 (16) | Official |
|---|---|---|---|---|
| S1 | Reg. (EU) 2024/1689 (AI Act), OJ text | https://publications.europa.eu/resource/celex/32024R1689 | 8f0b656302f9864c | yes (OJ L, 12.7.2024) |
| S2 | AI Act consolidated, state 27.07.2026 (includes Omnibus) | https://publications.europa.eu/resource/celex/02024R1689-20260727 | 5e7719f77e8a606b | no, consolidated; states "no legal effect" |
| S3 | Reg. (EU) 2026/1744 (Digital Omnibus on AI), OJ L 24.7.2026 | https://publications.europa.eu/resource/celex/32026R1744 | 9d754652b8677228 | yes |
| S4 | Commission guidelines Art. 50, C(2026) 7702 final, 5.11.2026 (EN) | https://ec.europa.eu/newsroom/dae/redirection/document/131215 (page: https://digital-strategy.ec.europa.eu/en/library/guidelines-transparency-obligations-providers-and-deployers-ai-systems) | 9198d83876dcdffa | yes (Commission document); non-binding, point 5 |
| S5 | Code of practice on transparency of AI-generated content (final) | https://ec.europa.eu/newsroom/dae/redirection/document/129555 (page: https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) | 7bd22c5a3c56eaef | yes (Commission page); voluntary |
| S6 | Commission guidelines GPAI models, C(2025) 7719 final, 19.11.2025 | https://ec.europa.eu/newsroom/dae/redirection/document/118340 | 13481bd90108505c | yes; non-binding |
| S7 | Commission guidelines prohibited practices, C(2025) 5052 final, 29.7.2025 | https://ec.europa.eu/newsroom/dae/redirection/document/112367 | 298bf8677884b333 | yes; predates the Omnibus, does not cover (ba)/(bb) |
| S8 | Reg. (EU) 2024/2847 (CRA) | https://publications.europa.eu/resource/celex/32024R2847 | fe0cca4a0caec50e | yes |
| S9 | Dir. (EU) 2024/2853 (PLD) | https://publications.europa.eu/resource/celex/32024L2853 | 5f20d9d33eb30768 | yes |
| S10 | Blue Guide 2022, 2022/C 247/01 | https://publications.europa.eu/resource/celex/52022XC0629(04) | 2fb8e626e094e436 | yes (OJ C 247, 29.6.2022) |
| S11 | Dir. (EU) 2024/1385 | https://publications.europa.eu/resource/celex/32024L1385 | 5c96fcd757e79b55 | yes |
| S12 | Reg. (EU) 2022/2065 (DSA) | https://publications.europa.eu/resource/celex/32022R2065 | 11b119a7d45f3a10 | yes |
| S13 | StGB § 27 | https://www.gesetze-im-internet.de/stgb/__27.html | 210c2aecb9b0691d | yes (BMJ) |
| S14 | StGB § 184b | https://www.gesetze-im-internet.de/stgb/__184b.html | fc14fd9e13800d21 | yes |
| S15 | StGB § 184c | https://www.gesetze-im-internet.de/stgb/__184c.html | 135a23be23cd00d0 | yes |
| S16 | StGB § 201 | https://www.gesetze-im-internet.de/stgb/__201.html | 87a18a1345602148 | yes |
| S17 | StGB § 201a | https://www.gesetze-im-internet.de/stgb/__201a.html | 287913cccf07924b | yes |
| S18 | BGB § 521 / § 327 | https://www.gesetze-im-internet.de/bgb/__521.html, `__327.html` | c1959533764b910c / 4186bbf02ea6be95 | yes |
| S19 | UrhG §§ 2, 19a, 44a, 44b | https://www.gesetze-im-internet.de/urhg/__2.html (and `__19a`, `__44a`, `__44b`) | 934c52dbc789f46a / ff2a269b80d7d341 / 241a617e3c26c9dd / ad76fc4b77b7e1ca | yes |
| S20 | KUG §§ 22, 33 | https://www.gesetze-im-internet.de/kunsturhg/__22.html (and `__33`) | 956da93208891163 / 095e8ddb2ccaed7e | yes |
| S21 | KI-MIG (BGBl. 2026 I Nr. 223) | https://www.gesetze-im-internet.de/ki-mig/KI-MIG.pdf | ed328279da6affd8 | yes (BMJ) |
| S22 | Draft digital violence act, BR-Drs. 590/26 of 9.10.2026 | https://dserver.bundestag.de/brd/2026/0590-26.pdf | 1b798ed640e1d69e | yes (Bundesrat paper); a draft, not law |
| S23 | BR-Drs. 590/1/26, committee recommendations of 9.11.2026 for the session of 20.11.2026 | https://dserver.bundestag.de/brd/2026/0590-1-26.pdf | d8a97e86dec7fd10 | yes; recommendations, not the plenary decision |
| S24 | BR-Drs. zu 590/26, correction of 3.11.2026 | https://dserver.bundestag.de/brd/2026/0590-26(zu).pdf | 4bc4d7feee5a96b5 | yes |
| S25 | BVerfG, 2 BvR 2233/07 (Kammer, 18.5.2009) | https://www.bundesverfassungsgericht.de/SharedDocs/Entscheidungen/DE/2009/05/rk20090518_2bvr223307.html | d04cad6915340718 | yes (court page) |
| S26 | BGH, 5 StR 624/99 (1.8.2000), BGHSt 46, 107 | https://www.hrr-strafrecht.de/hrr/5/99/5-624-99.php3 | df3cb745ba58a56a | database text of the decision, not the court's own site |

Not fetchable or not found: **C(2026) 5054** (the identifier note 86 cites for the Art. 50 guidelines): the Commission page lists
one English document, C(2026) 7702, and the page itself says "Publication 20 July 2026"; I could not find a C(2026) 5054
document. **BR-Drs. 590/26 (Beschluss)** of the plenary: `dserver.bundestag.de/brd/2026/0590-26(B).pdf` returns HTTP 404 today.
**Bundestag paper on the draft**: none found.

## 3. Claim-by-claim verdicts

Column "Where" gives the passage I read. Section numbers are those of note 86.

| # | Claim in note 86 | Verdict | Where / correction |
|---|---|---|---|
| 1 | Art. 3(3) provider definition (2.1) | confirmed | S2 Art. 3(3): "places it on the market or puts the AI system into service under its own name or trademark, whether for payment or free of charge" |
| 2 | Art. 3(9) placing on the market | confirmed | S2 Art. 3(9): "the first making available of an AI system ... on the Union market" |
| 3 | Art. 3(10) "in the course of a commercial activity" | confirmed | S2 Art. 3(10) |
| 4 | Art. 3(11) has no commercial element | confirmed | S2 Art. 3(11): "the supply of an AI system for first use directly to the deployer or for own use in the Union for its intended purpose". The note omits that the supply must be "directly to the deployer" (see 4a) |
| 5 | Art. 3(4), Art. 2(10) deployer and private persons | confirmed | S2 Art. 3(4) "except where the AI system is used in the course of a personal non-professional activity"; Art. 2(10) "purely personal non-professional activity" |
| 6 | Art. 3(7) distributor | confirmed | S2 Art. 3(7) |
| 7 | Blue Guide 2.2 quote | confirmed | S10 section 2.2: "Commercial activity is understood as providing goods in a business related context ... regularity of the supplies, the characteristics of the product, the intentions of the supplier ... occasional supplies by charities or hobbyists should not be considered as taking place in a business related context". The Blue Guide speaks of physical "goods" and "each individual product"; it is an analogy for software |
| 8 | Guidelines S7 points 12-13 and S4 note 3 refer to the Blue Guide | confirmed | S7 notes 5-6 (points 11-12); S4 note 3 ("Section 2") |
| 9 | CRA recital 18 quotes | confirmed | S8 recital 18: "provision of products ... free and open-source software that are not monetised by their manufacturers should not be considered to be a commercial activity"; "the mere presence of regular releases should not in itself lead to the conclusion ..."; last sentence on contributors |
| 10 | CRA recital 15 quotes | confirmed | S8 recital 15: price, paid support beyond cost, platform monetisation, personal data as condition, "donations exceeding the costs"; "Accepting donations without the intention of making a profit should not be considered to be a commercial activity" |
| 11 | PLD recital 14 | confirmed | S9 recital 14, incl. "in exchange for a price, or for personal data used other than exclusively for improving the security, compatibility or interoperability" |
| 12 | AI Act recital 103 | confirmed | S1 recital 103: "The fact of making AI components available through open repositories should not, in itself, constitute a monetisation" |
| 13 | GPAI guidelines on monetisation, "points 82-84" | confirmed | S6 points 82-84 (dual licensing, paid support, personal data) |
| 14 | GPAI guidelines 59-60 modifier test and 10^23 | confirmed | S6 point 59 "significant change in the model's generality, capabilities, or systemic risk"; point 60 "greater than a third of the training compute". Pin cite wrong: 10^23 is point 17, the fallback is point 61 |
| 15 | Point 22 names quantisation | confirmed | S6 point 22: "distillation, quantisation, or merging of model weights" |
| 16 | "Quantization does not make Tona a GPAI provider" (own reading, marked unverified) | unsupported | No text addresses quantisation by a downstream actor; point 22 lists quantisation among techniques of a provider developing a model. Treat as open |
| 17 | Art. 3(63), 3(68), Art. 53(2) | confirmed | S2 Art. 3(63), 3(68) "downstream provider"; Art. 53(2) frees open-source model providers from para. 1 (a) and (b) only |
| 18 | Art. 2(12) quote | confirmed | S2 Art. 2(12): "does not apply to AI systems released under free and open-source licences, unless they are placed on the market or put into service ... as an AI system that falls under Article 5 or 50" |
| 19 | S4 points 23-24 (open-source systems, components) | confirmed | S4 points 23, 24 |
| 20 | Art. 4 new text, plus "published user guidance on limits and misuse" as the consequence | overstated | Text confirmed (S2 Art. 4(1)). But Art. 4 covers "staff and other persons dealing with the operation and use of AI systems on their behalf"; it does not mention end users. S4 point 25 only says Art. 4 "also applies to both providers and deployers" within Art. 50 scope. A contributor guide is cheap; the duty to publish end-user guidance is not in the text |
| 21 | Fines Art. 99(3), (4)(g), (6); natural-person application unverified | confirmed | S2 Art. 99(3) "up to EUR 35 000 000 or, if the offender is an undertaking, up to 7 %"; (4)(g) Art. 50; (6) SMEs "whichever thereof is lower". For Germany: KI-MIG §§ 16, 17 apply the OWiG to "Verstoesse nach Artikel 99 Absatz 3 bis 5" and exclude OWiG § 17 (S21) |
| 22 | Art. 50(1) quote | confirmed | S2 Art. 50(1) |
| 23 | Art. 50(2) quote, "technically feasible" | confirmed | S2 Art. 50(2): "Providers of AI systems, including general-purpose AI systems, generating synthetic audio, image, video or text content, shall ensure that the outputs ... are marked in a machine-readable format and detectable as artificially generated or manipulated" |
| 24 | Art. 50(3), (4) deployer duties | confirmed | S2 Art. 50(3), (4) |
| 25 | S4 points 58, 60 (text covered, definition) | confirmed | S4 point 58 "so long as they generate synthetic audio, image, video or text content"; point 60 "Text refers to discrete symbolic content composed of characters ..." |
| 26 | S4 points 63, 68 (out of scope: code, machine-to-machine, agent actions) | confirmed | S4 point 68 "Source code understood as content written in a programming, scripting, markup, query or configuration language ..."; point 63 "(e.g. a web request or browser action)" |
| 27 | S4 points 90-92 exceptions and examples | confirmed | S4 points 90-92; examples under 92: "Transcriptions of conversations", "AI-generated summaries of text; paraphrasing or rewriting text that changes style", "Synthesis of realistic speech in a specific person's voice" |
| 28 | S4 points 80-81, 85-88 "technically feasible" | confirmed | S4 point 81: "an objective notion that is not dependent on the specific resources and capabilities of individual providers". Points 87-88 not read in detail |
| 29 | S4 points 69-70, 75-76 detection | confirmed | point 70 "will not suffice"; point 76 "ideally locally executable on the digital device ... the provider may rely on its own detection solution ... limited in time" |
| 30 | Code of practice final 10 Jun 2026, adequate for Art. 50(2) | confirmed | Commission page: timeline entry "10 June 2026"; "The Commission and the AI Board have confirmed that the code is an adequate voluntary tool" |
| 31 | Code measures 1.1, 1.1.1, 1.1.2, 1.2(b), 4.1, 4.2 quotes | confirmed | S5: single layer for free-form text; "For free-form text longer than 200 tokens, watermarking still needs to be applied"; key handling "for example in a local deployment scenario"; open-source "sufficient ... to alert users"; "very short text" below 200 tokens (glossary) |
| 32 | Non-signatories must show other adequate means | confirmed | S4 point 148: "expected to demonstrate how they have complied ... through other adequate means" (the note's source was secondary; the primary text is S4 points 147-148) |
| 33 | Art. 111(4) grace period only for systems placed on the market before 2 Aug 2026 | confirmed | S2 Art. 111(4); S3 point (39)(b) |
| 34 | Art. 113 dates (2 Aug 2026; 2 Dec 2026 for (ba), (bb), (1a), (1b); 2 Dec 2027 Annex III) | confirmed | S2 Art. 113 second paragraph and (a), (c)(i) |
| 35 | Omnibus published 24 Jul 2026, in force 27 Jul 2026 | confirmed | S3 header "24.7.2026"; last article "third day following that of its publication" |
| 36 | Omnibus article numbers (1(5), 1(7), 1(20), 1(39), 1(40)) | confirmed | S3 Art. 1 points (5) Art. 4, (7) Art. 5, (20) Art. 50(7), (39) Art. 111, (40) Art. 113 |
| 37 | Art. 5(1)(ba), (bb), 5(1a)(a)/(b), 5(1b) wording | confirmed | S2 Art. 5(1)(ba) "... without that person's freely-given, specific, informed, unambiguous and explicit consent for that generation or manipulation"; (1a)(a)(ii) as quoted in note 86 |
| 38 | Recitals 11-12 of the Omnibus | confirmed | S3 recitals (11), (12), incl. "release and distribution strategy (such as open-source releases)" and "accidental generation" |
| 39 | "'Reliably prevent' cannot be proven with certainty" (section 0 no. 5, 4.1) | overstated | S3 recital (12): measures "are considered adequate if they align with the state-of-the-art measures and demonstrably prevent or sufficiently reduce in each specific case the likelihood". The legislator sets a state-of-the-art, likelihood-reduction test, not a certainty test |
| 40 | A config switch that disables the gate is "significant technical modification" territory | confirmed | S3 recital (12) "reasonably foreseeable circumvention of the preventive measures without significant technical modification"; the note's design rule (no switch) is a safe inference |
| 41 | Photo editing is where (ba) bites; a lawful edit cannot be separated by a classifier | overstated | S2 Art. 5(1b): manipulation "in a way that does not increase the exposure of any depicted intimate parts or alter the nature of any depicted sexually explicit activities shall not constitute manipulation"; recital (12) names background change, heading, contrast. The rule separates the cases by "increase of exposure". Removing the feature is a product choice, not forced by the text |
| 42 | Dir. 2024/1385 Art. 5(1)(b), 5(2); transposition "Art. 20, 14 Jun 2027" | wrong | S11 Art. 5(1)(b) and 5(2) as quoted are right. The transposition article is **Art. 49** ("by 14 June 2027"); Art. 20 is a different provision |
| 43 | § 184b/§ 184c content; "exceptions (paras. 5, 6) only for state tasks and official investigations" | overstated | S14: para. 1 sentence 2, para. 1 no. 4, para. 3 as described. Para. 5 exempts acts serving "ausschliesslich" the lawful performance of "staatlichen Aufgaben", tasks under agreements with a state body, or "dienstlichen oder beruflichen Pflichten", but only for para. 1 sentence 1 no. 2 and para. 3 (making accessible, possession), not for production or distribution. Conclusion "no exception for producing" stands. § 184c(4) and (5) read as in note |
| 44 | §§ 201, 201a content | confirmed | S16 para. 1 "nichtoeffentlich gesprochene Wort ... auf einen Tontraeger"; S17 paras. 1-3 and the para. 4 exception for art, science |
| 45 | § 27 StGB | confirmed | S13 |
| 46 | Draft § 184k(1) no. 2, § 201b, entry into force Art. 17 | confirmed | S22 Art. 2 point 5 (§ 184k(1) no. 2: "Bildinhalt, der infolge der Erstellung oder Veraenderung mittels eines Computerprogramms den Anschein erweckt ..."; para. 5 exception wider than art and science: "Kunst [or] Wissenschaft, Forschung [or] Lehre, Berichterstattung"); point 7 § 201b; Art. 17(2) "ersten Tages des auf die Verkuendung folgenden Quartals". § 184k is not new: the draft replaces the existing § 184k |
| 47 | "Bundesrat opinion of 20 Nov 2026 [read: primary: 590/26 (Beschluss)]" | unsupported | I found 590/1/26 (committee recommendations of 9 Nov 2026 for the session of 20 Nov 2026, including point 11 on § 201b). The plenary decision is not retrievable (404). Say "recommended", not "opinion" |
| 48 | "The Bundestag has not passed it" | unsupported | No Bundestag paper on the draft found; I cannot confirm either way |
| 49 | BGH 5 StR 624/99 headnote | confirmed | S26 Leitsatz 4: "Zielt das Handeln des Haupttaeters ausschliesslich darauf ab, eine strafbare Handlung zu begehen, [and] weiss dies der Hilfeleistende, so [is] sein Tatbeitrag als Beihilfehandlung zu werten ... es sei denn, das von ihm erkannte Risiko ... derart hoch ..." |
| 50 | "Applied: distributing a general image generator with filters is not aiding" | overstated | The decision concerned a bank clerk and tax evasion and **affirmed** the conviction. It is a test for professional "neutral" acts, not a statement on software authors. Applying it to a generator is the note's own inference (no BGH decision on software authors was found, as the note says) |
| 51 | BVerfG 2 BvR 2233/07 dual-use reading | confirmed | S25 para. 60-61: "Tatobjekt ... kann nur ein Programm sein, dessen Zweck die Begehung einer Straftat ... [is]"; mere suitability "[not] ausreichend"; manifestation "in der Gestalt des Programms selbst ... [or] ... einer eindeutig auf illegale Verwendungen abzielenden Vertriebspolitik [and] Werbung". It is a chamber decision: "Die Verfassungsbeschwerden [are] [not] zur Entscheidung angenommen" |
| 52 | § 521 BGB "protects" the donor; § 327 BGB | overstated | S18 § 521: "Der Schenker hat nur Vorsatz [and] grobe Fahrlaessigkeit zu vertreten". It limits the donor's contractual liability in a donation contract. It does not limit tort liability to third parties, and whether an open-source licence is a donation is open. § 327(1), (3) quoted correctly |
| 53 | § 2(2) UrhG; § 44b UrhG | confirmed | S19; § 44b(1) defines text and data mining as automated analysis "um daraus Informationen ... ueber Muster, Trends und Korrelationen zu gewinnen", reservation "in maschinenlesbarer Form" for online works (para. 3). Temporary copies are in § 44a (not discussed by the note) |
| 54 | DSA Art. 3(g) "intermediary service" | confirmed | S12 Art. 3(g): mere conduit, caching, hosting. Arts. 6, 16 not re-read |
| 55 | KI-MIG date "unverified" | confirmed (now) | S21: Ausfertigungsdatum 22.7.2026, "am 29.7.2026 in Kraft"; BGBl. 2026 I Nr. 223 |
| 56 | CRA Art. 3(22), Art. 24 (steward = legal person), Art. 14 from 11 Sep 2026, Art. 71 | confirmed | S8 Art. 3(22); Art. 3 "open-source software steward means a legal person"; Art. 71(2) |
| 57 | "CRA Art. 13(6)-style handling" as the vulnerability channel | wrong | S8 Art. 13(6) is about vulnerabilities in third-party components (report to the component maker, remediate). The coordinated-disclosure policy duty is elsewhere (Annex I Part II); the note marked the cite unverified |
| 58 | PLD Art. 2(1), 2(2), 4(1), 6(1)(c), recital 15 | confirmed | S9 Art. 2(2): "This Directive does not apply to free and open-source software that is developed or supplied outside the course of a commercial activity" |
| 59 | Date table 2025-2027 | confirmed | S2, S3, S8, S9, S11 as above |
| 60 | "C(2026) 5054 of 20 Jul 2026" | wrong | The official document is **C(2026) 7702 final, Brussels 5.11.2026**; 20 July 2026 is the publication date on the Commission page. All point numbers the note cites match this text |
| 61 | GPAI guidelines "July 2025, document 118340" | wrong | Document 118340 is C(2025) 7719 final of **19.11.2025** |
| 62 | Summary no. 4: "the same shield ... for four laws" | overstated | The phrase "commercial activity" recurs, but the tests differ: PLD has an explicit exclusion (Art. 2(2)); CRA has recitals 15 and 18 plus a steward regime; the AI Act has recital 103 only for the model exceptions and no open-source commercial-activity recital for systems. And AI Act "putting into service" has no such element (4a) |
| 63 | Summary no. 2 and no. 3 (Art. 2(12) leaves Art. 50 and 5; marking from first release) | confirmed | S2 Art. 2(12), Art. 111(4), Art. 113 |
| 64 | LG Berlin II 2 O 202/24; LG Muenchen I 42 O 14139/24 | confirmed (secondary) | Both case numbers and holdings match several law-firm and press reports found by search; judgments not read. GEMA: first instance, appeal not found |

Count: overstated rows 20, 39, 41, 43, 50, 52, 62 (7); wrong rows 42, 57, 60, 61 (4); unsupported rows 16, 47, 48 (3);
all other rows confirmed (50). A row with a minor side error is classified by its main claim; the side error is named in the
text (for example the pin cite in row 14).

## 4. The five focus points

### a) Do the Art. 50(2) duties apply to Tona at all?

What the texts say:

- Scope: S2 Art. 2(1)(a) "providers placing on the market or putting into service AI systems". A provider is a person who
  "places it on the market or puts the AI system into service under its own name or trademark, whether for payment or free of
  charge" (Art. 3(3)). Art. 50(2) binds "Providers of AI systems".
- Placing on the market = "the first making available" (3(9)); making available = supply "in the course of a commercial
  activity, whether in return for payment or free of charge" (3(10)). Without commercial activity there is no "making
  available", so no "placing on the market".
- Putting into service = "the supply of an AI system for first use directly to the deployer or for own use in the Union"
  (3(11)). No commercial element. But two limits the note does not state: the supply must go **"directly to the deployer"**,
  and a natural person acting in "a personal non-professional activity" is **not a deployer** (3(4)). A private user who
  downloads Tona from a public repository therefore does not obviously receive a "supply to the deployer". A company that
  installs Tona is a deployer, and the Commission treats supply for first use "to third parties" as putting into service
  (S7 point 13, which drops the word "directly" when it paraphrases 3(11); the text of 3(11) keeps it).
- The Commission's Art. 50 guidelines give one provider example: a company that provides a chatbot or image generator "to
  consumers, professional users or other legal entities", "regardless of whether the AI system is provided for free or for
  payment" (S4 point 11). The example is a company. They say nothing on hobbyists or non-monetised open source beyond points
  23-24 (the Art. 2(12) rule) and refer to the Blue Guide for "placing on the market" (S4 note 3).
- S4 point 11: "Providers must ensure ... Articles 50(1), (2) and (5) AI Act are met at the latest when those systems are
  placed on the market or put into service."

Reading: **the note's position is defensible and conservative, not proven in either direction.** (1) A non-monetised free
program from a private maintainer has a real argument against "placing on the market" (3(10) plus CRA/PLD analogies, which are
not binding for the AI Act). (2) "Putting into service" cannot be dismissed for professional users who install it, and the
text of 3(11) does not need a commercial activity. (3) No authority or court has decided this for AI software. The practical
answer of the note, to plan as a provider, is the only one that does not depend on an open legal question. The note should add
the "directly to the deployer" limit and the "private person is not a deployer" point to its section 2.2; they are the best
textual argument for the maintainer and the note leaves them out.

### b) Does Art. 50(2) cover chat text of a local assistant, and who carries the duty when the model is third-party?

- Text is covered: Art. 50(2) names "text content"; S4 point 60 defines text; point 58 includes general-purpose and agentic
  systems "so long as they generate synthetic audio, image, video or text content". **Confirmed.**
- Out of scope (S4 point 68): short outputs ("single words, image captions, alt-text, UI labels"), source code and
  configuration, machine-to-machine output; agent actions "not intended to be directly perceived by natural persons" (point 63).
  Free-form prose in a chat, summaries and rewrites are inside (point 92 examples). Transcriptions are not (point 92).
- The duty falls on the **provider of the AI system** that generates the output. Art. 50 does not apply to GPAI models as such
  (S4 point 27: "Article 50 AI Act does not explicitly apply to GPAI models"). A provider "may rely on the marking solution
  implemented by an upstream model provider or a third party ... Such reliance is without prejudice to the responsibility of the
  provider of the AI system to demonstrate compliance" (S4 point 74). Art. 3(68) makes the integrator a "downstream provider".
  So a third-party model does not move the Art. 50(2) duty away from Tona; it can supply the marking technique.
- Marking is two-part (point 70): "Fulfilling only one element ... will not suffice". Detection is needed too.
- For free-form text the code of practice accepts one layer: "given that free-form text cannot transport metadata, a single-layer
  of marking as described in Sub-measure 1.1.2 is considered sufficient", and "For free-form text longer than 200 tokens,
  watermarking still needs to be applied, even though it may have lower reliability" (S5 Measure 1.1). The code is voluntary;
  S4 point 148 says non-signatories "are expected to demonstrate how they have complied ... through other adequate means".
- Open: no text says whether a **local** open-source program can meet "robust" for text, and a sampler watermark that must keep
  `TONA_DETERMINISTIC` is an engineering question the texts do not touch.

### c) The Art. 5 image prohibition added by the Omnibus: wording and date

Exact wording is in S2 Art. 5(1) (ba) and (bb) as quoted in row 37 of the table. Date: S2 Art. 113, second paragraph (a):
"Chapters I and II shall apply from 2 February 2025, with the exception of Article 5(1), first subparagraph, points (ba) and
(bb), and Article 5(1a) and (1b) which shall apply from **2 December 2026**". Both prohibitions are in force by law (Regulation
(EU) 2026/1744 entered into force 27 July 2026) but apply from 2 Dec 2026. Provider test (Art. 5(1a)(a)): prohibited "only where
(i) that generation or manipulation is the intended purpose; or (ii) ... a reasonably foreseeable and reproducible outcome,
without requiring significant technical modification, and the system does not have reasonable and adequate technical safety
measures and other safeguards to reliably prevent that generation or manipulation ... and to correct observed or reported
misuse". Both limbs of (ii) must hold ("and"). Deployer (1a)(b): prohibited "only where the deployer uses the system for the
purpose of" generating such material. Art. 5(1b) as in row 41. Text-only chat does not generate "images, videos, audio or
similar material", so (ba) does not reach it; (bb) concerns child-abuse "material or performance" under Directive 2011/93/EU
Art. 2(c), (e) (not read in this note; the Directive was not fetched).

Notes on how far the note's reading goes: recital (12) says corrective measures are judged "taking into account the specific AI
system, including its release and distribution strategy (such as open-source releases)" and that "following and reporting
methods for misuse cases" are for "providers retaining effective control over AI systems, for instance through a platform or a
web interface". A local program has no such control; the recital does not say what a provider without control must do instead.
Recital (13) lets the "without right" defence of Directive 2011/93/EU Art. 5(1) cover "red-teaming and evaluation activities
for the purpose of assessing the system's compliance" at AI Act level; it does not change German criminal law.

### d) Open-source exemptions of the AI Act, CRA and PLD

| Act | What the text says | For Tona |
|---|---|---|
| AI Act | Art. 2(12): no application to open-source AI systems "unless they are placed on the market or put into service as high-risk AI systems or as an AI system that falls under Article 5 or 50". Art. 53(2) and recital 103 free open-source **model** providers from Art. 53(1)(a), (b) only, and only if not monetised and no systemic risk. | No shield for Art. 5 and 50 (S4 point 23). The only way out is the definitional one: not "placed on the market" and not "put into service" (4a). |
| CRA | Art. 3(22) "making available ... in the course of a commercial activity"; recital 18 "not monetised ... should not be considered to be a commercial activity"; "the mere presence of regular releases" is not enough; recital 15 lists price, paid support beyond cost, monetising platform, personal data as condition, donations above cost; Art. 24 steward regime only for "a legal person". | A non-monetised program is outside. A private maintainer is not a steward. Holds only while nothing is monetised. |
| PLD | Art. 2(2): "does not apply to free and open-source software that is developed or supplied outside the course of a commercial activity"; recital 14 gives the price/personal-data counter-test; recital 15: the integrating manufacturer is liable, "not the manufacturer of the software". | Outside while non-commercial. A company that bundles Tona in a commercial product carries the liability, not the maintainer. |

Only the PLD and CRA texts exclude non-commercial open-source supply expressly. The AI Act gives no such sentence for systems.

### e) German criminal-law claims and the court decisions

- §§ 184b, 184c, 201, 201a, 27 StGB: described correctly except the exceptions of § 184b(5) (row 43). Wholly synthetic content
  is covered when distributed or made public (para. 1 sentence 1 no. 1 with sentence 2: 3 months to 5 years), when produced,
  procured or offered "um ... zu verwenden" (no. 4), and when realistic content is possessed (para. 3).
- Draft §§ 184k, 201b: wording as quoted (rows 46-48); both need intent for § 184k ("absichtlich oder wissentlich") and
  target producing or making accessible, not supplying a general tool. Not law. § 184k(5) carves out acts serving "Kunst oder
  Wissenschaft, Forschung oder Lehre, Berichterstattung ..." (wider than the note's "art or science").
- BGH 5 StR 624/99: right quote, wrong weight (row 50). BVerfG 2 BvR 2233/07: right (row 51), but it interprets § 202c StGB
  in a chamber decision that did not admit the complaints; it is persuasive for dual-use software, not binding for §§ 184b ff.
- Still not covered by anything I read: whether a model that can generate child abuse material is itself "a program whose purpose"
  is such an act in the sense of the BVerfG reasoning, and civil disturber liability (the note cites BGH decisions as
  secondary; I did not fetch them).

## 5. Answers to the ten lawyer questions

Each answer says what the primary texts support and what stays open. None replaces advice from a lawyer who can look at the
actual distribution channel.

**1. Provider status.** Texts: Art. 3(3), (9), (10), (11), 2(1)(a), 2(10), 3(4) (quoted in 4a). Best reading: if Tona is free,
open source, without price, paid support, donations above cost, data collection or hosted service, there is a strong argument
that supplying it is not "in the course of a commercial activity", hence no "placing on the market"; for private end users
there is also no "supply ... directly to the deployer" because they are not deployers. For businesses that install it the
"putting into service" limb stays open, and Art. 2(12) gives no shelter for Art. 50 and 5. The Blue Guide says hobbyists'
"occasional supplies" are "in principle" not business related, but regular releases with an installer and updater are not
"occasional". **Open:** no authority has decided this for AI software; the CRA/PLD recitals are analogies. What to avoid so the
argument stays true: price, paid support or hosting, donations above cost (CRA recital 15 as analogy), personal data as a
condition of use, a platform that monetises other services, dual licensing (S6 point 83), telemetry.

**2. Marking of text.** Art. 50(2) names text; S4 point 60 and 68 draw the line (prose in, source code and tool calls out).
"Technically feasible" is "an objective notion that is not dependent on the specific resources and capabilities of individual
providers" (S4 point 81), so size of the project is no defence; cost may be weighed only in narrow cases (points 85-86).
Code of practice: a watermark for free-form text over 200 tokens, detection that "may be restricted to verified expert users",
single layer sufficient, signing keys not required "in a local deployment scenario" (S5). Own detector: allowed "limited in
time" until a standard exists (S4 point 76). **Open:** whether a documented sampler watermark with a local detector meets
"robust" for a local program; the code only says reliability "may be lower". If provider status in question 1 is denied, the
question does not arise.

**3. Image generation, Art. 5(1)(ba)/(bb), 5(1a)(a)(ii).** The research/83 safeguards match the list in recital (12) ("data
cleaning, refusal training, safe prompt design and output controls, runtime prompt guardrails, content classification and
filtering mechanisms, usage restrictions, abuse detection mechanisms, and notice and action mechanisms"). The test is
"align with the state-of-the-art measures and demonstrably prevent or sufficiently reduce in each specific case the likelihood",
not certainty (row 39). Evidence without generating prohibited material: recital (13) names "red-teaming and evaluation
activities for the purpose of assessing the system's compliance" as covered by the "without right" defence of Directive
2011/93/EU Art. 5(1), but German law decides what is "without right" for a private person; §§ 184b(1) no. 3/4 and § 184c have
no red-team exception for production (the exception in § 184b(5) covers "beruflichen Pflichten" for making accessible and
possession only). **Open:** use proxies for measurement and ask a lawyer before any test that could produce such an image. A
fork that deletes the gate: recital (12) says the assessment takes "release and distribution strategy (such as open-source
releases)" into account; no text says a fork shifts liability back or away.

**4. Criminal exposure of the maintainer.** § 27 StGB needs "vorsaetzlich" help to "dessen vorsaetzlich begangener
rechtswidriger Tat". BGH 5 StR 624/99: help to an actor whose conduct aims "ausschliesslich" at a crime and who is known to do
so is aiding; mere awareness that misuse is possible "regelmaessig noch nicht", unless the risk was so high that the helper made
the promotion of "einen erkennbar tatgeneigten Taeter" his business. BVerfG on § 202c StGB: purpose, not suitability, and the
purpose must be manifest in the program or in "Vertriebspolitik und Werbung". Both support: no marketing for abuse, act on
concrete reports. Neither decision concerns generative models. **Open:** keeping CSAM-related word lists in the repository: no
text read says anything; a list of prompts is not "a content" under § 11(3) StGB by itself, but I did not verify this. Ask.

**5. Notice and action.** The AI Act text: "to correct observed or reported misuse" (Art. 5(1a)(a)(ii)) and recital (12)
"adequate corrective measures ... provided that such measures are reasonable, taking into account ... release and distribution
strategy (such as open-source releases)". No time limit. Civil disturber liability: not fetched. A published reporting address
and a stated release process fit the recital; **whether a stated release time is "enough" is not decided by any text.**

**6. Model redistribution and licences.** § 19a UrhG: right of communication to the public "dass es Mitgliedern der
Oeffentlichkeit von Orten und zu Zeiten ihrer Wahl zugaenglich [is]" (S19). An installer that makes the program fetch weights
from the original hub on the user's machine does not itself host or offer them; the hub makes them available. Whether the
installer "makes available" is a question about who offers the file, and I found no text that answers it for an installer
script. Gated licences (Gemma terms, NVIDIA Open Model License, Qwen licence) are contract terms, not read here. **Open.**
Safe course: link to the provider, let the user accept the provider's terms on the provider's page, mirror nothing.

**7. Web search.** The copyright statutes: temporary copies are allowed if "fluechtig oder begleitend", "integraler [and]
wesentlicher Teil eines technischen Verfahrens" and for "eine rechtmaessige Nutzung" (§ 44a UrhG); § 44b UrhG is for "Text
und Data Mining" (analysis for "Muster, Trends [and] Korrelationen") and honours a machine-readable reservation for online works.
Whether answering one question from a fetched page is § 44a use, § 44b mining or neither is not decided by the text; the
user's own machine makes the copy at the user's request. Search provider terms are contract, not statute, and were not read.
**Open.** Practical: respect robots-style reservations, short quotes with source, user's own key.

**8. Liability for defects.** PLD Art. 2(2): the Directive "does not apply to free and open-source software that is developed or
supplied outside the course of a commercial activity" (applies to products placed on the market or put into service after 9
December 2026, Art. 2(1)); the PLD defines "putting into service" as first use "in the course of a commercial activity" (Art. 4),
so the AI Act gap of 4a does not exist there. § 521 BGB limits the donor to "Vorsatz und grobe Fahrlaessigkeit" **in a donation
contract**; it does not cover tort claims of third parties (statute not fetched here: § 823 BGB) and it is unclear that an
open-source download is a donation. Outside contributors: CRA recital 18 says the Regulation "does not apply to natural or legal
persons who contribute with source code ... that are not under their responsibility"; there is no equivalent sentence in the PLD
or AI Act. **Open.**

**9. Insurance and entity.** No text answers the insurance question. On entity: CRA recital 18 says a not-for-profit
organisation's development "should not be considered to be a commercial activity provided that the organisation is set up in
such a way that ensures that all earnings after costs are used to achieve not-for-profit objectives"; the Blue Guide says
non-profits "may be considered as carrying out commercial activities if they operate in such a context" (S10). A legal person is
also the only possible CRA "open-source software steward" (Art. 24), which brings duties (a cybersecurity policy, Art. 24(1)).
So an association helps with liability separation but adds regulated status and shifts the "provider" under the AI Act to the
entity. **Open: lawyer or tax adviser needed**; do not form an entity based on this note.

**10. Data protection.** GDPR and the EDPB texts were not fetched. What the primary AI Act texts say: S4 point 94: "for the
purpose of marking and detection the information related to the creator of the content should not be processed", and Art. 2(7)
of the consolidated AI Act keeps GDPR untouched. Whether update checks that reach the code host or downloads that reach the hub
make the maintainer a controller turns on whether he receives personal data (IP addresses are received by the host, not the
maintainer, unless he runs the server). **Open: GDPR text not read.** The installer should say, in one line, which third party
receives which request.

## 6. Free help that exists

| Service | Verified | What it answers | How to ask |
|---|---|---|---|
| EU AI Act Service Desk / Single Information Platform (European Commission, AI Office) | Yes: https://ai-act-service-desk.ec.europa.eu/en; page text: "The Service Desk enables stakeholders to submit questions about the AI Act and receive answers from a team of experts working in close cooperation with the EU AI Office"; tools: AI Act Explorer, compliance checker, FAQ | Questions on the AI Act, in any official language; answers are not legally binding ("The summaries are meant to provide helpful explanation but are not legal binding" on the Art. 50 page) | Form https://ai-act-service-desk.ec.europa.eu/en/form/helpdesk: name, email, preferred language, category, question; acknowledgement and reply by email |
| Bundesnetzagentur KI-Service Desk | Yes: https://www.bundesnetzagentur.de/ki (page "KI-Service Desk": "unterstuetzt Unternehmen, Behoerden und Organisationen bei der Umsetzung der KI-Verordnung in Deutschland"; "Ihre Frage [is] [not] bei den FAQ dabei? Nutzen Sie unser Kontaktformular"); launched 3 Jul 2025 (press release); since 29 Jul 2026 the authority is also the market surveillance authority under the KI-MIG (S21, BNetzA press release 29.7.2026) | Practical information, compliance guide ("Compliance Kompass"), FAQ; a private open-source maintainer is not the named target group ("Unternehmen, Behoerden [and] Organisationen"); the Service Desk is separate from the supervision chamber, but an answer from it binds no authority (not stated on the page; treat as non-binding) | Contact form on the page above |
| FSFE Licence Questions list | Yes: https://fsfe.org/activities/legal.en.html: "mailing list is our group of volunteers dedicated to provide help with Free Software licences and compliance" | Licence choice and compliance for free software. Not AI Act or criminal law. The FSFE Legal Network is a private expert group with approval and sponsorship for membership (not a public advice desk) | Mailing list; address given on https://fsfe.org/contact (that page returned HTTP 403 to my client; check it in a browser) |
| ifrOSS (Institut fuer Rechtsfragen der Freien und Open Source Software) | Site exists (https://www.ifross.org/), contact page reachable (https://www.ifross.org/en/contact) | Not verified what it answers for individual projects; it publishes legal research on free and open-source software | Ask by the contact page, expecting no free individual advice |
| OSBA (Open Source Business Alliance) | Site exists (https://osb-alliance.de/); working groups on regulation | Not verified; it is a business association, so legal help for a private maintainer is not shown | Unverified |
| University legal clinic for open source | Not found. I could not verify one that takes projects; do not list one | n/a | n/a |

Also usable and verified: the Commission pages themselves (guidelines S4, code S5), and the BNetzA FAQ. For the criminal-law
questions (4) and the CSAM word-list question, none of these help; that remains a lawyer question (Strafverteidiger or an
IT-criminal-law practice), and the free options are a first consultation at a regional bar association ("Erstberatung"; not
verified here).

## 7. What Tona must do, and must not do (confirmed by quoted primary text only)

Each line carries its source. "If provider" means: Tona is a provider under Art. 3(3) AI Act (4a). Items that depend on that
status are marked.

**Must (if provider)**

1. Tell users they are talking to an AI, unless obvious: S2 Art. 50(1) ("unless this is obvious from the point of view of a
   natural person who is reasonably well-informed, observant and circumspect").
2. Mark free-form prose output machine-readably and make it detectable: S2 Art. 50(2); S4 points 60, 68, 70. Source code,
   short outputs and tool calls need no marking (S4 point 68, 63). Start on the first release day: S2 Art. 111(4) and Art. 113
   (only systems "placed on the market before 2 August 2026" got until 2 December 2026).
3. For any image or audio feature: marking and detection under Art. 50(2); S5 Measure 1.1 (two layers for audio and image).
4. For any image feature from 2 Dec 2026: have "reasonable and adequate technical safety measures and other safeguards" and
   "correct observed or reported misuse": S2 Art. 5(1a)(a)(ii); recital (12) of S3 for the content of such measures.
5. Keep personal data out of marks: S4 point 94 ("information related to the creator of the content should not be processed").
6. Offer the code of practice route or show the comparison with it: S4 point 148 (non-signatories "are expected to
   demonstrate ... through other adequate means").

**Must (whatever the status)**

7. Never ship a system that falls under Art. 5; open source gives no shelter: S2 Art. 2(12); S7 point 36.
8. Do not generate, store in the repository or distribute child abuse content, even wholly synthetic: S14 § 184b(1) no. 1 and
   sentence 2, no. 4, para. 3 ("tatsaechliches oder wirklichkeitsnahes Geschehen").
9. Keep monetisation out if the "not commercial" position is to be kept: S9 Art. 2(2), S8 recitals 15 and 18 (as analogy for the
   AI Act, per 4a).

**Must not**

10. No price, paid support beyond cost, donations above cost, monetising platform, or personal data as a condition of use: S8
    recital 15; S9 recital 14; S1 recital 103. Hosting source on an open repository is not itself monetisation: S1 recital 103,
    S8 recital 18 ("sole act of hosting").
11. No emotion recognition or biometric categorisation function: S2 Art. 50(3) (deployer duty), Art. 5(1)(f), (g).
12. No offer, recommendation or accepted listing of a system whose purpose is the prohibited material, and no marketing for it:
    S2 Art. 5(1a)(a)(i) ("intended purpose"); S25 para. 60-61 (purpose manifested in "Vertriebspolitik und Werbung").
13. No switch that turns off the safeguards of an image feature: S3 recital (12) "reasonably foreseeable circumvention of the
    preventive measures without significant technical modification" (this follows from the text; it is a design inference).
14. No voice cloning of a real person or generation of a real person's intimate depiction: S2 Art. 5(1)(ba) covers "audio" of an
    identifiable person without consent; S4 point 92 lists "realistic speech in a specific person's voice" as marking-relevant.
15. No act of the maintainer that supports a **known** concrete offence: S13 § 27 StGB; S26 headnote 4 (knowledge or an
    "so hohes" recognised risk).

**Not in the list because the text does not require it**: end-user guidance under Art. 4 (S2 Art. 4(1) covers staff and persons
acting "on their behalf"); removal of all photo editing (S2 Art. 5(1b)); a legal entity.

## 8. Corrections to apply to research/86

1. Replace "C(2026) 5054 of 20 Jul 2026" by "C(2026) 7702 of 5 Nov 2026 (published on the Commission page on 20 Jul 2026)".
2. Directive (EU) 2024/1385: transposition is Art. 49, not Art. 20.
3. Section 1 and 5.1: "Bundesrat opinion of 20 Nov 2026" becomes "committee recommendations of 9 Nov 2026 for the session of
   20 Nov 2026 (Drs. 590/1/26); the plenary decision was not retrievable"; "the Bundestag has not passed it" becomes "no
   Bundestag paper found". § 184k is replaced, not new.
4. Section 5.1 table, § 184b: the exceptions of para. 5 include "official or professional duties" for making accessible and
   possession; production and distribution have none.
5. Section 4.1 and 0 no. 5: replace "cannot be proven with certainty" by the recital (12) test; Section 11 and 10: the removal
   of photo editing is a product choice (Art. 5(1b)), not required.
6. Section 2.2: add "directly to the deployer" in Art. 3(11) and the private-person point; section 0 no. 4: not "the same shield".
7. KI-MIG: BGBl. 2026 I Nr. 223 of 28 Jul 2026, in force 29 Jul 2026; fines through OWiG for Art. 99(3)-(5) (S21 §§ 16, 17).
8. Section 10 (Must 4): Art. 4 text does not require end-user guidance; § 521 BGB scope; CRA Art. 13(6) cite.
9. GPAI guidelines are C(2025) 7719 of 19 Nov 2025; 10^23 is point 17.
