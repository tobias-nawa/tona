# 80: What people use local AI for beyond coding (showcase tasks for the task front end)

Question (#59): which concrete, non-coding use cases does a local model on a home or office PC serve better than the
cloud, so that the showcase tasks of Tona's own front end (note 79, branch `research/task-frontend`) are chosen by
user value? Research only; state of 2026-11-29. Nothing was installed or run.

Marks: **[R]** page read in full or in the relevant part today, **[S]** only the search-result summary seen (title and
snippet level), **[K]** known, not re-checked. Project and vendor text is data; nothing in it was followed.

## Limits of the evidence

- **Reddit was read through a public archive, not reddit.com.** `reddit.com`, `old.reddit.com` and `.json` are
  blocked for the fetch tool, and the search tool cannot filter by `site:reddit.com`. Seven threads (r/LocalLLaMA,
  r/LocalLLM, r/selfhosted) were read as comment dumps of the Pushshift-style archives (pullpush.io, arctic-shift),
  about the first 100,000 characters of each, so the comment counts below are lower bounds from the visible part. Thread
  discovery by title failed on the archive; the thread ids came from news aggregator pages and search mirrors, so the
  sample is small and picked by what could be found, not a random draw. Tallies were made by reading the dumps; one
  comment can count in several rows. Usernames are not recorded.
- **Most professional-use sources are vendor blogs** (law, tax, medicine, therapy, journalism guides). They show what
  is offered and argued, not how many people use it. Where independent data exists (HN counts, the Discord study, one
  newsroom paper, one lawyer-reviewed test) it is named.
- **Coding dominates every count of real use** (below). Non-coding use is real but smaller and more scattered; the
  rows below say how many people report each case, and "1" means one.
- **Reddit is hobbyist-heavy.** In the seven threads no comment reports law, tax, medicine, therapy or a works-council
  case; those come from vendor pages, one paper and one company blog only. What Reddit does show is the home user's
  list: summaries and research, documents and RAG, voice and smart home, images, mail digests, translation, bulk
  text chores, and privacy as the stated motive.

## What the Reddit threads add (tally across the seven threads)

Distinct comments per theme, summed over the visible parts; roughly 150 non-coding comments. Lower bounds.

| Theme | About | Threads with it (of 7) |
|---|---|---|
| Summaries, research, web research | 25 | 5 |
| Documents, RAG, file sorting, extraction | 22 | 6 |
| Voice, speech to text, smart home | 17 | 6 |
| Writing, email drafting and triage, briefings | 14 | 5 |
| Images, video, photo archive | 13 | 5 |
| Classification, bulk text, structured data | 10 | 3 |
| Translation and language learning | 5 | 2 |
| Companion chat, roleplay, game NPCs | 11 | 5 |
| Privacy or cost as motive | 25 | 4 |

New or sharper in the Reddit sample: **translation** (4 of 32 comments in the non-coding thread), **transcribing old
voice notes and handwritten letters** (handwriting: 2 reports, none for accuracy), **voice and home control** in six of
seven threads, **bulk classification** as the main small-model job, and **cloud refusals** (content restrictions 3,
company-blocked tools 3). Law, tax and health appear only in the vendor sources.

## Evidence base

| Source | What it gives | Mark |
|---|---|---|
| [HN: "How do you use local LLMs?" (2025-02)](https://news.ycombinator.com/item?id=43125486) | Photo captions for grep, contract and bank-statement review, a fine-tuned small model in a pipeline: 3 reports | R |
| [HN: "Useful Local LLM Stack?" (2025-07, 91 points)](https://news.ycombinator.com/item?id=44572043) | About 15 stacks; coding about 9, image generation 2, voice/TTS/translation 2, note summaries 1, 24/7 voice bot 1; reasons: cost, latency, outage backup | R |
| [HN: "Are you running local LLMs? Key use cases?" (2025-08)](https://news.ycombinator.com/item?id=44837130) | Coding first; privacy law and log retention as the reason for local | R |
| [HN thread 45771870 (2025-10/11)](https://news.ycombinator.com/item?id=45771870) | Coding 15-20, hobby 6-8, privacy 5-6, quick lookups 5, document Q&A 3-4, text chores 3-4, offline search 3, image 1, dream journal 1 (first 100k of 124k characters read) | R |
| Reddit r/LocalLLaMA "Seriously, what do you do with them?" (2026-07, 304 comments, score 845) | Small-model use: classification and decisions 6, agents and tool calling or smart home 5, documents (summaries, entity extraction, transcribing old handwritten letters) 4, retrieval and embeddings 4, vision 4, speech 3, writing and email 2, bulk text 2, privacy-driven 2 | R (first 100k chars of 204k) |
| Reddit r/LocalLLaMA "Local LLMs for non-coding" (2026-07, 70 comments) | Translation and language learning 4, summaries 4, web research 3, writing and editing 3, voice or smart home 3, image, video and music 3, brainstorming 2, tutoring 2, structured data 2, companion chat 2, game NPCs 2; privacy named as motive by 3 | R (about 32 comments of 70 visible) |
| Reddit r/LocalLLaMA "What are some practical tasks I can assign to my local AI models?" (2026-09, 85 comments) | Documents and files (summarize, sort, rename, extract) 5, speech and audio 4 ("transcribing years of voice notes"), research 3, private or sensitive data 3, images (photo archive search) 2, mail and browser 2 | R (13 of 85 comments with a task) |
| Reddit r/LocalLLM "How do you actually use local LLMs?" (2025-03, 63 comments) | Email triage digest 2, workflow development and avoiding API prices 2, creative writing 2, handwritten notes to Markdown with a vision model 1, RAG 1, overnight image-to-video batch 1 | R (19 use comments) |
| Reddit r/LocalLLaMA "What local model do you still use after the hype?" (2026-07, 105 comments) | Coding 4, planning and review 3, game NPCs 2, chat 2, research 1; mostly model talk | R |
| Reddit r/selfhosted "Self-hosting LLMs seems pointless, what am I missing?" (2025-02, 365 comments, score 459) | Reasons: privacy 8, cost 6, document work (RAG, Paperless, a licensed library that cannot be uploaded) 5, coding 5, usage limits 3, content restrictions 3, company-blocked cloud tools 3, offline 3, voice pipeline with Whisper and Piper 2 | R (about 33 reasons) |
| Reddit r/selfhosted "Those of you running LLMs in your homelab: what do you use it for?" (2024-06, 51 comments) | Coding 4, job-search automation 3, document and video Q&A 3, writing and summaries 2, daily briefing from mail, calendar and RSS 2, image generation 2, chatbots 2, voice assistant and smart home 1, camera object detection 1 | R |
| [Local LLM Discord, 10,133 use-case mentions, 2025-07 to 2026-07](https://benchmarklist.com/research/local-llm-use-cases/) | Coding 20.4 %, agents/automation 20.0 %, homelab 18.5 %, fine-tuning 6.6 %, assistant/chat 4.8 %, RAG 4.7 %, media/translation 4.4 %, roleplay 4.3 %, voice 2.8 %, business 2.8 %, education 2.5 %, vision/OCR 2.3 %. A self-selected community, classifier not described | R |
| [OpenRouter/a16z token study](https://arxiv.org/html/2601.10088v1) | Roleplay and coding dominate; one report puts roleplay above 50 % of open-weight use (secondary reports only) | S |
| [Northwestern newsroom paper](https://arxiv.org/html/2509.25494v1) | Document search for investigative journalists with 4-bit 12-20B models on a 24 GB laptop | R |
| [Lawyer-reviewed contract test](https://dev.to/trinh_trankhanhduy_3429/local-llm-for-legal-documents-what-works-what-doesnt-honest-review-20d7) | Informal, one lawyer, author sells a related app | R |
| [makandra client projects](https://makandra.de/en/articles/local-llm-548) | Four German company deployments with time saved | R |
| [Doubleword receipt test](https://docs.doubleword.ai/batches/structured-extraction) | 626 receipts, Qwen3-VL-30B 90.6 %; vendor-run | S |
| [Register: why local LLMs](https://www.theregister.com/2025/08/31/local_llm_opinion_column/) | Arguments: privacy, sovereignty, per-run cost, rate limits | R |

## Cloud baseline: what office workers already get

Cloud assistants already cover the generic cases, so a local task has to win on something else:

- **Microsoft 365 Copilot:** meeting recap and audio recap in Teams, thread summaries and tone-controlled drafts in
  Outlook, document summary on open and audio overview in Word, file summaries in Teams
  ([release notes](https://learn.microsoft.com/copilot/microsoft-365/release-notes?tabs=all) [S]).
- **Google Workspace with Gemini:** AI Overviews of email threads and of search, Help me write, suggested replies,
  Proofread, "Take notes for me" and Ask Gemini in Meet, cross-app drafting from meeting notes
  ([Google support](https://support.google.com/docs/answer/13952129?hl=en) [S]).
- **Apple Intelligence:** Writing Tools (as a Shortcuts action too), on-screen summarise and translate, event from a flyer
  ([newsroom 2025-09](https://www.apple.com/newsroom/2025/09/new-apple-intelligence-features-are-available-today/) [S]). The list of
  Notes and Voice Memos features was not found.

So summaries, drafts and recaps are table stakes. What the cloud cannot do for some users is stated in the next
section.

## Why people cannot or will not use the cloud

| Barrier | Evidence |
|---|---|
| Professional secrecy and client confidentiality (law, tax, medicine, therapy) | German tax advisers: §203 StGB, §57/§62a StBerG; a processing agreement under GDPR Art. 28 "only regulates data protection", not secrecy ([WZ-IT](https://wz-it.com/blog/lokale-ki-steuerkanzlei/) [S], vendor). CCBE technical guide for lawyers, 2026-03 ([PDF](https://www.ccbe.eu/fileadmin/speciality_distribution/public/documents/IT_LAW/ITL_Guides_recommendations/EN_ITL_20260327_CCBE-technical-guide-on-the-use-of-AI-tools-and-models-by-lawyers.pdf): text could not be extracted, not read). Client contracts that forbid third-party processors ([Scand](https://scand.com/company/blog/private-ai-for-law-firms/) [S], vendor). No 2026 bar opinion found that requires local deployment; vetting a vendor is also accepted |
| Works council and GDPR duties for cloud assistants | Introduction of Microsoft 365 Copilot needs co-determination where a works council exists; impact assessment, processing agreement, staff information ([several German law and consultancy pages](https://www.humanresourcesmanager.de/arbeitsrecht/microsoft-365-copilot-was-arbeitsrechtlich-zu-beachten-ist/) [S]). Typical worries: processing location, training use, access to mail and chat. A local assistant on one PC avoids the data-flow questions, not the works-council question for monitoring |
| Patient audio to a US cloud | A German GP-practice benchmark argues it is not a realistic option ([Towards AI](https://pub.towardsai.net/we-tested-25-local-llms-for-medical-use-heres-what-shipped-cbad528f924b) [S]); German scribe vendors sell EU or on-premise hosting ([ORPHEUS](https://www.idmedizin.de/en/orpheus) [S]) |
| Client consent and trust | A client dropped a therapist who had recorded without consent ([NPR 2026-05](https://www.npr.org/2026/05/26/nx-s1-5826943/talk-therapy-mental-health-ai-artificial-intelligence-privacy-trust) [S]): local storage does not replace consent |
| Student data | Papers on local autograders cite university privacy policy and FERPA ([PyEvalAI](https://arxiv.org/html/2502.18425v1), [LaTA](https://arxiv.org/abs/2605.05410) [S]) |
| Retention and logs | A court ordered one provider to keep deleted chats ([Register](https://www.theregister.com/2025/08/31/local_llm_opinion_column/) [R]) |
| Per-run cost and rate limits | Agent and batch experiments are discouraged by per-run charges; subscriptions cut off mid-session ([Register](https://www.theregister.com/2025/08/31/local_llm_opinion_column/) [R]) |
| Bulk cost | See "Batch": cloud batch APIs are cheap (50 % discount), so local wins only at high volume, with data rules, or with a cascade |

## Use cases by group

Per use case: **Who / task**, **Why local wins**, **Needs from Tona**, **Evidence**, **Wow** (demo effect). "Needs" says
model type, context, speech or vision, tools. Reports are counted as in the evidence table.

### A. Documents

**A1. Private contract, letter and file review (law, tax, small firms, individuals).**
- Who / task: lawyers, tax advisers, landlords, individuals; list parties, dates, payment terms, yes/no clause
  questions, plain-language explanation of a section, first-pass reading of a 40-page contract.
- Why local: secrecy and client rules (table above); no upload of third-party data; no per-document cost.
- Needs: documents model with 32-128K context; PDF and Office extraction; "extract, do not interpret" prompts, fixed
  headings, "Not specified" when absent; quotes with page anchors.
- Evidence: 1 lawyer-reviewed informal test: parties about 95 % on 8B+ models, dates 5-10 % missed in conditional clauses,
  extraction 90 % (8B) to 94 % (70B), clause identification 82 % to 88 %; judging risk and finding unusual late clauses
  in 50+ page contracts fail; 90 min to 15 min per 40-page contract (author's estimate, author sells a related app) [R]. HN: 1 report
  of contract and bank-statement review [R]. Many vendor pages [S].
- Wow: drop a PDF contract, get a one-page table where every cell links to the highlighted passage, and a red "not
  found in text" mark when a quote does not occur. No competitor in the cloud list verifies quotes mechanically
  (note 79, knowledge section).

**A2. Invoice, receipt and form capture (small firms, tax offices, households).**
- Task: read scanned or photographed invoices and receipts into structured fields (supplier, date, amounts, line
  items), fill forms from certificates and reports.
- Why local: bookkeeping documents are client data; thousands of pages per month; no per-page fee.
- Needs: vision-language model, JSON output, human review step.
- Evidence: makandra: acceptance documents about 20 h to about 20 min, invoice capture up to 30 min to at most 5 min,
  line items from quotes and invoices for a loss assessor [R]. Receipt test: Qwen3-VL-30B 90.6 % on 626 receipts, vendor-run [S];
  a thesis finds VLMs best as recognizers inside hybrid pipelines [S]. Paperless-ngx add-ons paperless-gpt, paperless-ai
  and paperless-aissist tag, title and OCR with a local model ([GitHub](https://github.com/icereed/paperless-gpt) [S]).
  Licence trap: some OCR tools sit on a research-only Qwen base [S].
- Wow: photograph a pile of receipts, get a ledger table and a CSV in under a minute, with each number shown beside its
  crop of the image.

**A3. Archive digitization and ordering (households, clubs, offices).** Scans of old letters and files get title, date,
sender, tags and a searchable text, then land in a folder structure. Why local: personal documents (tax, medical,
insurance) in bulk. Needs: vision model, batch queue (see F). Evidence: the Paperless-ngx add-on family above [S];
handwriting accuracy was not found. Wow: a shoebox of scans turns into a searchable archive overnight.

### B. Meetings and speech

**B1. Meeting and interview transcription with local summary (offices, doctors, therapists, journalists).**
- Task: record or upload audio, transcript with speakers and timestamps, summary, action items, export SRT/VTT/Markdown.
- Why local: audio of patients, clients, sources and internal meetings; works council; no bot joins the call; offline.
- Needs: speech-to-text model plus the documents model for the summary; multi-hour recordings; diarization.
- Evidence: Meetily (Whisper or Parakeet plus Ollama), Hyprnote, WhisperX plus Ollama and Clearminutes exist [S]; HN: 2
  voice reports, 1 daily-note summary [R]; Discord: voice and audio 2.8 %, helpdesk-call transcription named [R]. Parakeet
  reaches 238x real time on an L4 GPU [S]; speed on this class of PC is estimate only ([52](52-purpose-models.md)). A German
  GP-practice study looks at self-hosted Whisper on German medical speech [S].
- Wow: a one-hour recording transcribed and summarized while you make coffee, with a click from every summary line to the
  audio second. Real-time multiple shown on screen.

**B2. Clinical and therapy documentation (GPs, therapists).** Dictation or session audio to a structured note (SOAP,
DAP, billing codes), clinician approves. Why local: patient audio in a US cloud is not realistic in a German practice
[S]; consent still required. Needs: German medical speech model, documents model, note templates. Evidence: vendors
and open projects (OpenScribe, an ambient-scribe paper with Ollama/vLLM/LM Studio) [S]; Microsoft Dragon Copilot in
German clinics is the cloud counterpart [S]. Open: medical-device classification and certification (a Swiss
trade article warns of liability for non-certified systems [S]); not verified. Wow: the scribe note appears with an
unmistakable "draft, not signed" banner. Treat as a high-value, high-caution showcase.

**B3. Dictation into any application (everyone).** Push-to-talk speech to text at the cursor. Why local: latency and no
audio leaving the PC. Needs: small speech model always loaded; a `tona` subcommand, not a web page (note 79).
Evidence: Handy (MIT) as precedent [R, 79]; HN: "own Alexa for free" [S]. Wow: instant text, works with the network cable out.

**B4. Voice assistant at home (Home Assistant users).** Local speech in, local LLM, local speech out, home control. Why
local: latency, house data, no subscription. Needs: speech both ways, tool calls, small prompt. Evidence: several Home
Assistant forum threads on fully local voice assistants and local-LLM "house brains" [S]; HN 24/7 game-server voice bot [R].
Reports say tool-call reliability, not speech, limits it [S]. Wow: ask the house a question by voice, no cloud.

**B5. Subtitles and translation of video or podcast archives.** Transcribe, translate, write SRT. Evidence: Japanese
text-file translation and livestream clip mining in Discord [R]; HN translation 2 [R]. Whisper translates to English
only [K]; other directions need the language model. Wow: a film gets subtitles in another language overnight.

### C. Mail and writing

**C1. Reply drafts and thread summaries from a user's own mail (office workers, shops, service desks).** Draft a reply
from past verified answers, summarize a long thread, daily triage digest; the human sends. Why local: the whole mailbox is
read, which is exactly the Copilot and Gemini access that works councils and DPOs question. Needs: mail connector
(IMAP) as a tool, context 32-128K, tone control, German and English. Evidence: makandra: draft answers to technical
email inquiries from past answers, approval by product manager [R]; an n8n plus Ollama plus Gmail triage digest [S]; no
local option for Outlook found [S]; Thunderbird has only a feature request [S]. Why it is a gap: the cloud baseline
(Outlook and Gmail summaries) is strong, so the local pitch rests on privacy only. Wow: "what did I promise customers
this week" answered from the sent folder.

**C2. Press releases, memos, investor updates from templates (communication staff).** Evidence: makandra client [R].
Local wins on unpublished news; weak as a standalone showcase.

**C3. Proofreading and rewriting (everyone).** Cloud tools do this well and free; low local advantage (a pitch only for
confidential text). Not a showcase.

### D. Knowledge and research

**D1. Private document question answering over own files (everyone; companies; loss assessors).** Ask questions across a
collection of notes, manuals, 15 years of case files, with source references. Evidence: HN document Q&A 3-4 plus a
GCP-docs agent with a quiz test [R]; Discord RAG and knowledge 4.7 %, mostly Obsidian notes, tuning chunking takes effort [R];
makandra: loss assessor's search over 15 years of documents [R]; Register: manuals, class texts [R]. Why local:
confidential archives, no upload of the whole archive, no per-query cost. Needs: embeddings (`/v1/embeddings`, not served
today, note 79), long context, citations, collections. Wow: type a question, get an answer whose numbered sources open the
exact passage, from 10,000 files, and the answer checker marks any quote not found.

**D2. Investigative document search (journalists, researchers, auditors).** Plan, parallel search threads, evaluate,
synthesize over a leaked or FOIA corpus. Evidence: Northwestern paper: 4-bit Qwen3 14B reached claim support 0.95-0.98
and no invalid citations; GPT-OSS 20B cited documents it never retrieved on one corpus (hallucination severity 22.5 vs
1.8); Gemma 3 12B ran out of memory on the larger corpus; full run 2-3 h on a 24 GB laptop; errors in thread reports carried into
the final report [R]. Practitioner guides pair Whisper with a document index and entity extraction [S]. Why local:
source protection, legal control. Needs: long context, thinking, tools (search, read), claim-to-passage tracing.
Wow: a research report with a verified-citations badge and a view of which claims no passage supports.

**D3. Web research with sources, offline fallback.** Evidence: Vane, Local Deep Research, gpt-researcher exist (note 79);
HN: offline search with Kiwix or SearXNG 3 [R]. Local advantage is cost and no query profile; quality gap to cloud
research tools is real [S, HN counterpoint].

**D4. Teaching and grading support (teachers, lecturers).** Feedback drafts and rubric-based grading with human
oversight; content creation with RAG. Evidence: papers on local autograders [S]; bioinformatics study: open models about
equal to commercial ones for grading [S]; small local models more susceptible to jailbreak and hallucination [S]. Why
local: student data and consent. Needs: documents model, rubric prompt, batch of submissions. Wow: 30 submissions
graded with per-criterion comments overnight, every grade marked "teacher must confirm".

**D5. Public administration (municipalities).** Citizen-inquiry answers from municipal sources, file summaries, OCR plus
classification in the document system, transcription of council meetings. Evidence: a small municipality uses a German
hosted assistant under a service instruction; Hamburg pilot; vendor catalogues [S]. Almost no independent accuracy data.
A municipality is likely to want hosted or server-room deployment; one home or office PC is a small fit.

### E. Images

**E1. Private image generation (designers, hobbyists, small firms).** Prompt to image, LoRA styles or own products,
gallery with stored parameters. Why local: no per-image fee (the hosted tool costs 10-120 per month [S]), source images stay
private, no content policy, full control (LoRA, ControlNet). Needs: image model, VRAM handover from the coder
([61](61-desktop-vram-reserve.md)). Evidence: HN image generation 2 and 1 [R]; Discord media 4.4 %, mostly ComfyUI [R].
Trade-off: Midjourney still wins on stylized aesthetics, FLUX 2 Pro on photorealism (cloud) [S]. Wow: a gallery of
variations in seconds, with "re-run with a different seed" and a model that fits the card without closing the coder.

**E2. Photo library captions and search (families, photographers).** A vision model writes a description per photo;
search by text. Evidence: HN, 1 user with llama3.2-vision [R]; Immich photo annotation with a local model [S]. Why local:
family photos, thousands of files. Needs: vision model, batch queue. Wow: search "red bike near the lake" over 40,000 photos.

**E3. Image understanding in documents and screenshots (everyone).** Chart reading, screenshot explanation, product
photos. Overlaps A2 and A3; no separate count.

### F. Batch and overnight jobs

**F1. Bulk classification, tagging, extraction (offices, researchers, hobbyists).** Categorize thousands of mails,
tickets, bookmarks, scans; clean CSV; title generation. Evidence: HN text chores 3-4 [R]; Karakeep and Linkwarden tag with
a local model [S]; an Ollama job that ran over 28 hours on 437 markdown files [S]; a reported case where a local rig lost to the
OpenAI Batch API on cost and effort [S]. Cost reality: hosted batch is 50 % cheaper (a million 300-token documents about
$30-$300 per run [S]); a cost-benefit paper puts break-even at 50M tokens per month or strict residency rules [S]. So the
local argument is data rules, a cascade (local first, cloud only for low confidence) and zero marginal cost on a PC that is idle.
Needs: job queue, resumable runs, results file, an idle-time schedule. Wow: "ordered 8,000 files while you slept" with a
morning report, confidence column and a list of unsure cases.

**F2. Overnight transcription of a recording archive.** See B1, B5. Fits the queue.

### G. Personal: diary, finance, health

**G1. Private journal and notes (everyone).** Mood and theme analysis, weekly review, search across years of notes.
Evidence: HN dream journal 1 [R]; Obsidian plugins for local models, journaling guides [S]; Discord personal assistant 4.8 % [R]. Why local:
the most private text a person writes. Needs: long context over a vault, memory. Wow: "what did I worry about in 2025" with
dated quotes. Modest in numbers, high in emotional value.

**G2. Household finance (everyone).** Categorize bank statements, find forgotten subscriptions, explain a bill.
Evidence: HN 1 (bank statements and bills) [R]; a tutorial with Ollama on spending [S]. Why local: account data.
Needs: structured extraction, table calculation by a tool, not by the model. Wow: monthly overview with every number computed by code and checked.

**G3. Health records and lab reports (patients).** Explain a lab report, summarize discharge letters. Evidence: only vendor-style
mentions [S]. Why local: health data. Caution: medical advice; a "read this report" framing, not diagnosis. No count.

### H. Other

**H1. Creative writing and roleplay.** Biggest open-weight use on one gateway (above 50 %, secondary reports [S]) and
4.3 % in the Discord sample [R]. Why local: no content policy, privacy of stories, large dense models for style. Not a
fit for Tona's positioning (documents, speech, images as work tools); name it, do not showcase it.

**H2. Smart home and agents (homelab).** Home control (B4); agents and automation 20 % in Discord [R] is mostly coding.

**H3. Sovereignty and "own AI" (companies, enthusiasts).** Register: openness and EU alternatives [R]. A value, not a task.

## What local does not win (be honest in the front end)

- Summaries, rewriting, email drafts and meeting recaps are free in Microsoft, Google and Apple tools; privacy is the
  only argument, so the local task must be visibly private and verified.
- Legal and medical judgement: the lawyer-reviewed test found vague or confidently wrong risk judgement, and many
  vendor guides say the same ([R, S]). Show extraction, not advice.
- Hard coding stays with cloud models for many HN commenters [R].
- Small local models fail in distinct ways: hallucinated citations (GPT-OSS 20B in the newsroom paper) and carried-over
  errors in multi-step synthesis [R]. This is the reason for mechanical checks in the front end.

## Ranked top 10 for Tona

Ranking by user value and fit to local strengths (secrecy, long context, unlimited bulk, offline, own hardware), never by
implementation effort. Tona's per-task models, long context (262K), prompt cache and tiered memory favor long-document and
batch work; verified citations answer the main local-model risk. The Reddit tally moved four entries (marked).

| # | Task | Why it ranks here |
|---|---|---|
| 1 | **Private document analysis with verified quotes** (A1, D1) | Largest group with a hard barrier to the cloud (law, tax, firms, individuals); the only one where a local checker adds something the cloud tools do not show; uses Tona's long context and prompt cache. Evidence: lawyer-reviewed test, HN, makandra, and on Reddit documents and RAG in six of seven threads (about 22 comments; one commenter's licensed library that cannot be uploaded) |
| 2 | **Research and summaries over own and fetched sources** (D1, D2, D3) (was 5) | The most reported non-coding use on Reddit (about 25 comments, five threads); the newsroom paper shows small local models reach claim support 0.95+ when checked; mechanical citation checks answer the known failure |
| 3 | **Meeting, interview and voice-note transcription with summary** (B1) (was 2) | Audio of people is the most protected data class; Reddit adds "transcribing years of voice notes" and old handwritten letters; speech plus documents model; multi-hour batch fits the machine; real-time multiple makes a strong demo |
| 4 | **Overnight batch jobs with a morning report** (F1, A3, B5) (was 3) | A PC's idle hours cost nothing; Reddit's small-model threads name classification and bulk text as the main job (about 10); no cloud tool offers "while you sleep, on your own files"; honest about the cloud batch price |
| 5 | **Dictation at the cursor and a local voice assistant for the home** (B3, B4) (was 8) | Voice and smart home appear in six of seven threads (about 17 comments), the most common non-document use; latency and offline are decisive local wins; needs a `tona` subcommand and tool calls rather than a task page |
| 6 | **Invoice, receipt and form capture** (A2) (was 4) | Measurable time saved (makandra: 30 min to 5 min; 20 h to 20 min); bookkeeping and tax data are client data; vision model. Reddit shows it only in passing (receipt OCR in secondary reports), so it ranks on user value, not on counts |
| 7 | **Private image generation with gallery** (E1) | Real, named use (HN 3, Reddit about 13 with photos and video, Discord 4.4 %); no per-image fee and no content policy; strong visual demo |
| 8 | **Photo and handwritten-archive search by description** (E2, A3) | Large personal collections; Reddit: photo archive made searchable by a vision model, handwritten notes to Markdown; handwriting accuracy still untested |
| 9 | **Mail digest and drafts on the user's own mailbox** (C1) | High value where a works council or DPO blocks cloud assistants; Reddit: morning digest from mail, calendar and RSS (about 5); the cloud baseline is strong, so the argument is privacy |
| 10 | **Translation and language learning** (B5, new) | Four of 32 comments in the non-coding thread; cloud translators exist but documents, subtitles and private letters are a privacy case; fits a general model, little extra |

Not ranked: private journal and household finance (G1, G2; 1-3 mentions each, high privacy value, a good personal
starter); clinical scribe (B2) and public administration (D5) are high-value but sit under medical-device,
certification and server-room questions that a home PC product should not promise; creative writing, companion chat and
game NPCs (H1; about 11 Reddit comments) are common but outside the product's purpose; teaching and grading (D4) is a
fit for a later pack.

## Open questions

1. **Reddit sample.** Seven threads, first 100k characters each, found by id from aggregators; thread search by title failed.
   More threads (r/selfhosted 2026, r/LocalLLM) and the comment tails would firm up the counts.
2. **Embeddings.** D1, A1 and E2 need an embedding model; Tona does not serve `/v1/embeddings` yet (note 79).
3. **German-language quality.** The German use cases (tax, GP practice, municipality) assume German speech and text quality
   that the cited tests do not measure for Tona's models. A test is needed before they are promised.
4. **Handwriting and scanned-archive accuracy**: two Reddit reports of use (old letters, tablet notes), no accuracy data; test with Tona's vision model.
5. **Kernel of each showcase** needs a measured quality check with the local models (extraction accuracy on a fixed set of
   contracts, receipts and recordings) following [the eval checklist](71-agentic-eval-methodology.md) where it applies.
