# 92: Recall inside one session: word search, meaning search, and what each costs (#1637)

Research and proposal, 2026-12-22. Scope: one session; nothing across sessions. Numbers marked [measured] come from
`research/measurements/2026-12-22-recall-bench.md` (synthetic sessions written for the test, 12 sessions, 1,164
requests; the stemmer and identifier split are tested against forms the bench contains, so gains show that an option
works, not how much real use it covers).

Marking: **[src]** page opened and read by me; **[agent]** read by a research agent, numbers not re-opened; **[code]**
our source; **[measured]**; **[estimate]** own arithmetic.

Update, same day: the German option and the German stop word list of the first run were replaced by options that
need no language (UTF-8 words with case folding, character pairs for Han, kana and Thai, words that start alike match,
a query word that no section holds counts 0.4 of its mass). Tuned on fact set 1, run once on a second set and on the
recorded sessions: `research/measurements/2026-12-22-recall-set2.md`. They are the default now. Where the text below
says "german", read "unicode, start, unknown weight"; its numbers for the German cases are the old ones.

## Update 2: languages and the four arms (2026-12-22)

Measurements: [recall-arms](measurements/2026-12-22-recall-arms.md). Words without any language switch lift German,
French, Spanish, Italian, mixed German-English text and the scripts of the smoke set; the English stop list is the only
language-specific piece. What words alone do not reach: other words for the same thing, and a question in one language
about a statement in another. Four ways to close that gap, measured on the same sessions:

| Arm | Source and license | Download | Result |
|---|---|---|---|
| Model writes search words | the loaded model | none | offline run pending (needs the server) |
| Dictionaries after word lookup | WordNet 3.0 (permissive), MCR Spanish and MultiWordNet Italian (CC BY 3.0), OpenThesaurus and OdeNet German (CC BY-SA, measurement only), WOLF French (CeCILL-C, measurement only) | 22 MB of word tables | no gain on other words |
| Static multilingual vectors | potion-multilingual-128M (MIT), static-similarity-mrl-multilingual-v1 (Apache-2.0) | 13 to 52 MB cut and 8 bit | signal on other words, threshold does not transfer |
| Token table of the loaded model | the GGUF itself | none, no extra RAM | strongest signal for other words, same threshold problem |

Decision: none of the three offline arms goes into the product on its own; a judge over the top candidates (#1643) or
the search words of arm A are the open routes.

## 0. Summary

1. Today's recall is a word match with a 50% rule. [measured] On requests that use the words of the fact it finds the
   section in 73% (short question) and 32% (instruction with filler words) of the cases; plural forms 5% and 0%; facts
   in tool output with snake_case keys 0 of 46; German about German 0%; other words for the same thing 0%; the other
   language 0 to 8%; role references 35% and 0%. Requests that need nothing old fire 0% (general question, new topic)
   but 100% when they are in the area of earlier work (about 1,650 tokens added).
2. Word-level changes, no download, below 2 ms per request, repair the first four classes: identifier parts, light
   English stemming, German stop words with UTF-8 letters, and a cover of 0.40 instead of 0.50 give 100% for the same
   words (both styles), 100% for plural forms, 92% and 19% for German about German, role 56% and 27%, with 3% false
   alarms on general questions [measured]. They cannot reach other words, the other language or role words (0%).
3. Meaning search reaches those: Qwen3-Embedding-0.6B (the model `tona-embed` reads today) ranks the right section in the
   top three for other words in 60% and 68%, German about English 91% and 92%, English about German 75% and 83%, role
   references 89% and 88% [measured]. With a threshold that lets 10% of the general and new-topic requests fire, 21% to
   89% remain. Cost: a 639 MB model, about 1.6 s of CPU per section and 0.15 s per request at 236 to 270 tokens/s on a
   busy machine [measured], 4 KB of vectors per section.
4. Decision for Tobias: an embedding model in the product (not built, not proposed to ship without his word). The word
   options are switchable by `TONA_LOOKBACK_RECALL_WORDS` and off by default.

## 1. What `tona-embed` can do today [code]

`engine/apps/tona_embed.cpp` reads a Qwen3-Embedding GGUF (`models/qwen3_embed`: model, tokenizer, CPU and CUDA
embedders, Q8 path), embeds one text per line of a JSONL file and prints the vectors plus tokens, seconds and tokens per
second. `EmbeddingService` is the same code behind a server route. It is not used by Lookback, no embedding model is in
the model catalog offer, and only the Qwen3 architecture loads. Another small model (multilingual-e5, granite, bge-m3)
would need its own architecture in `engine/models/`. The local file is `Qwen3-Embedding-0.6B-Q8_0.gguf`, 639 MB.

## 2. What the literature says

- **BM25 against dense by task.** On MIRACL German, BM25 gets 12.0 nDCG@10 and BGE-M3 dense 56.7 (all modes 59.8)
  [src: arxiv 2402.03216v4, table 1]. That BM25 uses the benchmark's own German analysis, which we do not have; the
  gap shows what word match without German handling loses. On long documents (MLDR) BM25 beats most dense models
  (53.6 against 34.2 for mE5-large; BGE-M3 sparse 62.2) [agent: same paper].
- **Agent memory.** AgentIR (2026), LongMemEval with BGE-small: strict accuracy BM25 0.246, dense 0.236, plain RRF 0.248,
  RRF with recency 0.254; the BGE-small query encoder takes about 170 ms on the CPU and dominates the hybrid latency; on
  LoCoMo BM25 alone reaches Hit@10 0.945 at 0.22 ms per query [src: arxiv 2605.25092 §1, §5.7]. Conversational memory
  benchmarks are English only; no German or cross-language result for agent memory was found [agent].
- **What memory systems do about paraphrase.** Mem0, A-MEM and the LongMemEval fact-key variant rewrite the text with an
  LLM when it is written (facts, keywords, tags); Zep/Graphiti adds BM25, BGE-M3 embeddings and graph search; Claude Code
  keeps plain files and lets the model read an index (no embeddings) [agent: arxiv 2504.19413, 2501.13956, 2502.12110,
  2410.10813; code.claude.com/docs/en/memory]. LongMemEval: LLM-extracted facts as index keys raised Recall@5 from 0.582
  to 0.644; time-aware query expansion worked with GPT-4o and failed with an 8B model [agent]. Role references ("the
  limit we set earlier") are handled by the model, at write time or by rewriting the query, not by the retriever.
- **Word-level repairs.** Identifier-aware BM25 tokens (whole identifier plus parts) raised CoIR CodeSearchNet nDCG@10 on
  Go from 0.309 to 0.563; on Python splitting added only 0.3% [agent: arxiv 2605.18561, a preprint]. Stemming and
  conservative decompounding help German retrieval in CLEF studies (about 25% with a part-of-speech splitter, no
  BM25 table) [agent: Monz and de Rijke 2001; Braschler and Ripplinger 2004]. Character n-grams rival unnormalized words
  [agent: Monz 2003]. RM3 feedback gains are mixed and small [agent]. No measured evidence for session-local synonym
  lists.
- **Reranking.** A cross-encoder on top of BM25 gives +11% on BEIR but costs 6.1 s on CPU for 1M documents; for 50
  candidates 7 to 35 s with 135M to 596M parameter rerankers [agent: arxiv 2104.08663, 2612.08384]. Three candidates
  would take about 1 to 2 s [estimate]. Not worth it for three sections.
- **Small embedding models with MIT or Apache-2.0 on a CPU.** Checked on cards: multilingual-e5-small is MIT [src],
  118M parameters, 384 dimensions, about 15 ms per short query and 22 passages/s of 130 tokens on 4 threads
  [agent: arxiv 2612.13444]; its German retrieval score (75.7, four tasks) beats Granite 107M and 278M multilingual
  (70.3, 71.2) [agent: arxiv 2502.20204]. Others read as Apache-2.0 or MIT [agent]: bge-m3 (568M, 1,024 dimensions,
  Q4_K_M community GGUF 438 MB), gte-multilingual-base (305M), Qwen3-Embedding-0.6B (0.6B, MTEB multilingual retrieval
  64.64), Granite R2 97M and 311M, nomic-embed-text-v2-moe. Excluded for license: EmbeddingGemma (Gemma terms),
  jina-embeddings v3, v4, v5 text nano (non-commercial). Static embeddings (model2vec, sentence-transformers static)
  run at about 100,000 texts/s but score lower (potion-multilingual-128M retrieval 37.86). No source gave a llama.cpp
  speed for any of them.

## 3. Proposal

| Miss class | Fix by words alone | Gain [measured] | Needs meaning search |
|---|---|---|---|
| filler words dilute the 50% rule | cover 0.40 with the options below | same/task 32% to 100% | no |
| identifiers in tool output (`retry_limit`) | parts of snake_case and camelCase, whole word kept | tool-output same 0 of 46 to 46 of 46 | no |
| plural and verb forms | light English stemming | inflect 5% and 0% to 100% | no |
| German words, umlauts, filler | German stop words, UTF-8 letters inside words | same_de ask 0% to 92%, task 19% | no |
| German compounds | splitting (not built) | not measured | no |
| other words for the same thing | static synonym lists would only fit this bench; ledger aliases need the extractor model | 0% | yes (60% to 68% dense) |
| the other language | none | 0% to 8% | yes (75% to 92% dense) |
| role reference | only through the subject words | 56% and 27% | yes (88% to 89% dense) |

Cost of each, per session [measured unless marked]:

| Option | Download | RAM | Latency | Risk |
|---|---|---|---|---|
| word options (identifiers, stem, german) and cover 0.40 | none | one extra word per identifier in the term index | below 2 ms per request (97 requests over 599 sections in 0.19 s with JSON load) | cover 0.40 and the German list are tuned on the bench; check on the two captured real sessions of research/78 before a default changes |
| `known` (share counts only words some section holds) | none | none | none | 85% false alarms on general questions alone; not needed once the options above are on |
| Qwen3-Embedding-0.6B Q8 as a second channel | 639 MB | 639 MB model plus 4 KB per section [estimate: 1,000 sections 4 MB] | 1.6 s CPU per 370-token section (done when a section closes, in idle time), 0.15 s per request at 236 to 270 tokens/s on a busy machine | disturbs GPU decode through CPU and memory load: not measured; 1 to 2 low-priority threads; threshold chosen on the test set |
| multilingual-e5-small Q8 (community GGUF 126 MB [agent]) | about 126 MB | about 130 MB | about 15 ms per request [agent] | needs a new model architecture in the engine; German retrieval better than Granite per [agent] |
| cross-encoder rerank of the top three | 300 to 600 MB | same | 1 to 2 s [estimate] | not worth it |

Order proposed: (1) switch on the word options with cover 0.40 after a replay on real sessions; (2) decide whether the
cases that stay at 0% (other words, other language, role) justify a model; (3) if yes, measure the dense channel on the
real sessions first, with the GPU busy, and pick the model by size and German score; fusion with the word ranking did
not help the hard classes in the bench (it helped where words match), so use the dense channel only for requests the
word search leaves empty.

On a search engine or database for extended memory: for one session the sections are a few hundred to a few thousand,
so a brute-force scan over word lists or vectors takes milliseconds and needs no index structure. An FTS5 trigram index
would add partial-word matching (German compounds, identifier fragments) but no meaning; it was not measured here. A
store across sessions is out of scope.

Not verified: German or cross-language results for agent memory systems; BM25 with trigrams or Snowball on German; GPU
decode loss while the CPU embeds; Q4 file sizes for several models; llama.cpp speeds for any small embedding model.
