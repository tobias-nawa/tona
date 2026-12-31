# Lookback with one long text: what comes back when the text fits and when it does not (2026-12-24)

Question: does Lookback keep a pasted text whole when the text fits the window with its answer, and when the window is
too small, does a question about one fact (or about several) get the passages that name it?

## Plan (written before the run)

- Cause (code): the first request after a paste took the largest old message as its growth estimate, so the trigger was
  `eff - min(text, eff / 4)` = 75% of the window; one long text in an older turn counted as the only compactable section;
  recall gave a section at most `recall room / 3` tokens, so a 240K-token section came back as a clipped summary.
  Same code in rc.8 (fixed trigger of 75%, same recall text): not new in rc.9.
- Change: growth estimate from the newest turn; the user's own messages stay out of the observed growth; passages of a
  long user text are chosen again for every request (room / 16 per passage, whole lines, first by the weight of request
  words that no earlier pick holds, then the next best by cover, document order, position and a "rest exists" line).
- Window 262,144 (Ornith as the setup starts it, `TONA_LOOKBACK` unset, 253,246-token needle text, 20 single questions):
  expectation not compacted, 20 of 20. Window 131,072, same text: expectation compacted to about 5,000 tokens, 20 of 20.
  Question for 20 names at once: expectation as many names as the room holds (16 passages of the share of one section).
- Before: 0 of 40 at 262,144 (compacted 253,211 to 4,823 tokens) and 0 of 20 at 131,072.
- Price: seconds to the first token of a question, tokens computed again per question (limit: about 3 s at this card's
  prefill speed).
- Stop: the 20 single questions are in (and the multi answer for the second pass); no further runs.

## Host tests (no model, tokens = bytes / 4; `engine/context/tests/test_lookback_longtext.cpp`)

| Case | Result |
|---|---|
| Text of 90% of a 262K window, 5 questions | never compacted |
| 5 small turns, text of 60% of a 131K window, 3 questions | never compacted, trigger at or above 95% of the window |
| Text of 1.9 times a 131K window, 5 facts at 10/30/50/70/90% depth | each question brings its fact, prompt within the window, 1,351 tokens of recall room |
| 3 and 20 names in one question (131K window) | 3 of 3 and 16 of 20 (the room holds 16 passages: 4,327 of 4,369 tokens) |
| One name in five passages with the same words, answer only in the fourth | the fourth is returned (1,394 tokens of room) |
| 3 questions that match nothing (two English, one German) | no passage |
| Scoring a text of 250,020 tokens by passages | 29 ms at one thread (-O1) |
| Agent replays (`test_lookback_shape`, 18 rows) | identical to before (prompt sizes, reuse, batches) |

## Card, first pass (Ornith 1.5 35B A3B Q4_K_M, RX 9060 XT 16 GB, PC; commit `f95a945f`, passages by cover only)

| Window | Text | Compacted | Single questions correct | First question | Later questions |
|---|---|---|---|---|---|
| 262,144 before | 253,246 tokens | 253,211 -> 4,823 tokens | 0 of 40 | - | - |
| 262,144 after | 253,246 tokens | no | 20 of 20 | 157.4 s (253,154 computed) | 27 to 28 computed, 1.9 to 3.0 s |
| 131,072 before | same | yes | 0 of 20 | - | - |
| 131,072 after | same | 253,211 -> about 5,100 tokens | 20 of 20 | 1.35 s (5,115 computed) | 312 to 825 computed, 0.29 to 0.59 s |

Lowest free VRAM during the start: 912 MiB (262,144), 2,418 MiB (131,072). The passages that change from one question to
the next cost 300 to 800 computed tokens, under 0.6 s at the prefill speed of this card. The needle text repeats one
sentence pattern, which is harder for word scoring than real text. The multi block (20 names in one question) gave 0 of 20
in the first pass of the small window; the 262,144 window was run with singles only.

## Card, second pass (build with the steps and the fill)

Build with `7d5e1abe` (candidate head `4372aed0`), window 131,072, same 253,246-token text, Lookback unset.

| Question | First pass (cover only) | Second pass (steps, filled room) |
|---|---|---|
| 20 single questions | 20 of 20 | 20 of 20 |
| One question naming 20 names | 0 of 20 | 13 of 20 (the room holds 16 passages) |
| First request | 1.35 s, 5,115 computed | 1.4 s, 5,321 computed |
| Second single (juniper) | not listed | computed everything: 5,286 tokens, 1.33 s |
| Later 18 singles | 0.29 to 0.59 s, 312 to 825 computed | 289 to 675 ms prompt time, 312 to 1,031 computed |
| 20-name request | not measured | 8,660 tokens computed in 2.1 s |
| Lowest free VRAM | 2,418 MiB | 2,373 MiB |

The 20-name question gave 13 right numbers and wrote "unknown" for the other 7 (indigo, quartz, umber, velvet, lotus, tundra, ember); it invented none. One run; not repeated. Cause, found on the host with this exact text, question and window: a long section had a cap of recall_frac / recall_sections of the window (4,369 tokens), a passage was a sixteenth of that cap, so the cap held about 16 passages whatever the room was (host: 16 passages, 15 of 20 names; the card's tokenizer counts more per byte, so 13). With the whole room (13,107 tokens) the passages grew with the cap and the host still found 14 of 20. A further name (quartz) was left out by the picks because 12 or more passages hold a similar word (quarter), which lowered its weight below the floor.

## Test conditions

- CPU: AMD Ryzen 9 9950X, 16 cores / 32 threads; GPU: AMD Radeon RX 9060 XT (gfx1200, 15.9 GiB); RAM 60.5 GiB; Fedora 44.
- Each start ran behind the memory slot, the verify lock and the GPU queue; free VRAM before each start 15,180 MiB.
  `tools/quiet_check.py` was not run around the starts (the queue held the card exclusively); the host tests ran at
  nice 15 with other builds active.

## Host check of the fix (no card run)

Same text (837,723 characters, ember 1.3% to tundra 97.0%), question and window 131,072 on the host, tokens as bytes / 3.3 (the
result was the same at 2.5):

| Build | Names found of 20 | Passages | Recall room |
|---|---|---|---|
| Second pass build | 15 | 16 | 4,344 |
| Passage size from the share, cap from the free room | 19 | 22 | 5,954 |
| Plus the exact holders of a name | 20 | 23 | 6,234 |

Eight single questions (cedar, glacier, heron, kelp, ember, quartz, tundra, moss) give the same prompt as before for
seven; the single for tundra takes one more passage (5,314 to 5,589 tokens) with the exact-holder step, because the word
"answer" of the question stands in one passage of the text. Without that step all eight are byte for byte as before and
the 20-name question gives 19. The synthetic tests give 20 of 20 at 131,072; the room of a full question leaves the next
question uncompacted at windows of 32,768, 65,536, 131,072 and 262,144 (prompt at most 11,406 of 262,144); three long
texts that all hold the names each get a third of the room (13,081 of 13,107 tokens); scoring 250,020 tokens takes about
28 ms at one thread.

## Card, third pass (room fix and exact holders)

Same card, window 131,072, same text and script. Build `c94b4be1` has the room fix only, build `707cadb3` has both.

| Question | Second pass (`4372aed0`) | Room fix only | Room fix and exact holders |
|---|---|---|---|
| 20 single questions | 20 of 20 | 20 of 20 | 20 of 20 |
| One question naming 20 names | 13 of 20, 7 times "unknown" | 18 of 20 (quartz, ember: "no part number") | 20 of 20, no "unknown" |
| 20-name request | 8,660 tokens, 2.1 s | 10,428 tokens, 2.5 s | 6,944 tokens, 1.8 s |
| First request | 1.4 s | 1.4 s | 1.4 s |
| Lowest free VRAM | 2,373 MiB | 2,343 MiB | 2,322 MiB |

Singles with both changes: 14 of the 18 cached ones compute the same tokens as before; flint, willow, cobalt and nova compute
312 to 873 tokens instead of 330 to 462 (one more passage, up to 0.6 s prompt time), iris 338 instead of 403. Largest prompt
time of a cached single 0.64 s. One run each, not repeated.

## Host: a longer request without names

Three requests of 60 to 80 words about the code in the text (no list of names), same text and window, prompt tokens
(bytes / 3.3) before (`a448b4f3`) and after (`707cadb3` content):

| Request | Before | After |
|---|---|---|
| Rope and int8 kernels | 7,088 | 8,735 |
| Error handling | 7,337 | 9,495 |
| Quantized layout | 5,965 | 7,313 |

The passages that the request words add count as named, so the room of such a request grows by 1,350 to 2,160 tokens
(recall room 1,416 to 2,778 tokens before, 2,764 to 4,936 after, of 13,107).

## Card, three pasted texts in one chat

Build `3cb88881` (contains the spread over long sections), Ornith, window 131,072, three texts of about 65,536 tokens
(214,492 tokens in the chat, 7 distinct names in each text), a short answer after each, Lookback unset. One run; the same
script with texts of 8,192 tokens at window 16,384 passed first.

| Question | Result | Prompt tokens computed | Prompt time |
|---|---|---|---|
| One name of each text | 3 of 3 | 8,456 | 2.1 s |
| Seven names of each text | 21 of 21 | 13,302 | 3.1 s |
| A name that stands in none of the texts | "unknown", no number | 7,445 | 1.9 s |

Lowest free VRAM 2,308 MiB. Compaction took the chat from 214,492 to 8,496 tokens.

Known limit: at most `recall_sections` (3) sections come back for one request, so a question about four or more
pasted texts gets three of them.

Time of the section ranking per request (host, replay with 93 to 100 requests, total compaction time 220 to 250 ms with
and 223 to 305 ms without the spread step) is below the noise of the measurement.
