# Changelog

All notable changes to Tona are written here, newest first, in the form of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The text of a version is what the release page shows and
what `tona` shows in its update dialog, so write for the user, in short lines. To release, run
`scripts/release-next.py` (it computes the version and drafts the section from the pull request titles), edit the
section for users and keep an empty `[Unreleased]` above it; the release script takes the text of the
version from here and fails without it (docs/maintain/release.md).

## Versioning

Tona follows [Semantic Versioning](https://semver.org/). While the major version is 0, the public interface is not
frozen: **a minor version (0.Y.0) may contain breaking changes**, and each one is listed under "Changed" or "Removed"
with what to do. A patch version (0.Y.Z) fixes bugs and does not break the interface.

The version is computed from the titles of the pull requests, which are Conventional Commits
(`scripts/release-next.py`, `tools/gates/pr_title.py`): while the major version is 0, a breaking change (`!` in the
title or a `BREAKING CHANGE:` paragraph) or a `feat` raises the minor version, a `fix` or `perf` the patch version.
From 1.0.0 a breaking change raises the major version, a `feat` the minor, a `fix` or `perf` the patch. `docs`, `test`,
`refactor`, `build`, `ci` and `chore` alone make no release. The first release is 0.1.0.

What counts as the public interface:

- the commands and options of `tona` and `tona-server`,
- the keys of the settings file `~/.config/tona/tona.conf` and the environment variables documented in `docs/`,
- the HTTP API (OpenAI- and Anthropic-compatible endpoints) of `tona-server`.

Not part of it: output texts of the programs, the layout of the user interface, internal file formats, the files
under `research/`, the code of the engine, and measured speeds.

## [Unreleased]

### Added

- Images in chat on NVIDIA cards: Ornith, Coder and Bolt accept pictures through `--mmproj` as they do on AMD, with the
  speculative drafter on. The image tower works in memory the prompt processing borrows anyway, so a chat without
  pictures keeps all its expert slots; where that memory is too small, about 334 MB stay free for it.

## [1.0.0-rc.9] - 2026-12-24

Ninth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.9`). It contains everything listed under
1.0.0-rc.8 (which was not signed) and earlier, plus these changes:

### Added

- `logprobs` and `top_logprobs` on `/v1/chat/completions`: the log-probability of every generated token and its best alternatives, for external checks of an answer. Requests without it cost nothing.
- The chat shows under each answer how much of the model's context window the conversation fills and how fast the model wrote it ("13.2K of 131.1K tokens of context · 62 tokens per second").
- `tona doctor --answers` asks the loaded model five small questions (a tool call, JSON to a schema, a number, a fact from a text, a form) and says for each whether the answer is right, in under a minute.
- The app says under an answer when the engine cut it off: "The answer reached its length limit." or "The answer was
  ended because it kept repeating itself." The line stays when you reopen the chat. The engine marks the second case
  with the extra field `tona_stop: "loop"`.
- Project memory (off by default): `tona memory on` keeps your lasting rules and decisions of a project and brings them
  into new chats of that project. `tona memory` lists, adds, deletes and switches it; `[tona:no-memory]` starts a clean
  helper chat. The app has a page for it: switch it on per project, see what Tona kept, delete single entries or all of
  them. It says when Lookback is off.
- Lookback keeps long sessions going. It summarizes sections in chunks that survive a cancelled idle job, finds earlier
  sections by their words in any language, keeps a ledger of your decisions and hands a later question the decisions
  that fit it. It changes the prompt only at a batch, learns the context limit of your client and compacts inside one
  very long turn. In a test with 200 decisions (Inkling 2 Mini, RTX 5060 Ti, 32K window), all 40 of 40 questions about
  decisions far back in the chat are answered right; the old build found none of the 15 decisions beyond its cap.
  Shortening a long chat takes about a third of the processor time (42.2 to 14.7 s over 46 replayed sessions, same
  prompts).
- Lookback keeps a long text you paste whole when it fits the window with its answer. When the window is too small, it
  brings back the passages that your question names, word for word: with a text of 253,000 tokens and a window of
  131,072, all 20 single questions and one question about 20 things at once are answered right (Ornith, RX 9060 XT;
  before, none), and one question can name things in up to three pasted texts (21 of 21). A thing that stands nowhere
  in the text is answered with "unknown".
- Lookback finds statements in other languages more often from an English question: a second short call after the
  summary writes search words in English and in the language you write in, and the search uses them only when the words
  of the sections find nothing. A question in another language about an English statement is not better yet.
- When the 35B model gets stuck in a loop while summarizing, the summary is asked for once more as the summary text
  alone, so the section no longer stays without one.
- On NVIDIA cards Inkling 2 Mini reads a long prompt faster: on a 16 GB card with 4 GB held by other programs a prompt
  of 20,905 tokens takes 15.4 s instead of 20.2 s (prefill), and answers decode 8.8% slower in that case (interval
  4.6% to 12.8%, 8 prompts). The width of the pass is chosen by the total time it saves and costs.
- A reply that repeats one short unit over and over ends on its own, after 4,096 tokens of repeats plus the longest
  repeat in your request (a pasted table or array is copied freely). Nothing is held back while it streams, so no reply
  is delayed. A loop no longer runs to `max_tokens`: with a budget of 8,192 tokens it uses half of it, with 32,768 an
  eighth. `TONA_LOOP_GUARD=off` switches it off.
- On a Mac, the next question after a stopped long prompt in Ministral 3 is answered after 1.3 s instead of 7.3 s
  (prompt of 33,263 tokens, three runs).
- `tona-server` names a `TONA_*` setting that nothing reads (a typo or an old name) in one line at the start, with the
  close match when there is one, instead of ignoring it silently.
- The status shows the drafter the engine really runs, and says why it runs none when one was asked for.
- Setup recommends only models that fit the machine, and counts the memory of Ministral 3 on a Mac from the same
  buffers the engine counts at its start.
- Long prompts are read faster, with the same answers token for token on NVIDIA and AMD (prefill, RTX 5060 Ti and
  RX 9060 XT, both 16 GB). Ornith on NVIDIA: 128K tokens in 86 s instead of 160 s, 32K in 15.0 s instead of 22.5 s.
  Ministral 3 on NVIDIA: 90K tokens in 104 s instead of 129 s, 32K in 22.9 s instead of 26.1 s. Ornith on AMD: 2.6%
  less time at 32K and 2.2% at 128K.
- On a Mac, Ministral 3 reads a prompt of 47K tokens 18 to 19% faster (prefill, M1 Max), with 99.8 to 99.9% of the next
  tokens unchanged.
- With part of Inkling 2 Mini in the computer's memory, a prompt of 20,905 tokens is read in 15.6 to 15.8 s instead of
  40.7 to 41.1 s (-61%), with 4 GB of the 16 GB card held, for 0.7% less context and one expert slot per layer less.
- On NVIDIA cards a chat stored on the SSD answers its next request after 2.03 s instead of 17.13 s (Inkling 2 Mini,
  27,024 tokens) and 1.74 s instead of 38.49 s (Ornith, 35,045 tokens); the answers equal the ones computed again.
- Sampling: presence, frequency and repetition penalty, `min_p` and `logit_bias`. The server lists the request fields it
  ignores in the header `X-Tona-Ignored-Fields` and maps `output_config.format` to a JSON schema.
- Audio: WebM with Opus, AIFF, CAF and ALAC in M4A on every platform, and AAC (M4A and ADTS) on Linux, Windows and
  Macs. On Linux and Windows a separate, locked-down process decodes AAC, so a harmful file cannot reach the server.
  The app decodes AAC in the browser when the engine cannot.
- The model status tells missing, unproven and unknown points apart, per platform.
- Inkling 2 Mini keeps its cache in 4 bit on AMD cards and on Macs, so the same memory holds a longer chat; the loss
  stays inside 0.01 of the 8 bit cache. NVIDIA keeps 8 bit by default: 4 bit costs nothing on a short chat, but slows a
  decode step by 10% on a chat of 82,400 tokens. `TONA_KV_FORMAT=int4` or `int8` changes it; a chat stored in the other format is computed
  again. On a Mac without the drafter, decode of Inkling 2 Mini at 4K and 16K is within 1.4% of 8 bit.
- Ministral 3 keeps the keys of its cache in 8 bit and the values in 4 bit on AMD and NVIDIA cards, and Inkling 2 Mini
  keeps 8 bit on NVIDIA, so the same card holds a longer context. Ministral 3 on an RX 9060 XT: 83,676 instead of
  65,081 positions with 1.66 GiB used by other programs, 92,892 instead of 72,250 on an empty card, decode between
  -0.1% and +5.7%, and all 120 of 120 needle questions answered at 60,000 tokens. On an idle 16 GB NVIDIA card:
  90,306 instead of 71,092 positions at the same speed, 40 of 40 needle questions at 60K. Answers differ slightly from
  before; `TONA_KV_FORMAT=f16` brings the old cache back. On NVIDIA cards Ornith, the Coder and Bolt keep the cache in
  main memory like on AMD cards.
- On AMD cards the experts the router picks most often stay in graphics memory when a card cannot hold all of them
  (before, the first ones by index). RX 9060 XT with 1.66 GiB used by other programs: the automatic context grows from
  158,988 to 230,210 positions at the same speed within 2%. The automatic context now follows an exact rule that
  allows at most 10% decode speed against all experts in memory (the numbers here were measured at an earlier limit of 2.9%): with 1.1 GiB used by others, Inkling 2 Mini chose
  248,374 positions and took 1.8% more time per step (32.66 against 33.26 ms). At a requested 262,144 positions decode
  is 6.6% faster. On an idle 16 GB AMD card the setup shows 237,568 positions of Inkling 2 Mini and the engine gives 248,240.
- On NVIDIA cards that cannot hold all experts, the same order makes Inkling 2 Mini answer 31% faster: 25.3 to
  33.1 tok/s with 4 GiB of a 16 GB card in use.
- Macs grow the cache of Inkling 2 Mini and Qwen4 in steps instead of holding the whole context from the start. At 16K
  context Inkling decodes 18.1 against 18.3 tok/s and prefills 272 against 273 tok/s; an 86K request peaked at 20.5 GB
  of wired memory instead of 23.3 GB.
- A chat that is stored on the SSD while memory is tight is written in pieces, on AMD and NVIDIA cards (on AMD, an
  agent request with an 8.4K-token system part waits 0.4 s for its first token instead of 4.3 s, 8,413 tokens reused from the SSD).
- A conversation survives a stop and a restart of the server: when it stops, Tona saves the chats in graphics memory
  and the unsaved entries of the memory cache, newest first, for at most about 17 s, and writes a file only when that
  is cheaper than computing it again. A second stop signal ends the stop at once. After a restart the first token takes
  0.4 to 0.7 s instead of 2.7 to 6.1 s at 8,400 to 10,900 tokens on AMD cards, and 79 to 252 ms for 8,134 to 9,830
  tokens on a Mac.
- When memory is short, a chat that another one displaces is kept on the SSD and comes back in 193 ms instead of
  being computed again (15,191 tokens on a Mac with 32 GB: 125.9 s before; 1,793.7 s at 80K tokens).
- On NVIDIA cards Ornith, the Coder, Bolt and Qwen4 choose the context and the part of the cache in graphics memory by
  one rule: a short chat may lose at most 10% of its decode speed for more context, and the setup shows the context the
  engine gives.
- Bolt reads a prompt of 20K tokens 6.7% faster on NVIDIA cards (interval 4.1% to 9.2%, prefill) because its Mamba-2
  layers run as chunked scans; the likelihood of the answers is unchanged.
- On NVIDIA cards the drafter of Ornith, Qwen4 and the Coder keeps its cache in the format of the main cache (1,152 instead of
  2,048 bytes per position at 8 bit), and a switch between chats keeps the drafter's state, so the next answer computes
  nothing again.
- The experts and cold cache cells that stay in main memory follow one rule on NVIDIA and AMD cards: the free memory
  keeps the engine's reserve and a RAM limit keeps the engine's own bytes. On a 32 GB machine at the balanced setting the
  plan is 16.0 instead of 12.6 GB of pinned experts.
- The page reader (OCR of PDFs) runs on the graphics card by default on AMD and NVIDIA cards; it borrows memory from the
  chat model, makes room when a chat needs the card, and continues there afterwards. A page that arrives while the chat
  model is loading waits for it instead of being read by the processor.

### Changed

- A response format schema is followed in the order it declares its keys in, no longer in alphabetical order: a
  schema with `reasoning` before `answer` makes the model write the reasoning first. Lookback's own schemas keep the
  order they had. The folder proposal of the app now writes its explanation before the assignments.
- The `query_documents` tool of the app asks only for `mode` and `table`; a list or a search no longer has to send a
  `field` it does not use (4 of 123 recorded tool calls broke the old schema for this reason).
- Deleting a chat in the app also deletes what the engine kept of it: copies on the SSD and in memory, Lookback
  summaries, and the notes Tona took from it on its own; notes you asked for stay. `tona cache clear` removes the
  stored conversations of all models, and `POST /admin/forget` does the same through the API for the whole server.
  Files from earlier versions that belong to no known chat are deleted at the first start.
- `TONA_MINERU_THREADS` is now `TONA_READER_THREADS`. The old name is not read any more.
- Setup plans the context from the memory the engine really has: the free graphics memory less the engine's reserve,
  and for models that keep their cache in main memory the RAM above the pinned experts. It writes no graphics memory
  limit any more; set one with `tona config set vram_gb <GB>` and remove it with `tona config set vram_gb auto`. An
  older limit that only equalled the card size less 1 GB is dropped once, and setup says so. A model that does not
  fit a card is refused with the memory it needs; models with 8K to 32K of context stay in the list with a note.
- On Windows the setup counts the graphics memory that other programs use, so it plans from what is really free. On a
  Radeon PRO V710 with another program holding 4 GiB, Inkling 2 Mini with its drafter gets 115,500 positions instead
  of 224,703 and ends the load with 0.98 GiB free against the 1 GiB reserve.
- Inkling 2 Mini keeps room for its answer: with a `max_tokens` limit and thinking off, Inkling still starts thinking
  on its own, and thinking now ends in time for the answer. In a test of 122 questions, 8 replies ended without an
  answer before and none now. `TONA_THINK_RESERVE=0` switches it off.
- Macs keep the K and V cache in FP16 by default; chats stored by older versions are computed again.
- On AMD cards Inkling 2 Mini runs two chats at the same time in one cache, without extra graphics memory.
- On a Mac, a second chat in Ornith and Bolt takes its memory when it starts and gives it back when it is parked. A chat
  in Ornith or the Coder that comes back after another one keeps the state of its drafter instead of computing it again.
- On a Mac, long chats decode faster: at 64K context Ministral 3 at 10.9 instead of 8.9 tok/s (+23%) and Inkling 2 Mini
  without the drafter at 15.7 instead of 13.7 tok/s (+15%) on an M1 Max, one run each.
- Macs: Ministral 3 decodes faster on an M1 Max (32 GB): 25.0 to 26.0 tok/s at 4K context (+4.7%) and 17.3 to
  18.8 tok/s at 16K (+8.9%). Qwen4 reads a 68K prompt faster: 204 to 244 s to the first token instead of 328 to 343 s.
- Windows runs speech recognition on the processor's AVX2 units: 5.5 s of speech take 2.6 s instead of 5.5 s, with
  the same text.
- On NVIDIA cards a long chat decodes faster without the drafter: Inkling 2 Mini at 80K context goes from 42.0 to
  45.1 tok/s (7%), equal at 16K.
- The Coder on AMD cards predicts code better: the small step that was cut to 8 bit now runs in two 8-bit parts. On
  3,300 code tokens the loss against 16-bit weights falls from 0.0071 nat to 0.0002 nat (interval -0.0052 to +0.0054)
  for about 1% more time per step. Qwen4 keeps one part, where the second gave nothing.
- With part of Inkling 2 Mini in the computer's memory, NVIDIA cards answer about 30% faster: on a 16 GB card with
  4 GB held by other programs, decode with the drafter goes from 34 to 45 tokens per second (+31.6%, interval +28.0% to
  +35.2%, 8 prompts).
- The setup counts the extra memory of the cache indexes and the drafter cache, so it offers a context that fits when
  you want four agents: NVIDIA 12 GB with the Coder 4 x 146,703 positions, NVIDIA 8 GB with Qwen4 2 x 134,875, AMD 8 GB
  with Qwen4 3 x 137,845 (each showed 4 x 262,144 before). With 32 GB of RAM and four conversations asked on a 16 GB card, Ornith gets
  4 x 76K positions on AMD and 4 x 65K on NVIDIA (K is 1,024 positions), and Bolt 1 x 256K.
- On NVIDIA cards a 16 GB card with an 8-bit cache and the drafter is idle: the setup shows 139,264 positions of
  Inkling 2 Mini and the engine gives 145,793. Ministral 3 shows 91,536 positions on an idle 16 GB card, and the
  engine gives 93,955.
- On NVIDIA cards Ornith loads its weights in one block instead of hundreds of small ones, which frees about 290 MiB of
  graphics memory (329 to 39 MiB taken outside the engine's buffers). At each start the engine measures what the driver
  takes beside its buffers and counts it at the next start.
- The setup shows the context the engine will really give, not an estimate of its own, and plans a Mac from the memory
  its GPU can really use. On a Mac with 16 GB it offers Ministral 3 14B for knowledge (37,013 positions) instead of a
  model that would not start. On Macs with 18 GB the setup recommends Ministral 3 with 57,468 tokens instead of
  Inkling 2 Mini, because Inkling leaves too little graphics memory beside other programs and answers could become
  several times slower. 24 GB: Ministral 3 with 108,444; 32 GB: Ministral 3 with 177,879, Ornith with 139,264, Qwen4
  with 149,504, Bolt and Inkling with 262,144; the four models measured on a 32 GB Mac started without a warning of the
  engine. The setup leaves the top of what an idle desktop holds in graphics memory (0.57 GB) free.
- While a displaced chat is written to the SSD, other requests keep being answered.
- On a Mac, stopping a question frees the engine at once: the next small answer comes after 2.7 s instead of 7.5 s (Inkling 2 Mini).
- A busy engine is no longer reported as stopped in the app, `tona update`, `tona ocr` and `tona transcribe`; the app
  says "Busy". `tona status` and the launcher show a busy server on a Mac as running; before, the launcher could start
  a second server.

### Fixed

- The thinking limit now ends at the same token with and without a draft model. With one, it
  could run up to 8 tokens over.
- Ornith on NVIDIA cards no longer stops with a memory fault on a prompt longer than 16,384 tokens as its first request.
- The setup page shows the graphics memory other programs use on NVIDIA cards instead of "in use: not known".
- Radeon RX 7000 and PRO W7000/V710 cards: when the engine checks several predicted tokens in one step, the attention
  now gives exactly the numbers of single steps (checked on a Radeon PRO V710).
- On Windows, `tona ocr` on a PDF failed with "cannot start tona-parse: error 203" from 1.0.0-rc.1 to rc.8; the
  confined reader process now gets what it needs. The app was not affected.
- The server ends when its supervisor ends without a stop, and a crashed server restarts on macOS and Windows and
  stops gracefully on Windows.
- The audio readers decode ALAC files that end a frame with silence; before, such files failed on every platform.
- Ministral thinking blocks come back as reasoning, not as answer text; a tool call written inside a thinking block is
  recognized.
- The app no longer converts audio with ffmpeg on Linux and confines `heif-convert`.
- Macs: Qwen4 with a long prompt no longer fails when macOS cancels a command buffer.
- A request you cancel during a long prompt stops at its next chunk on every backend, and the server notices a closed
  connection within half a second. The next request then waits much less: Inkling 2 Mini with a 59,585-token prompt on
  an RTX 5060 Ti, client gone after 5 s: 0.66 s instead of 40.2 s (with its drafter); Ornith with 60,585 tokens: 0.35 s; on an RX 9060 XT
  with its drafter, 30,146 tokens, client gone after 2 s: 1.7 s instead of 14.2 s. On Windows with a Radeon card the
  next request is answered 1.9 to 2.1 s later (0.8 s on an idle server).
- Windows with a Radeon card reads the start of a long prompt faster when the model file is not in the cache: 3.9 to
  9.2 s instead of 51 to 82 s for prompts of about 4,000 tokens of Qwen4.

## [1.0.0-rc.8] - 2026-12-22

Eighth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.8`). It contains everything listed under
1.0.0-rc.7 and earlier, plus these changes:

### Changed

- Settings in `tona` are three questions: how much room Tona gets next to your other programs, what closing the window
  does, and how other programs connect (address and API key). Memory limits, the longest chat, thinking, saved chats,
  the port and keeping the graphics card awake sit under Advanced, all automatic by default. A saved change that needs
  a restart restarts the server as soon as it is idle.
- The Agents tab of `tona` is gone; start an agent with `tona claude <folder>`, `tona pi <folder>`, `tona opencode` or
  `tona junie`. The tabs are 1 Start, 2 Models, 3 Settings.
- Setup names its last steps plainly: "Save your settings" and "Install the background service".

### Fixed

- Inkling 2 Mini on a 16 GB card no longer starts with a context of a few thousand tokens when other programs hold
  graphics memory: it moves part of its experts to main memory and keeps a context a coding agent can use (about 75,000
  tokens or more; decode about 10% slower in that layout). The server log names the context it got.
- Setup keeps the document reader ticked when you switch a task off and on, go back a page, or resume an unfinished
  setup; only your own untick leaves it out.

## [1.0.0-rc.7] - 2026-12-21

Seventh release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.7`). It contains everything listed under
1.0.0-rc.6 and earlier, plus these changes:

### Added

- Reading scanned documents: setup offers MinerU 2.5 Pro as the row "Read scanned documents". `tona ocr <file>` turns
  PDF pages and images into Markdown, the server reads pages through `POST /v1/ocr`, and the app reads scanned pages of
  a document with it. A table that continues on the next page comes back as one table.
- `tona models rm` removes a model from disk.
- `tona app url` prints the app sign-in link at any time, and `tona app --print-url` prints it at the start also
  without a terminal, such as under a service.
- App: search finds todos and opens them in the Todos view.

### Changed

- App: every view has its own address (`#/chat/<id>`, `#/notes`, `#/documents`, ...). Back stays in the app, a reload
  keeps the view, and a link opens it.
- App: open tabs follow each other, so a chat or note made in one tab shows in the others without a reload.
- App: an open tab stays signed in when tona-app restarts, and shows one plain banner while the app is down. A new
  token (`--new-token`), sign-out and "sign out everywhere" end the stored sign-ins.
- App: search finds words with one wrong, missing, extra or swapped letter, matches the German spellings with ss, ae, oe
  and ue, and shows snippets without Markdown marks. The search field above the notes list matches the words inside pages.
- App: the Documents card names the reason a document needs attention, and the file picker offers only the types that
  can be read.
- Setup: one first-run selection for `--yes` and the pages (the recommended coding model, audio to text with speaker
  labels, knowledge off). The first page has an optional Knowledge row. `q` before the installation exits with 1 and
  says that nothing was installed, and the desktop launcher is a row you can untick.
- Setup: every disk need reads the same way ("need 33.6 GB (download 28.6 GB + buffer 5.0 GB), free 25.0 GB"), and the
  size of a model includes its small helper model everywhere.
- Setup: the Machine and no-card pages say what was checked and what to do; on Windows the cores are counted without
  the hardware threads.
- Setup: help and the footers name the keys of the page you are on, and the model page says when a small terminal cuts
  the tables.
- Setup: the Licenses page asks "Accept these terms and install?", and when the terms cannot be fetched it names the way
  on (press Esc and untick the model).
- Setup: a second run says which version is installed and starts from what is installed; the Advanced page names the
  small helper model instead of its internal name.
- Setup: the choices after a failed download depend on why it failed (network, full disk, no permission, gated model,
  wrong checksum) and offer only what can work.
- `tona`: a model has one name everywhere, as "Name (id)", and `tona use inkling` takes the same names as
  `tona setup --models`. Sizes include the helper model and have one decimal.
- `tona`: `tona use` and `tona config set agents|context` say whether the server started again; `tona models --json`
  adds `fits` and `partial_bytes`.
- `tona update` names a release that was rolled back, offers it again only with `tona update --again`, and a second
  `--rollback` no longer goes forward.

- Speech: the audio models run on the blocked AVX-512 matrix kernel; Parakeet needs 8.9% less time per audio second
  with identical output.
- Setup: Options > Directory is the field for the models folder, the details of a model say why it is recommended, and
  the last page shows only the commands that apply to this install.
- Setup: each model is estimated with its own limits, and on Linux setup asks before it starts the phone app helper at
  every login.
- `tona`: the first start recommends a model that fits and resumes a stopped download; the Models page and
  `tona models` say what is on disk and what fits; the Settings page takes numbers as numbers and asks before it drops
  changes.
- App: texts from the server follow the chosen language, code blocks are relabeled when the language changes, a
  document chat is named after its document, and a chat sends only the tools the workspace can use.
- App: the key file and `tona.conf` are read from the install folder first, the folder the installer uses.

### Fixed

- App: a large text file with one long line no longer keeps the CPU busy; the document says how much of it search
  covers.
- `tona doctor` compares the graphics memory limit with what the card has free, names out-of-range values of a
  hand-edited settings file, and says "no limit set", "none installed" or "not needed" instead of "ok" about nothing.
- `tona`: the start page shows one slot figure, lists recent requests with the right agent and project, and reports a
  failed update check in plain words.
- `tona`: the Agents page shows which agents are installed and says so in place instead of leaving for a failing
  command.
- `tona`: the port changes only when the start on it works; a failed start leaves `tona.conf` as it was.
- `tona start` always reports the error line of a server that fails right after the start.
- `tona transcribe` names unknown options, models and languages plainly.
- `tona transcribe` keeps the speech after a change of language in one recording.
- Chats with tools reach the model as one text again, so a word next to a tool tag is no longer split into extra
  tokens.
- The server starts when only a document model or only a speech model is installed.
- `tona start` no longer takes a running server for gone while the server rewrites its pid file.
- A host that stalls under load no longer ends a generation with no message.
- Ctrl+C stops a model download cleanly and says that the partial file stays for the next run.
- `tona uninstall` leaves no lock file and ends the programs of its installation.
- Setup names the reason when the settings file, the policy file or the user PATH cannot be written, says what a
  missing release means, and shows progress while it checks a download.
- `tona` names the system's reason when it cannot write an agent configuration.
- Notes: a folder name that differs from an existing one only in upper and lower case or in Unicode form is refused on
  every system.
- App: the header, footer and text boxes of a DOCX file are read once, not twice.

## [1.0.0-rc.6] - 2026-12-19

Sixth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.6`). 1.0.0-rc.5 was built but not published;
this candidate contains everything listed under 1.0.0-rc.5 and earlier, plus this change:

### Changed

- Lookback keeps the summaries and the ledger of a session without an age limit, so a coding session resumed after
  months continues with them. The cache stays within 20 MB (the least recently written sessions go first), and
  `tona cache clear` deletes it.

## [1.0.0-rc.5] - 2026-12-19

Fifth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.5`). It contains everything listed under
1.0.0-rc.4 and earlier, plus these changes:

### Changed

- Setup ticks audio to text and speaker labels from the start, and keeps the update check ticked until you turn it off.
- A second setup starts from the choices of the first and says when the last one did not finish. When a step fails,
  the settings stay as they were.
- On a Mac, setup keeps no graphics memory limit, because the server reads none there.

### Fixed

- Setup: a port counts as free when nothing listens on it; the free space is read again while a page says there is
  too little; the last page fits 24 rows, says whether the server runs, and says that a running server keeps its
  settings until `tona restart`. Ctrl+C, q and Esc do what the footer says.
- Setup says why a headless run stops, names the models it keeps, and gives advice that fits the failed step.
- `tona` starts on the configured port first, follows a port changed while the server is down, and names why a start
  failed in `tona status` and `tona start`. Every command has its own help (`tona help <command>`), and `--help` or an
  unknown argument never starts or stops anything.
- `tona`: the Models and Settings pages and their dialogs say what happens, propose values that can be saved, and Esc
  during a model switch says that the old model loads again.
- App: an unsent text stays with its chat, the model menu lists chat models only, each answer ends in one final state,
  and the banner follows the engine. With thinking off, no "Thought for" line and no empty canvas step appear.
- App documents: a document is filed under a folder that its text or your folders support, never under a number or an
  empty name; the sender comes from the document's own text; a question about a document shows only the question.
- Server: speaker labels show in the text format of a transcription, with word times; a wrong key on the OpenAI routes
  gets an OpenAI-shaped error.
- A model with a draft helper starts again; it stopped with "DFlash: target_layers entry out of range".
- `tona update` on a release candidate reports no error when there is no stable release yet.

## [1.0.0-rc.4] - 2026-12-18

Fourth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.4`). It contains everything listed under
1.0.0-rc.3 and earlier, plus these changes:

### Changed

- Setup recommends the best model for each language you choose (fewest test errors, weighed with speed and room on
  your PC) and shows one table per task with the Tona test result of every language. The `C / C++` coding choice is
  gone until a test exists.
- Setup, the app and `tona` show each model's real name with family and version (for example Qwen3.8 Flash Next Coder
  instead of Coder); the old short names still work in commands.
- The licence page of setup shows the links to the terms and one question, not the full text.

### Fixed

- Setup installs the release it belongs to; it stopped with "HTTP 404" on the first step for a release candidate. A
  failed download names the address.
- An old settings file with a 0 GB memory limit no longer stops setup; the limit counts as not set.
- When setup stops, the reason and the next step stay on screen, and the log view wraps long lines instead of cutting
  them.
- Setup and `tona` screens: every key in the footer works, help lists every key, nothing is cut mid-word at 80
  columns, errors name the failed step and what to do next, and no screen shows internal model ids or file names.

## [1.0.0-rc.3] - 2026-12-17

Third release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.3`). 1.0.0-rc.2 was built but not published,
because the local check build of the Linux document reader did not match; this candidate contains everything listed
under 1.0.0-rc.2 and 1.0.0-rc.1, plus this fix:

### Fixed

- The release build of the document reader is reproducible again, so every Linux release can be checked by rebuilding it.

## [1.0.0-rc.2] - 2026-12-17

Second release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.2`). The release build of 1.0.0-rc.1 stopped
before it was published; this candidate contains everything listed under 1.0.0-rc.1, plus these fixes:

### Fixed

- macOS: the install script accepts Tona's signed programs (the signature check failed on every Mac).
- Linux with NVIDIA graphics: the release package builds again.

## [1.0.0-rc.1] - 2026-12-16

Release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.1`). It contains everything listed under 1.0.0 below,
plus these fixes:

### Fixed

- Windows with AMD graphics: answers are fast again (about 28 to 37 tokens per second instead of 1 to 3 on a Radeon PRO
  V710).
- Windows: PDF and Office documents can be read again (the document reader failed to start).
- App: leaving a note with unsaved changes asks whether to save, also on reload or when the tab closes.
- App: a document that could not be read is reported as such in the chat.
- Many smaller fixes in the engine, the app, the installer and `tona` from the pre-release code audit.

## [1.0.0] - 2026-12-11

### Added

- **Seven LLM launch models across AMD HIP, NVIDIA CUDA, and Apple Metal:**
  - **Inkling 2 Mini** (11.9 GB, DSpark speculative drafter): top coding and agent tool-calling model (64/78 coding, 32/32 tool calls), runs from 8 GB VRAM via zero-copy MoE offload and Metal Split-K attention.
  - **Ornith 1.5 35B-A3B** (21.7 GB, built-in MTP drafter): fastest decode (up to 494 tok/s on RTX 5090), multilingual knowledge and web search, runs from 8 GB VRAM.
  - **Qwen4 35B-A3B** (34.9 GB, MTP drafter, 1M context, Apache-2.0): top 5-language knowledge (90.2% across DE/EN/FR/ES/IT) and C#/TS/Rust coding, runs from 8 GB VRAM + 64 GB RAM, 12-32 GB GPUs + 32 GB RAM, or 32 GB Macs.
  - **Qwen Coder** (62.5 GB, MTP / DFlash2 drafter and vision): large coding model for 64 GB RAM PCs.
  - **Ministral 3 14B Instruct** (8.2 GB, Apache-2.0): compact multilingual assistant fitting completely inside 12 GB VRAM or a 16 GB Mac.
  - **Nemotron 3.5 Bolt 74B** (23.0 GB, LiLiCorr drafter): multilingual knowledge (#1 Italian at 90.9%) and instruction following (96.0%), runs from 8 GB VRAM.
  - **Bienenelfe 1.1 (`IQ2_XS`)** (21.3 GB, Apache-2.0): German and English assistant with 99.0% web search accuracy, runs from 8 GB VRAM + 64 GB RAM, 12-32 GB GPUs + 32 GB RAM, or 32 GB Macs.
- **Native offline audio and local OCR:**
  - Speech-to-text and speaker diarization (`tona transcribe`, `/v1/audio/transcriptions`) running **Parakeet Ultra** (0.7 GB, 57x real-time on CPU, CC-BY-4.0), **Cohere Transcribe 2.0** (2.4 GB, 2.56% DE / 3.54% EN WER, Apache-2.0), and **Nemotron-3-Diarization** (109 MB, OpenMDW-1.1) with zero `ffmpeg` or `libtranscribe` dependencies.
  - Local document and image OCR (`tona ocr` and `tona-app` scanned-page OCR) using **Granite Docling V2** (500M / 2B, Apache-2.0) with DocLang XML and OTSL table extraction.
- **Platform GPU backends and roofline optimizations:**
  - **AMD HIP (`gfx1101`, `gfx1200`, `gfx1201`) on Linux and Windows (`windows-x86_64-hip-*`):** Waves A-D prefill and decode kernels (WMMA attention, LDS IQ LUTs, zero-drain async MoE routing, compact Q8_0 routers, GPU-direct bypass, NVFP4 `Raw<40>` matvec, and WMMA FP16 LiLiCorr scorer).
  - **NVIDIA CUDA (`sm_80+`) on Linux and Windows:** FP8 E4M3 prefill, `IQ1_M` support, batched Bienenelfe 1.1 prefill/GQA-12/CUDA Graph, and Ministral 3 GQA-4/FP8 kernels (up to 47.8x faster Bienenelfe 1.1 prefill on RTX 4090).
  - **Apple Silicon Metal:** superblock-coalesced matvec, 4-simdgroup FP16 prefill GEMM, GQA-4 FlashAttention-2, DeltaNet chunked prefill, `IQ1_M` / `IQ*` vectorized matvec, and `MTLDispatchTypeConcurrent` encoding across all seven LLM architectures.
- **Symmetric multilingual quality benchmark (`bench/quality/`):** 550 paired DE/EN/FR/ES/IT items across knowledge (300), math (100), web-search calibration and hallucination traps (100), and instruction following (50).
- **Continuous hardware fit and 2-step setup wizard (`tona setup`):** sizes models continuously to actual GPU VRAM and system RAM (from 8 GB / 12 GB GPUs and 16 GB Macs up to 32 GB+ GPUs and 64 GB+ workstations), with two pre-filled steps (Languages & Coding, Recommended with all models inline) plus Options behind `o` (automatically skipping the hardware screen when GPU and driver checks pass).
- **One-line install per OS and WSL2 (experimental):** `install.sh` for Linux (AMD Radeon, NVIDIA GeForce, and `--wsl` for WSL2) and Apple silicon macOS, plus `install.ps1` for Windows 11 (NVIDIA CUDA and AMD Radeon HIP `windows-x86_64-hip-*`), shipped inside each signed release.
- **OpenAI, Anthropic, and Tona APIs, coding agents, and local workspace:**
  - OpenAI (`/v1/chat/completions`, `/v1/audio/transcriptions`), Anthropic (`/v1/messages`), and versioned Tona (`/tona/v1/*`) endpoints on `http://127.0.0.1:8662`, Lookback v2 background context compaction, `tona api` quick-start, and launchers for `tona claude`, `tona opencode`, `tona junie`, and `tona pi`.
  - Local workspace `tona-app` (chat, Canvas widgets, Markdown notes, interactive Knowledge Graph, approved web search, encrypted local/S3/WebDAV/SFTP backups, folder-first Documents workspace, spreadsheets and charts), sandboxed document parser `tona-parse` with pinned PDFium, and background scheduler/notification daemon `tona-agent`.
  - Native **iOS/iPadOS and Android companion apps** (`mobile-v*`) with QR device pairing, offline-first sync for notes and todos, voice dictation, camera document scanning, and LAN or HTTPS access to `tona-app`.
- **Shell tab completions and package-manager generators:** `tona completions bash|zsh|fish|powershell`, plus `scripts/release-packaging.py` for Homebrew Tap formulas and WinGet manifests from release `SHA256SUMS`.
- **Stepped Dynamic KV, single-pass async caching, and desktop memory protection:** lower idle VRAM footprint, faster cold starts, dynamic VRAM reserve, and Apple Metal unified-memory arena governor.

### Security

- **Hardware-backed release signing:** offline minisign release keys (`release/main.pub`, backup `release/backup.pub`) on YubiKey 5 PIV Ed25519 hardware tokens (`scripts/release_sign_yubikey.py`).
- **Native OS code signing:** Apple Developer ID and notarization on macOS (`macos-arm64-*`), Authenticode via Microsoft Azure Artifact Signing on Windows (`windows-x86_64-*`, `windows-x86_64-cuda-*`, `windows-x86_64-hip-*`), and signed iOS/Android companion releases (`mobile-v*`).
- **SBOM, build provenance, and MitM documentation:** deterministic SPDX 2.3 SBOMs (`tona-sbom.spdx.json` and `tona-mobile-v<version>-sbom.spdx.json`) with GitHub build and SBOM attestations, plus full defense matrix and 3-command verification instructions in `SECURITY.md` and `CODE_SIGNING_POLICY.md`.

### Changed

- Switched default Bienenelfe 1.1 recommendation from `Q4_K_M` (45.5 GB) to `IQ2_XS` (21.3 GB) based on symmetric multilingual quality evaluation (2.1x less memory, 1.9x faster, within 2.7 pp of `Q4_K_M`).
- Persisted the installed server platform in `state.json` so `tona update` and `tona --version` follow the active GPU backend.
- Rewrote user-facing documentation in plain US English and aligned model and platform tables to v1.0.0.
- Linux release builds run inside a pinned Ubuntu 24.04 container (`glibc 2.39`, `g++-14`) with reproducible static OpenSSL 3.5.10 matching `scripts/release-verify-build.sh` (with rootless Podman SELinux compatibility).

## [0.1.0] - 2026-11-27

### Added

- `tona` asks on its first start (and again with `tona setup`): it detects your hardware, asks what you want to do
  and in which programming languages, recommends one model per task with its measured speed, strengths and limits,
  downloads it and sets up the server (a systemd user unit on Linux, launchd on macOS). Autostart is off unless you
  choose it.
- After the installation the setup asks two things, each an explicit tick: add `~/.local/bin` to your PATH (a marked
  block in your shell profile, removed again by `tona uninstall`) and check for updates once a day.
- `tona`, the control centre: running conversations with decode and prefill rate, memory, last requests, server
  start and stop, and a launcher for coding agents (Claude Code, OpenCode, Junie, Pi) that talk to the local server.
- `tona` is the one program you download: setup, control centre, commands without a screen, the coding agents, the
  background server, `tona update` and `tona uninstall`; it needs neither bash nor `jq`.
- `tona-server`: OpenAI- and Anthropic-compatible API on `127.0.0.1:8662`, optional API key.
- Three models on the PC: Coder (Qwen3.8-Flash-Next, IQ1_M) for coding agents, Ornith 1.5 35B-A3B (Q4_K_M) for
  coding, strong in Rust, and Nemotron 3.5 Bolt 74B-A9B (2-bit) for knowledge and research. Numbers and limits:
  README and `BENCHMARKS.md`.
- Updates you switch on yourself: `tona` checks for a new release (two small files, no identifier) and installs
  it only after you confirm. Every release is signed with minisign and carries build attestations.
- Experimental: macOS 15 or newer on Apple silicon (Metal). The release carries prebuilt `tona-server`,
  `tona` and the Metal kernels as `macos-arm64-*` files; `tona` installs them into `~/.local/share/tona`
  (`tona start`, `tona stop`, `tona update`, optional autostart at login). On the Mac the setup offers the Coder
  with one agent and 32K context. Not part of the Mac release yet: notarization (a browser download needs one
  command, see `docs/use/macos.md`).

### Security

- Releases are installable only with a valid minisign signature of `manifest.json` (published as
  `manifest.json.minisig`); the installer and `tona` check it against keys compiled into the program, then size
  and SHA-256 of every file. Release key ID 8023179EE8B21737 (`release/main.pub`), backup key ID
  DDEC9F11E653337D (`release/backup.pub`). How to check by hand: `docs/maintain/release.md`.
- Model files are checked against pinned SHA-256 values; a wrong file never gets its final name.

### Known limits

- Supported: AMD Radeon RX 9060 XT (16 GB) with 64 GB of DDR5 on Linux. Apple silicon with macOS 15 or newer is
  experimental (see above): Coder only, one agent. Other hardware is not supported yet.
- Not built yet, no date promised: reading documents and images, audio to text, reading aloud, image generation.

[Unreleased]: https://github.com/tobias-nawa/tona/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/tobias-nawa/tona/compare/v0.1.0...v1.0.0
[0.1.0]: https://github.com/tobias-nawa/tona/releases/tag/v0.1.0
