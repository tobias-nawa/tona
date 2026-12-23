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

## [1.0.0-rc.9] - 2026-12-23

Ninth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.9`). It contains everything listed under
1.0.0-rc.8 (which was not signed) and earlier, plus these changes:

### Added

- Project memory (off by default): `tona memory on` keeps your lasting rules and decisions of a project and brings them
  into new chats of that project; `tona memory` lists, adds, deletes and switches it, and `[tona:no-memory]` starts a
  clean helper chat.
- The app has a page for project memory: switch it on per project, see what Tona kept, delete single entries or all of
  them. It says when Lookback is off.
- Lookback keeps long sessions going: it summarizes sections in chunks that survive a cancelled idle job, finds earlier
  sections by their words in any language, and keeps a ledger of your decisions. It changes the prompt only at a batch,
  learns the context limit of your client and compacts inside one very long turn.
- Sampling: presence, frequency and repetition penalty, `min_p` and `logit_bias`. The server lists the request fields it
  accepts without effect in the header `X-Tona-Ignored-Fields` on every route and maps `output_config.format` to a JSON
  schema.
- The audio readers decode WebM with Opus, AIFF, CAF and ALAC in M4A on every platform, and AAC (M4A and ADTS) on
  Linux with a system library and on Windows through Media Foundation; the unit tests on Windows and Linux decode the
  files and check the damaged and cut ones. The app decodes AAC in the browser when the engine cannot. On a Mac the unit test decodes M4A and AAC through AudioToolbox and survives cut and mutated files
  (`research/measurements/2026-12-23-mac-audio-containers.md`).
- The model status tells missing, unproven and unknown points apart, per platform.
- Inkling 2 Mini keeps its cache in 4 bit on AMD cards and on Macs; NVIDIA cards keep 8 bit by default, because the
  4 bit cache slows a decode pass on a long context by more than the 3% limit; `TONA_KV_FORMAT=int4` selects it there
  (`research/measurements/2026-12-23-cuda-kv-formats.md`). The loss of the
  4 bit cache stays inside 0.01 of the 8 bit one (`research/measurements/2026-12-23-kv4-packed.md`,
  `research/measurements/2026-12-23-mac-inkling-kv-int4.md`). DECIDE AT THE FREEZE (repeat with the drafter): On the Mac, decode at 4K and 16K is within 1.4% of 8 bit;
  longer prompts are not measured with 4 bit there. `TONA_KV_FORMAT=int8` brings the 8 bit cache back; a chat stored in
  the other format is computed again.
- On AMD cards the experts that the router picks most often stay in graphics memory when a card cannot hold all of
  them; before, the first ones by index stayed. On an RX 9060 XT (other programs held 1.66 GiB) the automatic context
  grows from 158,988 to 230,210 positions at the same speed within 2% (ms per pass 0.4% lower, decode 2.0% lower in
  tok/s).
  A separate check of the exact rule, which allows at most 2.9% decode against all experts resident: On an RX 9060 XT
  with 1.1 GiB used by other programs, Inkling 2 Mini chose 248,374 positions and took 1.8% more time per pass than
  with nearly all experts on the card (32.66 against 33.26 ms per pass, 2 to 8 prompts;
  `research/measurements/2026-12-23-hip-auto-context-proof.md`). At a requested 262,144 positions decode is 6.6%
  faster (`research/measurements/2026-12-23-expert-order.md`).
  The card can hold 262,144 positions when asked, and 165,000 with an 8 bit cache
  (`research/measurements/2026-12-23-hip-vram-accounting.md`).
- On NVIDIA cards that cannot hold all experts the same order makes Inkling 2 Mini answer 31% faster: decode goes from
  25.3 to 33.1 tok/s with 4 GiB of a 16 GB card in use (8 prompts, two starts per arm,
  `research/measurements/2026-12-23-expert-order.md`).
- Lookback notes: a later question gets the ledger items that fit it as a note before its message, and the note keeps
  its bytes until the next batch, so the prefix cache keeps hitting. The ledger shares one budget between the head, the
  guard block and the notes. In a card test with 200 synthetic decisions (Inkling 2 Mini on an RTX 5060 Ti, 32K window,
  without recall), all 40 of 40 questions about decisions far back in the chat are answered right with notes (the old
  build found 0 of 15 of the decisions beyond its cap; 38 of 40 with notes before the duplicate fix)
  (`research/measurements/2026-12-23-ledger-notes-card.md`).
- Shortening a long chat takes about a third of the CPU time: over 46 replay sessions the compaction work goes from
  42.2 to 14.7 s, and the prompts stay byte for byte the same (4,304 requests compared). The machine was not quiet, so
  the times are upper bounds (`research/measurements/2026-12-23-lookback-test-time.md`).
- Macs grow the cache of Inkling 2 Mini and Qwen4 in steps instead of holding the whole context from the start. At 16K
  context Inkling's decode and prefill are unchanged (decode 18.1 against 18.3 tok/s, prefill 272 against 273 tok/s; Qwen4
  is not measured); an 86K request of Inkling peaked at 20.5 GB of wired memory instead of 23.3 GB
  (`research/measurements/2026-12-23-mac-inkling-kvstep-16k-ab.md`).
- The audio readers decode ALAC files that end a frame with silence; before, such files failed on every platform.
- On AMD cards a chat that is stored on the SSD while the memory is tight is written in pieces whose size follows the
  measured cost per piece (before, the piece job was dropped for Inkling, Ornith and the Coder). An agent request with
  an 8.4K-token system part waits 0.3 s (RAM for the whole file) or 0.4 s (file read from the SSD) for its first token
  instead of 4.1 to 4.2 s (`research/measurements/2026-12-23-stash-fresh-pages.md`). CUDA and Mac are not proven yet.
- On NVIDIA cards, too, a chat is saved to the SSD in pieces when memory is short.
- A conversation survives a stop and a restart of the server: when it stops, Tona writes the conversation in graphics
  memory and the entries of the memory cache that are not on the SSD yet, newest first, for at most about 17 s (five
  sixths of the 20 s stop time), and a file is written only when that is cheaper than computing it again. A second stop
  signal ends the stop at once without saving (`docs/architecture/server-restart.md`). On AMD cards the first token after a restart takes 0.4 to 0.7 s instead of 2.7 to 6.1 s
  at 8,400 to 10,900 tokens (`research/measurements/2026-12-23-hip-stop-save.md`).
- When memory is short, a chat that another one displaces is kept on the SSD and comes back in 193 ms instead of being
  computed again (15,191 tokens on a Mac with 32 GB; before 125.9 s, and 1,793.7 s at 80K tokens;
  `research/measurements/2026-12-23-mac-displaced-chat-ssd.md`). On a Mac, a conversation also survives a stop and a
  restart: 8,392, 9,830 and 8,134 tokens come back from the SSD in 79, 106 and 252 ms with equal answers
  (`research/measurements/2026-12-23-mac-ssd-stop-restart.md`).

### Changed

- Deleting a chat in the app also deletes what the engine kept of it: copies on the SSD and in memory, Lookback
  summaries, and the notes Tona took from it on its own; notes you asked for stay. `tona cache clear` removes the stored
  conversations of all models, and `POST /admin/forget` does the same through the API for the whole server. Files from
  earlier versions that belong to no known chat are deleted at the first start.
- `TONA_MINERU_THREADS` is now `TONA_READER_THREADS`: a setting names its task, not a model. The old name is not read
  any more.

- Macs: Qwen4 reads a 68K prompt faster. First token of a 68K prompt: 328 to 343 s before, 204 to 244 s now
  (`research/measurements/2026-12-22-mac-qwen4-64k-prefill-stall.md`).
- Windows runs speech recognition on the CPU's vector units (AVX2) instead of plain code: 5.5 s of speech take 2.6 s
  instead of 5.5 s, with the same text (`research/measurements/2026-12-23-windows-speech-avx2.md`).
- DECIDE AT THE FREEZE (repeat with the drafter): Long chats decode faster on NVIDIA cards: Inkling 2 Mini at 80K context goes from 42.0 to 45.1 tok/s (7%), equal at
  16K (`research/measurements/2026-12-23-cuda-kv-template-int8-int4.md`).
- The setup on Windows counts the graphics memory that other programs use (all processes), so it plans the context from
  what is really free. On a Radeon PRO V710 with another program holding 4 GiB, a new process still sees 12.51 GiB free,
  while the Windows counter shows 4.23 GiB used; the engine plans from the counter: Inkling 2 Mini with its drafter gets
  115,500 positions instead of 224,703 and ends the load with 0.98 GiB free against the 1 GiB reserve
  (`research/measurements/2026-12-23-windows-hip-v710.md`). After a client leaves in the middle of a 30K prompt, the next
  request is answered 1.9 to 2.1 s later (0.8 s on an idle server).
- `tona status` and the launcher show a busy server on a Mac as running; before they said "not running" and the
  launcher could start a second server.
- Macs keep the K and V cache in FP16 by default; chats stored by older versions are computed again.
- Inkling 2 Mini keeps room for its answer: when you set a `max_tokens` limit and thinking is off, Inkling still starts
  thinking on its own, and thinking now ends in time for the answer. In a test of 122 questions, 8 replies ended without
  an answer before and none now. `TONA_THINK_RESERVE=0` switches it off.
- Macs: Ministral 3 decodes faster, because it uses the same Metal kernels as the other models (the kernels written only for it
  are gone). On an M1 Max (32 GB), decode at 4K context goes from 25.0 to 26.0 tok/s (+4.7%) and at 16K from 17.3 to
  18.8 tok/s (+8.9%)
  (`research/measurements/2026-12-23-mac-ministral-generic-mv-ab.md`).
- Setup plans the context from the memory the engine really has: the free graphics memory less the engine's own reserve,
  and for models that keep their cache in main memory the RAM above the pinned experts. It writes no graphics memory
  limit any more; set one with `tona config set vram_gb <GB>` and remove it with `tona config set vram_gb auto`. An
  older limit that only equalled the card size less 1 GB is dropped once, and setup says so.
- A model that does not fit a card is refused with the memory it needs; models with 8K to 32K of context stay in the
  list with a note.
- Ministral 3 keeps its cache in 8 bit (on AMD cards the keys in 8 bit and the values in 4 bit, K8V4), and Inkling 2 Mini
  does in 8 bit on NVIDIA cards, so the same card holds a longer context. On an RX 9060 XT with other programs holding 1.66 GiB
  the planned context for Ministral 3 goes from 65,081 to 83,676 positions; on an empty card from 72,250 to 92,892
  positions. Decode speed against 8 bit is between -0.1% and +5.7% (short prompts faster, 32K unchanged), and all 120 of
  120 needle questions are still answered at 60,000 tokens
  (`research/measurements/2026-12-23-ministral-k8v4-hip.md`). Answers differ slightly from before, because the cache
  holds fewer digits; `TONA_KV_FORMAT=f16` bring the old cache back. On NVIDIA cards
  Ornith, the Coder and Bolt place the cache in main memory like on AMD cards.
- Ministral 3 on NVIDIA cards keeps the keys in 8 bit and the values in 4 bit (K8V4) like on AMD cards: on an idle 16 GB
  card the engine holds 90,306 instead of 71,092 positions at the same speed, and all 40 of 40 needle questions are
  still answered at 60K (`research/measurements/2026-12-23-cuda-ministral-k8v4.md`).
- The Coder on AMD cards predicts code as well as with 16-bit weights in the part that was cut to 8 bit before, because
  two int8 planes carry it. DECIDE AT THE FREEZE (measurement file of fix/rc9-hc-two-plane and the per-model plane
  count): quality +0.0002 [-0.0052, +0.0054], about 1% more time per pass.
- A busy engine is no longer reported as stopped in the app, `tona update`, `tona ocr` and `tona transcribe`; the app
  says "Busy".

### Fixed

- On Windows, `tona ocr` on a PDF failed with "cannot start tona-parse: error 203" from 1.0.0-rc.1 to rc.8, because the
  confined reader process got no `LOCALAPPDATA`; it now gets one. The app was not affected.
- The server ends when its supervisor ends without a stop, and a crashed server restarts on macOS and Windows and stops
  gracefully on Windows.
- On Linux, AAC files are decoded in a separate, locked-down process, so a harmful file cannot reach the server.
- Ministral thinking blocks come back as reasoning, not as answer text; a tool call written inside a thinking block is
  recognized.
- The app no longer converts audio with ffmpeg on Linux and confines `heif-convert`.
- Macs: Qwen4 with a long prompt no longer fails when macOS cancels a command buffer.
- A request you cancel during a long prompt stops the prefill at its next chunk on every backend and the server logs one
  line, "stopped after N of M prompt tokens: the client left". The server also notices a closed connection within half a
  second while a prompt is computed. DECIDE AT THE FREEZE (NVIDIA numbers repeat with the drafter): On an NVIDIA RTX 5060 Ti, Inkling 2 Mini with a prompt of 59,585 tokens and a client
  that leaves after 5 s: the next answer comes after 0.66 s instead of 40.2 s; with Ornith and 60,585 tokens it comes
  after 1.24 s. On an AMD RX 9060 XT, Inkling 2 Mini with its drafter, 30,146 tokens and a client that leaves after 2 s waits 1.7 s
  instead of 14.2 s (`research/measurements/2026-12-23-prefill-abort.md`).
- Windows with a Radeon card reads the start of a long prompt faster when the model file is not in the cache: 3.9 to 9.2
  s instead of 51 to 82 s for prompts of about 4,000 tokens of Qwen4
  (`research/measurements/2026-12-22-windows-v710-prefill.md`).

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
