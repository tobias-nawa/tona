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

## [1.0.0-rc.11] - 2027-01-01

Eleventh release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.11`).

### Added

- Out-of-the-box image reading for all six multimodal models (`Inkling 2 Mini`, `Ornith 1.5 35B`, `Qwen4 35B`,
  `Ministral 3 14B`, `Nemotron 3.5 Bolt 74B`, and `Qwen3.8 Flash Next Coder`) across AMD HIP, NVIDIA CUDA, Apple
  Metal, and CPU:
  - `tona setup` and `tona models get` automatically download and verify the companion vision tower (`mmproj`) alongside
    each model and wire it into `models-catalog.json`.
  - Added full `inkling2v`, `pixtral`, and `nemotron_omni` vision towers plus mixed `Q8_0`+`F16` tower support for
    `Qwen4 35B`, native Metal `qwen3vl_merger` GPU vision encoding, and `set_image_rows` across HIP, CUDA, Metal, and
    CPU.
- Multi-model switching in `tona claude`: passes all installed chat models via `--settings` `availableModels` so `/model`
  can hot-swap models directly on the running local server.
- Native desktop tray icon for `tona app` on Linux (StatusNotifierItem via D-Bus), macOS (menu bar item), and Windows
  (system tray icon) to bring the window to the front or quit cleanly.
- Automatic server stop when closing the `tona app` window if no coding agent (`tona claude`, `opencode`, `junie`, `pi`)
  or active API request is running (unless `close` is set to `keep`).
- Platform parity (`#1638`): unified `kv_pool_stats` across all 15 HIP, CUDA, and Metal chat backends, desktop VRAM
  parking (`vram_tick` / `take_park_request`) on HIP Inkling and Ministral 3, lazy slot deactivation on Metal, and
  `pass_costs` parity on Ministral 3.

### Changed

- Project memory is now on by default for projects (`tona memory off`, `tona memory off --all`, and `[tona:no-memory]`
  in the first message opt out), expanded from 5 to 16 phrase-table languages, proposes `noted` rules from repeated
  corrections (`#1640`), and uses local `Qwen3-Embedding-0.6B` on CPU when installed for paraphrase updates,
  whole-sentence forget, and cross-lingual recall (`TONA_MEMORY_EMBED=0` opts out).
- Streamlined the installer (`Knowledge (optional - for app usage)`, removed redundant uninstall notes on the Finish
  screen, simplified the Ready screen to `tona`, `tona app`, and coding agents).
- Redesigned `tona` Control Center screens:
  - `1 Start`: clear idle status (`Ready - no active requests` / `Server is stopped.`), binary GiB VRAM display clamped
    to total, `Chats` instead of `Slots`, removed `priority` and `KV pool` jargon, and quiet background update checks.
  - `2 Models`: groups the active and installed models at the top above an `Available to download` divider.
  - Slimmed all confirmation and close dialogs to one short sentence and a single action bar.
- Replaced the web search approval checkbox in the web app with a three-option permission dropdown (`Allow this time`,
  `Always allow`, `Never allow` in English and German) with persistent opt-out and a re-enable control in Sources.
- Localized inline tool activity lines (`Searched the web`, `Fetched`, and related tool summaries) in German.
- Replaced internal `"vision tower"` error text with plain `"This model cannot read images."`.

### Fixed

- Updated Go, npm, Python, pre-commit, and GitHub Actions dependencies (`golang.org/x/crypto`, `typescript`,
  `minimatch`, `js-yaml`, `clang-tidy`, `pyyaml`, `lizard`, `ruff-pre-commit`, `shellcheck-py`, `codeql-action`).
- Fixed a hardcoded `2027-01-01` date in an app server unit test and updated `docs/maintain/release.md` to document
  automatic `seq` computation in `scripts/release-sign.sh`.
- Added zero-dependency static-analysis gates (`dead-code`, `error-handling`, `duplication`), cleaned up unreferenced
  C++, Go, and WebUI helpers, removed duplicated Go sync and mDNS socket option code, and converted silent Python
  `except: pass` blocks in tooling to `contextlib.suppress`.

## [1.0.0-rc.10] - 2026-12-31

Tenth release candidate for 1.0.0, for testers (`TONA_VERSION=v1.0.0-rc.10`). Includes everything under 1.0.0-rc.8 and
1.0.0-rc.9 (unsigned) and earlier, plus:

### Added

- Images in chat on NVIDIA cards: Ornith, Coder and Bolt accept pictures through `--mmproj` as on AMD, with the
  speculative drafter on. The image tower uses prompt-processing scratch memory, keeping expert slots intact for
  text-only chats (or reserving about 334 MB when scratch is smaller).
- `logprobs` and `top_logprobs` on `/v1/chat/completions` (zero overhead when off).
- The chat shows context usage and decode speed under each answer ("13.2K of 131.1K tokens of context · 62 tokens per
  second").
- `tona doctor --answers` runs five quick checks against the loaded model (tool call, JSON schema, number, text fact,
  form) in under a minute.
- The app notes when an answer stopped early ("The answer reached its length limit." or "The answer was ended because
  it kept repeating itself.", persisted across reloads; engine emits `tona_stop: "loop"`).
- Project memory (off by default): `tona memory on` carries lasting project rules and decisions into new chats of that
  folder (`tona memory list|on|off|add|delete|sure|adopt`, `[tona:no-memory]` for clean helper chats), with a matching
  page in the app.
- Lookback improvements: chunked summaries that survive cancelled idle jobs, multilingual keyword recall, a decision
  ledger (40 of 40 distant decisions recalled in a 200-decision test on Inkling 2 Mini, RTX 5060 Ti, 32K window),
  batched prompt rewrites, client context-limit detection, in-turn compaction, and ~3x lower CPU compaction cost (42.2
  to 14.7 s across 46 sessions). Pasted texts stay whole when they fit and are recalled verbatim when larger (20 of 20
  single questions and 21 of 21 multi-text questions on a 253K-token paste in a 131K window, Ornith, RX 9060 XT).
  Multilingual fallback search terms aid cross-language recall, and looping 35B summaries retry cleanly.
- Repetition loop guard stops degenerate repeats automatically after 4,096 tokens plus the longest prompt repeat
  without buffering streamed output (`TONA_LOOP_GUARD=off` disables it).
- Faster prompt processing across backends (same tokens): Ornith on NVIDIA (128K in 86 s vs. 160 s; 32K in 15.0 s vs.
  22.5 s), Ministral 3 on NVIDIA (90K in 104 s vs. 129 s; 32K in 22.9 s vs. 26.1 s), Ornith on AMD (-2.6% at 32K, -2.2%
  at 128K), Ministral 3 on Mac (-18 to -19% at 47K on M1 Max, 99.8-99.9% identical next tokens), and Inkling 2 Mini
  with host-resident experts (20,905 tokens in 15.6-15.8 s vs. 40.7-41.1 s on 16 GB cards with 4 GB held).
- Faster SSD chat resume on NVIDIA cards (Inkling 2 Mini 27K tokens in 2.03 s vs. 17.13 s; Ornith 35K in 1.74 s vs.
  38.49 s, bit-exact) and piece-wise SSD saves on AMD and NVIDIA under tight memory (8.4K prompt resumes in 0.4 s vs.
  4.3 s on AMD).
- Graceful shutdown saves active GPU and RAM chats to SSD (newest first, up to ~17 s; second signal exits immediately)
  so restarts resume in 0.4-0.7 s on AMD (8.4K-10.9K tokens) and 79-252 ms on Mac (8.1K-9.8K tokens). Displaced chats
  also spill to SSD (15K tokens on 32 GB Mac resume in 193 ms vs. 125.9 s).
- On Mac, stopping a long Ministral 3 prompt (33K tokens) serves the next request in 1.3 s vs. 7.3 s.
- Sampling: `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `min_p`, `logit_bias`, `X-Tona-Ignored-Fields`
  header, and `output_config.format` JSON schema mapping.
- Audio formats: WebM/Opus, AIFF, CAF, and ALAC in M4A on all platforms, plus AAC (M4A/ADTS) via a confined decoder
  process on Linux and Windows (with browser fallback in the app).
- Compact KV caches for longer contexts: 4-bit KV on AMD and Mac for Inkling 2 Mini (8-bit default on NVIDIA;
  `TONA_KV_FORMAT=int4|int8`), and 8-bit K / 4-bit V on AMD and NVIDIA for Ministral 3 (92,892 vs. 72,250 positions on
  idle RX 9060 XT; 90,306 vs. 71,092 on idle 16 GB NVIDIA; 120/120 and 40/40 needle recall at 60K; `TONA_KV_FORMAT=f16`
  reverts). Ornith, Coder and Bolt keep KV in host RAM on NVIDIA as on AMD.
- Frequency-ordered expert placement on AMD and NVIDIA keeps the hottest experts in VRAM under memory pressure: on
  RX 9060 XT (+1.66 GiB used) Inkling 2 Mini auto context grows from 159K to 230K; on 16 GB NVIDIA (+4 GiB used)
  Inkling 2 Mini decode rises from 25.3 to 33.1 tok/s (+31%).
- Unified memory and context planning on AMD and NVIDIA: auto context follows a 10% decode-budget rule, setup reports
  matching contexts, host-RAM pinned experts honor reserves and limits (16.0 vs. 12.6 GB on 32 GB balanced), and Macs
  grow Inkling 2 Mini and Qwen4 caches incrementally (86K peak wired memory 20.5 vs. 23.3 GB).
- Chunked Mamba-2 scans speed up Bolt 20K prefill on NVIDIA by 6.7% (4.1-9.2%, identical log-likelihood).
- On NVIDIA, Ornith, Qwen4 and Coder drafters match the main cache format (1,152 vs. 2,048 B/pos at 8-bit) and preserve
  drafter state across chat switches.
- GPU OCR by default on AMD and NVIDIA: borrows VRAM from the chat model, yields when chat needs the card, and waits
  during model load instead of falling back to CPU.
- `tona-server` warns on unknown `TONA_*` environment variables (with closest match), `tona status` reports the active
  drafter and why none loaded if requested, and model status distinguishes missing, unproven and unknown per platform.

### Changed

- JSON response-format schemas preserve declared key order (e.g. `reasoning` before `answer`), and the app's
  `query_documents` tool no longer requires an unused `field` parameter for list or search modes.
- Deleting a chat in the app also removes its engine RAM/SSD cache, Lookback summaries, and auto-saved memories;
  `tona cache clear` and `POST /admin/forget` clear all stored conversations and orphaned files.
- `TONA_MINERU_THREADS` is renamed to `TONA_READER_THREADS` (old name removed).
- Setup plans context from real free VRAM/RAM (including other programs' VRAM on Windows) and stops writing a fixed
  VRAM limit (`tona config set vram_gb <GB>|auto` to override; old card-minus-1-GB limits migrate once). Setup refuses
  models that do not fit and keeps 8K-32K fits listed with a note.
- Inkling 2 Mini reserves output tokens when `max_tokens` is set with thinking off so replies do not end inside
  thinking (0 of 122 truncated vs. 8 before; `TONA_THINK_RESERVE=0` disables it).
- Macs default to FP16 KV cache (older cached chats recompute once); second Ornith/Bolt chats allocate and release
  memory on demand and keep drafter state across switches.
- Faster decode across platforms: Mac M1 Max Ministral 3 (+4.7% at 4K, +8.9% at 16K, +23% at 64K), Inkling 2 Mini
  without drafter (+15% at 64K), and Qwen4 68K prefill (204-244 s vs. 328-343 s); NVIDIA Inkling 2 Mini without
  drafter (+7% at 80K) and with host experts + drafter (45 vs. 34 tok/s, +31.6%); Windows AVX2 speech transcription
  (5.5 s audio in 2.6 s vs. 5.5 s).
- On AMD, Coder uses two-part 8-bit quantization for its small step (loss vs. 16-bit drops from 0.0071 to 0.0002 nat
  for ~1% step cost), and Inkling 2 Mini serves two concurrent chats from one shared cache.
- On NVIDIA, Ornith loads weights in a single block (~290 MiB less driver overhead) and measures driver overhead at
  startup for accurate next-start planning.
- Setup accounts for cache index and drafter overhead for multi-agent plans and Mac GPU budgets (recommending
  Ministral 3 on 16-18 GB Macs and accurate contexts on 24-32 GB Macs, reserving 0.57 GB for idle desktop VRAM).
- Displaced-chat SSD writes no longer block concurrent requests; stopping a request on Mac frees the engine promptly
  (2.7 s vs. 7.5 s on Inkling 2 Mini).
- Busy engines report "Busy" in the app and stay recognized as running in `tona status`, `tona update`, `tona ocr`,
  `tona transcribe`, and the Mac launcher.

### Fixed

- Thinking token limits now stop at the exact same token with and without a draft model (previously up to 8 tokens over).
- Ornith on NVIDIA no longer faults on a first prompt longer than 16,384 tokens, and setup shows real VRAM used by
  other programs on NVIDIA instead of "in use: not known".
- Radeon RX 7000 and PRO W7000/V710 multi-token verification attention now matches single-step values bit-for-bit.
- Windows `tona ocr` on PDFs no longer fails with "cannot start tona-parse: error 203".
- Server shutdown follows supervisor exit cleanly, restarts after crashes on macOS and Windows, and stops gracefully on
  Windows.
- Audio readers decode ALAC frames ending in silence, and the app drops Linux ffmpeg audio conversion while confining
  `heif-convert`.
- Ministral thinking blocks return as reasoning (not answer text) and tool calls inside thinking blocks are parsed.
- Macs no longer fail long Qwen4 prompts on cancelled command buffers.
- Cancelled long prompts abort at the next chunk on every backend (next request waits 0.35-1.7 s vs. 14-40 s across
  NVIDIA, AMD and Windows Radeon), and cold-cache Qwen4 prefill on Windows Radeon drops from 51-82 s to 3.9-9.2 s.
- Follow-up turns in the local browser app (main chat, notes, todos, knowledge, and document extraction) keep the
  engine's prompt cache instead of recomputing conversations from token 0.
- Server status and multi-model memory planning report real GPU VRAM on Linux NVIDIA (including systems with an
  integrated GPU), Windows, and macOS.
- Mobile global search finds and opens todos reliably across iOS and Android, pruning deleted or local-only items.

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
