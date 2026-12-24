# tona-app

A local browser app for chatting with your Tona models, writing and linking Markdown notes, searching across chats and notes, and starting or stopping Tona, served locally from your own computer.

```sh
tona app                    # start on http://127.0.0.1:8667 in a native desktop window (falls back to the browser)
tona app --browser          # start and open in your web browser
tona app --no-open          # start headless without opening a window or browser
tona app --server-only --lan # headless LAN server: prints a single-use pairing URL and Unicode QR code
tona app url [--lan] [--qr] # print the sign-in link (and optional QR code) again
```

From a checkout, build with `just app` (or build and run directly with `just app-run`). The engine listens on `http://127.0.0.1:8662` (`tona start`); without it the chat says so and keeps your message.
Releases bundle `tona-app` next to `tona` and `tona-server` on Linux, macOS, and Windows. Start it with `tona app` or from the per-user `tona` desktop launcher installed by setup (Linux application menu, macOS `~/Applications/tona.app` and Spotlight, or Windows Start Menu); `tona uninstall` removes the launcher.

## What works

| Part | State |
|---|---|
| Chats | new, list, rename, delete; one JSON file per chat; mic dictation, audio recording transcription with optional speaker labels, and live model switching |
| Answers | streamed from the engine's `/v1/chat/completions`, 4-level thinking effort selector (`Off`, `Low`, `Medium`, `High`) persisted across reloads, thinking shown folded, Stop keeps the part written |
| Notes | page tree, links, backlinks, versions, undo, mic dictation in edit mode; works without the engine ([Notes](#notes)) |
| Search | one field for notes and chats ([Search](#search)) |
| Documents | upload PDF, Office/LibreOffice (`.docx`, `.pptx`, `.odt`, `.ods`, `.odp`, `.rtf`, `.epub`, `.eml`), structured data/e-invoices/code (`.txt`, `.md`, `.csv`, `.tsv`, `.xlsx`, `.json`, `.jsonl`, `.yaml`, `.toml`, `.ini`, `.html`, `.xml`, `.ics`, `.vcf`, source code), images/scans (`.png`, `.jpg`, `.webp`, `.gif` including animated contact sheets, `.bmp`, multi-page `.tiff`, `.svg`, `.heic`/`.avif`), and audio recordings (`.wav`, `.mp3`, `.m4a`, `.aac`, `.aiff`, `.caf`, `.flac`, `.ogg`, `.opus`, `.webm` with Opus; AAC on Linux needs the system `fdk-aac` library, see [media formats](../docs/use/media-formats.md)); folder-first workspace with `All documents`, `Deadlines`, `Needs attention`, `Folders`, `Reorganize`, version history, and per-document chat; works without the engine ([Documents](#documents)) |
| Sources | upload (button or drop), list with search and filters, detail, extracted Markdown text for Office/ODF/RTF/EPUB/EML, structured data/HTML/XML/SVG, spreadsheets (`.xlsx`/`.xlsm`/`.ods`/`.csv`/`.tsv`), and transcribed audio, delete as purge, forget after 90 days; works without the engine ([Sources](#sources)) |
| Web search | editable query approval card, automatic privacy guard against local notes and documents, unchanged result-link fetching, arbitrary URL approval, and citable web sources ([Web search](#web-search)) |
| Canvas | versioned widgets per chat (text, table, chart from spreadsheets, calculator, clock, image, audio, transcript, key points), chat functions, SVG/PNG chart export, insert into note, audio time marks ([Canvas](#canvas)) |
| Scheduled | one-off and recurring reminders, document deadlines, scheduled agent jobs with chat approval, 20-runs/day cap, run history, 1-click Undo, and persistent folder batch jobs with 3-sample preview ([Scheduled](#scheduled)) |
| Knowledge | persistent workspace knowledge graph (`knowledge.db`, `/api/knowledge`) across `Organizations`, `People`, `Systems & projects`, and `Decisions`, with `Graph` and `Index` views, topic chat, and `Rebuild`/`Export`/`Reset` ([Knowledge](#knowledge)) |
| Project memory | the lasting rules, decisions, facts, and dead ends of a coding project, kept by the engine and shown per project; entries are newest first with the chat they came from, a noted entry can be made firm, delete with undo, and a preview of what a new chat starts with ([Project memory](#project-memory)) |
| Engine | Start in the chat banner, Start and Stop in Settings; progress while the model loads; the output and the log tail when a start fails ([Engine control](#engine-control)) |
| Settings | engine address and state, appearance (`System`, `Light`, `Dark`), forgetting of unused sources, sign out |

## Addresses

Every view has an address in the part after `#`: `#/chat/<id>` (`#/chat` is a new chat, `#/chats` the chat list), `#/notes/<page>`, `#/documents/<id>`, `#/sources/<id>`, `#/todos`, `#/scheduled`, `#/knowledge`, `#/settings`. Each view you open is a history entry, so Back and Forward step through your views and stay in the app. A reload or a saved link opens the same view. On a wide screen an address without an item (`#/notes`) shows the view with no page open, and an address always names what the screen shows; on the phone the list and the open item are separate entries. An answer that was running when you reloaded is shown as far as it was stored, marked as stopped.

## Several tabs

Tabs of one session follow each other. A change in one tab (chats, notes, to-dos, scheduled items, documents, sources, settings) is announced to the other tabs on a `BroadcastChannel` that carries only the area name, and each tab reads that area again after 0.2 s. A tab that was hidden for more than 3 s also reads the chat list and its open area when it is shown again. Settings are not read again while you are typing in them; an open note with unsaved text keeps your text.

## Chat tools

Every tool schema is part of the prompt of every turn, so the chat sends only the tools the workspace can use. With no files in Sources, the tools that take a source id (`list_sources`, `read_source`, `add_image_widget`, `add_audio_widget`, `attach_source_to_page`) are left out. With no documents, `query_documents` is left out, and `inspect_spreadsheet` stays out until Sources or Documents hold a file. The list follows the workspace, so it stays the same during a conversation until the first file arrives. A new chat of an empty workspace sends about 21% fewer tool tokens; `go test ./internal/agent` holds a budget for both sets.

## Search

Press Ctrl+K (Cmd+K on a Mac) or click Search to find any word, phrase, or code identifier across all your notes, chats, documents, sources and todos as you type. A todo is found by its title, notes, steps and list name, and a click opens it in the Todos view. Deleted notes and chats are scrubbed from the search index immediately so removed text does not linger on disk. A word of five or more letters with one wrong, missing, extra, or swapped letter still finds its page (German spellings with ss, ae, oe, and ue match the letters with sharp s and diaeresis), and results show plain text without Markdown marks. The search field above the notes list matches page names and the words inside pages the same way.

Technical details: one local SQLite index (`<data-dir>/index.db`, mode 0600, `secure_delete` on):

| Part | Rule |
|---|---|
| Matching | two FTS5 tables (the trigram table only for queries of up to 6 words) over the same chunks: trigram (any part of a word, identifiers, `"quoted phrases"`) and porter (word forms, the last word also as a prefix); words under 3 letters are matched in the text; the two lists are fused by reciprocal rank (k = 60); a page or chat shows once, with its best chunk |
| Chunks | notes by heading, chats by message, at most 1500 characters; a page without text is found by its name |
| Kept current | after every change through the app, at start, and every 30 seconds for changes made outside it; a page or chat deleted while the app was stopped is removed at start |
| Delete | removes the text at once and purges the index (merge, truncate the log): the text is in no file of the index afterward; an edit starts the same purge in the background (one at a time, a search never waits for it), so its old text is out of the files within the purge time, about 0.3 s at 10,000 chunks; one purge also runs at start, in case the app died with one pending |
| Rebuilt | the file is derived: it is built again when missing, damaged or of another schema version |
| Chat about the notes | `search_notes` is served from the same index |
| Speed | queries as typed: p95 under 45 ms on 10,000 chunks; a pasted sentence (more than 6 words) is answered by the word arm alone: p95 under 90 ms at 18,000 chunks ([measurement](../research/measurements/2026-11-30-search-lexical-latency.md)) |

## Notes

Notes are Markdown files in `<data-dir>/notes/`: `Page.md` and a folder `Page/` for its child pages. Any editor reads them.

| Part | Rule |
|---|---|
| Names | 1 to 80 letters, digits, spaces and `- _ . , ( ) '`; no case-only twins, Windows device names, or `.md` endings |
| Limits | 256 KiB per page, 5000 pages, 8 levels, 200 versions per page, 200 operations in the journal |
| Links | relative Markdown links, `[text](../Other/Page.md#part)`; a rename or move rewrites every link that points into or out of the moved pages |
| Backlinks | computed from the files, also after edits outside tona-app |
| Versions | every save is a version; `<notes>/.tona-history/` holds versions, deleted pages and the journal |
| Undo | steps back through one journal across all pages; Changes lists the operations and restores deleted pages; History in the page header lists its versions |
| Shown | headings, paragraphs, lists, tables, quotes, code, bold, italic, links; other Markdown shows as text; no HTML |

### Chat about the notes

The right column of the notes view is a chat with the model about the notes. The engine gets a list of functions (OpenAI `tools` format); tona-app runs each call against the notes store, never the browser.

| Part | Rule |
|---|---|
| Functions | list, search (text), read, create, write, append, rename, move, link, delete; no commands, files outside the notes, or network access |
| One task | all changes of one request carry one task id in the journal; "Undo this task" takes them all back, across pages, as long as no later change exists |
| Marked | a page the model changed says "Changed by tona: <request>" with an Undo |
| Asks first | deleting child pages, more than 2000 bytes of text or the third page of a task, and a rewrite that cuts a long page by half, wait for Allow or Don't allow; no answer in 10 minutes, a closed request or a refusal is a no |
| Limits | 10 steps and 30 calls per request, 16 KiB per result, one request at a time |
| Stored | `<data-dir>/notes-chat.json` (0600), one conversation, 200 messages at most |

Not built yet: inserting images (needs attachments), search by meaning (#48).

## Documents

Documents are stored under `<data-dir>/documents/` with metadata, extracted page text, and word boxes next to their original source files.

| Part | Rule |
|---|---|
| Upload and extraction | uploaded PDF, Office/LibreOffice, e-book, email, structured data/e-invoice (XRechnung/ZUGFeRD/UBL XML), image/scan, and audio files extract title, type, date, sender, amount, deadline, tags, flexible `structured_json` details (indexed in full-text search and passed to chat queries), and rendered previews; password-protected files and unsafe archives report a clear error; duplicates, version candidates, and retryable errors appear under `Needs attention` |
| Scanned pages and OCR | pages without extractable text and uploaded scans (`.png`, `.jpg`, `.webp`, `.gif` with animated contact-sheet sampling, `.bmp`, multi-page `.tiff`, pure-Go `.avif` on all platforms, and `.heic`/`.heif` via Windows WIC, macOS `sips`, or optional Linux `heif-convert`) are read page by page by the document reader (`mineru-2.5-pro`) through `POST /v1/ocr`; its blocks (titles, section titles, paragraphs, tables, formulas, code, page headers and footers, printed page numbers, with their positions) become Markdown with headings and pipe tables, searchable text, and grounded fields; `.svg` extracts XML text directly without OCR; without the document reader, items appear under `Needs attention` with `Scanned page (OCR model not loaded)` |
| Audio ingestion | uploaded `.wav`, `.mp3`, `.m4a`, `.aac`, `.aiff`, `.caf`, `.flac`, `.ogg`, and `.opus` files route through `/v1/audio/transcriptions` so transcripts become indexed, searchable documents; when the transcription engine is offline, items appear under `Needs attention` with a retryable error |
| Preview, versions, and chat | inspect rendered previews, extracted text, editable fields, and version history (`Replace file`, restore earlier versions), or ask questions in the per-document chat dock |
| Folders and Reorganize | create nested folders, move documents via drag-and-drop or the folder menu, or open `Reorganize` to review, refine, apply, and undo a proposed folder tree |
| Views and filters | browse by `All documents`, `Deadlines` (with `.ics` export), `Needs attention`, or `Folders`, and filter within the active view; works without the engine |
| Delete | deletes the document record and removes its text from the search index |

## Sources

Uploaded files are kept in `<data-dir>/sources/<id>/`: `original`, `text.md` (when a text version exists), and `meta.json`.

| Part | Rule |
|---|---|
| Upload | file picker or drag and drop on the Sources tab; 50 MiB per file, 2000 sources; the display name is never used as a path (the ID is 128 random bits) |
| Text version | `.md`, `.markdown`, and `.txt` files store verbatim UTF-8 text; `.xlsx`, `.xlsm`, `.ods`, `.csv`, and `.tsv` spreadsheets store parsed Markdown tables; Office/LibreOffice (`.docx`, `.pptx`, `.odt`, `.odp`, `.rtf`, `.epub`, `.eml`), structured data/HTML/XML/code, `.svg`, and transcribed audio store extracted Markdown next to the original; binary files such as PDFs keep the original |
| Search | matches name, origin, and text version; filters All, Uploaded, Fetched, and Web |
| Detail | origin, size, added date, Open original, Text (.md), Keep forever, Delete, and Used in |
| Open original | always served as a download with a neutral type, never rendered on this origin |
| Delete | removes the entire source folder (original, text version, metadata) and notifies the search index (`sources.Index`) |
| Forgetting | Settings: forget sources unused for 90 days (off by default); Keep forever exempts a source; one week before deletion, items appear under Forgotten soon |

## Web search

Only `tona-app` sends approved web searches and page fetches. The engine server has no network access.

| Part | Rule |
|---|---|
| Query approval | `web_search` pauses the turn and shows the proposed queries in an editable list (edit, remove, add, `Search`, `Don't search`). `tona-app` sends only the approved list and sends nothing on cancel, decline, or timeout. |
| Result links vs other URLs | Links returned unchanged by an approved search in the same chat can be fetched via `web_fetch` without a second prompt. Any other URL (such as a direct PDF link or a modified query string) pauses for explicit URL approval first. |
| Always skip and privacy guard | The approval card and the Sources panel offer "Always skip this step" (`<data-dir>/web-search.json`, mode 0600). Before skipping, `tona-app` checks every query against the local notes and documents index and for encoded high-entropy blobs; a match forces manual approval and names the local note or document. |
| Egress checks | GET only, no cookies, no credentials in URLs, ports 80 and 443 only, connect-time IP checks blocking loopback, RFC 1918, link-local, CGNAT, and ULA addresses, redirect re-checks (up to 5 hops), and a 2 MiB size cap. |
| Sources and citations | Fetched web pages are stored in Sources (`web` as `.md` text, binary files such as PDFs as `fetched`), linked to the chat in `Used in`, and shown as clickable citations below the answer. |

## Canvas

Each chat has a collapsible canvas pane on desktop (and a bottom sheet on phones) holding versioned widgets added by the user or the model. Stored as one JSON file per chat in `<data-dir>/canvas/`.

| Part | Rule |
|---|---|
| Widgets | text (Markdown), table (up to 12 columns, 200 rows), chart (bar, line, horizontal bar computed deterministically in Go from spreadsheets), calculator, clock (timer, stopwatch, alarm), image and audio (from Sources), transcript (lines with timestamps), and key points (optional timestamps); up to 100 widgets per chat |
| Charts | attach `.xlsx`, `.csv`, or `.tsv` in chat or Sources; the model supplies only the chart specification (sheet, columns, kind, filters, colors), `tona-app` computes every value with exact rational arithmetic (`math/big.Rat`), tracks file and sheet attribution, versions follow-up changes, exports SVG and PNG, and inserts into a note |
| Attribution | every widget shows "added by you" or "added by tona"; version history records who edited it |
| Editing | edit, reorder up/down, delete, restore deleted widgets, and restore earlier versions (up to 50 versions per widget) |
| Chat functions | list/add/edit/delete widgets, calculate, add clock widgets, inspect spreadsheets, create/update charts, and list/read sources with the same limits as notes chat (10 steps, 30 calls, 16 KiB per result); calls show above the answer |
| Time marks | timestamps such as `12:31` in answers jump to the matching audio position and highlight the transcript line when audio or a transcript exists on the canvas |
| Media | `/media/<source id>` serves only png, jpeg, gif, webp, and common audio types with `nosniff`, sandbox CSP, and range seeking (never SVG) |

## Scheduled

Reminders, scheduled agent jobs, and document deadlines share one SQLite store (`<data-dir>/scheduled.db`, mode 0600, RFC 5545 RRULE subset) designed so `tona-agent` (#289) can open the same file later without migration.

| Part | Rule |
|---|---|
| Unified list | User reminders, agent jobs, and document deadlines (#280) appear in one list with creator labels (`you`, `agent, approved by you`, `document`) and due/missed-while-closed catch-up banners (`While tona was closed: N reminders`). |
| Agent tool `schedule` | Supports `add`, `list`, `pause`, and `delete`. A simple one-off reminder is created directly; anything recurring or loading a model pauses and shows an inline `Schedule these?` approval card (reads, writes, model, expected duration). Declining leaves zero rows in SQLite. |
| Safety caps | At most 20 agent job runs per UTC day, at most 10 active agent jobs, and at most 5 items per chat proposal. Running jobs cannot create new scheduled jobs, see only granted permissions, and pause when web search approval is needed. |
| Run history and undo | Every agent job run is stored in `schedule_runs` with timestamp, model, duration, summary, and a pre-write snapshot; History opens from the job row and offers 1-click Undo to revert note edits cleanly. |

### Folder batch jobs

The `Folder batch jobs` tab inside Scheduled runs a task across a local folder in the background (`<data-dir>/batch-jobs.db`, mode 0600, #61).

| Part | Rule |
|---|---|
| Read-only originals | Folder paths reject `..` segments, NUL bytes, and symlinks escaping the selected root. Source files are opened read-only and are never modified, renamed, or deleted. |
| 3-sample preview | `Test on 3 samples` (`POST /api/batch-jobs/preview`) processes up to the first 3 matching files without persisting a job, showing extracted summaries, uncertainty flags, and an estimated full-folder duration. |
| Tasks | Supports `extract_invoices` (structured fields plus line-item sum checks), `ocr_scans` (document reader with graceful fallback when it is not installed), `transcribe_audio` (`/v1/audio/transcriptions`), and `tag_summarize` (local LLM summary and tags). |
| Polite scheduling | Runs `When idle`, `Run now`, or `Overnight (22:00-07:00)`. Sends `X-Tona-Priority: background`, registers/cancels `/tona/v1/jobs`, pauses automatically when you chat or a coding agent is active, resumes when idle, and recovers interrupted items after app restarts. |
| Review report | Every file ends as `done`, `needs_review` (with an explicit reason such as line-item sum mismatch or missing total), `failed`, or `skipped`. The report filters directly to `Needs a look` or `Failed` and supports `Pause`, `Resume`, `Cancel`, and `Retry flagged`. |

## Knowledge

`Knowledge` in the sidebar maintains a persistent workspace knowledge graph in `<data-dir>/.tona/knowledge.db` (mode 0600, served by `/api/knowledge`) from shared notes, documents, audio transcripts, chats, and sources. Items marked local stay private and are never indexed.

| Part | Rule |
|---|---|
| Entity types and filters | Filter by `All topics`, `Organizations`, `People`, `Systems & projects`, or `Decisions`, or search topics by name and summary. |
| Graph and Index views | Switch between the interactive SVG `Graph` view (with zoom and fit controls) and the structured `Index` view. |
| Topic inspector and chat | Click any topic to inspect its summary, connections, and grounded source excerpts, pin or unpin it (`POST /api/knowledge/entities/{id}/pin`), or ask questions scoped to that topic or the full graph (`POST /api/knowledge/ask`). |
| Rebuild, Export, and Reset | Use `Rebuild` (`POST /api/knowledge/rebuild`) to re-index shared workspace items, `Export` (`GET /api/knowledge/export`) to download JSON, or `Reset` (`POST /api/knowledge/reset`) to clear `knowledge.db` without modifying notes, documents, chats, or sources. |
| Lookback v2 ledger API | Engine Lookback v2 ledger endpoints are exposed separately under `/api/knowledge/graph` and `POST /api/knowledge/ledger/item` (proxying `/tona/v1/context/ledger`). |

## Ended answers

When the engine cuts an answer off, the app writes one quiet line under it (the same style as `Stopped before the end.`): `The answer reached its length limit.` for `finish_reason` `length`, and `The answer was ended because it kept repeating itself.` when the engine adds its own field `tona_stop: "loop"` to the last chunk (the loop guard, `docs/use/environment.md`). The server stores the reason as `ended` (`length` or `loop`) with the answer, so the line is back after a reload. An answer that you stopped or that broke off shows only its own note, and a finished one shows none. The app has no continue action; send a follow-up such as `continue` to go on.

## Context use and speed

Under each finished answer of a chat, one small line shows how much of the model's context window the conversation fills and how fast the model wrote the answer: `13.2K of 131.1K tokens of context · 62 tokens per second`. The numbers are the `usage` and `timings` of the last chunk of the engine for the last step of the answer (prompt plus answer tokens; the speed is the decode rate of that step), and the window is `n_ctx` of the engine at that time. The server stores them as `usage` with the answer, so the line is back after a reload. Another server that sends no numbers leaves the answer without a line; without a known window the line says `13.2K tokens of context`.

## Project memory

`Project memory` in the sidebar (below `Knowledge`, which shows what Tona knows about your workspace; this page shows what a coding project asks every new chat to know) lists and edits the project memory of the engine through `/api/memory`. The app stores nothing of it: every call goes to `/tona/v1/memory` of the engine. It is off for a project until the switch `Remember across chats` is turned on (or `In all projects, also new ones`, which also covers future projects), and the page says what is stored before that. Nothing on the page asks for attention: the memory works by itself, and the page is for looking and correcting. Corrections also work in a chat ("forget that", "we use tabs now"). Entries are user data and are always drawn as text.

| Part | Rule |
|---|---|
| Projects | A project appears by itself when a coding tool starts in its folder (for example `tona claude`); the picker shows the name and, for equal names, the folder. A project whose folder no longer exists is offered for `Take over` into the chosen project, after a confirmation. |
| Strength | A `sure` rule is always used (`Always used`); a `noted` entry (`Used when it fits`, with the hint that Tona is not certain it was meant to last) is used only when it fits the request. `Make firm` turns a noted entry into a sure one. |
| Entries | Add with a kind (rule, decision, fact, dead end; a search field shows above 20 entries), edit (the old text shows as replaced), delete waits 8 seconds and `Undo` only cancels it (it is sent at once when the page is left or closed, and the page says `Deleted` only after the engine answered). `Delete all` asks in the page and then says `Everything about <project> is deleted.` above the page; the project then leaves the list. |
| Refused text | An entry that looks like a secret is refused with a plain sentence; the text is not stored anywhere. |
| What a new chat starts with | `POST /tona/v1/memory/{key}/preview` for the typed request. |
| States | No project yet, memory off, empty list, engine not running, engine busy, engine without project memory, errors. |
| Scope | Chats of the app itself get no project memory in this version. |
| Tests | `app/uitest/memory_views.py` runs against the fake engine. `app/uitest/memory_real.py` starts a real `tona-server` without a model and a real tona-app on private ports and clicks every control; `just test-ui` runs it when `work/build/engine/tona-server` or `TONA_REAL_SERVER` exists and prints one `SKIP` line otherwise. |

## Engine control

tona-app runs the `tona` program of the installation with one fixed argument, `start` or `stop`. `tona start` knows how the engine is installed (user service of a release, recipe of a checkout), so the app does not.

| Part | Rule |
|---|---|
| Program | `--engine-control auto` finds `tona` next to tona-app, else on `PATH`, once at start; `off` or an absolute path also work; the program must be an executable file that no other user can write |
| Port | `tona` uses its own settings, so the engine address of tona-app must match them |
| Scope | only for an engine on this PC (`http://127.0.0.1:PORT`); no restart, no other command |
| Stop | the page asks first; the route needs `"confirm": true` |
| Failure | the output of `tona start` and the last 20 log lines (`--engine-log FILE`, else on Linux the journal of the user service since the start) |
| One at a time | a second start or stop answers 409 until the first has ended |

## Model install

The routes behind "install a model from the chat" (the chat card follows). tona-app runs the `tona` program of the installation with fixed arguments: `models --json` and `models get <id> --json [--yes]`.

| Route | Rule |
|---|---|
| `GET /api/models` | the offer without announced models, with the state of each (`installed`, `to_download`), and the last job |
| `POST /api/models/install` | `{"id": "...", "confirm": false}` runs `tona models get <id> --json`: it shows the license and size and ends in `needs_confirm`; `{"id": "...", "confirm": true}` adds `--yes` and downloads, but only when the last job for that id ended in `needs_confirm` within 15 minutes (else 409 `licence_first`) and a fresh preview still shows the same license and size (else 409 `licence_changed`): no client can skip the license. Unknown fields are refused |
| `GET /api/models/install` | the last job: `running`, `needs_confirm` (with `licence` and `size_gb`), `ok` or `failed` (with `message`), the last progress line |
| `POST /api/models/use` | `{"id": "..."}` switches the active model live via `POST /admin/switch` on `tona-server` and persists it with `tona use <id> --no-restart`; falls back to `tona use <id> --yes` when live switch is unavailable |
| `POST /api/engine/yield` | `{}` returns the GPU to a waiting coding agent via `POST /admin/yield` on `tona-server` |
| Id | the id must match `[a-z0-9][a-z0-9._-]{0,79}` and be a model that `tona models --json` lists as `to_download`; never text from the browser reaches a command line |
| One job | a second request answers 409 until the first has ended; no program, no control (`--engine-control off`, remote engine): 404 `control_off` |

## Options

| Flag | Default |
|---|---|
| `--port` | `8667` (the engine has 8662, its fallback 8663) |
| `--engine` | `http://127.0.0.1:8662`; plain HTTP only to a loopback address, else `https://` |
| `--engine-key-file` | `TONA_API_KEY_FILE`, else `~/.config/tona/api-key`; no file: no key is sent |
| `--data-dir` | `~/.local/share/tona/app` (macOS `~/Library/Application Support/tona/app`, Windows `%LocalAppData%\tona\app`) |
| `--engine-control` | `auto` (see [Engine control](#engine-control)) |
| `--engine-log` | none |
| `--token-file` | `~/.config/tona/app-token` |
| `--new-token` | replace the token: every browser signs in again (the stored sign-ins are deleted) |
| `--open` | open the sign-in link in the browser (passed by `tona app --browser`; default `tona app` opens a native OS WebView window and falls back to the browser when unavailable; pass `tona app --no-open` to skip) |
| `--print-url` | print the sign-in link even when stdout is not a terminal (used by `tona app` over an internal pipe to hand the link to the native window) |
| `--server-only` | headless server mode: never opens a window or browser; prints a single-use pairing URL and compact Unicode QR code to the terminal |
| `--lan` | bind on `0.0.0.0:<port>` and allow loopback plus detected private LAN IPv4 addresses and local hostname |
| `--host` | bind on a specific IP address (default `127.0.0.1`) |
| `--tls-cert`, `--tls-key` | PEM certificate and private key for native HTTPS (TLS 1.2 min / TLS 1.3); marks session cookies `Secure` |
| `--public-url` | exact reverse-proxy origin (e.g. `https://workstation.example.ts.net`); adds that host/origin to the guard, marks session cookies `Secure` for `https://`, and uses it in pairing QR codes |
| `--qr` | print a compact Unicode QR code with `tona app url` |

## Sign-in across a restart

A browser sign-in survives a restart of `tona-app` while the token is unchanged: an open tab keeps working without a new link. The sign-in is stored next to the token (`app-sessions.db` in the folder of `--token-file`, owner-only) as a keyed hash with an expiry of 30 days; the session id itself is never written to disk, and the cookie stays `HttpOnly` and `SameSite=Strict`. Signing out, Settings > Devices > sign out everywhere, and `--new-token` delete the stored sign-ins. While `tona-app` is down, the page says "tona-app is not running" with a Try again button and reconnects on its own. `tona app url` prints the sign-in link again.

## Security

`tona-app` listens on your own computer (`127.0.0.1:8667`) by default (`--lan` or `--host` expands the bind only when requested), requires a private local sign-in token stored in your user folder, and blocks other websites or local programs from reading your chats or notes. All notes and chats stay in owner-only files on disk, and model replies are rendered as plain text with no remote scripts or images.

Technical controls:

| Threat | Control |
|---|---|
| Other machines | listens on `127.0.0.1:8667` by default (IPv4 loopback; `--lan` or `--host` expands the bind only when requested) |
| DNS rebinding | every request needs `Host: 127.0.0.1:<port>` or `localhost:<port>`, static files too |
| Other sites, other servers on 127.0.0.1 | `Origin` must be the app's own; `/api/` needs `Sec-Fetch-Site: same-origin` when sent, the `X-Tona-App` header (no CORS preflight is ever answered) and JSON bodies; writes without `Origin` are refused; `http.CrossOriginProtection` behind that |
| Token theft | 256-bit token in a 0600 file, refused when others can read it; it travels in the URL fragment, which no server sees; the page sends it once and removes it from the address bar; the link is printed only to a terminal, never to a service log |
| Cookie theft | the cookie holds a random session id that lives in memory only, never the token (cookies are not isolated by port); `HttpOnly`, `SameSite=Strict`, 30 days or until tona-app restarts |
| Injected script | CSP `default-src 'self'`, no inline script or style, no other origin, Trusted Types with no policy; model output is set as text only; no remote images or fonts |
| Files | chat ids are 128 random bits made by the app; only names of that form become paths; files 0600, folder 0700, written atomically |
| Note paths | every path is split and checked name by name (no `..`, no separators, no Windows device names), then opened through an `os.Root` of the notes folder; every component is also checked with `Lstat`, and a link is refused; the hidden history folder is out of reach of page paths; a page changed by another writer is not overwritten (revision check) |
| Note text | drawn by an own renderer into DOM nodes; links only to other notes or `https:` (shown as text plus an "open" link for a new tab, no credentials in the address); images are text |
| Model functions | arguments are checked in tona-app and every path goes through the same name and path checks as the notes routes; page text reaches the model only as function results, and the instruction calls it data; no function reaches the network or runs a command; big deletes ask the user |
| Engine control | the browser sends no command, argument, path or environment: the routes take `{}` or `{"confirm":true}` and unknown fields are refused; the program is fixed at start; the same Host, Origin, Fetch Metadata, header and session checks as every route |
| Model install | the same Host, Origin, Fetch Metadata, header and session checks as every route; the program is the one enginectl checked; the id is a pattern-checked model that tona itself listed, the arguments are fixed; the download needs a second, explicit request, and the server itself requires that the license of that model was shown (preview) shortly before and has not changed; output shown to the user is stripped of control characters and cut |
| Engine key | read from its file, sent only to the engine, never to the browser; never through a proxy |

## Code

| Path | Content |
|---|---|
| `cmd/tona-app` | flags, folders, start, sign-in link |
| `internal/server` | HTTP routes, Host/Origin/Fetch Metadata checks, CSP, token and sessions, SSE to the browser |
| `internal/engine` | client of the engine API: health, streamed chat |
| `internal/enginectl` | runs `tona start` and `tona stop` in the background, one job at a time |
| `internal/modelctl` | runs `tona models --json` and `tona models get` in the background, one job at a time; two steps (license, then download) |
| `internal/chats` | the chat files |
| `internal/extract` | pure-Go ZIP-bomb-hardened extractors for Office/ODF/RTF/EPUB/EML, HTML/XML/XRechnung/JSON/YAML/ICS/VCF/code, SVG text, animated GIF contact sheets, BMP, multi-page TIFF, pure-Go AVIF, and native Windows WIC / macOS `sips` / optional `heif-convert` HEIC conversion |
| `internal/charts` | pure-Go `.xlsx`/`.ods`/`.csv`/`.tsv` reader, exact `big.Rat` aggregation and filtering, and SVG/PNG renderers |
| `internal/notes` | the note files: name and path checks, link scanner and rewriter, versions, journal |
| `internal/websearch` | approved web search provider, SSRF-checked page fetcher, local notes and documents privacy guard, approval broker, and settings |
| `web/` | HTML, CSS and JavaScript without a build tool, embedded into the program; fonts under the SIL OFL 1.1 |

Go version: `toolchain/go.toml` and the `toolchain` line of `go.mod`; `scripts/go.sh` downloads that Go into `work/go`
and checks its SHA-256. Tests: `just test` (with the race detector, plus a build for Linux, macOS and Windows).
