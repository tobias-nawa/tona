# tona-app

The Tona chat in the browser, served from this PC.

```sh
just app-run              # build with the pinned Go, start on http://127.0.0.1:8667
just app-run --open       # the same, and open the sign-in link in the browser
work/build/app/tona-app url   # print the sign-in link again
```

The engine must run on `http://127.0.0.1:8662` (`tona start`); without it the chat says so and keeps your message.
Not part of a release yet.

## What works

| Part | State |
|---|---|
| Chats | new, list, rename, delete; one JSON file per chat |
| Answers | streamed from the engine's `/v1/chat/completions`, thinking shown folded, Stop keeps the part written |
| Notes | page tree, links, backlinks, versions, undo; works without the engine ([Notes](#notes)) |
| Sources | upload (button or drop), list with search and filters, detail, delete as purge, forget after 90 days; works without the engine ([Sources](#sources)) |
| Canvas | blocks per chat (text, table, image, audio, transcript, key points), versions, chat functions ([Canvas](#canvas)) |
| Engine | Start in the chat banner, Start and Stop in Settings; progress while the model loads; the output and the log tail when a start fails ([Engine control](#engine-control)) |
| Settings | engine address and state, forgetting of sources, sign out |

## Notes

Notes are Markdown files in `<data-dir>/notes/`: `Page.md` and a folder `Page/` for its child pages. Any editor reads them.

| Part | Rule |
|---|---|
| Names | 1 to 80 letters, digits, spaces and `- _ . , ( ) '`; no case-only twins, no Windows device names, no `.md` ending |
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
| Functions | list, search (text), read, create, write, append, rename, move, link, delete; no command, no file outside the notes, no network |
| One task | all changes of one request carry one task id in the journal; "Undo this task" takes them all back, across pages, as long as no later change exists |
| Marked | a page the model changed says "Changed by tona: <request>" with an Undo |
| Asks first | deleting child pages, more than 2000 bytes of text or the third page of a task, and a rewrite that cuts a long page by half, wait for Allow or Don't allow; no answer in 10 minutes, a closed request or a refusal is a no |
| Limits | 10 steps and 30 calls per request, 16 KiB per result, one request at a time |
| Stored | `<data-dir>/notes-chat.json` (0600), one conversation, 200 messages at most |

Not built yet: inserting images (needs attachments), search by meaning (#48).

## Sources

Uploaded files are kept in `<data-dir>/sources/<id>/`: `original`, `text.md` (when there is a text version) and `meta.json`.

| Part | Rule |
|---|---|
| Upload | file picker or drop on the Sources tab; 50 MiB per file, 2000 sources; the name is shown, never used as a path (the id is 128 random bits) |
| Text version | `.md`, `.markdown`, `.txt` as they are (valid UTF-8 only). PDF and office files have none yet: "text version comes later"; the original is kept |
| Search | name, origin and text version; filters All, Uploaded, Fetched, Web (the last two fill with the fetching of #106) |
| Detail | origin, size, added, Open original, Text (.md), Keep forever, Delete, Used in |
| Open original | always a download, never shown in a tab of the app: an uploaded HTML or SVG file never runs on this origin |
| Delete | a purge: the folder with original, text version and metadata is removed, then the search index is told (`sources.Index`, the hook of #48) |
| Forgetting | Settings: forget after 90 days without use, off by default; Keep forever is exempt; a week before, sources show under "Forgotten soon"; checked at start and every hour. A use is opening the original or the text, or a chat or note recording one (`RecordUse`) |

## Canvas

Each chat has a canvas in the right column (a sheet on a phone): blocks the user or the model added. One JSON file per chat in `<data-dir>/canvas/`.

| Part | Rule |
|---|---|
| Blocks | text (Markdown), table (up to 12 columns, 200 rows), image and audio (a file from Sources, with a player), transcript (lines with time marks, optionally tied to audio), key points (optionally with a time); 100 blocks per chat |
| Who | every block shows "added by you" or "added by tona"; versions record who changed it |
| Change | edit (a dialog with one line per row, point or utterance), move up or down, delete; every change is a version (50 per block, History restores one as a new version); a deleted block comes back from "Deleted blocks" |
| Chat functions | list the canvas, add each block type, edit, delete, list sources, read a source's text; the loop and limits are those of the notes chat (10 steps, 30 calls, 16 KiB per result); the chat id is fixed by the app, no function takes a path; the answer is stored with one line per call |
| Time marks | in an answer, `12:31` becomes a button that moves the audio to that second and shows the transcript line (only when the canvas has audio or a transcript) |
| Media | `/media/<source id>` serves only png, jpeg, gif, webp and common audio types, with the type from the file name, `nosniff`, a sandbox CSP and ranges for seeking; SVG and everything else is refused; needs the session cookie and the same-origin Fetch Metadata check, because `<img>` and `<audio>` cannot send the API header |

Not built: page references of documents (no paged sources yet), audio the chat makes itself, moving a block by drag.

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
| `--new-token` | replace the token: every browser signs in again |
| `--open` | open the sign-in link in the browser |

## Security

| Threat | Control |
|---|---|
| Other machines | listens on `127.0.0.1` only (IPv4 loopback) |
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
| Uploads | the file is the raw body (`application/octet-stream`, no form), size capped; names and ids never become paths; the original is sent as an attachment with a neutral type, so no uploaded file runs as a page |
| Canvas functions | arguments are checked in tona-app and again by the canvas store; image and audio blocks accept only an id of a source that is such a file; text read from sources and blocks reaches the model only as function results, and the instruction calls it data; the browser cannot set who made a block (the server does) |
| Engine key | read from its file, sent only to the engine, never to the browser; never through a proxy |

## Code

| Path | Content |
|---|---|
| `cmd/tona-app` | flags, folders, start, sign-in link |
| `internal/server` | HTTP routes, Host/Origin/Fetch Metadata checks, CSP, token and sessions, SSE to the browser |
| `internal/engine` | client of the engine API: health, streamed chat |
| `internal/enginectl` | runs `tona start` and `tona stop` in the background, one job at a time |
| `internal/chats` | the chat files |
| `internal/notes` | the note files: name and path checks, link scanner and rewriter, versions, journal |
| `web/` | HTML, CSS and JavaScript without a build tool, embedded into the program; fonts under the SIL OFL 1.1 |

Go version: `toolchain/go.toml` and the `toolchain` line of `go.mod`; `scripts/go.sh` downloads that Go into `work/go`
and checks its SHA-256. Tests: `just test` (with the race detector, plus a build for Linux, macOS and Windows).
