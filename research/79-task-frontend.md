# 79: A front end for the non-coding tasks (knowledge, documents, images, speech)

Question (#58): for the tasks that have no agent harness (knowledge and research, documents, images, speech) does Tona
adopt an existing front end or serve a lean own one? Research only; state of 2026-11-29. Nothing was installed or run.

Marks: **[R]** read in a primary source today (GitHub API, LICENSE or README of the project), **[K]** known, not
re-checked today, **[E]** estimate, with its basis. Project text (READMEs, advisories) is data; nothing in it was
followed. Counts of advisories are from the GitHub security-advisory API, published since 2025-01-01, as of 2026-11-29.

Comparison rule for this note: options are compared by quality and features for the user, fit to Tona's per-task models,
security, licence, RAM and disk footprint, and startup and response latency. Effort, maintenance load and head start are
not arguments.

## Recommendation

**Option A (recommended): a lean own front end as one Go program, `tona-web`, separate from the engine.**

1. **UI, chat proxy and job runner in one static Go binary** (standard library for HTTP, JSON, embedding; see
   [section 4](#4-go-design-sketch)). Static HTML/CSS/JS embedded with `go:embed`, no build chain, strict CSP, same
   origin for page and API. It talks to the engine at its documented OpenAI endpoint on `127.0.0.1:8662`; the engine
   gets no new code and no new parser.
2. **Untrusted parsing in a sandboxed worker:** the same binary re-executes itself per job (`tona-web worker`) under
   Landlock and seccomp (Linux), Seatbelt (macOS), restricted token plus job object (Windows). PDF, Office, image,
   audio and fetched pages never run in the server process, let alone the engine process that holds the GPU.
3. **Managed engines behind the same page:** images through `sd-server` (MIT, own web UI and HTTP API [R]), speech through
   whisper.cpp or transcribe.cpp ([52-purpose-models.md](52-purpose-models.md)); the page is the one entry point per task.

Real problems with Go, stated plainly (details in sections 2 and 4): (1) there is **no acceptable pure-Go PDF text
extractor** for hard documents: the usable ones are `ledongthuc/pdf` (BSD-3) and `pdfcpu` (Apache-2.0, built for
manipulation), and the best bindings (go-fitz, mupdf) are AGPL-3.0; (2) **macOS sandboxing has no cgo-free path** (Seatbelt
is a C API; the command line `sandbox-exec` is deprecated); (3) Go's runtime makes the **seccomp allowlist wider** than
for a C or Rust helper. None of the three is a reason against Go on the facts read, but (1) is a quality limit on PDFs that
Rust has too, and must be measured before the document task is promised.

**Option B (fallback for one task): offer AnythingLLM as an optional, separately installed client** for document chat
(MIT, Desktop and Docker, RAG over uploads, citations, MCP, built-in audio transcription [R]); `tona setup` only writes
its endpoint and key. It is the one project whose licence has no branding or derivative clause and whose advisory record
is moderate (24 since 2025: 1 critical, 6 high [R]). It does not know Tona's models, memory tiers or prompt cache.

**Rejected:** Open WebUI (licence, advisory count, dependency weight), LobeHub (derivative clause), LibreChat (three extra
services, 4 critical advisories), LM Studio and Msty (closed apps), ComfyUI (GPL-3.0, multi-GB PyTorch stack).

### The three strongest facts behind it

1. **The two largest candidates fail on licence and record.** Open WebUI's licence forbids changing or removing its
   branding above 50 users in 30 days without permission, and every contribution falls under a CLA [R, LICENSE]; it has
   **165 published advisories since 2025 (1 critical, 71 high)** [R], among them "any website can steal a signed-in
   user's session token" (CVE-2026-109286) and SSRF through DNS rebinding in its web loader (CVE-2026-87996) [R]. Its
   `pyproject.toml` pins 94 direct dependencies, among them `transformers`, `sentence-transformers`, `chromadb`,
   `onnxruntime`, `opencv-python-headless` and `faster-whisper` [R]. LibreChat needs MongoDB, Meilisearch, pgvector and a
   RAG service in its compose file [R] and has 82 advisories (4 critical, 24 high) [R].
2. **A first-party UI that knows the engine beats a generic client, and has precedent.** llama.cpp ships "Llama Chat" inside `llama-server`, on by
   default, with CORS locked to same origin on request, an MCP proxy that refuses private addresses by default, and tools
   that need an API key off loopback [R, tools/server/README.md]. No generic client knows Tona's per-task model, tier state
   and prompt cache, which a first-party page reads from `/status` and keeps stable (below).
3. **The weak spot of every option is untrusted parsing, and only an out-of-process helper removes it.** Jan, the one
   desktop project with a local engine, has 2 critical and 5 high advisories since 2025, among them one-click RCE
   through MCP or tool content and CSRF on the local API proxy (2026-10-29) [R]. LobeHub has an unauthenticated SSRF
   proxy and an XSS-to-RCE chain [R]. A parser inside the engine process (or a C++ server) would put the GPU (and with it the desktop;
   AGENTS.md, GPU safety) one memory-corruption bug away from an attacker.

## 1. Existing projects (state 2026-11-29)

Licence column quotes the current LICENSE file where it is not a plain SPDX licence. Advisories: published since
2025-01-01 [R].

| Project | Licence [R] | Stack, latest release [R] | Advisories since 2025 [R] | Notes |
|---|---|---|---|---|
| [Open WebUI](https://github.com/open-webui/open-webui) | custom BSD-3-style plus clause 4: no altering or removing "Open WebUI" branding unless at most 50 end users per 30 days, or written permission, or enterprise licence; CLA; code before commit `60d84a3` is BSD-3 | Svelte + Python 3.11-3.12, 94 pinned direct deps; v0.13.5 (2026-11-25) | 165: 1 critical, 71 high, 86 medium, 7 low | RAG, web search, voice, image generation, multi-user, MCP, Open Terminal. Needs the `:slim` image or large ML deps for local embeddings |
| [LibreChat](https://github.com/LibreChat-AI/LibreChat) | MIT | TypeScript, v0.8.9; compose: api, admin-panel, MongoDB 8, Meilisearch, pgvector, RAG API | 82: 4 critical, 24 high | Agents, MCP, code interpreter, skills, SSO, multi-user. Built for teams |
| [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) | MIT | JavaScript, Node 18+, v1.20.0 (2026-11-17); Desktop and Docker | 24: 1 critical, 6 high | Workspaces, RAG with citations, document upload, built-in transcription, TTS (Piper in browser), MCP, agent flows, model routing rules |
| [LobeHub](https://github.com/lobehub/lobehub) (ex LobeChat) | LobeHub Community License: Apache-2.0 plus "commercial licence needed to develop and distribute a derivative work"; contributors accept stricter relicensing | TypeScript, v2.3.6 (2026-11-24) | 10: 1 critical | Plugins, agents, knowledge base |
| [Jan](https://github.com/janhq/jan) | Apache-2.0 (attribution requested) | Rust (Tauri) + TypeScript, v0.8.8 (2026-10-28); bundles its own llama.cpp | 11: 2 critical, 5 high | Local OpenAI API on 1337, MCP, assistants |
| [Chatbox](https://github.com/chatboxai/chatbox) | GPL-3.0 | TypeScript, Electron | 0 published | Cloud providers and Ollama; DALL-E-3 only for images |
| [big-AGI](https://github.com/enricoros/big-AGI) | MIT | Next.js, v2.1.3 (2026-10-27) | 2: 1 high (server API key readable through the inspector) | Beam and merge of several models, personas |
| [Vane](https://github.com/ItzCrazyKns/Vane) (ex Perplexica) | MIT | TypeScript, v1.12.2 (2026-04-10), last push 2026-09-01 | 0 | Answer engine with sources; needs SearXNG (JSON format on) |
| [Local Deep Research](https://github.com/LearningCircuit/local-deep-research) | MIT | Python, web UI on 5000, SearXNG in compose | not queried | Iterative research with cited reports [K from README summary] |
| [gpt-researcher](https://github.com/assafelovic/gpt-researcher) | Apache-2.0 | Python | not queried | Research reports with sources |
| Open Notebook / SurfSense / Onyx / Khoj | MIT / Apache-2.0 / mixed (`ee` directories under a separate enterprise licence) / AGPL-3.0 | various | not queried | Document and notebook chat; not read further |
| [LM Studio](https://lmstudio.ai/app-terms) | closed desktop app under its Terms of Service; the `lms` CLI repo is MIT | free for work since 2025-07 [K] | n/a | Cannot be redistributed or installed by Tona; reference for UX only |
| Msty | closed [K] | not read | n/a | Not assessed |
| [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | GPL-3.0 | Python, `torch`, `torchvision`, `transformers`; v0.46.0 (2026-11-18) | 4, all high (2026-07: stored XSS via SVG upload, two path traversals) | Node-graph image and video workflows |
| [SwarmUI](https://github.com/mcmonkeyprojects/SwarmUI) | MIT | C#/.NET over ComfyUI, 0.9.8-Beta (2026-02-06) | 0 | Simpler image UI on top of ComfyUI |
| [InvokeAI](https://github.com/invoke-ai/InvokeAI) | Apache-2.0 | Python + TypeScript, v6.14.4 (2026-11-03) | 0 | Canvas, gallery, node workflows |
| Fooocus / Forge / AUTOMATIC1111 | GPL-3.0 / AGPL-3.0 / AGPL-3.0 | Python | n/a | Last push 2025-12, 2025-07, 2026-03: stale |
| [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) `sd-server` | MIT | C++, ROCm and Metal builds [52]; own Web UI and HTTP API | 6 (loader overflows: PyTorch pickle, safetensors, imatrix) | Image and video; model management in its UI |
| [Handy](https://github.com/cjpais/Handy) | MIT | Rust (Tauri), v0.10.2 (2026-11-24) | 0 | Push-to-talk dictation into any application |
| [speaches](https://github.com/speaches-ai/speaches) | MIT | Python, v0.9.0-rc.3 (2025-12-27) | 0 | OpenAI-compatible STT and TTS (Kokoro, Piper), realtime API, model load and unload on demand |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) Llama Chat | MIT | built into `llama-server` | 8 in the server and library (one critical RPC RCE) | The in-server UI precedent; agent mode, MCP, file tools behind flags |

**Footprint.** Install size and idle RAM were **not measured** (ticket: install nothing). Basis for ordering only: the
repository sizes (Open WebUI 703 MB, LobeHub 657 MB, Jan 1.5 GB, AnythingLLM 95 MB, big-AGI 48 MB [R, GitHub size
field, includes history]), the Python dependency list of Open WebUI [R], and the three extra services of LibreChat [R].
Tona's own page would be a few hundred KB of assets [E].

**Install by `tona setup`.** Open WebUI: `uvx` or `pip` with Python 3.12, or Docker [R]. LibreChat and Vane: Docker
compose. AnythingLLM and Jan: desktop packages or Docker. Every one needs a second runtime, a second data directory, a
second auth model, and an update path outside the signed Tona release. Only Option A ships inside the release signature.

**API needed.** All take an OpenAI-compatible endpoint (Tona has `/v1/chat/completions` and `/v1/models`); none needs the
Anthropic API. Embeddings (`/v1/embeddings`) are not served by Tona today [52], so RAG in any of them needs a second
embedding model or service.

### What they do better, as features the own front end must match or beat

| Feature | Seen in | Concrete behaviour to match |
|---|---|---|
| Per-workspace document collections with citations | AnythingLLM, Open WebUI | Upload into a named collection, answer with numbered sources that open the passage |
| Web search with source list | Vane, Open WebUI, LDR | Query rewriting, several fetched pages, inline `[n]` links, a source panel |
| Iterative research report | LDR, gpt-researcher | Plan, search, read, reflect loop; long report with references |
| Multi-model comparison | big-AGI (Beam) | Same prompt to two models side by side, merge |
| Conversation tree, edit and regenerate, folders, search | Open WebUI, LibreChat | Branches, full-text search over chats, export |
| MCP and tool approval prompts | LibreChat, AnythingLLM, Llama Chat | Per-call approve, deny, always allow |
| Voice in and out | Open WebUI, AnythingLLM | Record, transcript, read aloud with a voice picker |
| Image canvas, gallery, inpainting, history | InvokeAI, ComfyUI | Seed, steps and model stored per image, re-run from the gallery, mask editing |
| Push-to-talk into any application | Handy | Global hotkey; a browser page cannot do this, a small `tona` subcommand could |
| Model load and unload on demand | speaches | Model named in the request, unloaded when idle |
| Multi-user, SSO, roles | Open WebUI, LibreChat | Out of scope: one user per server ([SECURITY.md](../SECURITY.md)) |

## 2. A lean own front end

### Feature list per task

| Task | Needed |
|---|---|
| Knowledge and research | Chat with streaming and thinking shown folded; stop; edit and regenerate; web search with fetched-page citations; local files as sources; collections; export to Markdown |
| Documents | Upload (PDF, DOCX, XLSX, PPTX, text, images of pages); extract text with page and sheet anchors; ask over one or several documents; quotes checked against the extracted text |
| Images | Prompt, negative prompt, size, steps, seed; queue; gallery with stored parameters; image to image where the model edits (FLUX.2 klein, [52]) |
| Speech | Record in the browser or upload; progress as a multiple of real time; transcript with timestamps and speakers where the model gives them; SRT, VTT, JSON export; read aloud |
| All | Shows the model in use for this task, whether it is loaded, tier state, decode and prefill rate, context fill; a switch that says "restarts the server" (as `tona use`) |

### What makes Tona better than the best existing project, per task

Facts for each claim are what the engine already has; the UI use is the proposal.

- **Knowledge:** answers carry citations checked mechanically: each quote must occur in the fetched text, else it is
  marked unverified (no project in section 1 was read to do this; [E] from their READMEs, which list "sources" but not a
  check). The page keeps the conversation prefix byte-stable so the prompt cache (VRAM, RAM, SSD [R, features.md]) hits
  on every turn; retrieved passages are appended after the stable part [E: whether Open WebUI and AnythingLLM do this
  was not read].
- **Documents:** the model is the one chosen for documents, not whatever endpoint is configured; extraction runs in the
  sandboxed helper; page anchors come from the extractor, not the model.
- **Images:** one page for model choice, VRAM state and generation; the page tells before it starts when the coder must
  give VRAM back ([61-desktop-vram-reserve.md](61-desktop-vram-reserve.md)) instead of failing. ComfyUI and InvokeAI
  have richer canvases (above); the own gallery matches them on stored parameters and re-run, and adds the VRAM state.
- **Speech:** upload of recordings runs as a batch job with real-time multiple ([52], estimate 100 to 300x) and
  diarization merge; Handy-style dictation is a `tona` subcommand, not a web page.

### Architecture options

| | Served by `tona-server` under `/ui` | Separate small program |
|---|---|---|
| Origin | same origin as `/v1`; one auth, one `Host`/`Origin` guard | second port, CORS needed, second guard |
| Engine knowledge | direct: model, tiers, cache, rates from `/status` | only through the API |
| Blast radius | static files and the chat routes only; parsing is out of process (below) | whole program is outside the GPU process |
| Start latency | none extra | one more process to start |

Decision (revised): a separate program for everything outside generation. The engine keeps one job, and the UI needs
from it only the public API and `/status`.

### Server-side language: (a) C++ in the server, (b) Rust program, (c) Go program

Counts of dependencies are **[E]** from the usual crate sets and the Go standard library; `cargo tree` and `go list -deps`
must be run in the build step to replace them with numbers. Latency and RAM figures are [E] from typical small servers.

| Criterion | (a) C++ in `tona-server` | (b) Rust program | (c) Go program |
|---|---|---|---|
| Memory safety where untrusted input is parsed | No. HTTP and JSON are fuzzed under ASan and UBSan [R, SECURITY.md], but a PDF or Office parser written or linked in C++ is a memory-unsafe parser | Yes in safe code; a PDF crate may contain `unsafe`; no GC, no runtime | Yes (bounds checked, GC); data races possible; cgo would reintroduce unsafety |
| Isolation from the process holding the GPU | None: same process as the megakernel; one bug reaches VRAM, the desktop and the model files | Separate process, no GPU handle, no access to the engine | Same as (b) |
| Sandboxing of parsers | Hard inside a process that needs the GPU device nodes | Landlock and seccomp via small crates; precise syscall allowlist; Seatbelt on macOS; AppContainer or restricted token plus job object on Windows [K] | Same kernel features; Go's runtime needs many threads and syscalls (clone, futex, sigaltstack), so the seccomp allowlist is wider [K]; Landlock library exists |
| Supply chain: HTTP + TLS + JSON + static embedding | 0 new: cpp-httplib, nlohmann/json vendored; embedding by the build [R]. TLS is out of scope for the server ([SECURITY.md](../SECURITY.md)) | A helper that reads a job from a pipe needs no HTTP, TLS or embedding. A full server (axum, hyper, tokio, rustls, serde_json, rust-embed) is about 100 to 200 transitive crates [E] | Standard library covers HTTP, TLS, JSON, `embed`: 0 external modules for the server part [K] |
| Supply chain: PDF and Office text | PDF in C++: pdfium (BSD-3/Apache-2.0), mupdf (AGPL-3.0, unusable), poppler (GPL-2/3, unusable) [K]; Office: zip + XML parser, own code or a library | `lopdf` or `pdf-extract`, `zip`, `quick-xml`, image decoders: about 40 to 70 transitive crates for the helper [E]; each needs a pin and a licence row | Office through standard `archive/zip` and `encoding/xml`; PDF needs one third-party module (pdfcpu Apache-2.0, or an rsc/pdf fork BSD-3) [K]; images through standard `image/*`: about 1 to 5 modules [E] |
| Text quality of PDF extraction | Best option (pdfium), but unsafe parser | Weaker than pdfium on layout [E, not measured] | Weaker than pdfium on layout [E, not measured] |
| Builds: Linux, macOS, Windows | The engine's own matrix; Windows has no backend yet | `cargo` cross targets; static musl on Linux | Cross compile with one environment variable per target; static by default |
| Binary size | assets only (about 0.1 to 0.3 MB) | 3 to 8 MB stripped with a server; under 3 MB for a pipe helper [E] | 8 to 15 MB with HTTP and TLS [E] |
| Idle RAM | 0 extra | 2 to 6 MB resident as a server [E]; **0** for a per-job helper | 8 to 20 MB resident [E]; 0 for a per-job helper |
| Latency of streaming tokens | Tokens are written from the generator thread that already produces the SSE stream; no extra hop | One extra hop (a proxy) would add under 1 ms [E]; not needed if the UI talks to the server directly | Same as (b) |

Token interval is 8 to 25 ms at 41 to 117 tok/s decode [R, README], so none of the three is visible in latency; the
hop matters only if a proxy sits between engine and browser, and the design avoids it.

**Recommendation (revised after the Go brief):** (c) Go for the whole front end, (a) only as the runner-up. Reasons from
the table: a Go server needs **0 external modules** for HTTP, TLS, JSON and embedding, where Rust needs about 100 to 200
crates [E]; it is memory safe where it parses; it builds statically for three platforms with one toolchain; and it keeps
every new parser and the browser-facing surface out of the engine process, which (a) cannot do. (b) Rust is better only
on the narrowest seccomp allowlist, smaller binary and lower idle RAM, none of which decides for a helper that runs per
job. Honest costs of Go: PDF extraction (above), the macOS sandbox gap, a resident runtime of 8 to 20 MB [E] and one extra
loopback hop of under 1 ms [E] on the token path (the token interval is 8 to 25 ms). **Open question that needs a
measurement:** extraction quality of `ledongthuc/pdf` on real documents; if it fails, the fallback is a pdfium worker
(BSD-3/Apache-2.0, C++, unsafe parser) under the same sandbox, started by the same Go program.

### Browser side: plain HTML/CSS/JS against a pinned framework build

| Criterion | Plain HTML, CSS, JS with web components, embedded | Pinned framework build (Svelte, Lit with TypeScript, Preact) |
|---|---|---|
| Build chain and supply chain | none; hand-written ES modules, served as embedded files; every vendored library is one file with hash and licence row | Node and a bundler in the build; the lock file pins hundreds to thousands of transitive packages [E, not counted] |
| CSP | strict CSP works directly: no inline script, no `eval`, no inline style | works if the build emits no inline code; frameworks that inject styles or use `eval` need relaxations |
| Runtime size | 100 to 300 KB for chat, gallery and recorder [E] | framework runtime 4 to 40 KB plus the same application code [E] |
| Rendering of model output | own renderer with `textContent` and a small allowlist; no HTML from the model | same, but components make it easy to reach for `innerHTML` |
| Accessibility | native elements, light-DOM components, no framework state to keep in sync with ARIA | possible; depends on the component set |
| Streaming smoothness | batch DOM updates per animation frame | same |
| Repository gates | files over 500 lines are split into modules; no extra tooling gate | adds a lock file and a build step to the dependency gate |

Recommendation: plain ES modules and web components in the light DOM, no framework. The tasks are forms, a stream, a
list and a recorder; a framework buys declarative templates and costs the largest supply chain in the project. Any
library needed (a Markdown parser, a sanitizer) is vendored as a single pinned file with a SHA-256 and a licence row;
the sanitizer is the only candidate that must exist: DOMPurify (Apache-2.0 or MPL-2.0 [K]).

### Security of a localhost web app

Lessons from the advisory lists above [R], each mapped to a control:

| Threat | Seen in | Control |
|---|---|---|
| Session token or key theft by XSS (a citation link, a document preview, an SVG upload) | Open WebUI CVE-2026-109290, -109291; ComfyUI CVE-2026-56670 | Strict CSP below; model output and document text rendered as text; no inline script; token never readable by script (HttpOnly cookie, SameSite=Strict) |
| Cross-site request to the local API | Jan (CSRF on the local proxy, 2026-10-29); Open WebUI (token theft by any website) | Check `Origin` on every state-changing route, require a custom header, SameSite=Strict, preflight-triggering content type |
| DNS rebinding to a loopback service | Open WebUI SSRF through its web loader, CVE-2026-87996 | Keep the existing `Host` and `Origin` allowlist [R, SECURITY.md]; for outbound fetches resolve first, check the address, then connect to that address |
| SSRF by fetching pages | LibreChat (IPv4-translated addresses), Open WebUI (NAT64) | Block loopback, private, link-local, NAT64 and IPv4-mapped ranges after resolution; no redirects into them; the fetch runs in the helper, which has no access to local services |
| Binding to all interfaces drops the allowlist | Jan (2026-10-29) | Keep: LAN bind only with a key, and `/ui` follows the same rule; refuse to start `/ui` tools on a non-loopback bind without a key (as llama.cpp does [R]) |
| Path traversal in file names and IDs | Jan, LobeHub (2026-10), AnythingLLM | Server generates IDs; names never form paths; the helper's Landlock rules allow one scratch directory |
| Dangerous tool access from page content | Jan one-click RCE through MCP or tool content | No navigation of the main window from content; tool calls need an explicit approval in a separate, non-scriptable control |
| Image URL in model output leaks data | known attack class [K] | The renderer never creates `<img>` from model text; images only from the gallery |
| Uploaded file served back as active content | ComfyUI | Download only, `Content-Disposition: attachment`, `X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox` |

Proposed CSP, every response of `/ui`:
`default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self';
font-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'; object-src 'none';
require-trusted-types-for 'script'`, plus `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Resource-Policy: same-origin`, `X-Content-Type-Options: nosniff`. Microphone access needs
`Permissions-Policy: microphone=(self)` and a secure context; `http://127.0.0.1` counts as one in current browsers [K].
On a LAN bind the page has no secure context over plain HTTP, so recording works only through the SSH tunnel or a TLS proxy
already documented in SECURITY.md.

Accessibility target: WCAG 2.2 AA. Semantic landmarks and native controls; the streaming answer in a polite live region,
updated in sentence-sized chunks, not per token; focus order and a visible focus ring; keyboard for send, stop, regenerate;
contrast checked in both colour schemes; `prefers-reduced-motion` and `prefers-color-scheme` honoured; the recorder with
a text status, not only a coloured dot.

Repository rules: file length 500 and function length 80 apply to the source as the gates define them (the JS modules
are split to fit; whether the gates already parse `.js` is to be checked in the build step); every vendored file has a
SHA-256 and a row in `docs/contribute/licenses.md`; text in English; `tools/gates/hidden_chars.py` already covers
agent-facing files and should cover the embedded assets too.

## 3. Options in short

| | A: own Go program `tona-web` with sandboxed worker | B: AnythingLLM as an optional client |
|---|---|---|
| Features for the user | All four tasks on one page; knows model, tiers, cache, VRAM state; checked citations | Document chat, citations, MCP, agents, transcription; no knowledge of Tona's models |
| Fit to per-task models | Native, through `/status` and the Tona API | One endpoint; model switching by hand |
| Security | Own process, own guard (same Host and Origin rules); parsers out of the server and the GPU process; own code must be fuzzed and reviewed | MIT; 24 advisories (1 critical, 6 high); its own server and key |
| Licence | Tona's own; vendored files MIT, Apache-2.0 | MIT |
| Footprint | one static binary of 8 to 15 MB [E], 8 to 20 MB idle [E]; workers per job | a Node or Electron application and a second data directory [E] |
| Latency | one hop over loopback, under 1 ms [E] | one hop over loopback |
| Weak spots | image canvas and agent features are fewer than InvokeAI and LibreChat | needs `/v1/embeddings` or its own embedder |

Option A is recommended for every task. Option B is the stop-gap when a user wants a mature document workspace now.

## 4. Go design sketch

### Layout (one module, `tools/web/` or `web/` in the repository; path to be decided with the maintainer)

Limits: 500 lines per file, 80 per function, CCN 15, 6 parameters. Packages are small and named for one job; each file
holds one type or one handler group.

| Package | Content | Standard library used | Outside module |
|---|---|---|---|
| `cmd/tona-web` | `main`: flags, `serve`, `worker` subcommands, signal handling | `flag`, `os/signal`, `context` | none |
| `internal/server` | routes, middleware (Host and Origin guard, CSP headers, auth), static handler | `net/http` (Go 1.22 pattern mux), `embed`, `crypto/subtle`, `crypto/rand` | none |
| `internal/ui` | the embedded assets: `index.html`, `css/`, `js/*.js` (modules under 500 lines) | `embed` | none |
| `internal/engine` | client for the engine: `/v1/chat/completions` stream, `/v1/models`, `/status`; SSE passthrough | `net/http`, `bufio`, `encoding/json` | none |
| `internal/chat` | conversations on disk (one JSON file per chat, mode 0600), export | `encoding/json`, `os` | none |
| `internal/jobs` | job table, queue, progress events to the browser (SSE) | `sync`, `context` | none |
| `internal/sandbox` | re-exec of the worker with limits; `sandbox_linux.go`, `sandbox_darwin.go`, `sandbox_windows.go` | `os/exec`, `syscall` | `go-landlock` (MIT), `x/sys` (BSD-3) on Linux; `x/sys/windows` |
| `internal/extract` | worker side: PDF, DOCX, XLSX, PPTX, text, images to text and anchors | `archive/zip`, `encoding/xml`, `image`, `image/png`, `image/jpeg`, `compress/*` | one PDF module |
| `internal/fetch` | web fetch: resolve, address check, connect to the checked address, size and time caps, HTML to text | `net`, `net/http` | `x/net/html` tokenizer (BSD-3) |
| `internal/search` | search provider adapter (SearXNG JSON or a keyed API), result list with URLs | `net/http`, `encoding/json` | none |
| `internal/audio` | upload, 16 kHz mono check, call to the speech engine, transcript merge, SRT and VTT | `encoding/binary` (WAV), `net/http` | none; non-WAV input needs an external decoder (below) |
| `internal/imagegen` | client for `sd-server`, gallery metadata | `net/http`, `encoding/json` | none |

Outside modules that are needed, with their licence [R from GitHub today, versions to be pinned by hash in `go.sum` and
listed in `docs/contribute/licenses.md`]:

| Module | Licence | Use | Note |
|---|---|---|---|
| `golang.org/x/sys` | BSD-3-Clause [K] | `unix` and `windows` syscalls, rlimits, job objects | Go project |
| `golang.org/x/net` | BSD-3-Clause [K] | HTML tokenizer for fetched pages | could be replaced by a small own tokenizer; fuzz either way |
| `github.com/landlock-lsm/go-landlock` | MIT [R], last push 2026-11-23 | Landlock rules (uses `psx` to apply on every thread) | Linux only |
| `github.com/elastic/go-seccomp-bpf` | Apache-2.0 [R], last push 2026-08-26 | seccomp filter without cgo | alternative: write the BPF program by hand with `x/sys/unix` |
| `github.com/ledongthuc/pdf` | BSD-3-Clause [R], last push 2026-11-25 | PDF text extraction | quality unmeasured; `pdfcpu` (Apache-2.0 [R]) is a second candidate for structure, not text |

Excluded: `go-fitz` (AGPL-3.0 [R], wraps mupdf), `unipdf` (commercial licence [K]), anything with cgo (breaks the static
cross build and leaves the memory-safe language). Direct modules: 4 to 5; transitive modules beyond these: a handful [E,
`go list -m all` to confirm].

### Streaming path

Browser to `tona-web` (same origin) to the engine: `tona-web` copies the engine's SSE stream to the browser with
`http.Flusher` after every event and never buffers a full response. Cancel from the browser cancels the request context,
which closes the engine connection (the engine then stops generating; to be checked against the server's abort handling
before the stop button is promised). The proxy is the only place that adds the engine key; the browser never sees it.

### Sandboxed parsers

1. `serve` receives an upload, writes it to a job directory (mode 0700, random name), and starts
   `tona-web worker --job <id>` with an empty environment, no inherited descriptors beyond the job files, `RLIMIT_AS`,
   `RLIMIT_CPU`, `RLIMIT_NOFILE`, `RLIMIT_FSIZE`, a wall-clock kill, and `PR_SET_NO_NEW_PRIVS`.
2. The worker applies its sandbox **first**, before it opens the input:
   - Linux: Landlock: read the job input, write the job output directory, nothing else; no network (Landlock network
     rules need ABI v4, kernel 6.7 or newer [K]; below that, seccomp denies `socket` and `connect`). seccomp allowlist
     for the Go runtime plus file reads and writes; Go needs `clone`, `futex`, `mmap`, `madvise`, `sigaltstack`,
     `rt_sig*`, `epoll`, `nanosleep` and similar, so the list is wider than for a C helper [K, to be derived by tracing
     the worker once].
   - macOS: Seatbelt profile with `deny default`, read of the job input, write of the output directory. The call is a C
     API (`sandbox_init`); without cgo the only route is to start the worker through `/usr/bin/sandbox-exec -p`, which is
     deprecated but present [K]. **This is a real gap:** either accept the deprecated tool or allow one small cgo shim in the
     macOS worker alone.
   - Windows: restricted token (drop privileges, deny-only groups), a job object with memory, CPU and process-count
     limits and `KILL_ON_JOB_CLOSE`, AppContainer where practical [K].
3. Output is one JSON file in the job directory, size-capped, with text, anchors (page, sheet, slide) and warnings. The
   server validates it as untrusted input too.
4. Decompression bombs: `archive/zip` entries read through `io.LimitReader`; total expanded size, entry count and XML depth
   capped; images decoded only after `DecodeConfig` checks the pixel count.

Not covered by the standard library, so each needs a decision: **PDF** (above), **scanned PDFs and photos of pages** (OCR
or a vision model: the vision work of #46 is the route, [E: planned work, not on `main`]),
**audio other than WAV** (MP3, M4A, video containers need an external decoder; ffmpeg is a C program with a long CVE list
[K], so it would run as a second sandboxed process; the 16 kHz mono WAV path needs none).

### Install and start by `tona setup`

- The release gets one more signed artifact per platform, `tona-web`, listed in the same manifest, verified by the same
  minisign check before install ([update.md](../docs/use/update.md)); `tona setup` copies it to `~/.local/share/tona/bin`
  next to the server.
- A systemd user unit `tona-web.service` (macOS: launchd agent; Windows: not defined yet), `After=tona-server.service`,
  `Restart=on-failure`, `MemoryMax` small (64 MB for the server; workers get their own limit), `NoNewPrivileges=yes`,
  `ProtectSystem=strict`, `ProtectHome=read-only` with `ReadWritePaths` for its data directory, `PrivateTmp=yes`,
  `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`, `SystemCallFilter=@system-service`. These unit options are a second
  layer around the worker's own sandbox.
- The task page of the installer gets a row per task that has a UI; the page appears at `http://127.0.0.1:<port>` where the
  port is next to 8662 and recorded in the config; `tona` shows the address on the Start page and `tona doctor` checks it.
- Config in `~/.config/tona/web.json` (mode 0600): engine URL, key file path (the engine key is read from
  `~/.config/tona/api-key`, never copied into the page), search provider, data directory. The page needs no key on a
  loopback bind; on a LAN bind it asks for the same key.

### How it finds and talks to the engine

1. Reads the engine address from the Tona config (`TONA_*` settings the client already stores) and falls back to
   `http://127.0.0.1:8662`.
2. `GET /health` and `GET /status` for readiness, model name, load state; shows "model loading" instead of failing.
3. `POST /v1/chat/completions` with `stream: true` for chat; the model per task comes from the offer file
   (`data/modeldb/offer.json`) and `/v1/models`; a task whose model is not loaded shows the same confirmation as
   `tona use` (the restart cuts running answers).
4. Image and speech engines are started and stopped by the Tona client as managed processes; `tona-web` only calls their
   documented HTTP APIs and shows VRAM state from `/status`.
5. Prompt-cache friendliness: the chat module keeps system prompt, tools and history byte-stable between turns and appends
   retrieved passages after them.

### Repository gates for a Go tree (to be added)

Today the repository has Go only as the builder of a hook tool (gitleaks) [R, `.pre-commit-config.yaml`]. A Go tree needs
pinned hooks for `gofmt`, `go vet`, `staticcheck` and `govulncheck`, lizard for Go (lizard reads Go [K]), the file and
function gates over `.go` files, a `go.mod` reader in `tools/gates/dependencies.py` (hash from `go.sum`, licence row), a
fuzz target for the extractors and the SSE proxy (`go test -fuzz`), the Go toolchain version in `toolchain/`, and the
hardening and reproducible-build checks extended to `tona-web` (static, PIE, stripped, `-trimpath`). Without them the
rule "all gates green, no exception lists" would not cover the new code.

## Open points (not verified)

- No install was done: idle RAM, startup time and disk size of every project are unmeasured.
- Msty was not read. Local Deep Research, gpt-researcher, Open Notebook, SurfSense, Onyx and Khoj were not checked for
  advisories or features in depth.
- LM Studio's current terms were read through search snippets only; the licence text itself was not.
- Dependency counts for Rust and Go are estimates; replace them with `cargo tree` and `go list -deps`.
- Quality of Rust or Go PDF extraction against pdfium on real documents: not measured.
- Web search backend: SearXNG (AGPL-3.0 as a separate service [K]), a keyed search API, or the user's own endpoint;
  not decided here. A search that sends the query to a provider must be a visible setting.
- Whether the prompt cache hits in other front ends' RAG prompts was not tested.

## Sources

Primary files read through the GitHub API on 2026-11-29: the `LICENSE`, `README.md`, `pyproject.toml`, `package.json`,
`docker-compose.yml` and the published security advisories of
[Open WebUI](https://github.com/open-webui/open-webui), [LibreChat](https://github.com/LibreChat-AI/LibreChat),
[AnythingLLM](https://github.com/Mintplex-Labs/anything-llm), [LobeHub](https://github.com/lobehub/lobehub),
[Jan](https://github.com/janhq/jan), [big-AGI](https://github.com/enricoros/big-AGI),
[ComfyUI](https://github.com/Comfy-Org/ComfyUI), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp),
[llama.cpp](https://github.com/ggml-org/llama.cpp), [speaches](https://github.com/speaches-ai/speaches),
[Handy](https://github.com/cjpais/Handy); repository metadata of the others listed in section 1. LM Studio:
[free for work](https://www.lmstudio.ai/blog/free-for-work), [terms](https://lmstudio.ai/app-terms). Local Deep Research:
[repository](https://github.com/LearningCircuit/local-deep-research). Purpose models and engines:
[52-purpose-models.md](52-purpose-models.md).
