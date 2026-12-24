# What Tona can do today

`partial`: works in part; `planned`: not built yet. Measured speeds are **decode** (writing tokens) or **prefill** (reading your prompt); full numbers across AMD HIP, NVIDIA CUDA, and Apple Metal are in [BENCHMARKS.md](../../BENCHMARKS.md). Supported platforms: Linux (AMD Radeon and NVIDIA GeForce), Windows 11 (NVIDIA GeForce and AMD Radeon), and macOS (Apple silicon); details in [install.md](../install.md).

## Models and tasks

- Seven supported models across AMD HIP, NVIDIA CUDA, and Apple Metal: **Inkling 2 Mini** (11.9 GB, top coding and tool-calling model), **Ornith 1.5 35B-A3B** (21.7 GB, fast multilingual knowledge and web search), **Qwen4 35B-A3B** (34.9 GB, top 5-language knowledge, C#/TS/Rust, 1M context, Apache-2.0), **Coder** (62.5 GB, C# and large-repository coding for 64 GB RAM machines), **Ministral 3 14B Instruct** (8.2 GB, compact multilingual assistant), **Nemotron 3.5 Bolt 74B** (23.0 GB, multilingual knowledge and #1 Italian), and **Bienenelfe 1.1 (`IQ2_XS`)** (21.3 GB, Apache-2.0 German and English web search and RAG). Details: [how-it-works.md](../how-it-works.md#the-models).
- Models are downloaded directly from Hugging Face at a pinned revision, checked with SHA-256, and keep their own license ([licenses.md](../contribute/licenses.md#models)).
- Setup and the control center share one model catalog with strengths, weaknesses, licenses, and measured speeds.
- Four tasks work today: **coding with agents**, **knowledge and research**, **speech to text** (`cohere-transcribe-2.0` with the lowest measured word error rate at 2.56% DE / 3.54% EN and Apache-2.0; `parakeet-ultra` at 740 MB, 57x real-time on CPU, and 25 EU languages; optional `nemotron-3-diarization` speaker labels), and **documents and images** (`MinerU 2.5 Pro` reads scans, photos of pages, invoices, and tables through `POST /v1/ocr`, used by `tona ocr` and by scanned pages in `tona-app`, which joins a table continued on the next page when the columns match; 1.0% of characters wrong on 40 German and English test pages).

## Setup (`tona setup`)

- Detects your hardware and tells you plainly if no GPU backend is available (exit code 3). Two pre-filled steps (**Languages & Coding** and **Recommended** with all models inline, plus optional **Options** behind `o`), so pressing Enter twice gives a working setup ([installer.md](installer.md#the-two-steps)).
- Everything also works from the command line without an interactive screen: `--task`, `--lang`, `--models`, `--dry-run`, `--json`, `--yes`, and fixed exit codes ([installer.md](installer.md#commands-without-a-screen)).
- Downloads are verified by SHA-256 and automatically resume if interrupted.
- Release installation installs a signed release into your user folder (no administrator or root rights needed) and puts `tona` on your `PATH`. Building from source: [development.md](../contribute/development.md#first-build).
- Generates an API key in `~/.config/tona/api-key`; listening for other devices on your network is off by default and requires the key.
- Priority (`work`, `balanced`, `tona`) controls how much memory Tona reserves for your other apps and how aggressively it parks idle sessions ([installer.md](installer.md#what-the-priority-does-today)). `tona uninstall` removes the installation cleanly.

## Client (`tona`)

- A control center with three pages (Start, Models, Settings) and commands `status`, `models`, `use`, `config`,
  `doctor` with `--json` and fixed exit codes ([client.md](client.md)).
- `tona use <model>` switches the active model live in-process via `POST /admin/switch` when only the model changes, draining active requests before unloading the old model and loading the new one; falls back to a server restart when context or agent count changes ([client.md](client.md#switching-the-model-restarts-and-updates)).
- Suggests another installed model when the project's languages fit it better; never switches by itself.
- `TONA_USE` is stored for the client; `TONA_PRIORITY` sets the stash RAM reserve and idle-slot parking on the HIP
  backend, and the arena reserve on Metal when `TONA_RAM_GB` is unset
  ([environment.md](environment.md#tools)).

## Agents

- `tona claude`, `opencode`, `junie` and `pi` start the agent in a project folder against the local server with its
  tools, MCP servers and skills ([client](client.md#coding-agents)). Claude Code's claude.ai connectors do not load
  against a local server.
- `TONA_TOOLS=lean` gives a smaller first prompt; Claude Code compacts from 128K tokens and starts in `acceptEdits` mode.
- Effort per role (main, subagent, auxiliary) and a thinking budget per effort level
  ([environment.md](environment.md#server)). Quality against thinking length is not measured (`partial`).

## Server and APIs

- OpenAI API (`/v1/chat/completions`, plain and streamed; `/v1/audio/transcriptions` for local speech-to-text with optional speaker diarization) and Anthropic API (`/v1/messages`, `/v1/messages/count_tokens`),
  plus `GET /v1/models`, `/status`, `/health`, `/admin/switch`, and `/admin/yield`; tool calls and thinking through both.
- Versioned Tona API v1 (`/tona/v1/status`, `/tona/v1/capabilities`, `/tona/v1/models`, `/tona/v1/models/load`, `/tona/v1/models/switch`, `/tona/v1/models/unload`, `/tona/v1/models/refresh`, `DELETE /tona/v1/models/:id` guarded by `X-Tona-Admin-Confirm: 1`, `/tona/v1/scheduler/yield`, `/tona/v1/jobs`, `/tona/v1/context/ledger`, and `POST /tona/v1/context/ledger/item`): exposes dynamic machine capabilities, model and scheduler control, background jobs with cancellation, and Lookback v2 ledger inspection plus pin/unpin/forget controls, with `/admin/*` and `/status` kept as backward-compatible aliases ([api.md](api.md)).
- Model scheduler between coding agents and `tona-app`: keeps both models resident when VRAM and RAM budgets allow; otherwise prioritizes coding agents, holds waiting coding requests with SSE keepalives while `tona-app` uses the GPU, auto-returns the GPU after idle (`TONA_SCHEDULER_RETURN_S`, default 30 s), and lets `tona-app` confirm inline or return the GPU via `POST /admin/yield`.
- Engine-side context compaction (**Lookback v2**, on by default via `TONA_LOOKBACK=auto`; opt out with `TONA_LOOKBACK=off`): maintains a typed active ledger of goals, rules, decisions, facts, file states, and open tasks across long conversations, reserves output and thinking headroom from the active effort level, re-compacts frozen heads in place when switching to a smaller context window, replaces oversized older tool outputs, stale file contents first, with deterministic type-aware digests that say how to read the output again (`TONA_LOOKBACK_MASK_TOOLS=0` to disable), in batches that start only when the prompt that is sent passes a threshold derived from the window and the observed growth, so the prompt between two batches only grows at the end (a text the user pasted does not count as growth, so a text that fits the window with its answer stays whole; when the window is too small for it, the passages that a question names come back verbatim, in document order, within the recall room of 10% of the window), and coordinates with `tona-app` via `/status` so compaction never runs twice. Per-session isolation scopes Lookback state by `X-Tona-Session` (fallback `x-claude-code-session-id` or OpenAI `prompt_cache_key`) and `X-Tona-Agent` (fallback `x-claude-code-agent-id`) combined with a non-reversible SHA-256 tenant hash of the request auth credential and caller user ID (`user` or `metadata.user_id`). Inactive by default under `TONA_DETERMINISTIC=1` unless `TONA_LOOKBACK` is explicitly set. When an agent compacts on its own (Claude Code `/compact`, its automatic threshold, or its reaction to a prompt-too-long error; pi; OpenCode), Lookback recognizes the summary request and the first request after it, adds the active rules, decisions, key facts, and open tasks that the summary no longer shows (verbatim, within about 4% of the context), keeps agent helper requests (summaries, titles, Junie step summaries) out of its sessions, and finds a session without a session ID again by the messages the agent kept. Ledgers are written to the 0600 cache as soon as they change (`TONA_LOOKBACK_PERSIST=0` disables it); idle summaries start 0.1 to 0.5 s after the last request ended, derived from the gaps between requests (`TONA_LOOKBACK_IDLE_S` sets a fixed delay in seconds).
- Compact Lookback session summary cache (`TONA_LOOKBACK_PERSIST=0` to disable; `tona cache clear` to delete): stores only hashed section summaries (with model provenance so extractive fallbacks upgrade cleanly when a model is idle) and ledger state (never raw transcripts) with `0700`/`0600` user-only permissions, no age limit (a session resumed after months keeps its summaries), and a 20 MiB total cap that removes the least recently written sessions first; relies on OS full-disk encryption (FileVault, BitLocker, LUKS) for data at rest. In `tona-app`, `Knowledge` in the sidebar maintains a persistent workspace knowledge graph (`knowledge.db`, `/api/knowledge`) across `Organizations`, `People`, `Systems & projects`, and `Decisions` with `Graph` and `Index` views, topic chat, and `Rebuild`/`Export`/`Reset` controls (while `/tona/v1/context/ledger` and `/api/knowledge/graph` expose the engine's Lookback v2 ledger separately).
- Several conversations at once (`TONA_SEQS`); prompt cache over VRAM, RAM and SSD, a hit gives the cold answer with
  `TONA_DETERMINISTIC=1` ([prompt-cache.md](prompt-cache.md)); warm-up requests with `max_tokens: 0`
  ([environment.md](environment.md#warm-up-requests)).
- Context up to 262,144 tokens at the service default; the server default is 16,384 ([how-it-works](../how-it-works.md#assumptions)).
- A model with a use policy (see [installer](installer.md#use-policies)) binds you to it when you open the API to other
  people: you pass the policy on to them.
- Binds to `127.0.0.1`; an optional API key protects `/v1/*`; foreign `Host` or `Origin` headers are refused on a
  loopback bind ([SECURITY.md](../../SECURITY.md)).

## Memory and speed techniques

Technical details live in [how-it-works.md](../how-it-works.md#how-the-engine-computes).

- Native GPU backends for AMD HIP, NVIDIA CUDA, and Apple Metal, built specifically for each platform.
- Automatic memory tiering across GPU memory, system RAM, and SSD: hot weights stay on the GPU, warm weights stay in RAM, and the CPU helps compute the rest in parallel.
- Built-in speculative decoding (predicting multiple tokens per step) using each model's drafter or recent prompt history.
- Smart context-memory placement so long conversations stay fast without running out of GPU memory.
- Reproducible mode (`TONA_DETERMINISTIC=1`) for repeatable testing ([testing.md](../contribute/testing.md)).

## Safety and desktop friendliness

- No blocking GPU call while the megakernel waits on the CPU; waits pause the kernel after 100 ms
  (`TONA_MEGA_YIELD_MS`) ([AGENTS.md](../../engine/backends/hip/AGENTS.md#safety)).
- Desktop memory protection: keeps a VRAM reserve for the desktop (default 1,024 MB on HIP, adjusted dynamically by `AdaptiveVramReserve` on HIP and CUDA; [environment.md](environment.md#backend)) and parks idle KV slots under sustained desktop VRAM pressure. On Apple Metal, the arena governor (`TONA_METAL_ARENA_GOVERN`, on by default) releases and reloads unified-memory blocks under macOS memory pressure. On AMD HIP, opt-in elastic slot release (`TONA_VRAM_GOVERNOR=1`, off by default) returns expert-slot VRAM while running; full chunked eviction across the core slot pool remains experimental ([vram-giveback.md](../architecture/vram-giveback.md)).
- RAM pressure (1 Hz, `TONA_MEM_PRESSURE=0` turns it off): tight or critical free RAM evicts the prompt checkpoints held in RAM. After five seconds of critical pressure while idle the model is unloaded only if that gives back at least as much host RAM as is missing below the critical threshold (a quarter of the stash reserve): pinned buffers count, on unified memory (Mac) also the heap buffers; the mapped weights file does not, because the system reclaims it itself. Otherwise the model stays loaded and the log says how much the unload would free and how much is missing, since the next request would pay the reload (about 1 s with the file cached, 10 s without).
- `TONA_FREE_CUS` leaves compute units to the desktop at a cost in speed; `TONA_CLOCK_HOLD` keeps the GPU clock up between
  requests; both off by default.
- The unit limits memory (`MemoryMax`, no swap) and restarts a failed server at most three times in ten minutes. On macOS and Windows `tona start --foreground` restarts a crashed server by the same rule, without the memory cap ([server-restart.md](../architecture/server-restart.md)).
- The measurement queue waits while a monitor is on and stops a GPU job within one second when the user returns
  ([shared-machine.md](../contribute/shared-machine.md)).

## Updates and releases

- `tona` checks for a release, installs it after your confirmation, restarts the server, and rolls back if it does not
  start; `tona setup` enables daily signed checks by default, with opt-out on the Finish screen or via `--updates off`
  ([update.md](update.md)).
- Only releases with a minisign signature of the two maintainer keys compiled into the program are accepted
  ([engine/update/keys.h](../../engine/update/keys.h), main and spare keys set).
- Releases are built reproducibly in a pinned container, attested, and published after the maintainer signs them locally
  ([release.md](../maintain/release.md)).

## Contributing and gates

- "Optimize Tona for my hardware" starts an agent playbook ([optimize-for-your-hardware.md](../contribute/optimize-for-your-hardware.md)).
- Code gates in every commit and in CI ([AGENTS.md](../../AGENTS.md#code-gates)); measurement tooling
  ([measurement.md](../contribute/measurement.md), [testing.md](../contribute/testing.md)); unit tests without model and GPU (`just test`),
  sanitizers, coverage floor and fuzzers.
- Backend blueprint and one page per candidate platform ([blueprint.md](../backends/blueprint.md), [backends/](../backends/)).
- macOS (Apple Metal) and NVIDIA (CUDA on Linux and Windows): native GPU backends running all seven supported models
  ([macos.md](macos.md), [windows.md](windows.md), [cuda.md](../backends/cuda.md)).
- Browser app (`tona-app`) and sandboxed document parser (`tona-parse`, PDFium plus Office, LibreOffice, structured data, XRechnung/UBL XML, image/animated GIF/TIFF, SVG, and audio document ingestion): chats, Markdown notes, interactive Knowledge Graph, folder-first Documents workspace, spreadsheets and charts, scheduled reminders and agent jobs, and persistent read-only folder batch jobs with 3-sample preview, idle/overnight scheduling, and uncertainty review reports ([app/README.md](../../app/README.md)).
- Weekly paper scan with a coverage ledger ([research/papers.md](../../research/papers.md)).
- [CONTRIBUTING.md](../../CONTRIBUTING.md), [SECURITY.md](../../SECURITY.md).
