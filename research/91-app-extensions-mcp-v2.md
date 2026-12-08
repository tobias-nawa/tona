# 91: Extensions for tona-app (MCP servers and connectors), v2

Research note for issue #72, 2026-12-08. Research only: no code, no dependencies added, no third-party servers contacted. Every external web page, paper, and repository below was read as untrusted data.

This note updates the 2026-11-29 baseline in [85-app-extensions.md](85-app-extensions.md) against the code that landed on `main` since then: web search with approval and local leak guard (`#546`, [app/internal/websearch/](../app/internal/websearch/service.go)), the GPU model scheduler (`#551` / `#67`, [model_scheduler.h](../engine/server/scheduler/model_scheduler.h)), Lookback v2 tool-output masking (`#543` / `#554`), and the Linux sandbox of `tona-parse` ([sandbox_linux.c](../app/parse/internal/sandbox/sandbox_linux.c)). It also fills the gaps left open in note 85: macOS and Windows sandboxing, CaMeL and Spotlighting prompt-injection defenses, deferred tool loading for tona's shipped local models, and integration with Tona API v1 (`#69`).

Source marks: `[repo]` verified in this checkout; `[read]` primary specification, paper abstract, or repository checked on 2026-12-08; `[secondary]` published benchmark summary or incident report; `[estimate]` own engineering derivation.

## Recommendation summary

1. Protocol: adopt MCP (`2026-07-28` stateless revision with `2025-11-25` fallback via `modelcontextprotocol/go-sdk` v1.9.1) for external service connectors, and keep declarative file-based Agent Skills (`SKILL.md`, no executable code in v2.0) for reusable prompt workflows. Defer OpenAPI imports to an adapter layer later; do not invent a proprietary plugin format.
2. Transport order: ship remote Streamable HTTP MCP servers with OAuth 2.1 first (v2.0). No third-party code executes on the user's PC, so the first two target integrations (Home Assistant on LAN, Atlassian wiki and tickets on cloud) work on Linux, macOS, and Windows without waiting on cross-platform process sandboxes.
3. Local `stdio` MCP servers (v2.2+): allow only from a hash-pinned, reviewed catalog in this repository, launched inside a verified OS sandbox (Linux Landlock ABI v4+ with seccomp-bpf, macOS Seatbelt or App Sandbox, Windows AppContainer with Job Objects). Disable `stdio` on any OS without a verified sandbox test suite.
4. Egress and approval (`#65` / `#546`): route all remote MCP traffic through a shared egress package extracted from [egress.go](../app/internal/websearch/egress.go), extend [approvals.go](../app/internal/websearch/approvals.go) with user-owned tool classes (`read`, `write`, `destructive`), and run [guard.go](../app/internal/websearch/guard.go) (`PrivacyGuard`) on cross-connector and open-world arguments. Pin tool definitions by SHA-256 hash so server-side schema changes disable the tool until re-approved.
5. Prompt injection: combine deterministic boundary controls (Spotlighting datamarking on tool results, CaMeL-style chat taint tracking and cross-flow approval gates, quarantined read-only extraction for untrusted third-party free text, and OS keyring secret isolation). Never implement MCP sampling.
6. Local model tool budget: cap active tools injected per turn at 8 to 15 (start at 12, tuned by measurement on `Inkling 2 Mini`, `Qwen4 35B-A3B`, and `Ornith 1.5 35B-A3B`) using per-connector allowlists plus deferred/dynamic tool loading (embedding retrieval or a `tool_search` meta-tool).
7. Scheduler and UI (`#67` / `#69`): execute all tools in `tona-app`, never in `tona-server`. Release GPU ownership (`AppGuard` / `POST /admin/yield`) during long MCP Tasks and approval waits so coding agents reclaim the GPU immediately, and surface running tools, approvals, jobs, and an inspectable audit log in `tona-app`.

## 1. Extension mechanisms compared

| Mechanism | Transport and auth | What runs on PC | Strengths for `tona-app` | Risks and limits | v2 decision |
|---|---|---|---|---|---|
| Remote MCP over Streamable HTTP | HTTPS POST + optional SSE; OAuth 2.1 + PKCE + Client ID Metadata Documents (CIMD), RFC 9728 discovery `[read]` | None (`tona-app` HTTP client only) | Official servers exist for Home Assistant and Atlassian; stateless `2026-07-28` spec; native Tasks extension and form/URL elicitation; Go SDK `v1.9.1` supports it `[read]` | Moving spec; cloud endpoints are egress paths; huge catalogs (Atlassian ~253 tools `[read, 85]`); tool descriptions are an injection surface | Ship in v2.0 |
| Local MCP over `stdio` | Subprocess stdin/stdout newline JSON; env vars or local tokens `[read]` | Arbitrary third-party binary or script | Connects to local-only software and self-hosted daemons without HTTP exposure | Full user privileges unless OS-sandboxed; supply-chain risk (`npx`/`uvx` pull unpinned deps; Postmark npm hijack Sep 2025 `[secondary]`) | Ship in v2.2+ from pinned catalog inside OS sandbox |
| OpenAPI tool descriptions | Plain HTTP + JSON; ad-hoc Bearer/API-key/OAuth2 | None (`tona-app` HTTP client only) | Many internal corporate services publish OpenAPI specs with no MCP server | No standard local OAuth discovery, no long-running Tasks, no elicitation; raw specs expose hundreds of operations | Optional v2.x adapter generating the same internal tool objects |
| Declarative skills (`SKILL.md`) | Local Markdown files + references (Agent Skills format) | None for text-only skills; scripts need sandbox | Fits local-first workflows, diff-able, loads metadata before full body | Cannot authenticate to or call external APIs on their own; bundled scripts carry the same risk as `stdio` servers | Pure-text skills in v2.0; scripted skills wait for sandbox |
| Proprietary Tona plugin format | Custom manifest + host RPC or WASM | Plugin code or WASM module | Total control over permissions and UI | Ecosystem starts at zero; high maintenance cost for spec, SDKs, and reviews | Reject |

Protocol facts verified on 2026-12-08 `[read]`:
- MCP revision `2026-07-28` is stateless (no `initialize` handshake or `Mcp-Session-Id`), moves server-initiated user input to multi round-trip `input_required` responses, adds the Tasks extension (`io.modelcontextprotocol/tasks`) for long-running calls, deprecates sampling, roots, and logging, and deprecates Dynamic Client Registration in favor of Client ID Metadata Documents (CIMD).
- The official Go SDK ([modelcontextprotocol/go-sdk](https://github.com/modelcontextprotocol/go-sdk)) reached `v1.9.1` on 2026-12-07 (Apache-2.0 for new contributions, MIT for existing code; negotiates `2026-07-28` down to `2024-11-05`; refuses cross-origin redirects by default). Adopting it requires an accepted issue, version pin in `app/go.mod`, and license entries in [licenses.md](../docs/contribute/licenses.md).

## 2. Fit with tona egress, approval, and leak-guard rules (`#65` / `#546`)

`tona-server` stays strictly offline (loopback bind, no outbound dialer). All outbound traffic originates in `tona-app`, which already enforces three defenses for web search in [app/internal/websearch/](../app/internal/websearch/):

1. Connect-time SSRF dialer ([egress.go](../app/internal/websearch/egress.go)): `NewSafeClient` checks every resolved IP inside `net.Dialer.Control` (`checkConnectAddr` -> `IsPublicIP`), blocking loopback, RFC 1918, CGNAT (`100.64.0.0/10`), link-local/cloud metadata (`169.254.169.254`), and IPv6 ULA/NAT64. It caps redirects at 5 hops, blocks HTTPS downgrades, strips `Authorization` and `Cookie` on redirects, and sets `Proxy: nil` and `Jar: nil`.
2. Explicit approval workflow ([approvals.go](../app/internal/websearch/approvals.go)): `Approvals.Ask` emits an SSE approval card with editable payloads, defaults to deny on timeout (10 minutes) or disconnect, and strips control runes.
3. Automatic leak guard ([guard.go](../app/internal/websearch/guard.go)): `PrivacyGuard` queries the local SQLite FTS5 notes and documents index for distinctive identifiers (emails, digit-bearing IDs, 8+ character tokens), two-word phrases, overlapping content words, and 28+ character high-entropy blobs. When triggered, it overrides "always skip" and forces explicit user approval.

How extensions map onto this layer:

| Rule | Web search (`#546`, shipped `[repo]`) | Remote MCP connector (v2 proposal) |
|---|---|---|
| Destination control | Fixed search provider host + approved result URLs | Explicit destination record created at connect time (scheme, host, port, OAuth issuer, kind: `internet` or `lan`). Extract shared `app/internal/egress` dialer used by both web search and MCP. |
| LAN exception (Home Assistant) | All non-public IPs blocked | User-confirmed `lan` connector resolves once at setup, displays the IP, and pins `(IP, port)` in `Dialer.Control`. Loopback, `tona-server` (8662/8663), `tona-app` (8667), and link-local metadata (`169.254.0.0/16`) stay blocked. DNS change fails closed. Plain HTTP on LAN is allowed only with explicit opt-in and a persistent "unencrypted" badge. |
| OAuth metadata and token fetch | N/A | Always uses the strict internet SSRF dialer (HTTPS only, public IPs only, no cross-origin redirects), except when the user pinned a `lan` Home Assistant issuer. Enforce RFC 8707 `resource` binding and RFC 9207 `iss` verification. |
| Leak guard (`PrivacyGuard`) | Runs on every query and arbitrary fetch URL | Runs on every cross-connector call (data from connector A or local notes/documents entering connector B or web search) and on all `read` calls if auto-approve is enabled. For a user-initiated `write` to a chosen connector (for example filing a Jira issue with user text), the approval card already shows the exact editable payload; `PrivacyGuard` highlights any matched local documents or high-entropy blobs as warnings on that card so accidental leaks stand out. |
| Per-call vs per-capability approval | Per-search query list (optional "always skip" unless guard triggers) | User-owned tool class set at connect time: `read` (allowed per connector after setup unless chat is tainted or guard triggers), `write` (asks every call or "this chat" with editable JSON fields), `destructive` (disabled by default; asks every call, "always" never offered). Server annotations (`readOnlyHint`, `destructiveHint`) only pre-fill defaults toward stricter classes and cannot downgrade a user-set class. |
| Definition pinning | N/A | Store SHA-256 of `(name, description, inputSchema)` per approved tool. Any upstream change disables the tool and shows a diff before re-approval (defeats rug pulls). New tools added by a server default to off. |
| Secret isolation | Provider API key in settings | Store OAuth access/refresh tokens and API keys in the OS secret store (Linux Secret Service, macOS Keychain, Windows Credential Manager; e.g., `zalando/go-keyring`, MIT `[read]`). Key credentials by `(issuer, resource URL)`. Never expose tokens to the LLM, chat storage, engine traces, child environment variables, or HTTP logs (`Authorization` redacted). Elicit secrets only via MCP URL mode in the browser. |

## 3. Sandboxing local `stdio` MCP servers across OSes

The MCP local server security guide states that `stdio` is not a sandbox: a launched child inherits the user's files, credentials, and network `[read]`. Tona already ships an unprivileged Linux sandbox in `tona-parse` ([sandbox_linux.c](../app/parse/internal/sandbox/sandbox_linux.c)) that applies Landlock ABI v1 to v10 (filesystem, TCP, UDP, scoped IPC), a `seccomp-bpf` allowlist, and `setrlimit` caps (`RLIMIT_DATA`, `RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE`) before untrusted code runs `[repo]`.

| OS | Native isolation primitives | Network confinement | Process and resource limits | Feasibility and caveats for `tona-app` |
|---|---|---|---|---|
| Linux | Landlock LSM (ABI v1+ FS allowlist; ABI v4+ TCP bind/connect port rules; ABI v6+ scoped IPC; ABI v10 UDP) + `seccomp-bpf` (`app/parse/internal/sandbox` pattern, or `landlock-lsm/go-landlock` MIT `[read]`) | Landlock TCP port rules on kernel >= 6.7, or unprivileged user+net namespace (`CLONE_NEWNET` / `bubblewrap`) routing outbound traffic only through a `tona-app` Unix-socket proxy | `setrlimit` (`RLIMIT_DATA`, `RLIMIT_CPU`, `RLIMIT_NOFILE`, `RLIMIT_NPROC`) and `PR_SET_NO_NEW_PRIVS` | High. Works without root on modern Fedora/Ubuntu kernels. Prefer a `tona-app` proxy socket over raw TCP allowlists so egress logging and connect-time IP checks still apply. |
| macOS | Seatbelt (`sandbox_init` / `sandbox-exec` with generated SBPL profile) for CLI/child processes; App Sandbox entitlements for signed app bundles | SBPL `(deny network*)` with explicit `(allow network-outbound (local unix-socket ...))` to a `tona-app` proxy | `setrlimit` + Mach watchdog timer in parent | Medium. `sandbox-exec` is marked deprecated by Apple but remains functional and widely used (for example by `anthropic-experimental/sandbox-runtime`, Apache-2.0 `[read]`). Requires notarized macOS CI tests because overly strict profiles break dyld/framework reads. |
| Windows | AppContainer (`CreateAppContainerProfile` + `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES` with zero capability SIDs by default) + explicit filesystem ACL grant to one working directory | Default AppContainer blocks all outbound network unless `internetClient` / `privateNetworkClientServer` SID is granted; combine with localhost loopback exemption only to a `tona-app` proxy or Windows Filtering Platform | Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `ActiveProcessLimit`, `JobMemoryLimit`, `JOB_OBJECT_UI_RESTRICTIONS`) | Medium. Supported natively on Windows 11 (Tona's Windows target `[repo]`). Requires careful ACL cleanup on exit and Windows CI probe tests matching `app/parse/integration/`. |

Policy for `stdio` servers (v2.2+):
- Run every `stdio` server through a single `tona-sandbox` launcher wrapper (mirroring `tona-parse`), with an automated probe test suite per OS verifying that a hostile child cannot read `~/.ssh` or `~/.config/tona/api-key`, write outside its scratch directory, dial arbitrary hosts, or spawn surviving background processes.
- Never allow runtime dependency fetchers (`npx`, `uvx`, `pipx`) or unpinned `:latest` images; catalog entries pin exact binary/archive SHA-256 digests and declared file/host grants.
- Because v2.0 ships remote Streamable HTTP connectors only, local `stdio` sandboxing does not block v2.0 delivery.

## 4. Prompt injection through tool results and descriptions

Indirect prompt injection through MCP tool outputs is demonstrated on our target use case: crafted Jira tickets hijacked an assistant connected to the Atlassian MCP server with the user's privileges (June 2025 `[secondary]`), and MCPTox (`arXiv:2508.14925`) measured 36.5% average attack success (up to 72.8%) and under 3% refusal across 20 agents when malicious instructions were embedded in 1,312 real-world tool descriptions `[read]`. Small 8B to 35B local models are at least as susceptible as frontier models `[estimate]`.

Effective defenses must rely on deterministic architecture in `tona-app` rather than asking the local model to ignore attacks:

1. Data/control separation inspired by CaMeL ([arXiv:2503.18813](https://arxiv.org/abs/2503.18813) `[read]`): CaMeL proves that tracking data provenance and enforcing capability policies outside the LLM blocks exfiltration even when the model is compromised. Full Python-interpreter planning (as in CaMeL's prototype) is brittle for small local models, so `tona-app` adopts its deterministic core:
   - Per-chat taint tracking: maintain a set of provenance labels on each chat turn (`user`, `local_doc`, `web`, `connector:<id>`). Once any untrusted external result enters context, the chat is marked tainted.
   - Capability policy gate: while a chat is tainted, any `write` or `destructive` tool call, and any cross-destination flow (data read from connector A or local notes/documents flowing into connector B or web search), forces an explicit approval card showing the exact destination and arguments, even if "this chat" auto-approval was active for reads.
2. Spotlighting tool outputs ([arXiv:2403.14720](https://arxiv.org/abs/2403.14720) `[read]`): Microsoft Research showed that delimiting and datamarking untrusted text reduced indirect injection attack success from over 50% to under 2% to 3.1% with minimal task degradation (encoding hurts small models, so avoid Base64 for 14B to 35B local models). `tona-app` applies delimiting with per-turn random boundary tags plus lightweight datamarking on untrusted free-text fields before inserting them into the model prompt.
3. Quarantined reader pass for free text (extending [84-egress-safety.md](84-egress-safety.md)):
   - Typed `structuredContent` validated against `outputSchema` (numbers, states, sensor readings, ticket IDs, dates) passes directly with size caps.
   - Untrusted third-party prose (wiki pages, ticket comments, emails) passes through a stateless, zero-tool extraction pass that returns only relevant facts and verbatim quotes checked against the source text. Full raw output is stored as an inspectable attachment in Sources so the user can read it without polluting the planner context.
4. Normalized, length-capped tool descriptions: strip control/bidi/hidden Unicode characters, drop server-supplied examples, cap description length, and prefer Tona's reviewed catalog descriptions over remote server text. Combined with SHA-256 schema pinning, this closes tool-poisoning and cross-server shadowing vectors.
5. UI rendering: render tool results as plain text or safe Markdown with no remote images (`Content-Security-Policy: default-src 'self'`), displaying raw hostnames for any link. Never implement MCP sampling.

## 5. Tool-count budget for small local models

Tool catalog bloat hurts both accuracy and latency on local hardware:
- LongFuncEval ([arXiv:2505.10570](https://arxiv.org/abs/2505.10570) `[read]`): across 128K open-weight models, function-calling accuracy drops 7% to 85% as tool count grows, 7% to 91% as tool responses lengthen, and 13% to 40% across multi-turn chats.
- Tool-DC ([arXiv:2603.11495](https://arxiv.org/abs/2603.11495) `[read]`): accuracy decay accelerates steeply for smaller models as candidate tools increase past 10 to 20.
- Real MCP catalogs are huge: the GitHub MCP server consumes ~55,000 tokens for 93 tools `[secondary]`, and Atlassian's remote MCP server exposes ~253 tools `[read, 85]`. Loading 253 tools would exhaust the 16K server default context and add multi-second prefill latency on every turn.
- Progressive/deferred tool loading solves both cost and accuracy:
  - Anthropic's Tool Search Tool (`defer_loading: true` + regex/BM25 search `[read]`) cut tool-definition token overhead by 85% (from ~72K-77K tokens to ~8.7K tokens) and raised MCP tool-selection accuracy from 49% to 74% (Opus) and 79.5% to 88.1% (Opus 4.5).
  - Semantic Tool Discovery ([arXiv:2603.20313](https://arxiv.org/abs/2603.20313) `[read]`): embedding retrieval selecting 3 to 5 tools out of 121 achieved 97.1% top-3 hit rate, 99.6% fewer tool tokens, and under 100 ms retrieval latency.
  - MCP-Zero ([arXiv:2506.01056](https://arxiv.org/abs/2506.01056) `[read]`): hierarchical on-demand tool discovery cut tokens by 98% across 2,797 tools.

Concrete budget for Tona's shipped launch models (`Inkling 2 Mini`, `Qwen4 35B-A3B`, `Ornith 1.5 35B-A3B`, `Ministral 3 14B Instruct`):

| Setting | Working default (`[estimate]`, to measure before v2.0 freeze) | Rationale |
|---|---|---|
| Hard cap of active tools in one request | 8 to 15 tools (default 12), including built-in notes/web tools | Stays below the steep decay knee observed in Tool-DC and LongFuncEval while fitting under ~2,500 prompt tokens. |
| Connector tool groups | Curated allowlist of 6 to 10 tools per connector (for example Atlassian: `search_confluence`, `get_page`, `search_jira`, `get_issue`, `create_issue`, `add_comment`) | Prevents 253-tool catalogs from entering retrieval or approval surfaces unless explicitly enabled by the user. |
| Dynamic/deferred loading | Hybrid two-tier selection in `tona-app`: (1) always keep core built-in tools + up to 3 recently used connector tools active; (2) when enabled tools exceed 12, retrieve top 5 to 8 candidate tools per turn via BM25/FTS5 (reusing `app/internal/index` with zero extra model load) or embeddings (`#48`), plus expose one `search_tools` meta-tool for explicit discovery. | Zero extra LLM round-trip for common turns, deterministic and fast (<10 ms in SQLite FTS5), and compatible with every local model without vendor-specific API flags. |
| Schema compaction | Strip verbose prose and examples from schemas sent to the model; keep full JSON Schema in `tona-app` for strict pre-call validation. | Saves 40% to 60% of schema tokens; validation errors return concise structured hints so the model can self-correct once. |
| Tool-output bounding | Cap inline tool output at ~4 KiB (with Lookback v2 `#554` automatically masking older large tool outputs in long chats); spill larger payloads to Sources with a summary and handle. | Prevents LongFuncEval's 7% to 91% degradation from oversized tool outputs and preserves prompt-cache efficiency. |

Required measurement before locking defaults (AGENTS.md rule 2): run a planned benchmark across `Inkling 2 Mini`, `Qwen4 35B-A3B`, `Ornith 1.5 35B-A3B`, and `Ministral 3 14B Instruct` at tool counts 5, 10, 15, 25, and 40 (with real catalog distractors and multi-connector mixes, >= 3 runs per cell) measuring tool-choice accuracy, valid JSON argument rate, end-to-end task completion, and injection resistance.

## 6. Model Scheduler (`#67`/`#551`), Tona API v1 (`#69`), and `tona-app` UI

### 6.1 Interaction with `ModelScheduler` (`#67` / `#551`)

In `tona-server`, [model_scheduler.h](../engine/server/scheduler/model_scheduler.h) coordinates GPU ownership (`GpuOwner::Coding` vs `GpuOwner::App`), keeps both models loaded when `can_co_reside` holds, queues coding requests with 5 s SSE keepalives while `tona-app` runs, auto-returns the GPU after `TONA_SCHEDULER_RETURN_S` (default 30 s), and accepts explicit `POST /admin/yield` `[repo]`.

Because `tona-app` executes every MCP call outside `tona-server`:
- Short tool calls (< 10 s): `AppGuard` ends as soon as the model finishes emitting the `tool_call` response. While `tona-app` calls the remote MCP server, the engine slot is idle; if no coding agent is waiting, the next continuation turn hits warm KV cache immediately.
- User approval waits (up to 10 min) and long MCP Tasks (`io.modelcontextprotocol/tasks`): as soon as `tona-app` enters a pending approval prompt or receives an MCP Task handle with expected duration > 10 s while `coding_waiting > 0` (visible in `/status`), `tona-app` proactively calls `POST /admin/yield`. Waiting coding agents immediately reclaim the GPU without waiting for the 30 s idle timer. When the tool finishes, `tona-app` resumes the chat using Tona's shared KV prefix checkpoints (`#552`), or displays the inline [scheduler-card.js](../app/web/js/scheduler-card.js) confirmation if a coding agent is actively running.

### 6.2 Alignment with Tona API v1 (`#69`)

- `tona-server` (`/tona/v1/status`, `/tona/v1/capabilities`, `/tona/v1/jobs`) stays strictly focused on local inference, hardware budgets, and engine jobs (transcription, OCR, index builds). It never stores MCP credentials or opens outbound sockets.
- `tona-app` owns `/api/extensions/*` and merges **engine jobs** (from `/tona/v1/jobs`) and **extension jobs** (persisted MCP Task IDs polled at `pollIntervalMs`, surviving browser reloads and app restarts) into one unified Jobs drawer in the UI. Cooperative cancellation sends `tasks/cancel` and marks the job "cancel requested".

### 6.3 UI for running tools, approvals, and undo/audit logs

1. Inline tool activity in Chat: short calls render as a compact collapsible status row ("Searched Jira (mcp.atlassian.com) · 1.8 s · 3 results") with expandable arguments, destination host, taint/reader-pass badge, and byte count.
2. Approval card (reusing `#546` web-search approval card design): shows connector name, exact destination host, tool name, user-set class (`write` / `destructive`), editable argument fields, any `PrivacyGuard` local-document warnings, and explicit scope buttons (`Allow once`, `Allow for this chat`, `Decline`; never `Always` for `destructive`). Elicitation (`input_required`) renders as a clearly labeled server form or browser URL link, never mixed into chat prose.
3. Connectors settings page: lists curated catalog connectors and user-added URLs ("Not reviewed" badge), connection status, OAuth account/scopes, per-connector "Read-only" toggle, per-tool class switches, schema-change diffs on hash mismatch, and a chat-level "Disable extensions in this chat" toggle.
4. Audit log and undo model: append-only local JSONL audit log (`0600` permissions under `tona-app` data dir) recording timestamp, chat ID, connector, host, tool name, class, approval decision, guard matches, duration, response bytes, and SHA-256 of arguments (optional plaintext preview for the user's own inspection, tokens always redacted). Local note changes already support task-level undo via `.tona-history/`; remote MCP writes cannot be undone automatically, so the audit entry displays a deep link or returned resource ID (for example Jira issue key or Home Assistant entity state before/after) so the user can reverse remote changes directly.

## 7. Staged v2 roadmap (no code in this PR)

| Stage | Scope | Gate before next stage |
|---|---|---|
| Stage 0: Foundations | Extract shared `app/internal/egress` dialer + `PrivacyGuard` from `app/internal/websearch`; add accepted dependency issues for `modelcontextprotocol/go-sdk` and OS keyring library; run the local-model tool-count measurement across Tona's launch models. | Measurement file committed under `research/measurements/`; unit tests green for shared SSRF dialer and LAN pinning. |
| Stage 1 (v2.0): Remote Streamable HTTP MCP | Implement `app/internal/extensions` (MCP `2026-07-28` client, OAuth 2.1 + CIMD + PKCE, OS keyring storage, SHA-256 definition pinning, user-set tool classes, Spotlighting + taint gate, FTS5/deferred tool selection <= 12 tools). Ship reviewed catalog entries for Home Assistant (LAN, read-only default) and Atlassian remote server (curated ~8-tool allowlist) + pure-text `SKILL.md` skills. | Full security test suite green: SSRF/DNS-rebinding table, OAuth `iss`/`resource` mismatch tests, schema rug-pull diff test, MCPTox poisoned-description tests, zero secret leakage in logs/traces, manual checklist on real Home Assistant and Atlassian instances. |
| Stage 2 (v2.1): Tasks, Jobs, and Scheduler Yield | Add MCP Tasks (`io.modelcontextprotocol/tasks`) durable polling, unified Jobs UI merging `#69` engine jobs and extension jobs, proactive `POST /admin/yield` during long approvals/tasks, and optional OpenAPI-to-tool adapter if requested. | Scheduler integration test: 30 s fixture MCP task yields GPU to waiting coding request and resumes chat with prefix reuse. |
| Stage 3 (v2.2+): Sandboxed Local `stdio` Servers | Build `tona-sandbox` per OS (Linux Landlock + seccomp + proxy; macOS Seatbelt; Windows AppContainer + Job Objects), ship reviewed SHA-256-pinned `stdio` catalog entries and scripted skills one OS at a time. | Per-OS hostile probe suite green in CI (matching `app/parse/integration/`); OSes without verified probe tests keep `stdio` disabled. |

## Sources

- MCP specification `2026-07-28`: [Changelog](https://modelcontextprotocol.io/specification/2026-07-28/changelog), [Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports), [Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization), [Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices), [Local Server Security](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security) `[read]`
- Go SDK and OS security libraries: [modelcontextprotocol/go-sdk](https://github.com/modelcontextprotocol/go-sdk) (v1.9.1, 2026-12-07), [anthropic-experimental/sandbox-runtime](https://github.com/anthropic-experimental/sandbox-runtime) (Apache-2.0), [landlock-lsm/go-landlock](https://github.com/landlock-lsm/go-landlock) (MIT), [zalando/go-keyring](https://github.com/zalando/go-keyring) (MIT) `[read]`
- Deferred tool loading: Anthropic, [Introducing advanced tool use](https://www.anthropic.com/engineering/advanced-tool-use) `[read]`
- Prompt injection and tool-calling papers:
  - CaMeL: Debenedetti et al., [Defeating Prompt Injections by Design (arXiv:2503.18813)](https://arxiv.org/abs/2503.18813) `[read]`
  - Spotlighting: Hines et al., [Defending Against Indirect Prompt Injection Attacks With Spotlighting (arXiv:2403.14720)](https://arxiv.org/abs/2403.14720) `[read]`
  - LongFuncEval: [arXiv:2505.10570](https://arxiv.org/abs/2505.10570) `[read]`
  - MCP-Zero: [arXiv:2506.01056](https://arxiv.org/abs/2506.01056) `[read]`
  - MCPTox: [arXiv:2508.14925](https://arxiv.org/abs/2508.14925) `[read]`
  - MCP-SafetyBench: [arXiv:2512.15163](https://arxiv.org/abs/2512.15163) `[read]`
  - Tool-DC: [arXiv:2603.11495](https://arxiv.org/abs/2603.11495) `[read]`
  - Semantic Tool Discovery: [arXiv:2603.20313](https://arxiv.org/abs/2603.20313) `[read]`
- Repository references `[repo]`: [85-app-extensions.md](85-app-extensions.md), [84-egress-safety.md](84-egress-safety.md), [74-document-parser.md](74-document-parser.md), [docs/use/features.md](../docs/use/features.md), [app/README.md](../app/README.md), [app/internal/websearch/egress.go](../app/internal/websearch/egress.go), [app/internal/websearch/approvals.go](../app/internal/websearch/approvals.go), [app/internal/websearch/guard.go](../app/internal/websearch/guard.go), [app/parse/internal/sandbox/sandbox_linux.c](../app/parse/internal/sandbox/sandbox_linux.c), [engine/server/scheduler/model_scheduler.h](../engine/server/scheduler/model_scheduler.h), [app/web/js/scheduler-card.js](../app/web/js/scheduler-card.js).

## Prior art

Change type: none (research note, no engine code).

- [CaMeL: Defeating Prompt Injections by Design](https://arxiv.org/abs/2503.18813), status: read. Adopted: provenance taint tracking and deterministic capability policy gates outside the LLM. Not adopted: full Python-interpreter planning loop, which is brittle on 14B to 35B local models.
- [Spotlighting: Defending Against Indirect Prompt Injection Attacks](https://arxiv.org/abs/2403.14720), status: read. Adopted: per-turn delimiting and lightweight datamarking of untrusted tool results. Not adopted: Base64 encoding, which degrades small-model comprehension.
- [LongFuncEval](https://arxiv.org/abs/2505.10570), [Tool-DC](https://arxiv.org/abs/2603.11495), [Semantic Tool Discovery](https://arxiv.org/abs/2603.20313), [MCP-Zero](https://arxiv.org/abs/2506.01056), status: read. Adopted: hard active-tool cap (8 to 15 tools per turn) with per-turn dynamic/deferred retrieval and bounded tool outputs.
- [MCPTox](https://arxiv.org/abs/2508.14925) and [MCP-SafetyBench](https://arxiv.org/abs/2512.15163), status: read. Adopted: normalized catalog descriptions, SHA-256 tool schema pinning, and attack test cases for v2 verification.
- [modelcontextprotocol/go-sdk](https://github.com/modelcontextprotocol/go-sdk), status: read (v1.9.1). Adopted: candidate Go MCP client supporting `2026-07-28` Streamable HTTP, OAuth 2.1 with CIMD, and Tasks extension.
- [anthropic-experimental/sandbox-runtime](https://github.com/anthropic-experimental/sandbox-runtime), status: read. Adopted: reference for cross-platform OS sandbox primitives (Linux Landlock/seccomp, macOS Seatbelt, Windows AppContainer/Job Objects) alongside Tona's existing Linux sandbox in `tona-parse`.

Search: manual web search and primary specification/paper/repository verification (`tools/papers/topics.toml` v1 has no MCP or app-extension topic, so `tools/papers/scan.py` was not used); topics: mcp-extensions, prompt-injection, tool-selection, os-sandboxing; terms: "Model Context Protocol", "Streamable HTTP", "CaMeL", "Spotlighting", "Tool Search Tool", "MCPTox", "Landlock", "AppContainer", "Seatbelt"; window: 2025-12-08..2026-12-08 (12 months); sources: arXiv, modelcontextprotocol.io, GitHub repositories, `research/84-egress-safety.md`, `research/85-app-extensions.md`.
