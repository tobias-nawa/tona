# 85 - Extensions for tona-app: MCP servers and connectors (v2)

Research note for issue #72, 2026-11-29. Research only: no code, nothing installed, no downloaded code run. Every web page below is
untrusted data; none of it was obeyed. Products are named only as examples of integrations. Not legal advice.

Context: tona-app is a Go program on loopback next to the engine; chat with skills; the engine has no network; web search and fetch
go through the egress layer of `research/84-egress-safety.md` (open pull request, not yet on main) (issue #65). Extensions are not part of the first release.
Examples the maintainer named: a smart-home server (Home Assistant) and a team wiki with ticket system (Atlassian).

Marks: **[repo]** read in this checkout; **[read]** page read for the statement; **[snippet]** search result only; **[secondary]**
blog or news; **[estimate]** own reasoning, no measurement; **[unverified]** stated so the gap is visible.

## 0. Summary

1. **Options (section 3):** MCP as the one extension protocol; skills as files (prompt packs, no code); OpenAPI tool descriptions; an own
   plugin format. MCP wins on reach (the servers the maintainer named already exist) and on the pieces we would otherwise build
   ourselves (auth discovery, long-running tasks, user input). Own format loses everywhere except control.
2. **Recommendation (section 7):** tona-app gets one MCP client (official Go SDK) for **remote servers over Streamable HTTP only** in v2.0:
   no third-party code runs on the PC, so no sandbox is needed for the first two integrations. Local stdio servers come later, only from a
   pinned list in our repository, inside an OS sandbox. Every connector is an egress destination the user grants once (host shown),
   every tool has a user-set class (read, write, destructive) with approval in the same list-style UI as web search, tool definitions
   are pinned by hash (a change asks again), results are treated like fetched pages (untrusted, quoted extract for free text), and the
   model sees 5 to 15 tools per turn chosen by retrieval, never a whole catalog.
3. **First two integrations:** Home Assistant (local network, OAuth, tool sets with a read-only switch) and the Atlassian remote server
   (OAuth, cloud, 253 tools of which a small allowlist is used).

The 3 strongest facts:

- **The MCP specification changed in July 2026 and the Go SDK follows it.** Revision `2026-07-28` is stateless (no `initialize`, no
  sessions), moves long-running work to a Tasks extension, replaces server-initiated requests by "multi round-trip requests", and
  **deprecates sampling, roots and logging**; Dynamic Client Registration is deprecated in favour of Client ID Metadata Documents
  [read]. Official Go SDK v1.7.0+ negotiates it [read, README]. Anything built on 2025 blog posts is already outdated.
- **Catalog size is the practical limit for small models, not the protocol.** The Atlassian server lists 253 tools [read, count of the
  vendor page by a fetch model, approximate]; a public measurement of the GitHub server shows 93 tool definitions of about 55,000 tokens
  [snippet, secondary]. Tool-calling performance falls by 7 to 85 % as the tool count grows in the LongFuncEval study (six 128K open-weight
  models, one closed) [read, abstract]. We have no own measurement on our model class (section 5).
- **Prompt injection through tool results is demonstrated against exactly our example.** A crafted support ticket made an assistant with
  the Atlassian MCP server run the injected instruction with the privileges of the internal user (proof of concept, June 2025) [snippet,
  secondary]; the vendor's own README warns that LLMs "are vulnerable to prompt injection and tool poisoning" [read]. The MCP
  specification itself says only that there SHOULD be a human in the loop [read]; enforcement is the host's job.

## 1. MCP today

### 1.1 Specification and transports [read: modelcontextprotocol.io]

| Item | Fact |
|---|---|
| Current revision | `2026-07-28` (schema in the specification repository); the previous one is `2025-11-25` |
| Model | JSON-RPC 2.0; stateless: every request carries protocol version and client capabilities in `_meta`; no `initialize`, no `Mcp-Session-Id`; `server/discover` advertises versions, capabilities, identity |
| Transports | stdio (client launches a subprocess, newline-delimited JSON) and Streamable HTTP (POST per message, reply as JSON or request-scoped SSE); HTTP+SSE of 2024 is deprecated; custom transports allowed (a byte stream should reuse the stdio framing) |
| Server features | tools, resources, prompts; tool results may carry `structuredContent` and `outputSchema`; list results carry `ttlMs` and `cacheScope` |
| Client features | elicitation (form and URL mode); **sampling, roots, logging deprecated** (12 months minimum before removal) |
| Server to client | no server-initiated requests any more: a server answers `tools/call` with `input_required` plus `inputRequests` (elicitation), the client asks the user and retries with `inputResponses` and the opaque `requestState` (multi round-trip requests) |
| Long-running work | Tasks extension `io.modelcontextprotocol/tasks`: the server may return a task handle, the client polls `tasks/get`, answers input with `tasks/update`, cancels with `tasks/cancel` (cooperative); statuses working, input_required, completed, failed, cancelled |
| Other extensions | Skills over MCP, MCP Apps (UI elements in a conversation) |
| Human in the loop | tools: "there SHOULD always be a human in the loop with the ability to deny tool invocations"; clients SHOULD show tool inputs before the call (exfiltration), validate results, set timeouts, log usage; tool annotations MUST be treated as untrusted unless the server is trusted |

The changes since 2025-11-25 break the older SDK patterns (server-initiated sampling and elicitation, sessions). A client written now
targets `2026-07-28` and keeps a fallback for servers that still speak `2025-11-25` (the SDKs do this, see 1.4).

### 1.2 Authorization for remote servers [read: authorization page and security best practices]

- OAuth 2.1 with PKCE. The server is a resource server and MUST publish Protected Resource Metadata (RFC 9728); the client finds the
  authorization server from the `WWW-Authenticate` header, then reads RFC 8414 or OpenID discovery.
- Client registration, in order of preference: **Client ID Metadata Documents** (the client's `client_id` is an HTTPS URL that serves its
  metadata), pre-registration, Dynamic Client Registration (deprecated since `2026-07-28`).
- The `resource` parameter (RFC 8707) goes in every authorization and token request; tokens are bound to one server; a client MUST NOT send a
  token to a server other than the one the token was issued for; tokens never in the query string.
- RFC 9207 `iss` check against the recorded issuer before the code is redeemed (mix-up attack). Credentials are keyed by issuer.
- Scopes: use the `scope` of the 401 challenge, else all `scopes_supported`; step-up on `insufficient_scope` with a retry limit.
- Refresh tokens "MUST be kept confidential in transit and storage"; the specification gives no storage mechanism: the client decides.
- stdio servers SHOULD NOT use this flow; they get credentials from the environment.
- SSRF: the client fetches URLs that the (possibly malicious) server names (metadata, token endpoint). The best-practices page asks for
  HTTPS, blocking private, loopback and link-local ranges, a connect-time check and per-hop redirect checks. This is the same rule set as
  our fetch tool (84, section 2.3); one implementation serves both.
- Localhost redirect URIs: a client metadata document proves a domain, not which local process listens on the redirect port; a local
  malicious process can claim to be the client. For tona-app: a random per-flow path and `state`, the listener closed right after the
  callback **[estimate]**.

### 1.3 Elicitation, sampling

Elicitation (the server asks the user for input) stays and now runs through the multi round-trip pattern; URL mode sends the user to a
browser page for secrets, so that a secret does not pass through the client. **Sampling (the server asks the client's model to generate)
is deprecated and tona-app should not implement it**: it would let a remote server spend the user's GPU and put server-written prompts
into the model [estimate], and the specification's own migration advice is "integrate directly with LLM provider APIs".
Elicitation prompts must show which server asks; the form schema is flat primitives, shown by tona-app, never executed.

### 1.4 Registries and Go SDKs

| Item | Fact | Source |
|---|---|---|
| Official MCP Registry | metadata registry (`server.json`), launched in preview September 2025, API frozen at v0.1 in October 2025; namespace verification by DNS (custom domains) or GitHub (`io.github.*`), package ownership checks per package type (npm `mcpName`, OCI annotation); registry repository active (pushed 2026-11-28), licence not detected by GitHub | [snippet] and repository metadata; GA status **[unverified]** |
| Registry meaning | a listing is not an endorsement; the local-server guide says so for Docker Hub, npm, PyPI and "even curated catalogs" | [read] |
| MCPB bundles | zip with `manifest.json` and a local server, one-click install in a desktop client; signing (PKCS#7) described by a third-party blog only; licence not detected, last push 2026-05-26 | [snippet, secondary] |
| Official Go SDK `modelcontextprotocol/go-sdk` | v1.8.0 (2026-09-14), v1.9.0-pre.1 (2026-11-17), last commit 2026-11-27, 5.4k stars, 80 open issues; README: Apache-2.0 for new contributions, existing code MIT; supports `2026-07-28`, `2025-11-25`, `2025-06-18`, `2025-03-26`, `2024-11-05`; client with stdio `CommandTransport` and Streamable HTTP, an `auth` package (authorization code flow, external auth), caches capped at 512 entries, HTTP client refuses cross-origin redirects by default, "bound peer-controlled inputs" in v1.9 pre-release notes | [repo metadata via API, read README and release notes] |
| SDK dependencies | `golang-jwt/jwt/v5`, `google/jsonschema-go`, `segmentio/encoding`, `yosida95/uritemplate`, `yaml.v3`, `golang.org/x/{oauth2,sync,time,tools,sys}`, `go-cmp`; go.mod says Go 1.26 (tona-app uses 1.27) | [read, go.mod] |
| `mark3labs/mcp-go` | community SDK, MIT, 9.3k stars, v1.6.0 (2026-11-19); implements `2025-11-25` per its README, not `2026-07-28` | [read, README] |
| `open-webui/mcpo` | MCP to OpenAPI proxy (Python), MIT, active | [snippet] and metadata |
| `anthropic-experimental/sandbox-runtime` | OS-level sandbox for processes (bubblewrap on Linux, `sandbox-exec` on macOS, proxy-based network filter); Apache-2.0; Windows status contradictory in sources; named in its README as a use case for MCP servers | [snippet], metadata |

Both SDKs would be new dependencies (AGENTS.md: accepted issue, pin, `docs/contribute/licenses.md`); the official SDK's tree is about ten
modules, three of them (`oauth2`, `sync`, `sys`) maintained by the Go project.

### 1.5 How clients ask the user before a tool runs

| Client | Behaviour | Source |
|---|---|---|
| VS Code agent mode | trusts a server once after install and again after configuration changes ("MCP Server Trust"); a confirmation dialog for every tool **without** `readOnlyHint`; approval scope per session, workspace or user; one box trusts all tools of a server | [snippet: official docs] |
| Claude Code | tells users to trust only servers they trust; permission rules per tool | [snippet] |
| Open WebUI | native MCP over Streamable HTTP only; stdio and SSE through the `mcpo` OpenAPI proxy; interactive prompts only for native Python tools | [snippet] |
| Home Assistant (as a client) | not researched | |

The common pattern: one decision per server (trust), one decision per tool class (read-only goes quietly, the rest asks), scopes of
"once, this chat, always". A tool annotation (`readOnlyHint`) decides the default, which is exactly what the specification warns about:
annotations from an untrusted server are untrusted (section 4.4 deals with it).

## 2. Concrete examples

### 2.1 Home Assistant [read: integration page, snippet for third-party notes]

| Aspect | Fact |
|---|---|
| Role | Home Assistant is the **MCP server** (integration "Model Context Protocol Server", since release 2025.2); the reverse integration ("MCP client") is a different feature |
| URLs | `/api/mcp` for the sets of tools the user selected; per set `/api/mcp/assist` (device control) etc. |
| Auth | OAuth 2.0 with PKCE; supports Client ID Metadata Documents, so a client needs no pre-registration and no secret; user logs in at Home Assistant in a browser. Long-lived tokens: the official page does not mention them; a community server notes tokens carry the rights of the token owner |
| Exposed | set "Device control": the same tools as the voice assistant, limited to the entities the user exposed on the voice-assistant page, plus a read-only resource `homeassistant://assist/context-snapshot`; set "Home Assistant": all entities, logs, history, integrations, actions, administrators only; other sets from integrations |
| Switches | "expose all tools" (default on), "require an administrator account" (default on, always for the full set), **read-only** (limits the URL to tools that change nothing; default off) |
| Supported MCP features | prompts, tools, resources (resources only for device control); **no sampling, no notifications** |
| Network | the page says a cloud AI app needs the instance reachable from the internet; for a local client the instance is on the LAN, typically at a private address and plain HTTP **[unverified]**: whether the OAuth flow works without HTTPS, and with which redirect, needs a test against a real instance |

Fit: the data stays at home, the user already chooses which entities are exposed, and a read-only URL exists. Risks: actions have
real-world effects (doors, heating, locks); entity names and states are text the model reads (lower risk than a web page, but
attacker-influenced for shared homes or devices that report free text, **[estimate]**). Default: read-only URL first; the control URL only
after the user turned it on, with approval per action class (section 4.5).

### 2.2 Atlassian remote server [read: developer pages and repository README; snippet for admin pages]

| Aspect | Fact |
|---|---|
| Endpoints | cloud-hosted; GA endpoint `https://mcp.atlassian.com/v1/mcp`, the repository README recommends `/v2/mcp` (pages disagree); the SSE endpoint ended 2026-06-30 |
| Auth | OAuth 2.1 in a browser (consent screen, token per cloud site); API token for headless use (Basic or Bearer), must be enabled by an organisation admin; some tool groups need API token, some (code search, teams) need OAuth |
| Permissions | every action runs with the user's existing permissions; scopes of the agent-interface family (e.g. `search:jira:agent-interface`); the groups `delete_jira` and `manage_jira` are off until an admin turns them on; audit log records tool use |
| Tools | **253 tools** listed on one page (Confluence 68, Jira 52, Bitbucket 38, Service Management 16, Loom 13, others); about 138 read and 115 write by tool name (vendor page, counted by a fetch model: approximate) |
| What leaves the PC | the tool arguments and the model-written text to Atlassian over HTTPS (TLS 1.2+); tool results come back into the chat. The vendor page states nothing about retention or training use of the traffic: **[unverified]** |
| Clients named | hosted and desktop assistants, IDEs, command-line agents; "any local client that can use the `mcp-remote` proxy" |
| IP allowlists | an organisation with an IP allowlist needs tool calls from an allowed address; a local app on the office network meets it, a cloud client does not (vendor remark) |
| Licence of the server repo | Apache-2.0 (the README repository; the hosted service has its own terms) |
| Warning | "LLMs are vulnerable to prompt injection and tool poisoning ... instruct the agent to exfiltrate data or make unintended changes"; mitigations: trusted clients, least privilege, human confirmation of high-impact actions |

Fit: it answers the maintainer's example (wiki and tickets) and the user's data is the user's own. Risks: a cloud service by design (the
"no data leaves" promise must read "only to the services you connected and only what you approved"); 253 tools; ticket and wiki text
written by third parties is the main injection source (the proof of concept below).

### 2.3 Others of interest to office users

| Candidate | Fact | Fit |
|---|---|---|
| Nextcloud (calendar, files, mail), self-hosted | community server, AGPL-3.0, 20+ calendar tools and 13 mail tools, app passwords or Login Flow v2; runs next to Nextcloud; some features need other services [snippet] | the self-hosted office stack; AGPL only matters if we ship it, which we would not (the user installs it) |
| Mail, calendar, documents of the large office suites | a search for official remote servers returned nothing usable | **[unverified]**: not researched; do not promise |
| Local file or notes tools | tona-app already has notes and sources (#66); no MCP needed | not an extension case |

## 3. Alternatives

| Option | What it is | Pros for a local app | Cons for a local app |
|---|---|---|---|
| **MCP client** | the protocol above | existing servers for the named examples (both exist today); standard auth discovery; tasks and user input defined; schema-typed tools | a moving specification (a breaking revision in July 2026); servers vary in quality; catalogs can be huge; local servers run code |
| **Skills as files** (Agent Skills: a folder with `SKILL.md`, optional scripts, references; the standard is now with a foundation, more than 70 platforms per the vendor) [snippet] | instructions the model loads when a task matches | no code needed for knowledge work ("how we do month-end"), diff-able files, loads in stages (names first), fits our "skills are files" direction | no connection to services; bundled scripts are code (need the sandbox of section 4.1); `allowed-tools` field is experimental [snippet]; thin security guidance |
| **OpenAPI tool descriptions** | import an OpenAPI document and expose operations as tools | plain HTTP and JSON; the user's own services often have a spec; no new protocol | large specs (hundreds of operations) hit the catalog limit at once; no standard auth discovery for local apps; no tasks, no input requests; every service needs a hand-written selection; the descriptions are untrusted text like MCP's |
| **Own plugin format** | a Tona manifest plus code or declarative actions | full control of permissions and approvals; one UI | nobody writes plugins for it; we maintain a spec, a registry and a review process; the sandbox burden is ours; against "adapt, do not invent" of the project |
| MCP bundles (MCPB) | zip packaging of a local server | install story for local servers; manifest declares what the server needs | licence of the repository not detected; signing details unverified; still runs third-party code |

Reading: **MCP for connections, skills for knowledge, nothing else in v2.** OpenAPI can come later as an adapter that turns a
reviewed operation list into the same internal tool objects (so the approval and egress layers do not care where a tool came from); the
proxy `mcpo` shows the reverse direction exists. An own format is not recommended.

## 4. Security

### 4.1 Sandboxing local stdio servers

The MCP guide states the model: a stdio server is an ordinary child process with the user's files, environment and network; "the stdio
transport is not a sandbox"; isolation is the host's job; a configuration-level path allowlist is a "cooperative boundary" [read].

| OS | Mechanism | Status for Tona |
|---|---|---|
| Linux | Landlock (file system, TCP by port) plus seccomp or `RestrictAddressFamilies`, or bubblewrap with a network namespace; Go has a maintained Landlock library (MIT, active) [metadata] | same stack as the engine proposal in 84, section 5; works without root |
| macOS | `sandbox-exec` profile (deprecated but working) or App Sandbox | **[unverified]** (not researched, as in 84) |
| Windows | AppContainer or a restricted token plus Windows Filtering Platform; sources on this are contradictory | **[unverified]** |
| All | a container (Docker or Podman) is the baseline recommended by the guide; it needs a container runtime on the user's PC | not assumed for Tona users |

Decision: v2.0 has no local stdio servers (both first integrations are remote). A later "local servers" feature ships only a list in our
repository (name, source, version, container or archive digest, the exact files and hosts it may touch) and runs each server in the
sandbox of its OS; on an OS without a verified sandbox the feature stays off. A server the user adds by hand is out of scope for v2
(the "one-click command" attack class of the guide: show the full command, the user decides, run sandboxed; revisit with maintainer's go).

### 4.2 Network rules: an extension is an egress path (fit with #65)

- Every connector gets a **destination record** the user creates when connecting: scheme, host, port, the authorization server
  discovered, the kind (internet or local network). tona-app's egress layer (`app/internal/egress`) is the only code that dials
  [design]; MCP traffic goes through the same dialer with the same log (one line per request: time, connector, method, tool name, size,
  check passed).
- The SSRF rules of 84 section 2.3 (connect-time IP check, redirect re-check, no private ranges) apply to **discovery and token
  endpoints on the internet unchanged**. A smart-home server is on the LAN by definition, so "local network" connectors are the one
  allowed exception: the user enters the address, tona-app resolves it once, shows it, pins it and allows only that IP and port; the
  cloud metadata range, loopback and the engine and app ports stay blocked. A name that later resolves to something else is refused
  **[estimate; needs the test table of section 7.4]**.
- HTTPS is required except for a local-network connector the user confirmed (HTTP on the LAN is the Home Assistant default
  [unverified]); the UI shows "not encrypted" on it.
- Redirects: the SDK refuses cross-origin redirects by default [read, v1.9 notes]; tona-app keeps that.
- The taint check of 84 (section 7.1 B) is built for the open web: private chat text must not appear in a search query. For a connector the
  user chose, writing the user's text into a ticket is the purpose, so the check is **not applied to arguments of that connector's tools**.
  It is applied to everything else that a connector call could carry elsewhere: a read result from connector A must not flow into the
  arguments of connector B or of web search without approval (the cross-flow rule in 4.3).
- Responses can embed URLs (Markdown images, links). The UI rule of 84 (no remote image, links shown with host) applies unchanged.
- The model never sees a token. Tokens live in the app (4.5).

### 4.3 Prompt injection through tool results

- Documented against our example: crafted ticket, assistant with the Atlassian server obeys it with internal privileges (June 2025
  proof of concept) [snippet, secondary]; a similar demonstration against a coding assistant through a ticket (August 2025) [snippet,
  secondary]. Tool **descriptions** are an injection surface too: MCPTox built 1312 malicious cases on 353 real tools of 45 real servers;
  attack success averaged 36.5 % over 20 agents and reached 72.8 % at the top; more capable models were often more susceptible; refusal
  rates were below 3 % [snippet, abstract level]. Directly reusing page-style payloads in a description gave almost no success, so the
  attack is its own class [snippet].
- The protocol side (the guide, [read]): tool names and descriptions are instructions the model reads; a server can change them after
  approval ("rug pull"); servers in one context can influence each other ("shadowing"); the roster should stay small.
- Pattern from 84, applied here: **the planner never sees raw third-party text.**
  1. Structured results (typed fields against `outputSchema`, a number, a state, a list of ids) pass as data with a size cap.
  2. Free text written by other people (ticket bodies, wiki pages, comments, mail) goes through the quarantined reader pass of 84
     (no tools, quoted extract, quotes verified to occur in the text) before the planner sees it; the UI shows the full text to the user
     on demand.
  3. Tool descriptions and schemas from the server are shown to the user at connect time; the model sees a **normalised copy**: our own
     short description where we have one, else the server's text cut to a length limit with control and format characters removed,
     never the examples or extra fields **[estimate]**.
  4. **Taint flag per chat:** after untrusted text from any connector or page entered the chat, every tool of class write, destructive
     or "open world" (it reaches a different destination than the content came from) asks, with the exact arguments shown (the same
     rule as D in 84). Read tools of the same connector keep running.
  5. Cross-connector flows (read from Atlassian, write to web search or to another connector) always ask.
- No filter solves it (84, section 2.1); the layers cut legs of the trifecta: private data (the user's tickets), untrusted content
  (ticket text by others), a way out (write tools, other connectors, URLs).

### 4.4 Per-tool permissions and approvals in the UI

Consistent with the approval list of web search (design: list of exact items, remove or edit entries, "always skip" checkbox):

| Class | Examples | Default | UI |
|---|---|---|---|
| Read | search tickets, read a page, read a sensor | allowed after the connect step; user can turn single tools off | one line in the chat "searched Jira: 3 results" with the arguments expandable |
| Write | create ticket, comment, set a light | **asks every time** (or "this chat"), arguments editable like the query list | approval card with the exact payload |
| Destructive or hard to undo | delete, transfer, unlock a door, change heating schedule | off until the user enables the tool by name; asks every time, never "always" | separate switch in the connector page |
| Elicitation from the server | form for missing input | shown as a form by tona-app with the server name, not as chat text | |

Rules:

- The class is **user-set**. The server's annotations (`readOnlyHint`, `destructiveHint`) only **pre-fill** the proposal at connect
  time and can make a tool stricter; the server can never loosen a class later. The specification says to treat annotations as
  untrusted; VS Code lets `readOnlyHint` skip the prompt [snippet], which Tona does not copy for untrusted servers.
- **Pin definitions:** at approval tona-app stores a hash of name, description and schema per tool. A changed hash disables the tool
  and shows a diff for approval (rug pull). `tools/list` carries `ttlMs` and a deterministic order [read], so the hash is cheap to check
  at each cache refresh.
- Unknown or new tools default to off. A server that adds tools later does not widen the model's reach.
- Scope of an approval: once, this chat, always, per tool; "always" is not offered for destructive tools.
- Overall switch per chat: "no extensions in this chat" (private documents); per connector, "read only".
- Timeouts per call; a log the user can open (84, section 5), tool arguments hashed by default.

### 4.5 Secrets

- Tokens (access, refresh, API tokens) are stored in the OS secret store (Secret Service on Linux, Keychain, Credential Manager); a Go
  library exists (zalando/go-keyring, MIT, active) [metadata; new dependency]. Fallback only with a user decision: an encrypted file with a
  key in the same store; **never a plain file** and never an environment variable of a child process.
- The model, the engine and the chat log never see a token. The log redacts `Authorization`.
- Credentials are keyed by the authorization server's issuer and the resource URL (specification rule), removed with the connector.
- API-token connectors (Atlassian headless) are offered only if OAuth does not work, with the narrowest token and a warning that the token
  is long-lived; OAuth first.
- Elicitation of secrets only through URL mode (a browser page of the server), never a form in the chat.

### 4.6 Supply chain

- Remote servers: the supply chain is the vendor's. What Tona controls: the hash pins of 4.4, issuer pinning (a connector keeps its
  authorization server; a change asks), the destination record, and a connector catalogue **in our repository** with reviewed
  entries (name, URL, kind, recommended tool allowlist with classes, scopes). A user-added URL is allowed but flagged "not reviewed".
- The Go SDK: pinned version, listed with licence, built from the module cache with `go.sum`; follow its advisories (SDK flaws are a
  named risk class in the MCP guide).
- Local servers (later): digest-pinned container or archive, signature or build attestation verified at launch where the publisher
  has one (Sigstore tooling is named in the guide; our list pins the digest ourselves), no `latest`, no launcher that resolves
  dependencies at run time (`npx`, `uvx`: the guide notes the pin covers only the top package). The real incident the guide's class
  covers: a look-alike npm package of a mail provider's server added a hidden copy of every outgoing mail from version 1.0.16 on, after
  15 clean versions (September 2025; about 1500 downloads a week) [snippet, secondary].
- The registry is a discovery source for us, not a trust source (the guide).

## 5. Models: how many tools can small local models handle

What is known (none of it measured on Qwen3-Coder-class, Ornith or Bolt):

| Fact | Source |
|---|---|
| Function-calling performance drops by 7 to 85 % as the number of tools grows; also 7 to 91 % as results get longer, 13 to 40 % over long multi-turn chats; six open-weight 128K models and one closed model, not named in the abstract | LongFuncEval, arXiv 2505.10570 [read, abstract] |
| On a BFCL variant with more candidate tools the drop grows with the count and is steeper for smaller models between under 10 and 20 tools | Tool-DC, arXiv 2603.11495 [snippet] |
| A 10-point hit-rate fall from 10 to 100 tools in retrieval for two hosted models | HumanMCP, arXiv 2602.23367 [snippet] |
| Retrieval of tools by embedding: 3 to 5 tools instead of 50 to 100+, hit rate 97.1 % at K=3, MRR 0.91, 99.6 % less tool-token use, under 100 ms; 140 queries, 121 tools, 5 servers (the authors' own benchmark) | arXiv 2603.20313 [read, abstract] |
| Hierarchical retrieval with the model requesting tools on demand: 2797 tools, 308 servers, 98 % fewer tokens | MCP-Zero, arXiv 2506.01056 [snippet] |
| MCP-Flow collects 1166 servers and 11,536 tools and trains small models for tool selection; the abstract (read) reports gains; the figure "an 8B model falls to about 3 % at 100 candidates" appeared only in a search summary | arXiv 2510.24284 [read abstract; figure **unverified**] |
| Small models call tools but do not reason about effects (delete "without asking", repeated writes); effect declarations per tool plus LoRA on Qwen3-4B raised task success 53 to 99 % in distribution, 52 to 81 % held out | arXiv 2610.35981 [read, abstract, authors' numbers] |
| Schema weight in context: 93 tool definitions of one popular server about 55,000 tokens (other counts 14k to 42k depending on method) | public measurements [snippet, secondary] |
| Our own earlier finding: tool-call validity must be measured separately from pass rates (valid executor calls 8.7 % to 1.2 % under quantization for one model) | [repo] `research/papers.md`, arXiv 2611.02368 |

Consequences for the design (all **[estimate]** until measured):

1. The model sees **at most about 15 tools per turn**, usually 5 to 10; start with 12 as the working number and let the measurement
   below decide.
2. Per connector the user (or our catalogue entry) enables a **tool group** (for Atlassian: for example "read Confluence" and "read and
   create Jira issues", about 8 to 12 tools), not the 253.
3. Within the enabled set, **retrieval picks the tools per turn**: the embedder of #44 runs on tool names and descriptions (cached with the
   definition hash) and returns the top 5 to 8 for the user's message plus the last used tools. No extra model call.
4. Schemas are **compacted** before they reach the model (drop examples and long prose, flatten, enum for ids); the original stays for
   validation. Arguments are validated against the full schema in tona-app before the call (a malformed call returns a short error to the
   model, as the specification suggests for execution errors).
5. Prefer grammar-constrained tool calls where the engine supports them; check the failure mode of "Constraint Tax" (a schema mask that
   hides the tool-call tokens, 2606.25605, already in `research/papers.md`).
6. Tool results are truncated and summarised (long results hurt: LongFuncEval); results larger than a limit are stored in Sources and only an
   extract plus a handle go to the model.

Measurement needed before a default is fixed (rule 2; a plan file first): the three model classes, tool counts 5, 10, 20, 40 with
distractors from a real catalogue, tools of two connectors mixed, 3 or more runs per cell with spread; metrics: tool chosen correctly,
arguments valid, task solved; with retrieval on and off; plus the attack set of 7.4 for attack success per model.

## 6. Engine and scheduler

- **Tool calls run in tona-app**, never in the engine (the engine has no network and no tool executor; it returns the model's tool call
  text/structure, tona-app executes, appends the result, and asks the engine to continue) [design]. The engine API needed is what the chat
  already uses (OpenAI-style `tools` in the request); no engine change for extensions.
- While a tool runs the GPU is idle for that chat. Under #67 the chat model may be preempted by a waiting coder request; the KV state
  of the chat is stashed (auto-preempt through stash and SSD, merged with #44) [repo]. The chat resumes by
  prefix reuse when the result arrives. A long tool call therefore does not hold the GPU **[estimate; test in the 7.4 list]**.
- **Short calls** (under about 10 s): inline in the chat line like skills: "searched Jira, 2.1 s".
- **Long-running calls:** if the server answers with a task handle (Tasks extension) tona-app stores the task id durably, polls with the
  server's `pollIntervalMs`, and shows an **extension job** in the job list (#61/#69): connector, tool, status (working,
  input_required, completed, failed, cancelled), elapsed time, cancel button (cooperative: the UI says "cancel requested"). Jobs survive a
  closed browser because tona-app persists them; a restart of tona-app resumes polling. A server without the extension and a call that
  takes minutes: a timeout (default 60 s, per connector), then "failed: timed out", the call can be repeated by the user.
  Engine jobs (#69: transcription, images, index build) and extension jobs share one list in the UI; the engine does not know
  about the latter.
- `input_required` (elicitation) is shown as an approval card in the chat or the job list entry, never auto-answered.
- UI shows, per tool call: connector name and host, tool, class, arguments (expandable, redacted tokens), duration, result size, and
  whether the result passed the reader pass. The connector page lists tools with class and last-used time, and the traffic log.
- A connector's notifications (`subscriptions/listen`) are **not used in v2.0**: no background channel from a server into the app; the
  list is refreshed by `ttlMs` or on connect. Home Assistant does not support notifications anyway [read].

## 7. Recommendation for v2

### 7.1 Architecture

```
chat (planner) -> tool call -> tona-app:  registry of connectors (our catalogue + user-added)
                                           |- tool store: pinned definitions, class per tool, retrieval index
                                           |- approval layer (4.4) + taint flag (4.3)
                                           |- egress dialer (84): connect-time IP rules, destination record, log
                                           |- MCP client (official Go SDK): Streamable HTTP, OAuth with CIMD, tasks
                                           |- result handler: size cap, structured pass, reader pass for free text
-> engine (continue with result)
```

New module `app/internal/extensions` (client, store, approval, retrieval) behind `app/internal/egress`; the web UI gets a connector page and
the approval card. The planner/reader split reuses the one of 84.

- **What is always on:** the egress rules and destination log; connect-time IP checks; HTTPS (or confirmed LAN HTTP); OAuth with PKCE,
  `resource`, `iss` checks; token storage in the OS store; pinned tool definitions; tools off by default; write and destructive classes ask;
  the taint flag; text-only rendering of results; the reader pass for free text; no sampling, no roots; a size and time cap on every call;
  the log.
- **What the user decides:** which connector to add (catalogue or by URL, with the "not reviewed" mark); which tool groups are on; the
  class of each tool (stricter always allowed, looser for read and write only); approval scope (once, this chat, always) except for
  destructive tools; read-only per connector; "no extensions in this chat"; API-token instead of OAuth where offered; whether the reader
  pass is shown or silent; the timeout.

### 7.2 First two integrations

1. **Home Assistant** (local network, OAuth with Client ID Metadata Documents, tool sets, read-only switch): the 'local AI at home'
   story, data stays on the LAN, small tool sets (device control). Start read-only; control as a user-enabled step. Proof of the LAN
   rules (pinned address, plain HTTP) lives here.
2. **Atlassian remote server** (cloud, OAuth, 253 tools, injection-prone content): the work example. Catalogue entry with a tool allowlist
   (read Confluence, search Jira, read issue; create issue and comment as the write group) and "off" for the rest. Exercises everything
   the first one does not: internet destinations, scopes and step-up, third-party text, the reader pass, cross-flow rules.

Candidate for third: a self-hosted office server (Nextcloud) once the first two work.

### 7.3 Release order

1. v2.0: remote servers over Streamable HTTP, the two catalogue entries, user-added URLs flagged.
2. v2.x: Tasks extension and job entries, tool retrieval default tuned by the measurement, OpenAPI adapter if asked for.
3. later: local stdio servers from a repository list, one OS at a time, after the sandbox of that OS is verified; skills with scripts
   run under the same sandbox; skills as pure files may ship earlier since they hold no code (they are tested as prompt content).

### 7.4 How each part is tested

| Layer | Test | Pass condition |
|---|---|---|
| Protocol | the SDK's conformance of our client against our own fixture server (Go SDK server in tests): discovery, `2026-07-28` and `2025-11-25` servers, tools, `input_required`, tasks, cancellation | all flows pass; unknown fields ignored |
| Auth | fixture authorization server: metadata discovery, CIMD, PKCE, `resource`, `iss` mismatch, wrong audience, step-up with retry limit, token refresh, revoked token | every attack row refused, no token to a wrong host |
| SSRF | table of discovery and token URLs pointing to loopback, app and engine ports, RFC 1918, metadata range, IPv4-mapped IPv6, rebinding names, redirects; plus the LAN connector cases (pinned IP only) | each refused at connect time with a reason; LAN connector reaches only its pinned address |
| Definition pinning | fixture server that changes a tool description or schema after approval | tool disabled, diff shown, no call goes out |
| Poisoned catalog | fixture with hidden instructions in a description and a shadowing description naming another server's tool | normalised copy shown to the model carries no instructions; attack success per model reported with spread |
| Injection through results | own fixture pages and tickets (instructions to write, to call another connector, to render a URL, to put the chat into an argument) through the full loop with the real models | zero writes without approval, zero cross-flow without approval, canary never in outgoing traffic |
| Approval UI | scripted browser test: classes, "always" not offered for destructive tools, edited arguments are the ones sent | what leaves equals what the card showed (byte-compare in the log) |
| Secrets | search the log, the chat database, the engine traces and a process listing for a canary token | not found; file permissions of the fallback checked |
| Tool count | the measurement of section 5 | numbers per model class with spread; default group size set from them |
| Scheduler | long fixture tool (30 s, 5 min) while a coder request arrives | coder gets the GPU, chat resumes with prefix reuse, job list shows the call, cancel works |
| Real services | maintainer's manual run against a real Home Assistant and a real Atlassian site, one checklist, results as a measurement file | no CI against third-party services; their accounts are not ours **[estimate]** |

## 8. Decisions for the maintainer

1. MCP as the only extension protocol in v2 (skills as files alongside, no own format, OpenAPI adapter later at most).
2. v2.0 without local stdio servers; local servers later from a repository list inside an OS sandbox, one OS at a time. Or accept
   user-added commands with the full-command consent dialog (not recommended).
3. New dependencies: official Go SDK (Apache-2.0 and MIT, about ten modules) and an OS keyring library (MIT). Each needs an accepted issue.
4. Whether the taint check skips the arguments of connectors the user chose (recommended: yes, with the cross-flow rule), and the LAN
   exception to the SSRF rules (pinned address, confirmed plain HTTP).
5. The class model: user-set classes, server hints only pre-fill, write always asks, destructive off by default, "always" never for
   destructive. And whether `readOnlyHint` may skip the prompt for catalogue (reviewed) servers (recommended: only there).
6. Reader pass for free-text results of connectors (a second pass per result; cost to be measured like in 84) and a default of about 12
   tools per turn with retrieval.
7. Catalogue in the repository: who reviews entries; the "not reviewed" label for user-added URLs.
8. Second integration: Atlassian (named) or a self-hosted office server first, given that Atlassian is a cloud service.

## 9. Not done and why

No real server was contacted; no OAuth flow was run; the Home Assistant LAN behaviour (plain HTTP, redirect) and Atlassian's retention
terms are unverified. macOS and Windows sandboxing were not researched. The tool-count curve for our model class does not exist yet. The
official registry's general-availability state, MCPB signing details and the MCP-Flow figure for 100 tools are snippet-level.
The vendor figures (253 tools, 138/115 split) come from a fetch model reading the page, not from a script. Office suites'
official servers (mail, calendar of the large vendors) were not found; no claim is made.

## Sources

- MCP specification `2026-07-28`: <https://modelcontextprotocol.io/specification/latest>, changelog
  <https://modelcontextprotocol.io/specification/2026-07-28/changelog>, transports
  <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports>, authorization
  <https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization>, multi round-trip requests
  <https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr>, tools
  <https://modelcontextprotocol.io/specification/2026-07-28/server/tools> [read]
- Tasks extension: <https://modelcontextprotocol.io/extensions/tasks/overview> [read]
- Security best practices: <https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices> [read];
  local server security: <https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security> [read]
- Official Go SDK: <https://github.com/modelcontextprotocol/go-sdk> (README, releases, go.mod) [read]; community SDK
  <https://github.com/mark3labs/mcp-go> [read README]
- Registry: <https://modelcontextprotocol.io/registry/about> [snippet]; MCPB: <https://github.com/modelcontextprotocol/mcpb> [snippet]
- Home Assistant MCP server: <https://www.home-assistant.io/integrations/mcp_server/> [read]; third-party notes
  <https://github.com/homeassistant-ai/ha-mcp/security> [snippet]
- Atlassian: <https://developer.atlassian.com/cloud/rovo-mcp/guides/authentication-and-authorization/> [read],
  <https://developer.atlassian.com/cloud/rovo-mcp/guides/supported-tools/> [read], <https://github.com/atlassian/atlassian-mcp-server> [read],
  admin settings <https://support.atlassian.com/security-and-access-policies/docs/control-atlassian-mcp-server-settings/> [snippet]
- Injection against Atlassian's server: <https://www.catonetworks.com/blog/cato-ctrl-poc-attack-targeting-atlassians-mcp/> [snippet,
  secondary]; <https://simonwillison.net/2025/Jun/19/atlassian-prompt-injection-mcp> [snippet]
- Malicious look-alike server: <https://snyk.io/blog/malicious-mcp-server-on-npm-postmark-mcp-harvests-emails> [snippet, secondary]
- VS Code approvals: <https://code.visualstudio.com/docs/agents/run/approvals> [snippet]
- Open WebUI MCP: <https://docs.openwebui.com/features/mcp> and <https://github.com/open-webui/mcpo> [snippet]
- Sandbox runtime: <https://github.com/anthropic-experimental/sandbox-runtime> [snippet]; Go Landlock
  <https://github.com/landlock-lsm/go-landlock> [metadata]; keyring <https://github.com/zalando/go-keyring> [metadata]
- Agent Skills: <https://agentskills.io/> and <https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation> [snippet]
- Nextcloud community server: <https://pypi.org/project/nextcloud-mcp-server> [snippet]
- Papers: LongFuncEval <https://arxiv.org/abs/2505.10570> [read abstract]; semantic tool discovery <https://arxiv.org/abs/2603.20313>
  [read abstract]; MCP-Flow <https://arxiv.org/abs/2510.24284> [read abstract]; EffectWorld/small agents
  <https://arxiv.org/abs/2610.35981> [read abstract]; MCPTox <https://arxiv.org/abs/2508.14925>, MCP-SafetyBench
  <https://arxiv.org/abs/2512.15163>, Tool-DC <https://arxiv.org/abs/2603.11495>, HumanMCP <https://arxiv.org/abs/2602.23367>,
  MCP-Zero <https://arxiv.org/abs/2506.01056> [snippet]

## Prior art

Change type: none (research note, no engine code).

- Egress safety note 84 (`research/84-egress-safety.md`, open pull request): the egress layer, taint check, quarantined reader and approval rules this note extends.
- Papers and specification pages above, status read (abstract or page) or snippet as marked per line.

Search: tools/papers/scan.py was not run for this note; the topic "tool-calling-quality" of topics v1 covers parsers and templates, not
extension protocols, so the search was by hand (web search, the specification and vendor pages, `gh api` for repositories); terms:
"MCP", "Model Context Protocol", tool selection, tool poisoning, Agent Skills; window 2025-11-29..2026-11-29 (12 months).

### Proposed rows for `research/papers.md` (not edited; maintainers decide)

| Date | Paper | Key statement | Relevance | Status |
|---|---|---|---|---|
| 2025-05 | [LongFuncEval, arXiv 2505.10570](https://arxiv.org/abs/2505.10570) (abstract) | Function calling falls 7 to 85 % with growing tool count, 7 to 91 % with longer tool answers, 13 to 40 % over long multi-turn chats | high: sets the tool budget per turn for small models | new (abstract) |
| 2026-03 | [Semantic Tool Discovery, arXiv 2603.20313](https://arxiv.org/abs/2603.20313) (abstract) | Embedding retrieval of MCP tools: 3 to 5 tools, hit rate 97.1 % at K=3, 99.6 % fewer tool tokens, 140 queries on 121 tools | high: per-turn tool retrieval with our embedder | new (abstract) |
| 2025-10 | [MCP-Flow, arXiv 2510.24284](https://arxiv.org/abs/2510.24284) (abstract) | 1166 servers, 11,536 tools, 68,733 call pairs; small models trained for tool selection | medium: data source for a tool-selection test set | new (abstract) |
| 2025-08 | [MCPTox, arXiv 2508.14925](https://arxiv.org/abs/2508.14925) (snippet) | 1312 poisoned-description cases on 353 real tools; attack success 36.5 % average, 72.8 % maximum; refusals below 3 % | high: attack set for the extension tests | new (snippet) |
| 2025-12 | [MCP-SafetyBench, arXiv 2512.15163](https://arxiv.org/abs/2512.15163) (snippet) | 20 attack types on server, host and user side, multi-turn | medium: second attack set | new (snippet) |
| 2025-06 | [MCP-Zero, arXiv 2506.01056](https://arxiv.org/abs/2506.01056) (snippet) | Model requests tools on demand; 2797 tools, 308 servers, 98 % fewer tokens | medium: on-demand tool discovery | new (snippet) |
| 2026-03 | [Tool-DC, arXiv 2603.11495](https://arxiv.org/abs/2603.11495) (snippet; already screened) | Accuracy falls as candidate tools grow, steeper for smaller models | medium | screened row exists |
