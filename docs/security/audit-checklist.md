# Security audit checklist and report template

Companion reference for the `security-audit` skill
([tools/agent_files/security-audit.md](../../tools/agent_files/security-audit.md)). Load this file during Phase 3
(manual deep-dive) and Phase 5 (report authoring) of an audit.

## Trust boundaries

```mermaid
flowchart LR
    U["Untrusted files (PDF, ZIP, XML, SVG, Media, GGUF)"] --> P["tona-parse sandbox"]
    U --> E["app/internal/extract and engine/gguf"]
    B["Browser or WebView (Host, Origin, CSP, Cookie)"] --> A["tona-app (127.0.0.1:8667)"]
    C["API clients and agents (API key)"] --> S["tona-server (127.0.0.1:8662)"]
    P --> A
    E --> A
    A --> S
    A --> OS["OS integrations (DB, notes, schedule, notifications)"]
    R["Release server and HTTPS"] --> UP["tona update (minisign Ed25519 + SHA-256)"]
    UP --> BIN["Installed binaries and configs (~/.config/tona)"]
    S --> CACHE["Prompt and Lookback caches (0700/0600)"]
```

## Phase 3: Manual deep-dive checklists by attack surface

Inspect live source files line by line for every in-scope area. Record exact file paths, line ranges, and verified
controls as you go. Do not hand-wave an area based on documentation alone.

### A1: Untrusted file, document, media, OCR, and GGUF parsers

Primary targets: `app/parse/internal/{pdf,office,sheet,doc,sandbox}/`, `app/internal/extract/`, `app/internal/documents/`,
`app/internal/index/`, `app/internal/parseclient/`, `app/internal/charts/`, `engine/gguf/`, `engine/server/api_image.cpp`.

- ZIP and archive safety (`office_zip.go`, `docx.go`, `pptx.go`, `odf.go`, `ods.go`, `epub.go`, `app/parse/internal/office/`):
  verify per-entry uncompressed size caps, total expanded byte caps, compression-ratio limits, entry count caps, and
  rejection of ZipSlip paths (`..`, absolute paths, drive prefixes, symlink entries).
- XML and markup parsers (`xml_einvoice.go`, `html.go`, `rtf.go`, `eml.go`, `app/internal/charts/svg.go`): verify that
  external entities (XXE), DTD entity expansion (billion laughs), external DTD fetches, and unbounded nesting are blocked.
- Subprocess, OCR, and media conversion (`documents/ocr.go`, `extract/image_convert.go`, `parseclient/`, `app/parse/`):
  verify no shell interpolation (`sh -c`, `cmd /c`), no option/argument injection from filenames starting with `-`, strict
  executable allowlists, and bounded execution timeouts.
- Sandbox confinement (`app/parse/internal/sandbox/`): verify OS sandbox enforcement (seccomp/Landlock/Seatbelt/AppContainer
  or fallback), file descriptor inheritance, environment scrubbing, and failure behavior when sandboxing is unavailable.
- Memory and OOM DoS (`image_bmp.go`, `image_gif.go`, `image_tiff.go`, `engine/server/api_image.cpp`, `structured.go`):
  check image dimension and pixel-count caps before allocation, streaming vs full-buffer reads, and JSON/CSV nesting or
  row caps.
- SQL and FTS5 injection (`documents/query_exec.go`, `documents/fields_db.go`, `documents/store.go`, `index/query.go`,
  `index/store.go`): verify all user-controlled values use bound parameters, dynamic column/table names come from closed
  allowlists, and FTS5 query syntax cannot cause unintended operator injection or resource exhaustion.
- GGUF and tokenizer parsing (`engine/gguf/gguf.cpp`, `tokenizer.cpp`, `quant*.cpp`): check signed/unsigned integer
  overflows in header counts, string/array lengths, tensor dimension products, file offset bounds, and vocabulary indices.

### A2: Local HTTP/SSE APIs, authentication, and Web UI

Primary targets: `engine/server/{request_guard.cpp,http_util.cpp,routes_*.cpp}`, `app/internal/server/{guard.go,session.go,token.go,server.go,stream.go,web_search.go,attachments.go,audio.go}`,
`app/internal/websearch/{guard.go,egress.go}`, `app/web/`.

- Listener binding and auth enforcement: confirm `127.0.0.1:8662` and `127.0.0.1:8667` defaults; confirm non-loopback
  binds fail closed without an API key (unless `--allow-no-auth` is passed) and require auth on `/status`.
- Host, Origin, CORS, CSRF, and DNS rebinding (`request_guard.cpp`, `app/internal/server/guard.go`): verify strict `Host`
  validation (rejecting arbitrary domains and bracket/port tricks), `Origin` allowlist checks, `Sec-Fetch-Site` rejection
  for cross-site requests, and no wildcard CORS headers with credentials.
- API key and session handling (`request_guard.cpp`, `token.go`, `session.go`): verify constant-time comparison,
  minimum key entropy/length, rejection of group/world-readable token files (`0600` check), `HttpOnly` + `SameSite=Strict`
  cookies, random unguessable session IDs, no tokens in query strings or server logs, and safe handling of URL fragments.
- Web UI XSS, CSP, and DOM sinks (`app/web/index.html`, `app/web/js/`, `app/internal/server/guard.go`, `charts/svg.go`):
  verify strict `Content-Security-Policy` (no `unsafe-inline`, no `unsafe-eval`), `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, zero unsanitized `innerHTML`/`outerHTML`/`insertAdjacentHTML`/`document.write` sinks, safe
  Markdown and link rendering (blocking `javascript:`/`data:`/`vbscript:` schemes), and safe SVG embedding.
- WebView isolation (where desktop WebView wrappers exist): verify navigation allowlists, blocked `file://` access from
  untrusted content, disabled remote debugging in release builds, and minimal JS-to-native bridge surface.
- Outbound web search and SSRF (`app/internal/websearch/{guard.go,egress.go,provider.go}`): verify scheme allowlists
  (`https://`), redirect re-validation, DNS rebinding and private/link-local/loopback IP blocking (`127.0.0.0/8`,
  `10.0.0.0/8`, `169.254.0.0/16`, `::1`, `fc00::/7`, IPv4-mapped IPv6), and response size/timeout caps.

### A3: Daemon, OS integrations, and batch jobs

Primary targets: `app/internal/schedule/`, `app/internal/agent/`, `app/internal/notes/`, `app/internal/documents/{paths.go,ingest.go,retention.go}`,
`app/internal/sources/`, `engine/update/script_service.cpp`, `scripts/tona-service.sh`, `installer/`.

- OS notification and desktop command injection: inspect any code invoking D-Bus, `notify-send`, `osascript`, or
  PowerShell/WinRT toasts; verify untrusted document titles, chat content, or model outputs are passed as structured
  arguments or XML-escaped data, never interpolated into AppleScript, shell, or PowerShell strings.
- Symlink and TOCTOU filesystem escapes (`notes/nofollow_unix.go`, `notes/nofollow_windows.go`, `notes/fsx.go`,
  `notes/ops.go`, `documents/paths.go`, `sources/store.go`): verify root-directory confinement, `O_NOFOLLOW` or handle-based
  traversal, rejection of symlinks escaping the vault/workspace, and protection against race windows between check and open.
- Read-only originals guarantee (`documents/ingest.go`, `documents/ocr.go`, `documents/retention.go`, `schedule/executor.go`):
  verify ingestion, OCR, indexing, and batch jobs open user source files read-only and never overwrite, truncate, move, or
  delete originals outside an explicit user-approved action.
- Autostart and service safety (`scripts/tona-service.sh`, `engine/update/script_service.cpp`, `installer/`): verify unit
  files, launchd plists, and Windows service/task definitions use absolute executable paths, proper argument quoting,
  non-world-writable directories, and no environment or PATH hijacking.
- File and directory permissions: verify directories holding credentials, chats, notes metadata, caches, or checkpoints
  are created with `0700` and sensitive files with `0600` (using `open(..., 0600)` or atomic temp files created at `0600`,
  never `0644` followed by `chmod`).
- Agent tool and scheduled/batch job boundaries (`agent/confirm.go`, `agent/exec.go`, `agent/schedule_tools.go`,
  `schedule/approvals.go`, `schedule/executor.go`): verify approval gates cannot be bypassed by prompt injection from
  ingested documents or web search results, and batch jobs enforce rate, concurrency, and runtime limits.

### A4: Memory safety and parser robustness

Primary targets: `engine/core/`, `engine/server/`, `engine/gguf/`, `engine/update/`, `engine/context/`.

- Buffer and integer safety: inspect raw pointer arithmetic, `memcpy`/`memmove` lengths, `mmap` slices, signed-to-unsigned
  conversions, and size multiplications in `engine/gguf/`, `engine/core/memory/`, `engine/core/experts/`, and
  `engine/server/`.
- Concurrency, lifetime, and cancellation races (`engine/server/{lifecycle.cpp,model_pool.cpp,job.cpp,routes_*.cpp}`):
  inspect request cancellation, client disconnect, model hot-swap, and server shutdown paths for use-after-free, dangling
  pointers, double-free, and lock-order inversions.
- Lookback disk cache and prompt checkpoints (`engine/context/persist.cpp`, `engine/server/prompt_cache.cpp`): verify
  magic bytes, format version, bounds on serialized counts and record lengths, checksum or truncation detection, safe
  cache-key-to-filename mapping (no path separators or `..`), and atomic writes (`temp` + `fsync` + `rename`).
- Structured output schema and request parsers (`engine/server/schema/`, `engine/server/api*.cpp`, `http_util.cpp`):
  verify recursion depth limits, state-count and memory caps on grammar/JSON-schema compilation, HTTP header/body size
  limits, and malformed UTF-8 handling.
- Fuzzing coverage gaps: compare current parsers against targets in `scripts/fuzz.sh` and `engine/testing/fuzz/`; record
  any new untrusted-input parser without a fuzz target as a finding or coverage gap.

### A5: Updater, cryptography, and supply chain

Primary targets: `engine/update/`, `release/`, `toolchain/`, `.github/workflows/`, `scripts/release-*.sh`, `tools/gates/`.

- Signature verification before parsing (`engine/update/{minisig.cpp,crypto.cpp,keys.h,manifest.cpp,updater.cpp}`): verify
  minisign prehashed `BLAKE2b-512` Ed25519 signature verification runs on raw manifest bytes against compiled-in public
  keys before JSON parsing; verify strict signature format checks, no algorithm confusion, and safe backup-key rotation.
- Downgrade, replay, and expiry protection (`manifest.cpp`, `state.cpp`, `updater.cpp`): verify monotonic sequence-number
  checks (rejecting equal or lower sequences), wall-clock expiry validation, and schema version validation.
- Transport, staging, and activation (`url.cpp`, `fetch.cpp`, `install.cpp`, `activate.cpp`, `switch.cpp`, `fsutil*.cpp`,
  `proc_win32.cpp`): verify `https://` enforcement (including across HTTP redirects), double SHA-256 and exact byte-size
  checks, refusal to run as root/admin, staging directory permissions (`0700`), symlink rejection, and atomic binary swap
  without a TOCTOU window between hash verification and activation.
- Dependency pinning and provenance (`toolchain/*.toml`, `.pre-commit-config.yaml`, `app/go.sum`, `app/parse/go.sum`,
  `docs/contribute/licenses.md`, `scripts/release-verify-build.sh`): verify all external binaries, containers, actions,
  and packages use immutable hashes or commit SHAs, and release provenance attestations match `CODE_SIGNING_POLICY.md`.
- CI/CD workflow security (`.github/workflows/*.yml`, `tools/gates/workflows.py`): inspect `pull_request_target`,
  untrusted checkout patterns, `github.event.*` interpolation in `run:` blocks, artifact poisoning across jobs, and
  minimal `permissions:` blocks.

## Phase 5: Report template

Use this exact top-level structure for `docs/security/audits/YYYY-MM-DD-<scope>.md`:

```markdown
# Security audit: <scope> (<YYYY-MM-DD>)

| Field | Value |
|---|---|
| Audit ID | `AUDIT-YYYY-MM-<short-scope>` |
| Date | `YYYY-MM-DD` |
| Pinned commit | `<full 40-char git SHA>` |
| Target release / ref | `<tag, branch, or release>` |
| Scope | `<full repo | subsystem list>` |
| Auditor / tooling | `<human and/or agent + model>` |

## Executive summary

Short 2 to 4 sentence summary of scope, overall posture, and release readiness.

| Severity | Total | Open | Fixed | Mitigated | Accepted Risk |
|---|---:|---:|---:|---:|---:|
| Critical | 0 | 0 | 0 | 0 | 0 |
| High | 0 | 0 | 0 | 0 | 0 |
| Medium | 0 | 0 | 0 | 0 | 0 |
| Low | 0 | 0 | 0 | 0 | 0 |
| Informational | 0 | 0 | 0 | 0 | 0 |
| Total | 0 | 0 | 0 | 0 | 0 |

## Scope and threat model

- In scope: `<exact directories and binaries>`
- Out of scope: `<items from SECURITY.md plus any deferred modules with reason>`
- Attacker classes: `<relevant classes from Phase 1>`

(Include the Mermaid trust-boundary flowchart scoped to the audited components.)

## Audit coverage matrix

| Area | Surface | Status | Files inspected | Controls verified | Findings |
|---|---|---|---|---|---|
| A1 | Parsers, media, OCR, GGUF | Clean / Findings / Out of scope | `<exact file list>` | `<verified guards>` | `<IDs or none>` |
| A2 | Local HTTP/SSE APIs, auth, Web UI | ... | ... | ... | ... |
| A3 | Daemon, OS integrations, batch jobs | ... | ... | ... | ... |
| A4 | Memory safety and parser robustness | ... | ... | ... | ... |
| A5 | Updater, cryptography, supply chain | ... | ... | ... | ... |

## Automated toolchain results

| Tool | Command | Version / pin | Result | Notes |
|---|---|---|---|---|
| govulncheck | `python3 tools/gates/go.py vuln` | `<ver>` | Pass / Fail / Skipped | `<summary>` |
| ... | ... | ... | ... | ... |

## Detailed findings

Order from Critical to Informational. Repeat the block below for each finding (or state "No findings." when count is 0):

### TONA-YYYY-MM-001: <Title>

| Field | Value |
|---|---|
| Severity | `<Critical / High / Medium / Low / Informational>` |
| Score | `<CVSS:3.1/... (X.X)>` |
| CWE | `<CWE-NNN: Name>` |
| Component | `<module> (<path:line-range>)` |
| Disposition | `<Open / Fixed in #PR / Mitigated / Accepted Risk>` |

**Attack scenario and PoC**

<Concrete trigger, input, or reproduction steps verified against the pinned commit.>

**Remediation**

<Exact code-level fix and regression test requirement.>

## Positive security controls observed

- `<file:line>`: `<concrete verified defense>`

## Remediation and re-test verification log

| Finding ID | Fix PR / commit | Regression test | Re-test date | Verdict |
|---|---|---|---|---|
| `TONA-YYYY-MM-001` | `#NNN` (`<sha>`) | `<test path>` | `YYYY-MM-DD` | Verified fixed / Open |
```
