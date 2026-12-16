# App HTTP and SSE API contract

Authoritative HTTP, SSE, and security contract shared by all three `tona-app` clients: web (`app/web/`), iOS/iPadOS (`mobile/ios/`), and Android (`mobile/android/`). Implementation lives in `app/internal/server/`.

## Transport, auth, and CSRF guards

`tona-app` binds `127.0.0.1:8667` by default. LAN and remote access require explicit opt-in flags (`--lan`, `--host`, `--tls-cert`/`--tls-key`, or `--public-url`). Every request passes through `headers` -> `guard.check` -> `http.CrossOriginProtection` -> `ServeMux` (`app/internal/server/server.go`, `guard.go`).

| Check | Rule | Rejection |
|---|---|---|
| `Host` allowlist | Must match `127.0.0.1:<port>`, `localhost:<port>`, a configured `--lan`/`--host` address, or `--public-url` host (stops DNS rebinding) | `403` `unknown host` |
| `Origin` allowlist | When present, must exactly match an allowed `<scheme>://<host>` origin; required on every non-`GET`/`HEAD` `/api/` request | `403` `foreign origin` or `missing origin` |
| Custom API header | Every `/api/` request must send `X-Tona-App: 1`; no CORS preflight is answered | `403` `missing X-Tona-App header` |
| Fetch Metadata | On `/api/`, if `Sec-Fetch-Site` is present it must equal `same-origin` | `403` `cross-site request` |
| Document image exception | `GET`/`HEAD` to `/api/documents/{id}/preview`, `/api/documents/{id}/page/{n}`, or `/api/documents/{id}/versions/{num}/preview` may omit `X-Tona-App` only when `Sec-Fetch-Site: same-origin` and `Sec-Fetch-Dest: image` are both set | `403` |
| Session cookie | `tona_app_<port>` (`HttpOnly`, `SameSite=Strict`, `Secure` when TLS or `https://` public URL); random 256-bit in-memory ID, 30-day TTL, max 32 active sessions, cleared on server restart | `401` `signed_out` |

### Session and single-use pairing QR flow

| Method and path | Request / Response | Behavior |
|---|---|---|
| `POST /api/session` | `{"token":"<hex>"}` -> `204` + `Set-Cookie` | Validates either the local 256-bit `app-token` (`0600`) or a single-use pairing token in constant time |
| `GET /api/session` | `204` or `401` | Verifies whether the current session cookie is active |
| `DELETE /api/session` | `204` | Deletes the caller's in-memory session and expires its cookie |
| `POST /api/sessions/revoke-all` | `{}` -> `{"revoked": N}` | Invalidates all active sessions across all devices and clears the caller's cookie |
| `GET /api/devices/info` | `{"lan_enabled", "https", "base_url", "public_url", "active_sessions", "paired_devices", "api_version", "min_client_api", "capabilities"}` | Reports server network mode, active session count, and client compatibility handshake |
| `POST /api/auth`, `POST /api/pair/exchange` | `{"token", "device_name", "platform"}` -> `{"ok", "api_version", "min_client_api", "capabilities", ...}` | Authenticates a device or redeems a single-use pairing code and returns the compatibility handshake |
| `POST /api/pair/create` | `{}` -> `{"url", "expires_at", "expires_in_seconds", "qr_size", "modules"}` | Mints a 256-bit single-use token valid for 5 minutes (max 16 in memory, deleted on first redemption); `url` puts `#token=<hex>` in the URL fragment so it never travels to servers, proxies, or `Referer` headers |

## REST and SSE endpoints

All routes below require a valid session cookie and `X-Tona-App: 1`. JSON request bodies require `Content-Type: application/json`, reject unknown fields (`DisallowUnknownFields`), reject trailing JSON tokens, enforce a 30 s read deadline, and cap payload size (`maxBody` for standard routes, `4 MiB` for `/api/sync/push`).

### Core domain routes

| Area | Endpoints | Notes |
|---|---|---|
| Chats | `GET/POST /api/chats`, `GET/PATCH/DELETE /api/chats/{id}`, `POST /api/chats/{id}/messages` (SSE), `POST /api/chats/{id}/compact`, `PATCH /api/chats/{id}/messages/{index}/scope` | Messages stream over SSE; canvas widgets live under `/api/chats/{id}/canvas` |
| Notes | `GET /api/notes`, `POST /api/notes/pages`, `GET/PUT /api/notes/page`, `POST /api/notes/{rename,move,delete,restore,undo,attach-source}`, `GET /api/notes/{versions,version,journal}`, `POST /api/notes/trash/restore`, `PATCH /api/notes/scope`, `GET/POST /api/notes/chat` (SSE), `POST /api/notes/chat/{answer,reset}`, `POST /api/notes/undo-task` | File-backed Markdown pages with revision checks to prevent lost updates |
| Documents | `GET/POST /api/documents`, `GET/PATCH/PUT/DELETE /api/documents/{id}`, `GET /api/documents/{id}/{preview,page/{n},download,line-items}`, `GET/POST /api/documents/{id}/versions`, `POST /api/documents/{id}/{file,retry,undo,resolve-duplicate,resolve-version}`, `GET/PUT /api/documents/{schemas,retention}`, `GET/POST/DELETE /api/documents/rules`, `POST/DELETE /api/documents/folders`, `POST /api/documents/reorganize/{propose,apply,undo}`, `GET /api/documents/{fields,deadlines,deadlines.ics}`, `POST /api/documents/query`, `PATCH /api/documents/{id}/scope` | Upload parses untrusted files inside sandboxed `tona-parse`; previews serve under strict CSP |
| Todos | `GET/POST /api/todos`, `PATCH/DELETE /api/todos/{id}`, `POST /api/todos/{id}/toggle`, `POST /api/todos/restore`, `POST /api/todos/lists`, `POST /api/todos/plan/{propose,apply}`, `POST /api/todos/ask` (SSE), `POST /api/todos/{id}/ask` (SSE) | Supports offline sync fields (`sort_key`, `deleted_at`, `sync_rev`) |
| Knowledge | `GET /api/knowledge`, `GET /api/knowledge/entities/{id}`, `POST /api/knowledge/entities/{id}/pin`, `POST /api/knowledge/ask`, `POST /api/knowledge/{rebuild,reset}`, `GET /api/knowledge/export`, `GET /api/knowledge/graph`, `POST /api/knowledge/ledger/item` | Workspace knowledge graph plus Lookback v2 engine ledger proxy |
| Backup | `GET/PATCH /api/backup/config`, `POST /api/backup/{create,verify,restore}` | Encrypted workspace backup configuration, atomic archive creation, verification, and restore |
| Localization and settings | `GET /api/i18n`, `GET/PATCH /api/settings` | Serves XLIFF-backed UI string catalogs and workspace locale/settings |
| Offline sync | `GET /api/sync?since=<int64>`, `POST /api/sync/push` | Delta pull by monotonic `cursor` and batched idempotent push (up to 200 ops, 4 MiB body cap) |

Additional workspace and runtime routes: `/api/search`, `/api/sources/*`, `/api/media/{id}`, `/api/scheduled/*`, `/api/batch-jobs/*`, `/api/audio/transcriptions`, `/api/web-search/*`, `/api/engine*`, `/api/status`, `/api/models*`, `/api/agent/*`, `/api/update-status`, and `/api/licenses`.

### Engine session isolation headers (`tona-server`)

When `tona-app` or external clients call `tona-server` (`/v1/chat/completions` or `/v1/messages`), two optional headers scope Lookback v2 compaction state and session summaries so concurrent chats, workspace tools, and subagents never mix state:

| Header | Fallback | Behavior |
|---|---|---|
| `X-Tona-Session` | `x-claude-code-session-id`, or OpenAI body `prompt_cache_key` | Scopes Lookback v2 session state, summaries, and ledger entries to that session ID (`tona-app` sends a distinct `X-Tona-Session` per chat, note chat, todo query, document action, and background job). |
| `X-Tona-Agent` | `x-claude-code-agent-id` | Partitions Lookback state per agent or subagent within a session (`<session>:agent=<agent>`, or `agent=<agent>` when sent alone). |

`tona-server` pairs the session key with a non-reversible SHA-256 tenant hash derived from the request auth credential (`x-api-key` or `Authorization: Bearer`) and caller user ID (`user` on OpenAI requests, `metadata.user_id` on Anthropic requests).

### Offline sync contract (`/api/sync` and `/api/sync/push`)

- **`POST /api/documents` idempotency:** clients may send `Idempotency-Key: <id>` (8-64 characters of `[A-Za-z0-9_-]`, otherwise `400 bad_request`). The server stores key to document id per authenticated device for 30 days. A repeat with the same bytes returns `200` with the current document in the same body shape as the first `201` (even while still processing or after failure) and never starts a second ingest, including while the first request is still running. The same key with different content returns `409 idempotency_conflict`. Without the header every upload creates a document.
- **`GET /api/sync?since=<int64>&epoch=<uuid>`:** returns `{"protocol_version": 1, "cursor", "epoch", "reset", "server_time", "todos", "notes", "documents", "chats"}`. Passing `since=0` (or omitting `since`) returns the full shared snapshot; passing a positive cursor returns deltas with `sync_rev > since`, including todo soft-delete tombstones and note deletion flags. Local-scoped (`scope=local`) items are excluded.
- **`POST /api/sync/push`:** accepts `{"protocol_version": 1, "client_id": "<id>", "ops": [{"op_id", "kind", "entity_id", "client_ts", "base_rev", "payload"}]}` (max 200 ops per batch; omitted `protocol_version` defaults to `1`, any value outside `1` returns HTTP 400) and returns `{"protocol_version": 1, "cursor", "server_time", "results": [{"op_id", "status", "entity_id", "conflict_path", "todo", "note_rev", "error"}]}`.
- Supported `kind` values: `todo.upsert`, `todo.patch`, `todo.delete`, `todo.reorder`, `note.save`.
- Per-operation `status` values:
  - `applied`: mutation committed and assigned a new `sync_rev`.
  - `duplicate`: `op_id` was already processed within the 30-day idempotency window; cached outcome returned without re-applying.
  - `conflict_copy`: `note.save` arrived with a stale `base_rev`; the server preserved both versions by writing a conflict copy at `conflict_path`.
  - `rejected`: invalid payload, disallowed path, or failed validation (`error` carries the reason). The client drops the op.
  - `retry`: transient server-side failure (I/O error, store unavailable). The server does not record it in the idempotency table; the client keeps the op in its outbox and resends it with the same `op_id` on the next sync.

### Server-Sent Events (SSE)

Streaming routes (`POST /api/chats/{id}/messages`, `POST /api/notes/chat`, `POST /api/todos/ask`, `POST /api/todos/{id}/ask`) answer with `Content-Type: text/event-stream; charset=utf-8` and frames formatted as:

```text
event: <name>
data: <json>

```

Chat stream events include `start` (chat metadata), `delta` (`{"text", "reasoning"}`), tool and canvas updates, `done` (final persisted message), and `error` (`{"error", "message"}`). The HTTP server sets no write timeout so long generations do not abort, and partial answers are saved to disk if the client disconnects mid-stream.

## Error format

Every JSON API error uses one envelope:

```json
{"error": "<code>", "message": "<plain user-facing sentence>"}
```

| HTTP status | Typical `error` code | Meaning |
|---|---|---|
| `400` | `bad_request`, `invalid`, `bad_effort`, `bad_attachment`, `empty` | Malformed JSON, unknown field, invalid parameter, or empty input |
| `401` | `signed_out`, `bad_token` | Missing/expired session cookie or invalid login/pairing token |
| `403` | plain text from guard | Blocked by `Host`, `Origin`, `X-Tona-App`, or `Sec-Fetch-Site` check |
| `404` | `not_found`, `control_off` | Unknown route, missing entity, or disabled local engine control |
| `409` | `conflict`, `licence_first`, `licence_changed` | Revision mismatch, concurrent job running, or unconfirmed model license |
| `413` | `too_large` | Body exceeded route byte limit |
| `415` | `bad_request` | Missing `application/json` `Content-Type` on a JSON route |
| `500` / `503` | `store`, `sync`, `unavailable` | Local storage error or unconfigured optional subsystem |

## Strict CSP and client security invariants

Every HTTP response sets these headers before route handlers execute (`app/internal/server/guard.go`):

- `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; font-src 'self'; connect-src 'self'; media-src 'self'; object-src 'none'; frame-src 'none'; worker-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; require-trusted-types-for 'script'; trusted-types 'none'`
- `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`
- `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`
- `Permissions-Policy: camera=(), microphone=(self), geolocation=(), usb=(), serial=(), hid=()`
- `Cache-Control: no-store` on `/` and `/api/*` (`public, max-age=3600` only on embedded static assets under `/js/`, `/fonts/`, and root `.css`/`.svg`).

Client invariants across all three clients:

- **Web (`app/web/`):** zero inline `<script>`, zero inline `style="..."`, zero `innerHTML`/`outerHTML`/`insertAdjacentHTML` sinks. Render all untrusted text and model replies with `document.createElement` and `textContent`.
- **iOS (`mobile/ios/`) and Android (`mobile/android/`):** store session cookies only in iOS Keychain (`kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`) or Android Keystore (AES-256-GCM). Permit cleartext HTTP only on private LAN/loopback addresses; require HTTPS for public hosts. Always send `X-Tona-App: 1` and a matching `Origin` header on `/api/` calls.
