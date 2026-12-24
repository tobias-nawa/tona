# Cross-Platform Contracts

`data/contracts/` holds the canonical wire schemas and language-agnostic golden test vectors shared by the Go backend (`app/`), the web UI (`app/web/`), the iOS companion (`mobile/ios/`), and the Android companion (`mobile/android/`).

No code generation step is required. Each platform keeps native types and executes its own unit test suite directly against these files.

## Layout

- `schemas/`: Draft 2020-12 JSON Schemas for the HTTP and SSE wire contracts:
  - `devices_info.schema.json`: `GET /api/devices/info` handshake and capability metadata.
  - `sync_pull.schema.json`: `GET /api/sync` snapshot and delta payload.
  - `sync_push.schema.json`: `POST /api/sync/push` request batch and per-operation results.
  - `sse_events.schema.json`: `POST /api/chats/{id}/messages` server-sent event frames.
  - `todos.schema.json`: `/api/todos/*` task items and list responses.
  - `notes.schema.json`: `/api/notes/*` page and version payloads.
  - `documents.schema.json`: `/api/documents/*` document summaries and metadata.
  - `chats.schema.json`: `/api/chats/*` chat metadata and stored messages.
  - `ocr.schema.json`: `POST /v1/ocr` (tona-server) request with one page image, answer with blocks and Markdown, and the error bodies.
- `vectors/`: Golden test vectors executed in CI by every affected runtime:
  - `api_compat_vectors.json`: `ServerInfo` payloads mapped to exact compatibility states.
  - `fracindex_vectors.json`: Base-62 fractional indexing validity, midpoints, initial spacing, and bisection invariants.
  - `sync_merge_vectors.json`: RFC3339Nano/HLC timestamp comparison, per-field LWW todo merge, legacy key stripping, and sort order.
  - `sync_wire_vectors.json`: Canonical `GET /api/sync` pull and `POST /api/sync/push` payloads (notes, todos, tombstones, conflict copies, epoch reset).
  - `sync_push_status_vectors.json`: Per-operation push statuses (`applied`, `duplicate`, `conflict_copy`, `rejected`, `retry`) with the client outbox rule (`keep_in_outbox`), the server idempotency rule (`idempotency_recorded`), `max_note_bytes`, and server scenarios that produce each status.
  - `upload_idempotency_vectors.json`: `Idempotency-Key` header on `POST /api/documents` (key pattern, valid and invalid keys, first 201, repeat 200, different content 409 `idempotency_conflict`, per-device scope); checked by `app/internal/server/upload_idempotency_test.go`.
  - `todo_limits_vectors.json`: Todo input limits (`max_title`, `max_subtasks`, `max_list_name`, `max_subtask_text`, `derived_list_names_within_max`) that mobile clients mirror before queueing; checked by `app/internal/todos/todo_limits_vectors_test.go`, `TodoLimitsVectorTests.swift`, and `ContractVectorTest.kt`.
  - `formula_eval_vectors.json`: Core arithmetic expressions (all 4 platforms) and extended calculator formulas (Go and Web JS).
  - `paired_redaction_vectors.json`: Paired-device chat redaction (`input` and `expected` message arrays): local messages, local attachments (`scope: local`), local quotes, and the `compact` summary after local content are dropped; a `compact` before any local content stays.
  - `query_encoding_vectors.json`: Query values (`a+b`, `C++`, `+49 151`, space, `&`, `=`, `%`, non-ASCII) with the percent-encoded wire form and the value Go's `url.ParseQuery` decodes; clients must send `+` as `%2B`. Checked by `app/internal/server/query_encoding_vectors_test.go` and `AuditA35HardeningTests.swift`.
  - `ocr_vectors.json`: Accepted and refused `POST /v1/ocr` bodies, the three error answers (503, 413, 400), and the answer for the recorded page `s1-04-b-en` (`engine/models/mineru/tests/data/`); checked by `tools/tests/test_ocr_contract.py` and the server test `routes_ocr`.
  - `ocr_table_join.json`: A table that continues on the next page (two pages of `POST /v1/ocr` blocks; expected: joined or not, the rows of the table ending page one, the block types left on page two), including a repeated header row dropped once and the tables that must stay apart. Checked by `app/internal/documents/ocr_table_join_test.go` and `engine/client/tests/ocr/test_client_ocr_join.cpp`.
  - `live_wire_responses.json`: Real Go HTTP handler responses (`/api/search`, `/api/documents`, `/api/documents/{id}`, `/api/todos`, `/api/chats/{id}`, `/api/notes`, `/api/sync`) verified by Go, iOS, and Android mappers.
- `extract-parity/`: small RTF, CSV, DOCX, PPTX, ODT, and ODP files (the zip formats hold only the one XML part under test, written once with Python `zipfile`) with `cases.json` listing the whitespace-normalized text both readers must produce: RTF `\u` escapes, Windows-1252 bytes, skipped `\pict` and `\bin` data, table separators; ODF footnote and text-box paragraphs; DOCX and PPTX line breaks and tabs; a Windows-1252 CSV.

## Test suites

| Platform | Test file | Vectors covered |
|---|---|---|
| Go | `app/internal/sync/contracts_test.go` | schemas, `api_compat`, `fracindex`, `sync_merge`, `sync_wire` |
| Go | `app/internal/server/sync_push_status_test.go` | `sync_push_status` (real push handler) |
| Go | `app/internal/server/live_wire_contracts_test.go` | `live_wire_responses` (real HTTP handlers) |
| Go | `app/internal/server/paired_redaction_contract_test.go` | `paired_redaction` (`filterChatForPairedDevice`) |
| Go | `app/internal/extract/parity_corpus_test.go` | `extract-parity` (in-process extractor) |
| Go | `app/parse/internal/sheet/parity_test.go` | `extract-parity` (sandboxed parser) |
| Go | `app/internal/agent/calc_contracts_test.go` | `formula_eval` (core + extended) |
| Python | `tools/tests/test_ocr_contract.py` | `ocr` schema and vectors |
| Web JS | `tools/tests/test_web_contracts.py` | schemas, `formula_eval` (core + extended) via `app/web/js/calc-eval.js` |
| iOS Swift | `mobile/ios/Tests/TonaCoreTests/PairedRedactionVectorTests.swift` | `paired_redaction` (`ChatDetail.filteringLocalScope`) |
| iOS Swift | `mobile/ios/Tests/TonaCoreTests/SyncPushStatusVectorTests.swift` | `sync_push_status` (`SyncPushResultItem`, `NoteLimits`) |
| iOS Swift | `mobile/ios/Tests/TonaCoreTests/ContractVectorTests.swift` | `api_compat`, `fracindex`, `sync_merge`, `sync_wire`, `formula_eval` (core), `live_wire_responses` |
| Android Kotlin | `mobile/android/app/src/test/java/dev/tona/mobile/ContractVectorTest.kt` | `paired_redaction` (`parseChatDetail`), `api_compat`, `fracindex`, `sync_merge`, `sync_wire`, `formula_eval` (core), `live_wire_responses`, `sync_push_status` (`SyncMutations.applyPushBatch`, `MAX_NOTE_BYTES`) |

## Evolving contracts safely

1. Prefer additive, optional fields so older mobile clients and servers remain compatible within `api_version` / `min_client_api`.
2. Advertise new optional features through `capabilities` in `GET /api/devices/info` instead of assuming all peers upgraded together.
3. Update the relevant file in `schemas/` and add or update golden cases in `vectors/` in the same pull request as the behavior change.
4. Run Go, Python/Web, iOS, and Android contract tests before merging so no platform silently drifts.
