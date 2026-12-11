# Workspace data model and SQLite migrations

Storage layout, SQLite database inventory, forward-only `PRAGMA user_version` migrations (`app/internal/migrate`), and offline sync fields for `tona-app` and `tona-agent`.

## Storage root and permissions

All workspace data lives under `<data-dir>` (default `~/.local/share/tona/app` on Linux, `~/Library/Application Support/tona/app` on macOS, `%LocalAppData%\tona\app` on Windows). Directories use mode `0700` and database/data files use mode `0600` on POSIX systems.

SQLite databases are opened via `modernc.org/sqlite` (pure Go, no cgo) with `journal_mode(WAL)`, `synchronous(NORMAL)`, `busy_timeout(5000)`, `foreign_keys(ON)`, and `db.SetMaxOpenConns(1)` to avoid write-lock contention inside a single process.

## SQLite databases

| Database file (under `<data-dir>`) | Package | Primary tables | Role |
|---|---|---|---|
| `documents/.tona/documents.db` | `app/internal/documents` | `documents`, `document_versions`, `document_file_versions`, `document_settings`, `document_fields`, `document_line_items`, `document_rules`, `document_folders`, `document_reorg_batches` | Authoritative metadata, extracted fields, OCR/page text, line items, filing rules, and version history for uploaded documents |
| `scheduled.db` | `app/internal/schedule` | `jobs`, `schedule_runs`, `meta` | Authoritative reminders, recurring agent jobs (RFC 5545 RRULE subset), document deadlines, and run/undo history; shared by `tona-app` and `tona-agent` |
| `.tona/knowledge.db` | `app/internal/knowledge` | `entities`, `edges`, `sources`, `edge_sources`, `meta` | Derived workspace knowledge graph over shared notes, documents, chats, and sources; rebuildable while preserving user-pinned entity slugs |
| `todos.db` | `app/internal/todos` | `todos`, `todo_lists` | Authoritative todo items and lists with per-field LWW clocks, fractional sort keys, and tombstones |
| `sync.db` | `app/internal/syncstore` | `sync_meta`, `sync_idempotency`, `sync_ledger` | Authoritative workspace sync cursor, workspace epoch, 30-day push idempotency log, and cross-domain entity revision ledger |
| `batch-jobs.db` | `app/internal/batchjobs` | `batch_jobs`, `batch_job_items` | Authoritative state and per-file progress for background folder batch jobs |
| `index.db` | `app/internal/index` | `chunks`, `docs`, FTS5 trigram and porter virtual tables | Derived full-text search index (`secure_delete = ON`); deleted and rebuilt automatically when missing, damaged, or on schema version mismatch |

Non-SQLite workspace files under `<data-dir>`:

- `chats/<id>.json`: one atomic `0600` JSON file per conversation (`app/internal/chats`).
- `notes/`: plain Markdown files (`Page.md` and `Page/` child folders) with versions, trash, and undo journal in `notes/.tona-history/` (`app/internal/notes`).
- `sources/<id>/`: `original`, optional `text.md`, and `meta.json` (`app/internal/sources`).
- `canvas/<chat-id>.json`: versioned per-chat canvas widgets (`app/internal/canvas`).
- `notes-chat.json`, `web-search.json`, `notify-policy.json`: single-file JSON stores for notes-assistant history, web search settings, and notification quiet hours.

## Schema migrations (`PRAGMA user_version` and `app/internal/migrate`)

Authoritative SQLite stores track their schema version with SQLite's built-in `PRAGMA user_version` integer and apply forward-only migrations through `app/internal/migrate`. Derived `index.db` also stores `PRAGMA user_version` and rebuilds from scratch on mismatch.

### How `migrate.Run` works

`migrate.Run(db, dbPath, steps)` executes five safety invariants on startup:

1. **Contiguous numbering:** `steps` must be non-empty and numbered `1..N` (`Step{Version, Name, Up}`) with no gaps, duplicates, or nil `Up` functions.
2. **Downgrade protection:** if `PRAGMA user_version > len(steps)`, `Run` returns `migrate.ErrSchemaTooNew` and refuses to open the database. An older binary cannot silently truncate or corrupt columns added by a newer release.
3. **No-op fast path:** if `PRAGMA user_version == len(steps)`, `Run` returns immediately with zero writes.
4. **Atomic pre-migration backup:** when upgrading an existing versioned database (`current > 0` and `dbPath != ""`), `Run` runs `VACUUM INTO '<dbPath>.pre-migrate-v<current>-<UTC>.bak'` (mode `0600` on POSIX, colon-free timestamp for Windows compatibility) before touching any table.
5. **Transactional steps:** each pending step runs inside its own `sql.Tx`, executes `step.Up(tx)`, sets `PRAGMA user_version = <step.Version>`, and commits. A failure rolls back the step cleanly without advancing `user_version`.

For additive column upgrades inside a step, use `migrate.EnsureColumns(tx, table, cols)` (passing static table names and column definitions only). It reads `PRAGMA table_info`, closes the cursor before issuing `ALTER TABLE ... ADD COLUMN` on the single-connection transaction, and skips columns that already exist.

### How to add a new migration safely

1. **Never edit shipped steps `1..N`.** Existing user databases already carry `user_version = N` and will never re-run earlier steps.
2. **Append step `N+1`** to the store's `[]migrate.Step` slice with a short descriptive `Name` and a transactional `Up func(*sql.Tx) error`.
3. **Prefer additive changes:** add nullable or defaulted columns (`NOT NULL DEFAULT ...`), new tables (`CREATE TABLE IF NOT EXISTS`), and new indexes (`CREATE INDEX IF NOT EXISTS`). If SQLite requires a table rebuild (changing constraints or dropping columns), copy rows into a temporary table, drop the old table, rename, and recreate indexes inside the same `Up(tx)`.
4. **Backfill deterministically:** populate new required fields (such as `sort_key` or `sync_rev`) inside the migration transaction so post-migration queries see consistent rows immediately.
5. **Test all paths:** add unit tests covering fresh database creation (`0 -> N+1`), upgrading a fixture frozen at version `N` (`N -> N+1`, checking data preservation and pre-migrate `.bak` creation), and downgrade rejection (`user_version = N+2` returns `migrate.ErrSchemaTooNew`).

## Offline sync schema fields

Offline sync across `app/web`, `mobile/ios`, and `mobile/android` is anchored in `sync.db` (`app/internal/syncstore`, `app/internal/sync`, and `/api/sync` + `/api/sync/push`), with todo LWW state stored alongside tasks in `todos.db`:

| Field or table | SQL definition | Purpose |
|---|---|---|
| `todos.sort_key` | `TEXT NOT NULL DEFAULT ''` (indexed by `todos_sort_key`) | Base-62 fractional ordering key. Reordering an item computes a midpoint string between its `before_id` and `after_id` neighbors so only one row updates and concurrent reorders merge without renumbering the list |
| `todos.field_clocks_json` | `TEXT NOT NULL DEFAULT '{}'` | JSON object mapping each mutable field name (for example `title`, `done`, `due_date`, `sort_key`, `deleted_at`) to a fixed-width UTC RFC3339Nano/HLC string (`2006-01-02T15:04:05.000000000Z[-<client>]`). Drives deterministic per-field last-write-wins (LWW) merging |
| `todos.deleted_at` | `TEXT NOT NULL DEFAULT ''` | UTC timestamp tombstone for soft-deleted todos. Tombstones remain queryable for `sync_rev > since` so offline devices remove deleted items instead of re-uploading them |
| `todos.sync_rev` | `INTEGER NOT NULL DEFAULT 0` (indexed by `todos_sync_rev`) | Monotonic server revision number allocated from `sync.db` on every committed mutation; drives `GET /api/sync?since=<cursor>` |
| `sync_meta` (`sync.db`) | `(key PRIMARY KEY, value)` | Persists the workspace monotonic `cursor`, `workspace_epoch` (rotated on backup restore and rollback), and one-time legacy migration marker |
| `sync_ledger` (`sync.db`) | `(entity_kind, entity_id, rev, content_hash, updated_at, deleted, sync_rev)` (indexed by `sync_ledger_kind_rev`) | Tracks server-side revision watermarks and deletion flags for file-backed and cross-store entities (`note`, `document`, `chat`, `virtual_todo`) so delta pulls stay consistent across all stores |
| `sync_idempotency` (`sync.db`) | `(op_id PRIMARY KEY, applied_at, response_json)` (indexed by `sync_idempotency_applied_at`) | Stores processed client `op_id` keys and cached JSON results for 30 days so retried `POST /api/sync/push` requests return `status: "duplicate"` without double-applying mutations |

### Conflict resolution rules

- **Todos:** concurrent edits on different fields both survive through `field_clocks_json` LWW; concurrent edits on the same field pick the higher `(timestamp, client_suffix)` clock. Reorder collisions resolve deterministically via fractional key adjustment. Delete vs. edit compares the incoming `client_ts` against `field_clocks_json["deleted_at"]`.
- **Notes:** notes are full Markdown documents stored as files, not field-merged rows. When `note.save` arrives with a `base_rev` older than the current server revision, the server preserves the existing file, writes the incoming text to a sibling conflict copy, and returns `status: "conflict_copy"` with `conflict_path` so no user text is lost.
