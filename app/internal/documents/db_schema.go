// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package documents

import (
	"context"
	"database/sql"
	"encoding/json"
	"log"
	"strings"
	"time"

	"github.com/tobias-nawa/tona/app/internal/migrate"
)

const schemaSQL = `
CREATE TABLE IF NOT EXISTS documents (
	id TEXT PRIMARY KEY,
	state TEXT NOT NULL,
	error_reason TEXT NOT NULL DEFAULT '',
	orig_name TEXT NOT NULL,
	rel_path TEXT NOT NULL,
	sha256 TEXT NOT NULL,
	size_bytes INTEGER NOT NULL,
	mime TEXT NOT NULL,
	title TEXT NOT NULL DEFAULT '',
	sender TEXT NOT NULL DEFAULT '',
	doc_type TEXT NOT NULL DEFAULT 'Other',
	folder TEXT NOT NULL DEFAULT '',
	summary TEXT NOT NULL DEFAULT '',
	doc_date TEXT NOT NULL DEFAULT '',
	amount TEXT NOT NULL DEFAULT '',
	currency TEXT NOT NULL DEFAULT '',
	deadline TEXT NOT NULL DEFAULT '',
	deadline_calc TEXT NOT NULL DEFAULT '',
	line_sum_error TEXT NOT NULL DEFAULT '',
	ocr_status TEXT NOT NULL DEFAULT '',
	paired_file TEXT NOT NULL DEFAULT '',
	duplicate_of TEXT NOT NULL DEFAULT '',
	duplicate_kind TEXT NOT NULL DEFAULT '',
	duplicate_score REAL NOT NULL DEFAULT 0,
	text_simhash TEXT NOT NULL DEFAULT '',
	tags_json TEXT NOT NULL DEFAULT '[]',
	uncertain_json TEXT NOT NULL DEFAULT '[]',
	pages_json TEXT NOT NULL DEFAULT '[]',
	page_count INTEGER NOT NULL DEFAULT 0,
	structured_json TEXT NOT NULL DEFAULT '{}',
	scope TEXT NOT NULL DEFAULT 'shared',
	scope_owner TEXT NOT NULL DEFAULT '',
	version INTEGER NOT NULL DEFAULT 1,
	version_count INTEGER NOT NULL DEFAULT 1,
	version_note TEXT NOT NULL DEFAULT '',
	version_of TEXT NOT NULL DEFAULT '',
	version_score REAL NOT NULL DEFAULT 0,
	version_reason TEXT NOT NULL DEFAULT '',
	auto_attached_version INTEGER NOT NULL DEFAULT 0,
	created_at TEXT NOT NULL,
	updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
CREATE INDEX IF NOT EXISTS idx_documents_updated ON documents(updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_documents_state_type ON documents(state, doc_type);
CREATE TABLE IF NOT EXISTS document_versions (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	doc_id TEXT NOT NULL,
	version INTEGER NOT NULL,
	actor TEXT NOT NULL,
	summary TEXT NOT NULL,
	snapshot_json TEXT NOT NULL,
	created_at TEXT NOT NULL,
	FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_doc_versions_doc ON document_versions(doc_id, version);
CREATE TABLE IF NOT EXISTS document_file_versions (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	document_id TEXT NOT NULL,
	version_num INTEGER NOT NULL,
	stored_rel_path TEXT NOT NULL DEFAULT '',
	orig_name TEXT NOT NULL DEFAULT '',
	sha256 TEXT NOT NULL DEFAULT '',
	size_bytes INTEGER NOT NULL DEFAULT 0,
	page_count INTEGER NOT NULL DEFAULT 0,
	note TEXT NOT NULL DEFAULT '',
	extracted_text TEXT NOT NULL DEFAULT '',
	pages_json TEXT NOT NULL DEFAULT '[]',
	summary TEXT NOT NULL DEFAULT '',
	created_at TEXT NOT NULL,
	UNIQUE(document_id, version_num),
	FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_doc_file_versions_doc ON document_file_versions(document_id, version_num DESC);
CREATE TABLE IF NOT EXISTS document_settings (
	k TEXT PRIMARY KEY,
	v TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_fields (
	doc_id TEXT NOT NULL,
	doc_type TEXT NOT NULL DEFAULT 'Other',
	sender TEXT NOT NULL DEFAULT '',
	field_key TEXT NOT NULL,
	field_kind TEXT NOT NULL DEFAULT 'text',
	value_text TEXT NOT NULL DEFAULT '',
	raw_value TEXT NOT NULL DEFAULT '',
	value_num REAL,
	currency TEXT NOT NULL DEFAULT '',
	date_iso TEXT NOT NULL DEFAULT '',
	grounded INTEGER NOT NULL DEFAULT 0,
	needs_review INTEGER NOT NULL DEFAULT 0,
	page INTEGER NOT NULL DEFAULT 0,
	span_start INTEGER NOT NULL DEFAULT -1,
	span_end INTEGER NOT NULL DEFAULT -1,
	box_x REAL NOT NULL DEFAULT 0,
	box_y REAL NOT NULL DEFAULT 0,
	box_w REAL NOT NULL DEFAULT 0,
	box_h REAL NOT NULL DEFAULT 0,
	source TEXT NOT NULL DEFAULT 'heuristic',
	PRIMARY KEY(doc_id, field_key),
	FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_doc_fields_type_key ON document_fields(doc_type, field_key);
CREATE INDEX IF NOT EXISTS idx_doc_fields_key_text ON document_fields(field_key, value_text);
CREATE INDEX IF NOT EXISTS idx_doc_fields_key_num ON document_fields(field_key, value_num);
CREATE INDEX IF NOT EXISTS idx_doc_fields_key_date ON document_fields(field_key, date_iso);
CREATE INDEX IF NOT EXISTS idx_doc_fields_sender ON document_fields(sender);
CREATE INDEX IF NOT EXISTS idx_doc_fields_date ON document_fields(date_iso) WHERE date_iso != '';
CREATE TABLE IF NOT EXISTS document_line_items (
	id INTEGER PRIMARY KEY AUTOINCREMENT,
	doc_id TEXT NOT NULL,
	line_no INTEGER NOT NULL DEFAULT 0,
	service TEXT NOT NULL DEFAULT '',
	region TEXT NOT NULL DEFAULT '',
	cost_type TEXT NOT NULL DEFAULT '',
	quantity REAL,
	unit TEXT NOT NULL DEFAULT '',
	amount REAL NOT NULL DEFAULT 0,
	currency TEXT NOT NULL DEFAULT '',
	page INTEGER NOT NULL DEFAULT 0,
	FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_doc_lines_doc ON document_line_items(doc_id, line_no);
CREATE INDEX IF NOT EXISTS idx_doc_lines_service ON document_line_items(service, region, cost_type);
CREATE TABLE IF NOT EXISTS document_rules (
	id TEXT PRIMARY KEY,
	match_sender TEXT NOT NULL DEFAULT '',
	match_text TEXT NOT NULL DEFAULT '',
	set_doc_type TEXT NOT NULL DEFAULT '',
	set_sender TEXT NOT NULL DEFAULT '',
	set_folder TEXT NOT NULL DEFAULT '',
	add_tags_json TEXT NOT NULL DEFAULT '[]',
	hit_count INTEGER NOT NULL DEFAULT 0,
	created_at TEXT NOT NULL,
	updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_doc_rules_sender ON document_rules(match_sender);
CREATE TABLE IF NOT EXISTS document_folders (
	path TEXT PRIMARY KEY,
	created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS document_reorg_batches (
	id TEXT PRIMARY KEY,
	preferences TEXT NOT NULL DEFAULT '',
	prev_preferences TEXT NOT NULL DEFAULT '',
	moves_json TEXT NOT NULL DEFAULT '[]',
	created_at TEXT NOT NULL,
	undone_at TEXT NOT NULL DEFAULT ''
);
`

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_documents_schema",
			Up: func(tx *sql.Tx) error {
				if _, err := tx.Exec(schemaSQL); err != nil {
					return err
				}
				return ensureDocumentColumns(tx)
			},
		},
		{
			Version: 2,
			Name:    "document_pages_side_table_and_indexes",
			Up:      migrateV2SideTableAndIndexes,
		},
		{
			Version: 3,
			Name:    "upload_idempotency",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(ddlV3UploadIdempotency)
				return err
			},
		},
	}
}

const ddlV2SideTableAndIndexes = `
CREATE TABLE IF NOT EXISTS document_pages (
	doc_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
	pages_json TEXT NOT NULL DEFAULT '[]',
	structured_json TEXT NOT NULL DEFAULT '{}'
);
INSERT INTO document_pages(doc_id, pages_json, structured_json)
SELECT id, pages_json, structured_json FROM documents
WHERE pages_json != '[]' OR structured_json != '{}'
ON CONFLICT(doc_id) DO UPDATE SET
	pages_json = CASE WHEN excluded.pages_json != '[]' THEN excluded.pages_json ELSE document_pages.pages_json END,
	structured_json = CASE WHEN excluded.structured_json != '{}' THEN excluded.structured_json ELSE document_pages.structured_json END;
UPDATE documents SET pages_json = '[]', structured_json = '{}'
WHERE pages_json != '[]' OR structured_json != '{}';
CREATE INDEX IF NOT EXISTS idx_documents_deadline ON documents(deadline, id) WHERE deadline != '' AND scope != 'local';
CREATE INDEX IF NOT EXISTS idx_documents_near_dup ON documents(created_at, id) WHERE text_simhash != '' AND scope != 'local';
CREATE INDEX IF NOT EXISTS idx_documents_owned_local ON documents(scope_owner, updated_at DESC) WHERE scope = 'local';
`

func migrateV2SideTableAndIndexes(tx *sql.Tx) error {
	_, err := tx.Exec(ddlV2SideTableAndIndexes)
	return err
}

// ensureDocumentColumns safely upgrades existing documents.db files created before newer releases.
func ensureDocumentColumns(tx *sql.Tx) error {
	if err := migrate.EnsureColumns(tx, "documents", [][2]string{
		{"folder", "TEXT NOT NULL DEFAULT ''"},
		{"summary", "TEXT NOT NULL DEFAULT ''"},
		{"deadline_calc", "TEXT NOT NULL DEFAULT ''"},
		{"line_sum_error", "TEXT NOT NULL DEFAULT ''"},
		{"ocr_status", "TEXT NOT NULL DEFAULT ''"},
		{"paired_file", "TEXT NOT NULL DEFAULT ''"},
		{"duplicate_of", "TEXT NOT NULL DEFAULT ''"},
		{"duplicate_kind", "TEXT NOT NULL DEFAULT ''"},
		{"duplicate_score", "REAL NOT NULL DEFAULT 0"},
		{"text_simhash", "TEXT NOT NULL DEFAULT ''"},
		{"page_count", "INTEGER NOT NULL DEFAULT 0"},
		{"structured_json", "TEXT NOT NULL DEFAULT '{}'"},
		{"scope", "TEXT NOT NULL DEFAULT 'shared'"},
		{"scope_owner", "TEXT NOT NULL DEFAULT ''"},
		{"version_count", "INTEGER NOT NULL DEFAULT 1"},
		{"version_note", "TEXT NOT NULL DEFAULT ''"},
		{"version_of", "TEXT NOT NULL DEFAULT ''"},
		{"version_score", "REAL NOT NULL DEFAULT 0"},
		{"version_reason", "TEXT NOT NULL DEFAULT ''"},
		{"auto_attached_version", "INTEGER NOT NULL DEFAULT 0"},
	}); err != nil {
		return err
	}
	if err := migrate.EnsureColumns(tx, "document_rules", [][2]string{
		{"set_folder", "TEXT NOT NULL DEFAULT ''"},
	}); err != nil {
		return err
	}
	_, err := tx.Exec(`CREATE INDEX IF NOT EXISTS idx_documents_folder ON documents(folder)`)
	return err
}

func (s *Store) insertDoc(d Document) error {
	tags, uncert, pages := marshalMeta(d)
	structJSON := structuredJSONForDB(d.StructuredJSON)
	scope := d.EffectiveScope()
	verCount := max(d.VersionCount, 1)
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	_, err = tx.Exec(`INSERT INTO documents(
		id, state, error_reason, orig_name, rel_path, sha256, size_bytes, mime,
		title, sender, doc_type, folder, summary, doc_date, amount, currency, deadline, deadline_calc,
		line_sum_error, ocr_status, paired_file,
		duplicate_of, duplicate_kind, duplicate_score, text_simhash,
		tags_json, uncertain_json, pages_json, page_count, structured_json, scope, scope_owner, version,
		version_count, version_note, version_of, version_score, version_reason, auto_attached_version,
		created_at, updated_at
	) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`,
		d.ID, d.State, d.ErrorReason, d.OrigName, d.RelPath, d.SHA256, d.SizeBytes, d.Mime,
		d.Title, d.Sender, d.DocType, d.Folder, d.Summary, d.DocDate, d.Amount, d.Currency, d.Deadline, d.DeadlineCalc,
		d.LineSumError, d.OCRStatus, d.PairedFile,
		d.DuplicateOf, d.DuplicateKind, d.DuplicateScore, d.textSimHash,
		tags, uncert, "[]", d.PageCount, "{}", scope, d.ScopeOwner, d.Version,
		verCount, d.VersionNote, d.VersionOf, d.VersionScore, d.VersionReason, d.AutoAttachedVersion,
		d.CreatedAt, d.UpdatedAt)
	if err != nil {
		return err
	}
	if err := upsertDocPagesExec(tx, d.ID, pages, structJSON); err != nil {
		return err
	}
	return tx.Commit()
}

type dbExecer interface {
	Exec(query string, args ...any) (sql.Result, error)
}

func upsertDocPagesExec(ex dbExecer, docID, pagesJSON, structJSON string) error {
	_, err := ex.Exec(`INSERT INTO document_pages(doc_id, pages_json, structured_json)
		VALUES(?, ?, ?)
		ON CONFLICT(doc_id) DO UPDATE SET pages_json=excluded.pages_json, structured_json=excluded.structured_json`,
		docID, pagesJSON, structJSON)
	return err
}

func saveDocExec(ex dbExecer, d Document) error {
	tags, uncert, pages := marshalMeta(d)
	structJSON := structuredJSONForDB(d.StructuredJSON)
	scope := d.EffectiveScope()
	verCount := max(d.VersionCount, 1)
	res, err := ex.Exec(`UPDATE documents SET
		state=?, error_reason=?, orig_name=?, rel_path=?, sha256=?, size_bytes=?, mime=?,
		title=?, sender=?, doc_type=?, folder=?, summary=?, doc_date=?,
		amount=?, currency=?, deadline=?, deadline_calc=?,
		line_sum_error=?, ocr_status=?, paired_file=?,
		duplicate_of=?, duplicate_kind=?, duplicate_score=?, text_simhash=?,
		tags_json=?, uncertain_json=?, pages_json='[]', page_count=?, structured_json='{}', scope=?, scope_owner=?, version=?,
		version_count=?, version_note=?, version_of=?, version_score=?, version_reason=?, auto_attached_version=?,
		updated_at=? WHERE id=?`,
		d.State, d.ErrorReason, d.OrigName, d.RelPath, d.SHA256, d.SizeBytes, d.Mime,
		d.Title, d.Sender, d.DocType, d.Folder, d.Summary, d.DocDate,
		d.Amount, d.Currency, d.Deadline, d.DeadlineCalc,
		d.LineSumError, d.OCRStatus, d.PairedFile,
		d.DuplicateOf, d.DuplicateKind, d.DuplicateScore, d.textSimHash,
		tags, uncert, d.PageCount, scope, d.ScopeOwner, d.Version,
		verCount, d.VersionNote, d.VersionOf, d.VersionScore, d.VersionReason, d.AutoAttachedVersion,
		d.UpdatedAt, d.ID)
	if err != nil {
		return err
	}
	if n, _ := res.RowsAffected(); n == 0 {
		return sql.ErrNoRows
	}
	return upsertDocPagesExec(ex, d.ID, pages, structJSON)
}

func (s *Store) saveDoc(d Document) error {
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if err := saveDocExec(tx, d); err != nil {
		return err
	}
	return tx.Commit()
}

func recordVersionExec(ex dbExecer, d Document, actor, summary string) error {
	copyDoc := d
	copyDoc.Pages = nil // pages live in documents; snapshots stay small and fast
	raw, err := json.Marshal(copyDoc)
	if err != nil {
		return err
	}
	_, err = ex.Exec(`INSERT INTO document_versions(doc_id, version, actor, summary, snapshot_json, created_at)
		VALUES(?,?,?,?,?,?)`, d.ID, d.Version, actor, summary, string(raw), d.UpdatedAt)
	return err
}

func (s *Store) recordVersion(d Document, actor, summary string) error {
	return recordVersionExec(s.db, d, actor, summary)
}

func (s *Store) saveProcessedTx(d Document, items []LineItem, summary string) error {
	return s.saveProcessedTxWithHook(d, items, summary, nil)
}

func (s *Store) saveProcessedTxWithHook(d Document, items []LineItem, summary string, txHook func(*sql.Tx) error) error {
	tx, err := s.db.BeginTx(context.Background(), nil)
	if err != nil {
		return err
	}
	defer func() { _ = tx.Rollback() }()
	if txHook != nil {
		if err := txHook(tx); err != nil {
			return err
		}
	}
	if err := saveDocExec(tx, d); err != nil {
		return err
	}
	if err := saveFieldsTx(tx, d.ID, d.DocType, d.Sender, d.Fields); err != nil {
		return err
	}
	if len(items) > 0 {
		if err := saveLineItemsTx(tx, d.ID, items); err != nil {
			return err
		}
	}
	if err := recordVersionExec(tx, d, "model", summary); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) failDocTx(d Document, err error, txHook func(*sql.Tx) error) (Document, error) {
	d.State = StateFailed
	d.ErrorReason = err.Error()
	d.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	populatePreviewMeta(&d)
	tx, terr := s.db.BeginTx(context.Background(), nil)
	if terr != nil {
		return Document{}, terr
	}
	defer func() { _ = tx.Rollback() }()
	if txHook != nil {
		if herr := txHook(tx); herr != nil {
			return Document{}, herr
		}
	}
	if serr := saveDocExec(tx, d); serr != nil {
		return Document{}, serr
	}
	if rerr := recordVersionExec(tx, d, "model", "Read failed: "+d.ErrorReason); rerr != nil {
		return Document{}, rerr
	}
	if cerr := tx.Commit(); cerr != nil {
		return Document{}, cerr
	}
	s.PurgeThumbCache(d.ID)
	s.gen.Add(1)
	return d, nil
}

func (s *Store) removeDeadlineReminder(docID string) {
	if rem, ok := s.DeadlinesSink.(DeadlineRemover); ok {
		_ = rem.RemoveDocumentDeadline(docID)
	}
}

func (s *Store) syncDeadlineReminder(d Document) {
	if s.DeadlinesSink == nil {
		return
	}
	deadline := strings.TrimSpace(d.Deadline)
	if d.IsLocal() || deadline == "" {
		s.removeDeadlineReminder(d.ID)
		return
	}
	due, err := time.Parse("2006-01-02", deadline)
	if err != nil {
		s.removeDeadlineReminder(d.ID)
		return
	}
	title := d.Title
	if title == "" {
		title = d.OrigName
	}
	suffix := ""
	if canon := sanitizeAmountValue(d.Amount); canon != "" {
		suffix = "(" + strings.TrimSpace(canon+" "+d.Currency) + ")"
	}
	details := "From document " + d.OrigName
	if d.DeadlineCalc != "" {
		details = d.DeadlineCalc
	}
	// A failed sync leaves a stale or missing reminder, so the cause must show up in the log.
	if err := s.DeadlinesSink.SyncDocumentDeadline(d.ID, reminderTitle(title, suffix), reminderDetails(details), due.Add(9*time.Hour)); err != nil {
		log.Printf("documents: deadline reminder sync for %s failed: %v", d.ID, err)
	}
}

var documentsPragmas = []string{
	"journal_mode(WAL)",
	"synchronous(NORMAL)",
	"busy_timeout(5000)",
	"foreign_keys(ON)",
	"cache_size(-16000)",
	"temp_store(MEMORY)",
}

func buildSQLiteDSN(dbPath string) string {
	return migrate.BuildSQLiteDSN(dbPath, "", documentsPragmas...)
}
