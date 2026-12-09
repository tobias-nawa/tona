// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package knowledge maintains the persistent workspace knowledge graph (.tona/knowledge.db)
// across shared notes, documents, audio transcripts, chats, and sources (#638).
package knowledge

import (
	"database/sql"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"

	_ "modernc.org/sqlite" // pure-Go SQLite driver pinned in app/go.mod
)

const schemaVersion = 1

// Entity kinds stored in knowledge.db.
const (
	KindOrg      = "org"
	KindPerson   = "person"
	KindSystem   = "system"
	KindDecision = "decision"
	KindTopic    = "topic"
)

// Source kinds recorded for grounded provenance.
const (
	SourceNote     = "note"
	SourceDocument = "document"
	SourceChat     = "chat"
	SourceFile     = "source"
	SourceAudio    = "audio"
)

// ErrNotFound is returned when an entity ID does not exist.
var ErrNotFound = errors.New("knowledge: entity not found")

// Entity is one workspace topic, organization, person, system, or decision in knowledge.db.
type Entity struct {
	ID          string `json:"id"`
	Slug        string `json:"slug"`
	Name        string `json:"name"`
	Kind        string `json:"kind"`
	Summary     string `json:"summary"`
	Pinned      bool   `json:"pinned"`
	SourceCount int    `json:"source_count"`
	UpdatedAt   string `json:"updated_at"`
}

// Edge is one labeled relation between two entities.
type Edge struct {
	FromID    string  `json:"from_id"`
	ToID      string  `json:"to_id"`
	Label     string  `json:"label"`
	Weight    float64 `json:"weight"`
	UpdatedAt string  `json:"updated_at"`
}

// SourceRef links an entity back to a grounded workspace note, document, audio transcript, chat, or source.
type SourceRef struct {
	EntityID    string `json:"entity_id"`
	SourceKind  string `json:"source_kind"`
	SourceID    string `json:"source_id"`
	SourceLabel string `json:"source_label"`
	TargetKind  string `json:"target_kind,omitempty"`
	Excerpt     string `json:"excerpt"`
	UpdatedAt   string `json:"updated_at"`
}

// Connection describes one relation of an entity together with its neighbor metadata.
type Connection struct {
	Direction string  `json:"direction"` // "out" or "in"
	Label     string  `json:"label"`
	Weight    float64 `json:"weight"`
	EntityID  string  `json:"entity_id"`
	Name      string  `json:"name"`
	Kind      string  `json:"kind"`
}

// EntityDetail is returned by GET /api/knowledge/entities/{id}.
type EntityDetail struct {
	Entity      Entity       `json:"entity"`
	Connections []Connection `json:"connections"`
	Sources     []SourceRef  `json:"sources"`
}

// GraphStats holds summary and per-kind counts across all entities in knowledge.db.
type GraphStats struct {
	Total     int            `json:"total"`
	Visible   int            `json:"visible"`
	Edges     int            `json:"edges"`
	Sources   int            `json:"sources"`
	ByKind    map[string]int `json:"by_kind"`
	UpdatedAt string         `json:"updated_at,omitempty"`
}

// GraphResponse is returned by GET /api/knowledge.
type GraphResponse struct {
	Entities []Entity   `json:"entities"`
	Edges    []Edge     `json:"edges"`
	Stats    GraphStats `json:"stats"`
}

// ExportPayload is the clean JSON export returned by GET /api/knowledge/export.
type ExportPayload struct {
	Version    int         `json:"version"`
	ExportedAt string      `json:"exported_at"`
	Entities   []Entity    `json:"entities"`
	Edges      []Edge      `json:"edges"`
	Sources    []SourceRef `json:"sources"`
}

// ContextHit is one grounded entity bundle returned by QueryContext for Q&A and chat context.
type ContextHit struct {
	Entity      Entity       `json:"entity"`
	Connections []Connection `json:"connections"`
	Sources     []SourceRef  `json:"sources"`
}

// AskResponse is returned by POST /api/knowledge/ask.
type AskResponse struct {
	Answer   string      `json:"answer"`
	Mode     string      `json:"mode"` // "engine" or "grounded"
	Entities []Entity    `json:"entities"`
	Sources  []SourceRef `json:"sources"`
}

// SyncStats reports how many workspace items were updated or purged during a sync pass.
type SyncStats struct {
	Indexed int `json:"indexed"`
	Purged  int `json:"purged"`
}

// Store owns the SQLite connection to .tona/knowledge.db.
type Store struct {
	mu   sync.Mutex
	path string
	db   *sql.DB
}

const schemaDDL = `
CREATE TABLE IF NOT EXISTS entities (
  id TEXT PRIMARY KEY,
  slug TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('org','person','system','decision','topic')),
  summary TEXT NOT NULL DEFAULT '',
  pinned INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_kind ON entities(kind);

CREATE TABLE IF NOT EXISTS edges (
  from_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  to_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  weight REAL NOT NULL DEFAULT 1.0,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (from_id, to_id, label)
);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges(to_id);

CREATE TABLE IF NOT EXISTS sources (
  entity_id TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
  source_kind TEXT NOT NULL CHECK(source_kind IN ('note','document','chat','source','audio')),
  source_id TEXT NOT NULL,
  source_label TEXT NOT NULL,
  excerpt TEXT NOT NULL DEFAULT '',
  updated_at TEXT NOT NULL,
  PRIMARY KEY (entity_id, source_kind, source_id)
);
CREATE INDEX IF NOT EXISTS idx_sources_item ON sources(source_kind, source_id);

CREATE TABLE IF NOT EXISTS edge_sources (
  from_id TEXT NOT NULL,
  to_id TEXT NOT NULL,
  label TEXT NOT NULL,
  source_kind TEXT NOT NULL,
  source_id TEXT NOT NULL,
  PRIMARY KEY (from_id, to_id, label, source_kind, source_id)
);
CREATE INDEX IF NOT EXISTS idx_edge_sources_item ON edge_sources(source_kind, source_id);

CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);
`

// Open opens or initializes knowledge.db at dbPath in WAL mode with owner-only permissions.
func Open(dbPath string) (*Store, error) {
	abs, err := filepath.Abs(dbPath)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(abs)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("knowledge dir: %w", err)
	}
	if runtime.GOOS != "windows" {
		_ = os.Chmod(dir, 0o700)
	}
	f, err := os.OpenFile(abs, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return nil, fmt.Errorf("knowledge db file: %w", err)
	}
	_ = f.Close()

	db, err := sql.Open("sqlite", buildDSN(abs))
	if err != nil {
		return nil, fmt.Errorf("open knowledge db: %w", err)
	}
	db.SetMaxOpenConns(1)
	if err := migrate(db); err != nil {
		_ = db.Close()
		return nil, err
	}
	chmodOwnerOnly(abs)
	return &Store{path: abs, db: db}, nil
}

// Close checkpoints and closes the underlying SQLite database.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	err := s.db.Close()
	s.db = nil
	return err
}

func buildDSN(abs string) string {
	q := url.Values{}
	for _, p := range []string{
		"journal_mode(WAL)",
		"synchronous(NORMAL)",
		"busy_timeout(5000)",
		"foreign_keys(ON)",
		"secure_delete(1)",
	} {
		q.Add("_pragma", p)
	}
	p := filepath.ToSlash(abs)
	if len(p) >= 2 && p[1] == ':' {
		p = "/" + p
	}
	return (&url.URL{Scheme: "file", Path: p, RawQuery: q.Encode()}).String()
}

func migrate(db *sql.DB) error {
	var v int
	if err := db.QueryRow("PRAGMA user_version").Scan(&v); err != nil {
		return fmt.Errorf("knowledge schema version: %w", err)
	}
	if v == schemaVersion {
		return nil
	}
	if v > schemaVersion {
		return fmt.Errorf("knowledge schema version %d is newer than supported %d", v, schemaVersion)
	}
	if _, err := db.Exec(schemaDDL); err != nil {
		return fmt.Errorf("init knowledge schema: %w", err)
	}
	_, err := db.Exec(fmt.Sprintf("PRAGMA user_version = %d", schemaVersion))
	return err
}

func chmodOwnerOnly(dbPath string) {
	if runtime.GOOS == "windows" {
		return
	}
	for _, p := range []string{dbPath, dbPath + "-wal", dbPath + "-shm"} {
		if err := os.Chmod(p, 0o600); err != nil && !errors.Is(err, os.ErrNotExist) {
			continue
		}
	}
}

// NormalizeKind maps raw kind strings into the five allowed entity kinds.
func NormalizeKind(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case KindOrg:
		return KindOrg
	case KindPerson:
		return KindPerson
	case KindSystem:
		return KindSystem
	case KindDecision:
		return KindDecision
	default:
		return KindTopic
	}
}

func kindPriority(kind string) int {
	switch kind {
	case KindDecision:
		return 5
	case KindOrg:
		return 4
	case KindPerson:
		return 3
	case KindSystem:
		return 2
	default:
		return 1
	}
}
