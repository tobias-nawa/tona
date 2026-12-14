// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Package todos persists manual workspace tasks and aggregates live Markdown note checkboxes and document deadlines
// while enforcing scope=local privacy isolation (#637).
package todos

import (
	"crypto/rand"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/migrate"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

// Source kinds for unified workspace todos.
const (
	SourceManual = "manual"
	SourceNote   = "note"
	SourceDoc    = "doc"
	SourceAI     = "ai"
)

// Due date buckets used across Today, Upcoming, and All views.
const (
	BucketOverdue  = "overdue"
	BucketToday    = "today"
	BucketTomorrow = "tomorrow"
	BucketWeek     = "week"
	BucketNone     = "none"
)

// Visibility scopes for todos (#606, #637).
const (
	ScopeShared = "shared"
	ScopeLocal  = "local"
)

// Input validation caps.
const (
	MaxTitle    = 300
	MaxListName = 60
	MaxSubtasks = 50
	MaxExcerpt  = 600
	MaxNotes    = 4000
	MaxTodos    = 2000
)

var validClientIDRe = regexp.MustCompile(`^[a-zA-Z0-9_-]{8,64}$`)

// ValidClientID reports whether id is a valid client-supplied identifier (such as UUIDv7).
func ValidClientID(id string) bool {
	return validClientIDRe.MatchString(id)
}

var (
	// ErrNotFound is returned when a todo ID cannot be resolved.
	ErrNotFound = errors.New("todo not found")
	// ErrExists is returned when creating a todo whose ID already exists.
	ErrExists = errors.New("todo already exists")
	// ErrInvalid is returned for malformed titles, lists, dates, or scopes.
	ErrInvalid = errors.New("invalid todo")
	// ErrLocalHidden is returned when a caller tries to access a local-scoped source from shared Todos.
	ErrLocalHidden = errors.New("source is local-only")
	// ErrTooMany is returned when the persisted todo count reaches MaxTodos.
	ErrTooMany = errors.New("maximum number of todos reached")
)

// Subtask is one checklist step attached to a todo.
type Subtask struct {
	Text string `json:"text"`
	Done bool   `json:"done"`
}

// Todo represents a manual, note-backed, document-deadline, or AI-captured task.
type Todo struct {
	ID          string            `json:"id"`
	Title       string            `json:"title"`
	DueDate     string            `json:"due_date,omitempty"`
	DueBucket   string            `json:"due_bucket"`
	DueLabel    string            `json:"due_label,omitempty"`
	ListName    string            `json:"list_name,omitempty"`
	Priority    int               `json:"priority,omitempty"`
	Notes       string            `json:"notes,omitempty"`
	Done        bool              `json:"done"`
	Subtasks    []Subtask         `json:"subtasks"`
	SourceKind  string            `json:"source_kind"`
	SourceRef   string            `json:"source_ref,omitempty"`
	SourceLabel string            `json:"source_label,omitempty"`
	Excerpt     string            `json:"excerpt,omitempty"`
	Scope       string            `json:"scope"`
	ScopeOwner  string            `json:"scope_owner,omitempty"`
	SortKey     string            `json:"sort_key,omitempty"`
	FieldClocks map[string]string `json:"field_clocks,omitempty"`
	DeletedAt   string            `json:"deleted_at,omitempty"`
	SyncRev     int64             `json:"sync_rev,omitempty"`
	CreatedAt   time.Time         `json:"created_at"`
	UpdatedAt   time.Time         `json:"updated_at"`
}

// Counts holds live sidebar badge counters for the 4 core views.
type Counts struct {
	Today     int `json:"today"`
	Upcoming  int `json:"upcoming"`
	All       int `json:"all"`
	Completed int `json:"completed"`
}

// ListEntry is one user list with its open task count.
type ListEntry struct {
	Name      string    `json:"name"`
	Count     int       `json:"count"`
	CreatedAt time.Time `json:"created_at,omitzero"`
}

// ListResponse is returned by GET /api/todos.
type ListResponse struct {
	Todos  []Todo      `json:"todos"`
	Counts Counts      `json:"counts"`
	Lists  []ListEntry `json:"lists"`
}

// CreateInput holds fields for creating a manual or AI-captured todo.
type CreateInput struct {
	ID          string // optional client-supplied UUIDv7 (^[a-zA-Z0-9_-]{8,64}$)
	Title       string
	Raw         string // optional quick-add line parsed for #List and due dates
	DueDate     string
	DueBucket   string
	ListName    string
	Priority    int
	Notes       string
	Done        bool
	SortKey     string
	Subtasks    []Subtask
	SourceKind  string
	SourceRef   string
	SourceLabel string
	Excerpt     string
	Scope       string
	ScopeOwner  string
}

// UpdateInput holds partial updates for PATCH /api/todos/{id}.
type UpdateInput struct {
	Title     *string
	DueDate   *string
	DueBucket *string
	ListName  *string
	Priority  *int
	Notes     *string
	Done      *bool
	SortKey   *string
	Subtasks  *[]Subtask
}

const ddl = `
CREATE TABLE IF NOT EXISTS todos (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL,
  due_date TEXT NOT NULL DEFAULT '',
  due_bucket TEXT NOT NULL DEFAULT 'none',
  list_name TEXT NOT NULL DEFAULT '',
  done INTEGER NOT NULL DEFAULT 0,
  subtasks_json TEXT NOT NULL DEFAULT '[]',
  source_kind TEXT NOT NULL DEFAULT 'manual',
  source_ref TEXT NOT NULL DEFAULT '',
  source_label TEXT NOT NULL DEFAULT '',
  excerpt TEXT NOT NULL DEFAULT '',
  scope TEXT NOT NULL DEFAULT 'shared',
  scope_owner TEXT NOT NULL DEFAULT '',
  dismissed INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS todos_open_due ON todos(dismissed, done, due_date);
CREATE TABLE IF NOT EXISTS todo_lists (
  name TEXT PRIMARY KEY,
  created_at TEXT NOT NULL
);
`

// Store manages persisted todos and live workspace aggregation; it is safe for concurrent use.
type Store struct {
	db              *sql.DB
	mu              sync.Mutex
	virtReconcileMu sync.Mutex
	now             func() time.Time
	notes           *notes.Store
	docs            *documents.Store
	sync            *syncstore.Store
	maxTodos        int
	noteRescanTTL   atomic.Int64
	noteCache       *noteTodoCache
	virtSync        virtualSyncState
}

// Open opens or creates the todos SQLite database at path (mode 0600 inside a 0700 directory).
func Open(path string) (*Store, error) {
	db, err := migrate.OpenSQLite(path, migrate.OpenOptions{
		Pragmas: []string{
			"busy_timeout(5000)",
			"journal_mode(WAL)",
			"synchronous(NORMAL)",
			"secure_delete(1)",
			"cache_size(-16000)",
			"temp_store(MEMORY)",
		},
		MaxOpenConns: 4,
	}, schemaSteps())
	if err != nil {
		return nil, fmt.Errorf("todos database: %w", err)
	}
	return &Store{
		db:        db,
		now:       func() time.Time { return time.Now().UTC() },
		noteCache: newNoteTodoCache(),
	}, nil
}

func schemaSteps() []migrate.Step {
	return []migrate.Step{
		{
			Version: 1,
			Name:    "initial_todos_schema",
			Up: func(tx *sql.Tx) error {
				_, err := tx.Exec(ddl)
				return err
			},
		},
		{
			Version: 2,
			Name:    "offline_sync_columns_fractional_keys_tombstones_idempotency",
			Up:      migrateV2OfflineSync,
		},
	}
}

// SetSources wires optional Notes and Documents stores for live workspace aggregation and 2-way note sync.
func (s *Store) SetSources(n *notes.Store, d *documents.Store) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.notes = n
	s.docs = d
	s.virtSync = virtualSyncState{}
	if s.noteCache != nil {
		s.noteCache.reset()
	}
}

// SetSyncStore wires the workspace sync.db store so todo writes advance the shared cursor
// and virtual todo reconciliation records revisions in sync.db instead of todos.db.
func (s *Store) SetSyncStore(ss *syncstore.Store) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sync = ss
	s.virtSync = virtualSyncState{}
}

// SetNow overrides the wall clock (for deterministic unit tests).
func (s *Store) SetNow(fn func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if fn == nil {
		s.now = func() time.Time { return time.Now().UTC() }
		return
	}
	s.now = fn
}

// SetMaxTodos overrides the active todo limit (values <= 0 restore MaxTodos).
func (s *Store) SetMaxTodos(n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.maxTodos = n
}

// SetNoteRescanTTL overrides the periodic disk rescan interval for external note edits (values <= 0 restore 30s).
func (s *Store) SetNoteRescanTTL(d time.Duration) {
	s.noteRescanTTL.Store(int64(d))
}

func (s *Store) effectiveNoteRescanTTL() time.Duration {
	if d := time.Duration(s.noteRescanTTL.Load()); d > 0 {
		return d
	}
	return defaultNoteRescanTTL
}

// Close checkpoints WAL and closes the underlying SQLite database.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	_, _ = s.db.Exec("PRAGMA wal_checkpoint(TRUNCATE)")
	return s.db.Close()
}

func newID() string {
	var b [12]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("t%d", time.Now().UnixNano())
	}
	return "t_" + hex.EncodeToString(b[:])
}

func marshalSubtasks(in []Subtask) string {
	if len(in) == 0 {
		return "[]"
	}
	b, err := json.Marshal(in)
	if err != nil {
		return "[]"
	}
	return string(b)
}

func parseSubtasks(raw string) []Subtask {
	if strings.TrimSpace(raw) == "" {
		return []Subtask{}
	}
	var out []Subtask
	if err := json.Unmarshal([]byte(raw), &out); err != nil || out == nil {
		return []Subtask{}
	}
	return out
}

func normalizeScope(raw string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", ScopeShared:
		return ScopeShared, nil
	case ScopeLocal:
		return ScopeLocal, nil
	default:
		return "", ErrInvalid
	}
}

func normalizeCreateSourceKind(raw string) (string, error) {
	switch strings.TrimSpace(raw) {
	case "", SourceManual:
		return SourceManual, nil
	case SourceAI:
		return SourceAI, nil
	default:
		return "", ErrInvalid
	}
}

func marshalFieldClocks(in map[string]string) string {
	if len(in) == 0 {
		return "{}"
	}
	b, err := json.Marshal(in)
	if err != nil {
		return "{}"
	}
	return string(b)
}

func parseFieldClocks(raw string) map[string]string {
	if strings.TrimSpace(raw) == "" {
		return map[string]string{}
	}
	var out map[string]string
	if err := json.Unmarshal([]byte(raw), &out); err != nil || out == nil {
		return map[string]string{}
	}
	return out
}
