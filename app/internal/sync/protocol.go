// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sync

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode/utf8"
)

// ProtocolVersion is the frozen canonical Sync v1 wire protocol version.
const ProtocolVersion = 1

// ErrUnsupportedProtocolVersion is returned when a sync request specifies a protocol_version outside v1.
var ErrUnsupportedProtocolVersion = errors.New("unsupported sync protocol version")

// ValidateProtocolVersion verifies that v matches the supported Sync v1 protocol version.
func ValidateProtocolVersion(v int) error {
	if v != ProtocolVersion {
		return fmt.Errorf("%w: got %d, want %d", ErrUnsupportedProtocolVersion, v, ProtocolVersion)
	}
	return nil
}

// Operation kinds accepted by POST /api/sync/push.
const (
	OpTodoUpsert  = "todo.upsert"
	OpTodoPatch   = "todo.patch"
	OpTodoDelete  = "todo.delete"
	OpTodoReorder = "todo.reorder"
	OpNoteSave    = "note.save"
)

// Per-operation statuses returned by POST /api/sync/push.
const (
	StatusApplied      = "applied"
	StatusDuplicate    = "duplicate"
	StatusConflictCopy = "conflict_copy"
	StatusRejected     = "rejected"
	// StatusRetry marks a transient server-side failure (I/O error, store unavailable). The server does not record
	// it in the idempotency table, so a resend with the same op_id is processed again, and clients keep the op.
	StatusRetry = "retry"
)

// MaxPushOps caps the number of operations accepted in a single POST /api/sync/push batch.
const MaxPushOps = 200

// MaxClientIDLen caps the client_id string length.
const MaxClientIDLen = 128

// MaxOpIDLen caps the op_id string length.
const MaxOpIDLen = 128

// FixedNanoLayout is a fixed-width UTC RFC3339Nano format whose lexicographical order matches chronological order.
const FixedNanoLayout = "2006-01-02T15:04:05.000000000Z"

// PullResponse is the JSON payload returned by GET /api/sync?since=<int64>&epoch=<uuid>.
type PullResponse struct {
	ProtocolVersion int                `json:"protocol_version"`
	Cursor          int64              `json:"cursor"`
	Epoch           string             `json:"epoch,omitempty"`
	Reset           bool               `json:"reset,omitempty"`
	ServerTime      string             `json:"server_time"`
	Todos           []TodoSyncItem     `json:"todos"`
	Notes           []NoteSyncItem     `json:"notes"`
	Documents       []DocumentSyncItem `json:"documents"`
	Chats           []ChatSyncItem     `json:"chats"`
}

// TodoSyncItem describes one shared todo delta or snapshot entry in GET /api/sync.
type TodoSyncItem struct {
	ID          string            `json:"id"`
	Title       string            `json:"title"`
	DueDate     string            `json:"due_date,omitempty"`
	DueBucket   string            `json:"due_bucket"`
	DueLabel    string            `json:"due_label,omitempty"`
	ListName    string            `json:"list_name,omitempty"`
	Priority    int               `json:"priority,omitempty"`
	Notes       string            `json:"notes,omitempty"`
	Done        bool              `json:"done"`
	Subtasks    []TodoSubtask     `json:"subtasks"`
	SourceKind  string            `json:"source_kind"`
	SourceRef   string            `json:"source_ref,omitempty"`
	SourceLabel string            `json:"source_label,omitempty"`
	Excerpt     string            `json:"excerpt,omitempty"`
	Scope       string            `json:"scope"`
	SortKey     string            `json:"sort_key,omitempty"`
	FieldClocks map[string]string `json:"field_clocks,omitempty"`
	DeletedAt   string            `json:"deleted_at,omitempty"`
	SyncRev     int64             `json:"sync_rev,omitempty"`
	CreatedAt   time.Time         `json:"created_at,omitzero"`
	UpdatedAt   time.Time         `json:"updated_at,omitzero"`
}

// NoteSyncItem describes one note delta or snapshot entry in GET /api/sync.
type NoteSyncItem struct {
	Path      string `json:"path"`
	Rev       int64  `json:"rev"`
	UpdatedAt string `json:"updated_at"`
	Deleted   bool   `json:"deleted"`
}

// DocumentSyncItem describes one document summary in GET /api/sync.
type DocumentSyncItem struct {
	ID        string `json:"id"`
	Title     string `json:"title"`
	DocType   string `json:"doc_type"`
	Folder    string `json:"folder"`
	UpdatedAt string `json:"updated_at"`
	State     string `json:"state"`
	Deleted   bool   `json:"deleted,omitempty"`
}

// ChatSyncItem describes one chat summary in GET /api/sync.
type ChatSyncItem struct {
	ID        string `json:"id"`
	Title     string `json:"title"`
	UpdatedAt string `json:"updated_at"`
	Deleted   bool   `json:"deleted,omitempty"`
}

// PushRequest is the JSON body accepted by POST /api/sync/push.
type PushRequest struct {
	ProtocolVersion int      `json:"protocol_version,omitempty"`
	ClientID        string   `json:"client_id"`
	Ops             []PushOp `json:"ops"`
}

// UnmarshalJSON decodes a PushRequest, rejecting unknown fields and defaulting omitted protocol_version to 1.
func (r *PushRequest) UnmarshalJSON(data []byte) error {
	type wire struct {
		ProtocolVersion *int     `json:"protocol_version"`
		ClientID        string   `json:"client_id"`
		Ops             []PushOp `json:"ops"`
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	var w wire
	if err := dec.Decode(&w); err != nil {
		return err
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return errors.New("unexpected trailing JSON token")
	}
	r.ClientID = w.ClientID
	r.Ops = w.Ops
	if w.ProtocolVersion == nil {
		r.ProtocolVersion = ProtocolVersion
	} else {
		r.ProtocolVersion = *w.ProtocolVersion
	}
	return nil
}

// PushOp describes one client-queued mutation in POST /api/sync/push.
type PushOp struct {
	OpID     string          `json:"op_id"`
	Kind     string          `json:"kind"`
	EntityID string          `json:"entity_id"`
	ClientTS string          `json:"client_ts"`
	BaseRev  int64           `json:"base_rev"`
	Payload  json.RawMessage `json:"payload"`
}

// PushResponse is the JSON payload returned by POST /api/sync/push.
type PushResponse struct {
	ProtocolVersion int        `json:"protocol_version"`
	Cursor          int64      `json:"cursor"`
	ServerTime      string     `json:"server_time"`
	Results         []OpResult `json:"results"`
}

// OpResult is the per-operation outcome returned by POST /api/sync/push.
type OpResult struct {
	OpID         string          `json:"op_id"`
	Status       string          `json:"status"`
	EntityID     string          `json:"entity_id"`
	ConflictPath string          `json:"conflict_path"`
	Todo         json.RawMessage `json:"todo,omitempty"`
	NoteRev      int64           `json:"note_rev,omitempty"`
	Error        string          `json:"error"`
}

// NoteSavePayload is the payload for a note.save push operation.
type NoteSavePayload struct {
	Path       string  `json:"path,omitempty"`
	Text       *string `json:"text,omitempty"`
	Content    *string `json:"content,omitempty"`
	ContentRev string  `json:"content_rev,omitempty"`
}

// ParseTS parses an RFC3339Nano timestamp or an HLC string of the form "<RFC3339Nano>-<suffix>".
func ParseTS(raw string) (time.Time, string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return time.Time{}, "", false
	}
	if t, err := time.Parse(time.RFC3339Nano, s); err == nil {
		return t.UTC(), "", true
	}
	if idx := strings.IndexByte(s, 'Z'); idx > 0 && idx+1 < len(s) && s[idx+1] == '-' {
		if t, err := time.Parse(time.RFC3339Nano, s[:idx+1]); err == nil {
			return t.UTC(), s[idx+2:], true
		}
	}
	return time.Time{}, "", false
}

// NormalizeTS validates an optional client timestamp, falling back to now when raw is empty.
func NormalizeTS(raw string, now time.Time) (string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return now.UTC().Format(FixedNanoLayout), true
	}
	t, suffix, ok := ParseTS(s)
	if !ok {
		return "", false
	}
	if suffix != "" {
		return t.UTC().Format(FixedNanoLayout) + "-" + suffix, true
	}
	return t.UTC().Format(FixedNanoLayout), true
}

// CompareTS compares two RFC3339Nano or HLC timestamps chronologically.
// Returns -1 if a < b, 0 if a == b, +1 if a > b. Empty timestamps sort before non-empty ones.
func CompareTS(a, b string) int {
	a, b = strings.TrimSpace(a), strings.TrimSpace(b)
	if a == b {
		return 0
	}
	if a == "" {
		return -1
	}
	if b == "" {
		return 1
	}
	ta, sa, oka := ParseTS(a)
	tb, sb, okb := ParseTS(b)
	if oka && okb {
		if ta.Before(tb) {
			return -1
		}
		if ta.After(tb) {
			return 1
		}
		return strings.Compare(sa, sb)
	}
	return strings.Compare(a, b)
}

// ConflictCopyName builds a safe page name "<base> (Offline conflict YYYY-MM-DD HHMM)" within maxRunes.
// Pass attempt > 1 to disambiguate multiple conflicts within the same minute.
func ConflictCopyName(base string, at time.Time, attempt, maxRunes int) string {
	stamp := at.UTC().Format("2006-01-02 1504")
	suffix := fmt.Sprintf(" (Offline conflict %s)", stamp)
	if attempt > 1 {
		suffix = fmt.Sprintf(" (Offline conflict %s %d)", stamp, attempt)
	}
	suffixRunes := utf8.RuneCountInString(suffix)
	budget := maxRunes - suffixRunes
	if budget < 1 {
		budget = 1
	}
	trimmed := truncateClean(base, budget)
	if trimmed == "" {
		trimmed = "Note"
	}
	return trimmed + suffix
}

func truncateClean(s string, maxRunes int) string {
	r := []rune(strings.TrimSpace(s))
	if len(r) > maxRunes {
		r = r[:maxRunes]
	}
	return strings.TrimRight(string(r), " .")
}

// Canonical client API compatibility status values shared with iOS and Android.
const (
	CompatCompatible           = "compatible"
	CompatDegraded             = "degraded"
	CompatServerUpdateRequired = "server_update_required"
	CompatAppUpdateRequired    = "app_update_required"
)

// Default client API compatibility bounds shared with mobile clients.
const (
	DefaultClientAPIVersion    = 1
	DefaultMinServerAPIVersion = 1
)

// ServerCompatibilityInfo is the version and capability subset of GET /api/devices/info.
type ServerCompatibilityInfo struct {
	APIVersion    int      `json:"api_version"`
	MinClientAPI  int      `json:"min_client_api"`
	Capabilities  []string `json:"capabilities"`
	ServerVersion string   `json:"version,omitempty"`
}

// CompatibilityResult is the deterministic outcome of EvaluateCompatibility.
type CompatibilityResult struct {
	Status              string
	MissingCapabilities []string
	MinClientAPI        int
	ServerAPI           int
	ServerVersion       string
}

// EvaluateCompatibility evaluates client/server API compatibility using the exact rule order shared by iOS and Android.
func EvaluateCompatibility(
	server ServerCompatibilityInfo,
	clientVersion, minServerVersion int,
	expectedCapabilities []string,
) CompatibilityResult {
	if server.MinClientAPI > clientVersion {
		return CompatibilityResult{
			Status:        CompatAppUpdateRequired,
			MinClientAPI:  server.MinClientAPI,
			ServerVersion: server.ServerVersion,
		}
	}
	if server.APIVersion < minServerVersion {
		return CompatibilityResult{
			Status:        CompatServerUpdateRequired,
			ServerAPI:     server.APIVersion,
			ServerVersion: server.ServerVersion,
		}
	}
	have := make(map[string]struct{}, len(server.Capabilities))
	for _, capName := range server.Capabilities {
		if trimmed := strings.TrimSpace(capName); trimmed != "" {
			have[trimmed] = struct{}{}
		}
	}
	var missing []string
	for _, capName := range expectedCapabilities {
		if _, ok := have[capName]; !ok {
			missing = append(missing, capName)
		}
	}
	slices.Sort(missing)
	if len(missing) > 0 {
		return CompatibilityResult{
			Status:              CompatDegraded,
			MissingCapabilities: missing,
			ServerVersion:       server.ServerVersion,
		}
	}
	return CompatibilityResult{Status: CompatCompatible, ServerVersion: server.ServerVersion}
}

// TodoSubtask represents one checklist item in cross-platform todo merge state.
type TodoSubtask struct {
	Text string `json:"text"`
	Done bool   `json:"done"`
}

// TodoMergeState holds the canonical syncable todo fields shared by Go, iOS, and Android.
type TodoMergeState struct {
	ID          string            `json:"id"`
	Title       string            `json:"title"`
	Done        bool              `json:"done"`
	DueDate     string            `json:"due_date,omitempty"`
	DueBucket   string            `json:"due_bucket,omitempty"`
	DueLabel    string            `json:"due_label,omitempty"`
	ListName    string            `json:"list_name,omitempty"`
	SortKey     string            `json:"sort_key,omitempty"`
	Subtasks    []TodoSubtask     `json:"subtasks,omitempty"`
	DeletedAt   string            `json:"deleted_at,omitempty"`
	SyncRev     int64             `json:"sync_rev,omitempty"`
	FieldClocks map[string]string `json:"field_clocks,omitempty"`
}

// CompareSortKeys compares fractional sort keys with empty keys sorted last.
func CompareSortKeys(a, b string) int {
	switch {
	case a == "" && b == "":
		return 0
	case a == "":
		return 1
	case b == "":
		return -1
	default:
		return strings.Compare(a, b)
	}
}

// SortTodoStates orders todos by non-empty sort_key ascending (empty last) and id ascending as tie-breaker.
func SortTodoStates(items []TodoMergeState) {
	slices.SortFunc(items, func(a, b TodoMergeState) int {
		if c := CompareSortKeys(a.SortKey, b.SortKey); c != 0 {
			return c
		}
		return strings.Compare(a.ID, b.ID)
	})
}

func cleanFieldClocks(in map[string]string) map[string]string {
	out := make(map[string]string, len(in))
	maps.Copy(out, in)
	delete(out, "due_bucket")
	delete(out, "due_label")
	return out
}

type todoMergeCtx struct {
	localClocks     map[string]string
	remoteClocks    map[string]string
	mergedClocks    map[string]string
	localRev        int64
	remoteRev       int64
	hasPendingLocal bool
}

func (c *todoMergeCtx) remoteWins(field string) bool {
	lts := strings.TrimSpace(c.localClocks[field])
	rts := strings.TrimSpace(c.remoteClocks[field])
	if rts != "" && lts != "" {
		cmp := CompareTS(rts, lts)
		win := cmp >= 0
		if c.hasPendingLocal {
			win = cmp > 0
		}
		if win {
			c.mergedClocks[field] = rts
		} else {
			c.mergedClocks[field] = lts
		}
		return win
	}
	if rts != "" {
		c.mergedClocks[field] = rts
		return true
	}
	if lts != "" {
		c.mergedClocks[field] = lts
	}
	return !c.hasPendingLocal && c.remoteRev >= c.localRev
}

// MergeTodo merges local and remote todo states per field using chronological LWW clocks.
func MergeTodo(local, remote TodoMergeState, hasPendingLocal bool) TodoMergeState {
	localClocks := cleanFieldClocks(local.FieldClocks)
	remoteClocks := cleanFieldClocks(remote.FieldClocks)
	ctx := &todoMergeCtx{
		localClocks:     localClocks,
		remoteClocks:    remoteClocks,
		mergedClocks:    cleanFieldClocks(localClocks),
		localRev:        local.SyncRev,
		remoteRev:       remote.SyncRev,
		hasPendingLocal: hasPendingLocal,
	}

	merged := local
	if ctx.remoteWins("title") {
		merged.Title = remote.Title
	}
	if ctx.remoteWins("done") {
		merged.Done = remote.Done
	}
	if ctx.remoteWins("due_date") {
		merged.DueDate = remote.DueDate
		merged.DueBucket = remote.DueBucket
		merged.DueLabel = remote.DueLabel
	}
	if ctx.remoteWins("list_name") {
		merged.ListName = remote.ListName
	}
	if ctx.remoteWins("sort_key") {
		merged.SortKey = remote.SortKey
	}
	if ctx.remoteWins("subtasks") {
		merged.Subtasks = slices.Clone(remote.Subtasks)
	}
	if ctx.remoteWins("deleted_at") {
		merged.DeletedAt = remote.DeletedAt
	}
	if remote.SyncRev > merged.SyncRev {
		merged.SyncRev = remote.SyncRev
	}
	merged.FieldClocks = ctx.mergedClocks
	return merged
}
