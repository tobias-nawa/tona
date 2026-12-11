// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package sync

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"testing"
)

func contractsDir(t *testing.T) string {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot resolve current file path")
	}
	dir := filepath.Dir(thisFile)
	for range 8 {
		cand := filepath.Join(dir, "data", "contracts")
		if st, err := os.Stat(cand); err == nil && st.IsDir() {
			return cand
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			break
		}
		dir = parent
	}
	t.Fatal("data/contracts directory not found")
	return ""
}

func readVectorFile(t *testing.T, name string, dst any) {
	t.Helper()
	path := filepath.Join(contractsDir(t), "vectors", name)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
}

func TestContractSchemasValidJSON(t *testing.T) {
	schemasDir := filepath.Join(contractsDir(t), "schemas")
	entries, err := os.ReadDir(schemasDir)
	if err != nil {
		t.Fatalf("read schemas dir: %v", err)
	}
	count := 0
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		count++
		raw, err := os.ReadFile(filepath.Join(schemasDir, e.Name()))
		if err != nil {
			t.Fatalf("read schema %s: %v", e.Name(), err)
		}
		var doc map[string]any
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatalf("schema %s invalid JSON: %v", e.Name(), err)
		}
		if schemaURI, _ := doc["$schema"].(string); schemaURI == "" {
			t.Errorf("schema %s missing $schema", e.Name())
		}
		if title, _ := doc["title"].(string); title == "" {
			t.Errorf("schema %s missing title", e.Name())
		}
	}
	if count < 4 {
		t.Fatalf("expected at least 4 contract schemas, found %d", count)
	}
}

type apiCompatVectorCase struct {
	Name                 string                  `json:"name"`
	ClientAPI            int                     `json:"client_api"`
	MinServerAPI         int                     `json:"min_server_api"`
	ExpectedCapabilities []string                `json:"expected_capabilities"`
	Server               ServerCompatibilityInfo `json:"server"`
	ExpectedStatus       string                  `json:"expected_status"`
	ExpectedMissing      []string                `json:"expected_missing_capabilities"`
	ExpectedMinClientAPI int                     `json:"expected_min_client_api"`
	ExpectedServerAPI    int                     `json:"expected_server_api"`
}

func TestContractAPICompatibilityVectors(t *testing.T) {
	var file struct {
		Cases []apiCompatVectorCase `json:"cases"`
	}
	readVectorFile(t, "api_compat_vectors.json", &file)
	if len(file.Cases) == 0 {
		t.Fatal("api_compat_vectors.json has no cases")
	}
	for _, tc := range file.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			assertAPICompatCase(t, tc)
		})
	}
}

func assertAPICompatCase(t *testing.T, tc apiCompatVectorCase) {
	t.Helper()
	got := EvaluateCompatibility(tc.Server, tc.ClientAPI, tc.MinServerAPI, tc.ExpectedCapabilities)
	if got.Status != tc.ExpectedStatus {
		t.Fatalf("status = %q, want %q", got.Status, tc.ExpectedStatus)
	}
	gotMissing := got.MissingCapabilities
	if gotMissing == nil {
		gotMissing = []string{}
	}
	wantMissing := slices.Clone(tc.ExpectedMissing)
	slices.Sort(wantMissing)
	if !reflect.DeepEqual(gotMissing, wantMissing) {
		t.Fatalf("missing = %v, want %v", gotMissing, wantMissing)
	}
	if tc.ExpectedStatus == CompatAppUpdateRequired && got.MinClientAPI != tc.ExpectedMinClientAPI {
		t.Fatalf("min_client_api = %d, want %d", got.MinClientAPI, tc.ExpectedMinClientAPI)
	}
	if tc.ExpectedStatus == CompatServerUpdateRequired && got.ServerAPI != tc.ExpectedServerAPI {
		t.Fatalf("server_api = %d, want %d", got.ServerAPI, tc.ExpectedServerAPI)
	}
}

type fracIndexVectorFile struct {
	Alphabet string `json:"alphabet"`
	Validity []struct {
		Key   string `json:"key"`
		Valid bool   `json:"valid"`
	} `json:"validity"`
	Between []struct {
		Name     string `json:"name"`
		Prev     string `json:"prev"`
		Next     string `json:"next"`
		Expected string `json:"expected"`
	} `json:"between"`
	InitialCounts []int `json:"initial_counts"`
	Bisections    []struct {
		Name  string `json:"name"`
		Prev  string `json:"prev"`
		Next  string `json:"next"`
		Steps int    `json:"steps"`
		Move  string `json:"move"`
	} `json:"bisections"`
}

func TestContractFractionalIndexVectors(t *testing.T) {
	var file fracIndexVectorFile
	readVectorFile(t, "fracindex_vectors.json", &file)
	if file.Alphabet != Alphabet {
		t.Fatalf("alphabet mismatch: got %q, want %q", Alphabet, file.Alphabet)
	}
	for _, tc := range file.Validity {
		if got := Valid(tc.Key); got != tc.Valid {
			t.Errorf("Valid(%q) = %v, want %v", tc.Key, got, tc.Valid)
		}
	}
	for _, tc := range file.Between {
		t.Run(tc.Name, func(t *testing.T) {
			mid := Between(tc.Prev, tc.Next)
			if mid != tc.Expected {
				t.Fatalf("Between(%q, %q) = %q, want %q", tc.Prev, tc.Next, mid, tc.Expected)
			}
			assertBetweenInvariants(t, tc.Prev, mid, tc.Next)
		})
	}
	assertInitialCounts(t, file.InitialCounts)
	assertBisections(t, file)
}

func assertInitialCounts(t *testing.T, counts []int) {
	t.Helper()
	for _, n := range counts {
		keys := Initial(n)
		if len(keys) != n {
			t.Fatalf("Initial(%d) len = %d", n, len(keys))
		}
		for i, k := range keys {
			if !Valid(k) {
				t.Fatalf("Initial(%d)[%d] invalid key %q", n, i, k)
			}
			if i > 0 && keys[i-1] >= k {
				t.Fatalf("Initial(%d) not strictly ascending at %d: %q >= %q", n, i, keys[i-1], k)
			}
		}
	}
}

func assertBisections(t *testing.T, file fracIndexVectorFile) {
	t.Helper()
	for _, bi := range file.Bisections {
		lo, hi := bi.Prev, bi.Next
		for range bi.Steps {
			mid := Between(lo, hi)
			assertBetweenInvariants(t, lo, mid, hi)
			if bi.Move == "prev" {
				lo = mid
			} else {
				hi = mid
			}
		}
	}
}

func assertBetweenInvariants(t *testing.T, prev, mid, next string) {
	t.Helper()
	if !Valid(mid) {
		t.Fatalf("midpoint %q is not a valid base-62 key", mid)
	}
	if prev != "" && !(prev < mid) {
		t.Fatalf("expected prev %q < mid %q", prev, mid)
	}
	if next != "" && !(mid < next) {
		t.Fatalf("expected mid %q < next %q", mid, next)
	}
}

type todoMergeExpected struct {
	Title       string            `json:"title"`
	Done        bool              `json:"done"`
	DueDate     string            `json:"due_date"`
	DueBucket   string            `json:"due_bucket"`
	ListName    string            `json:"list_name"`
	SortKey     string            `json:"sort_key"`
	Subtasks    []TodoSubtask     `json:"subtasks"`
	Deleted     bool              `json:"deleted"`
	SyncRev     int64             `json:"sync_rev"`
	FieldClocks map[string]string `json:"field_clocks"`
}

type syncMergeVectorFile struct {
	TimestampComparisons []struct {
		Name     string `json:"name"`
		A        string `json:"a"`
		B        string `json:"b"`
		Expected int    `json:"expected"`
	} `json:"timestamp_comparisons"`
	TodoMerges []struct {
		Name            string            `json:"name"`
		HasPendingLocal bool              `json:"has_pending_local"`
		Local           TodoMergeState    `json:"local"`
		Remote          TodoMergeState    `json:"remote"`
		Expected        todoMergeExpected `json:"expected"`
	} `json:"todo_merges"`
	TodoSorts []struct {
		Name        string           `json:"name"`
		Items       []TodoMergeState `json:"items"`
		ExpectedIDs []string         `json:"expected_ids"`
	} `json:"todo_sorts"`
}

func TestContractSyncMergeVectors(t *testing.T) {
	var file syncMergeVectorFile
	readVectorFile(t, "sync_merge_vectors.json", &file)

	for _, tc := range file.TimestampComparisons {
		if got := CompareTS(tc.A, tc.B); got != tc.Expected {
			t.Errorf("%s: CompareTS(%q, %q) = %d, want %d", tc.Name, tc.A, tc.B, got, tc.Expected)
		}
	}
	for _, tc := range file.TodoMerges {
		t.Run(tc.Name, func(t *testing.T) {
			got := MergeTodo(tc.Local, tc.Remote, tc.HasPendingLocal)
			assertMergedTodo(t, got, tc.Expected)
		})
	}
	for _, tc := range file.TodoSorts {
		t.Run(tc.Name, func(t *testing.T) {
			items := slices.Clone(tc.Items)
			SortTodoStates(items)
			gotIDs := make([]string, len(items))
			for i, it := range items {
				gotIDs[i] = it.ID
			}
			if !reflect.DeepEqual(gotIDs, tc.ExpectedIDs) {
				t.Fatalf("sorted ids = %v, want %v", gotIDs, tc.ExpectedIDs)
			}
		})
	}
}

func assertMergedTodo(t *testing.T, got TodoMergeState, want todoMergeExpected) {
	t.Helper()
	if got.Title != want.Title || got.Done != want.Done {
		t.Fatalf("title/done = (%q, %v), want (%q, %v)", got.Title, got.Done, want.Title, want.Done)
	}
	if got.DueDate != want.DueDate || got.DueBucket != want.DueBucket {
		t.Fatalf("due = (%q, %q), want (%q, %q)", got.DueDate, got.DueBucket, want.DueDate, want.DueBucket)
	}
	if got.ListName != want.ListName || got.SortKey != want.SortKey {
		t.Fatalf("list/sort = (%q, %q), want (%q, %q)", got.ListName, got.SortKey, want.ListName, want.SortKey)
	}
	if (got.DeletedAt != "") != want.Deleted {
		t.Fatalf("deleted = %v (%q), want %v", got.DeletedAt != "", got.DeletedAt, want.Deleted)
	}
	if got.SyncRev != want.SyncRev {
		t.Fatalf("sync_rev = %d, want %d", got.SyncRev, want.SyncRev)
	}
	if !reflect.DeepEqual(got.Subtasks, want.Subtasks) {
		t.Fatalf("subtasks = %+v, want %+v", got.Subtasks, want.Subtasks)
	}
	if !reflect.DeepEqual(got.FieldClocks, want.FieldClocks) {
		t.Fatalf("field_clocks = %+v, want %+v", got.FieldClocks, want.FieldClocks)
	}
}

type pullWireExpected struct {
	ProtocolVersion    int      `json:"protocol_version"`
	Cursor             int64    `json:"cursor"`
	Epoch              string   `json:"epoch"`
	Reset              bool     `json:"reset"`
	TodoCount          int      `json:"todo_count"`
	DeletedTodoIDs     []string `json:"deleted_todo_ids"`
	NoteCount          int      `json:"note_count"`
	DeletedNotePaths   []string `json:"deleted_note_paths"`
	DocumentCount      int      `json:"document_count"`
	DeletedDocumentIDs []string `json:"deleted_document_ids"`
	ChatCount          int      `json:"chat_count"`
	DeletedChatIDs     []string `json:"deleted_chat_ids"`
}

type syncWireVectorFile struct {
	PullPayloads []struct {
		Name     string           `json:"name"`
		Payload  json.RawMessage  `json:"payload"`
		Expected pullWireExpected `json:"expected"`
	} `json:"pull_payloads"`
	PushResponses []struct {
		Name     string          `json:"name"`
		Payload  json.RawMessage `json:"payload"`
		Expected struct {
			ProtocolVersion int    `json:"protocol_version"`
			Cursor          int64  `json:"cursor"`
			ResultCount     int    `json:"result_count"`
			ConflictOpID    string `json:"conflict_op_id"`
			ConflictPath    string `json:"conflict_path"`
			ConflictNoteRev int64  `json:"conflict_note_rev"`
			RejectedOpID    string `json:"rejected_op_id"`
			RejectedError   string `json:"rejected_error"`
		} `json:"expected"`
	} `json:"push_responses"`
}

func TestContractSyncWirePullVectors(t *testing.T) {
	var file syncWireVectorFile
	readVectorFile(t, "sync_wire_vectors.json", &file)
	for _, tc := range file.PullPayloads {
		t.Run(tc.Name, func(t *testing.T) {
			var pull PullResponse
			if err := json.Unmarshal(tc.Payload, &pull); err != nil {
				t.Fatalf("decode pull: %v", err)
			}
			assertPullMetaAndCounts(t, pull, tc.Expected)
			assertPullTombstones(t, pull, tc.Expected)
		})
	}
}

func assertPullMetaAndCounts(t *testing.T, pull PullResponse, want pullWireExpected) {
	t.Helper()
	if pull.ProtocolVersion != want.ProtocolVersion {
		t.Fatalf("protocol_version = %d, want %d", pull.ProtocolVersion, want.ProtocolVersion)
	}
	if pull.Cursor != want.Cursor || pull.Epoch != want.Epoch || pull.Reset != want.Reset {
		t.Fatalf("meta = (%d, %q, %v), want (%d, %q, %v)",
			pull.Cursor, pull.Epoch, pull.Reset, want.Cursor, want.Epoch, want.Reset)
	}
	if len(pull.Todos) != want.TodoCount || len(pull.Notes) != want.NoteCount ||
		len(pull.Documents) != want.DocumentCount || len(pull.Chats) != want.ChatCount {
		t.Fatalf("counts = (%d,%d,%d,%d), want (%d,%d,%d,%d)",
			len(pull.Todos), len(pull.Notes), len(pull.Documents), len(pull.Chats),
			want.TodoCount, want.NoteCount, want.DocumentCount, want.ChatCount)
	}
}

func assertPullTombstones(t *testing.T, pull PullResponse, want pullWireExpected) {
	t.Helper()
	gotTodos := []string{}
	for _, x := range pull.Todos {
		if x.DeletedAt != "" {
			gotTodos = append(gotTodos, x.ID)
		}
	}
	gotNotes := []string{}
	for _, x := range pull.Notes {
		if x.Deleted {
			gotNotes = append(gotNotes, x.Path)
		}
	}
	gotDocs := []string{}
	for _, x := range pull.Documents {
		if x.Deleted {
			gotDocs = append(gotDocs, x.ID)
		}
	}
	gotChats := []string{}
	for _, x := range pull.Chats {
		if x.Deleted {
			gotChats = append(gotChats, x.ID)
		}
	}
	if !reflect.DeepEqual(gotTodos, want.DeletedTodoIDs) || !reflect.DeepEqual(gotNotes, want.DeletedNotePaths) ||
		!reflect.DeepEqual(gotDocs, want.DeletedDocumentIDs) || !reflect.DeepEqual(gotChats, want.DeletedChatIDs) {
		t.Fatalf("tombstones = (%v,%v,%v,%v), want (%v,%v,%v,%v)",
			gotTodos, gotNotes, gotDocs, gotChats,
			want.DeletedTodoIDs, want.DeletedNotePaths, want.DeletedDocumentIDs, want.DeletedChatIDs)
	}
}

func TestContractSyncWirePushVectors(t *testing.T) {
	var file syncWireVectorFile
	readVectorFile(t, "sync_wire_vectors.json", &file)
	for _, tc := range file.PushResponses {
		t.Run(tc.Name, func(t *testing.T) {
			var resp PushResponse
			if err := json.Unmarshal(tc.Payload, &resp); err != nil {
				t.Fatalf("decode push response: %v", err)
			}
			if resp.ProtocolVersion != tc.Expected.ProtocolVersion {
				t.Fatalf("protocol_version = %d, want %d", resp.ProtocolVersion, tc.Expected.ProtocolVersion)
			}
			if resp.Cursor != tc.Expected.Cursor || len(resp.Results) != tc.Expected.ResultCount {
				t.Fatalf("cursor/len = (%d, %d), want (%d, %d)",
					resp.Cursor, len(resp.Results), tc.Expected.Cursor, tc.Expected.ResultCount)
			}
			byID := map[string]OpResult{}
			for _, r := range resp.Results {
				byID[r.OpID] = r
			}
			conf := byID[tc.Expected.ConflictOpID]
			if conf.Status != StatusConflictCopy || conf.ConflictPath != tc.Expected.ConflictPath || conf.NoteRev != tc.Expected.ConflictNoteRev {
				t.Fatalf("conflict result = %+v", conf)
			}
			rej := byID[tc.Expected.RejectedOpID]
			if rej.Status != StatusRejected || rej.Error != tc.Expected.RejectedError {
				t.Fatalf("rejected result = %+v", rej)
			}
		})
	}
}
