// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
	"testing/fstest"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/parseclient"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

const (
	contractDocID        = "doc_contract_pdf_001"
	contractLocalDocID   = "doc_contract_local_001"
	contractChatID       = "0123456789abcdef0123456789abcdef"
	contractEpoch        = "epoch-contract-v1"
	contractTimestamp    = "2026-11-01T10:00:00Z"
	contractTimestampNs  = "2026-11-01T10:00:00.000000000Z"
	contractTodoNoneID   = "0194f100-0001-7000-8000-000000000001"
	contractTodoDatedID  = "0194f100-0002-7000-8000-000000000002"
	liveVectorsRelPath   = "data/contracts/vectors/live_wire_responses.json"
	updateLiveVectorsEnv = "TONA_UPDATE_LIVE_VECTORS"
)

var (
	reRFC3339 = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$`)
)

type stubContractPDFParser struct{}

func (stubContractPDFParser) Parse(_ context.Context, _ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	return &parseclient.Result{
		Kind: "pdf", PageCount: 3,
		Pages: []parseclient.Page{
			{N: 1, Text: "Invoice Q4 2025\nFrom: Acme Cloud\nDate: 2025-10-15\nTotal: 240.00 EUR\nBeacon project hosting invoice.\n"},
			{N: 2, Text: "Itemized Services\nCompute Cluster  160.00 EUR\nObject Storage  80.00 EUR\n"},
			{N: 3, Text: "Payment Terms: Net 30 days. Reference: INV-2025-1042.\n"},
		},
	}, nil
}

type stubContractLocalPDFParser struct{}

func (stubContractLocalPDFParser) Parse(_ context.Context, _ parseclient.Kind, _ []byte) (*parseclient.Result, error) {
	return &parseclient.Result{
		Kind: "pdf", PageCount: 1,
		Pages: []parseclient.Page{{N: 1, Text: "Private Beacon Salary Memo\nConfidential local document.\n"}},
	}, nil
}

type liveContractFixture struct {
	f          *fixture
	docID      string
	localDocID string
	chatID     string
	epoch      string
}

type liveWireVectorFile struct {
	Version     int                        `json:"version"`
	Description string                     `json:"description"`
	Endpoints   map[string]json.RawMessage `json:"endpoints"`
}

func TestLiveGoToMobileWireContracts(t *testing.T) {
	lcf := setupLiveContractFixture(t)

	rawEndpoints := map[string][]byte{
		"search":          mustGetJSON(t, lcf.f, "/api/search?q=beacon&limit=10"),
		"documents_list":  mustGetJSON(t, lcf.f, "/api/documents"),
		"document_detail": mustGetJSON(t, lcf.f, "/api/documents/"+lcf.docID),
		"todos_list":      mustGetJSON(t, lcf.f, "/api/todos?view=all"),
		"chat_detail":     mustGetJSON(t, lcf.f, "/api/chats/"+lcf.chatID),
		"notes_tree":      mustGetJSON(t, lcf.f, "/api/notes"),
		"sync_pull":       mustGetJSON(t, lcf.f, "/api/sync?since=0"),
	}

	lcf.epoch = extractSyncEpoch(t, rawEndpoints["sync_pull"])
	replacements := map[string]string{
		lcf.docID:      contractDocID,
		lcf.localDocID: contractLocalDocID,
		lcf.chatID:     contractChatID,
		lcf.epoch:      contractEpoch,
	}

	got := liveWireVectorFile{
		Version:     1,
		Description: "Live wire responses captured from real Go HTTP handlers for cross-platform mobile contract verification.",
		Endpoints:   make(map[string]json.RawMessage, len(rawEndpoints)),
	}
	for name, body := range rawEndpoints {
		got.Endpoints[name] = normalizeWireJSON(t, body, replacements)
	}
	assertLiveWireInvariants(t, got.Endpoints)

	vectorPath := liveContractVectorPath(t)
	formatted := marshalCanonicalJSON(t, got)
	if os.Getenv(updateLiveVectorsEnv) == "1" {
		if err := os.WriteFile(vectorPath, formatted, 0o644); err != nil {
			t.Fatalf("write %s: %v", vectorPath, err)
		}
	}

	wantBytes, err := os.ReadFile(vectorPath)
	if err != nil {
		t.Fatalf("read %s (run with %s=1 to generate): %v", vectorPath, updateLiveVectorsEnv, err)
	}
	var want liveWireVectorFile
	if err := json.Unmarshal(wantBytes, &want); err != nil {
		t.Fatalf("decode %s: %v", vectorPath, err)
	}
	wantFormatted := marshalCanonicalJSON(t, want)
	if !bytes.Equal(formatted, wantFormatted) {
		t.Fatalf("live wire responses drifted from %s (run with %s=1 if intentional)\ngot:\n%s\nwant:\n%s",
			vectorPath, updateLiveVectorsEnv, string(formatted), string(wantFormatted))
	}
}

func setupLiveContractFixture(t *testing.T) *liveContractFixture {
	t.Helper()
	dir := t.TempDir()
	notesDir := filepath.Join(dir, "notes")
	if err := os.MkdirAll(filepath.Join(notesDir, "Projects"), 0o700); err != nil {
		t.Fatal(err)
	}
	roadmap := "# Beacon Roadmap\n\nShip the beacon cross-platform wire contract suite.\n"
	if err := os.WriteFile(filepath.Join(notesDir, "Projects", "Roadmap.md"), []byte(roadmap), 0o600); err != nil {
		t.Fatal(err)
	}
	f, ds, ts, ss := openContractStores(t, dir, notesDir)
	docID, localDocID := seedContractDocuments(t, ds)
	chatID := seedContractChat(t, f.store, docID)
	seedContractNotesAndTodos(t, f.notes, ts)
	seedContractSearchIndex(t, dir, f, ds)
	_ = ss
	return &liveContractFixture{f: f, docID: docID, localDocID: localDocID, chatID: chatID}
}

func openContractStores(t *testing.T, dir, notesDir string) (*fixture, *documents.Store, *todos.Store, *syncstore.Store) {
	t.Helper()
	store, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	pages, err := notes.Open(notesDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	eng, err := engine.New("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	files, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	hist, err := agent.OpenHistory(filepath.Join(dir, "notes-chat.json"))
	if err != nil {
		t.Fatal(err)
	}
	sheets, err := canvas.Open(filepath.Join(dir, "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	ds, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ds.Close() })
	ss, err := syncstore.Open(filepath.Join(dir, "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	ts, err := todos.Open(filepath.Join(dir, "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ts.Close() })
	ts.SetSources(pages, ds)
	ts.SetSyncStore(ss)

	web := fstest.MapFS{"index.html": {Data: []byte("<!doctype html><title>tona</title>")}}
	f := &fixture{store: store, notes: pages, files: files}
	f.cfg = Config{
		Port: testPort, Token: testToken, Engine: eng, Chats: store, Notes: pages, Sources: files,
		Canvas: sheets, Documents: ds, Parser: stubContractPDFParser{}, Todos: ts, Sync: ss,
		Agent:     &agent.Runner{Engine: eng, Notes: pages, Sources: files, History: hist, Confirms: &agent.Confirms{}},
		ChatAgent: &agent.ChatRunner{Engine: eng, Canvas: sheets, Sources: files, Notes: pages, Documents: ds, Todos: ts},
		Web:       web,
	}
	return f, ds, ts, ss
}

func seedContractDocuments(t *testing.T, ds *documents.Store) (string, string) {
	t.Helper()
	pdfBytes := []byte("%PDF-1.4\n% deterministic contract fixture\n")
	doc, err := ds.Ingest(context.Background(), "acme-q4-invoice.pdf", pdfBytes, stubContractPDFParser{})
	if err != nil {
		t.Fatalf("ingest contract pdf: %v", err)
	}
	summary := "Quarterly Acme Cloud invoice for beacon hosting."
	if _, err := ds.UpdateFields(doc.ID, documents.FieldPatch{
		Summary: &summary, Fields: map[string]string{"invoice_number": "INV-2025-1042"},
	}, "user"); err != nil {
		t.Fatalf("update contract pdf fields: %v", err)
	}
	items := []documents.LineItem{
		{LineNo: 1, Service: "Compute Cluster", Amount: 160.00, Currency: "EUR", Page: 2},
		{LineNo: 2, Service: "Object Storage", Amount: 80.00, Currency: "EUR", Page: 2},
	}
	if _, _, err := ds.UpdateLineItems(doc.ID, items); err != nil {
		t.Fatalf("update contract line items: %v", err)
	}
	localDoc, err := ds.Ingest(context.Background(), "local-secret-memo.pdf",
		[]byte("%PDF-1.4\n% deterministic local contract fixture\n"), stubContractLocalPDFParser{})
	if err != nil {
		t.Fatalf("ingest local contract pdf: %v", err)
	}
	if _, err := ds.SetScope(localDoc.ID, documents.ScopeLocal, ""); err != nil {
		t.Fatalf("set local contract pdf scope: %v", err)
	}
	return doc.ID, localDoc.ID
}

func seedContractChat(t *testing.T, cs *chats.Store, docID string) string {
	t.Helper()
	c, err := cs.Create("Beacon Architecture Review")
	if err != nil {
		t.Fatalf("create contract chat: %v", err)
	}
	msgTime := time.Date(2026, 11, 1, 9, 55, 0, 0, time.UTC)
	_, err = cs.Append(
		c.ID,
		chats.Message{
			Role:    "user",
			Content: "Summarize the beacon hosting invoice.",
			Time:    msgTime,
		},
		chats.Message{
			Role:    "assistant",
			Content: "The Acme Cloud beacon invoice totals 240.00 EUR across two services.",
			Citations: []chats.Citation{
				{Kind: "document", ID: docID, Title: "Invoice Q4 2025", Page: 1},
			},
			Time: msgTime.Add(time.Minute),
		},
	)
	if err != nil {
		t.Fatalf("append contract messages: %v", err)
	}
	return c.ID
}

func seedContractNotesAndTodos(t *testing.T, ns *notes.Store, ts *todos.Store) {
	t.Helper()
	if _, err := ns.Create("", "Welcome", "# Welcome\n\nOverview of the beacon workspace.\n"); err != nil {
		t.Fatalf("create welcome note: %v", err)
	}
	if _, err := ns.Create("", "Private", "# Private\n\nConfidential beacon journal.\n"); err != nil {
		t.Fatalf("create private note: %v", err)
	}
	if _, err := ns.SetScope("Private", notes.ScopeLocal); err != nil {
		t.Fatalf("set private note scope: %v", err)
	}
	if _, err := ns.Create("Private", "Secret", "# Secret\n\nNested private beacon draft.\n"); err != nil {
		t.Fatalf("create private child note: %v", err)
	}
	if _, err := ts.Create(todos.CreateInput{
		ID: contractTodoNoneID, Title: "Review beacon roadmap", DueBucket: todos.BucketNone, ListName: "Work", SortKey: "V",
	}); err != nil {
		t.Fatalf("create no-due todo: %v", err)
	}
	if _, err := ts.Create(todos.CreateInput{
		ID: contractTodoDatedID, Title: "Pay Acme Cloud invoice", DueDate: "2099-12-31", ListName: "Finance", SortKey: "b",
		Subtasks: []todos.Subtask{{Text: "Verify line items", Done: true}},
	}); err != nil {
		t.Fatalf("create dated todo: %v", err)
	}
}

type contractDocIndexSource struct{ s *documents.Store }

func (d contractDocIndexSource) DocStamps() ([]index.DocStamp, error) {
	stamps, err := d.s.Stamps()
	if err != nil {
		return nil, err
	}
	out := make([]index.DocStamp, len(stamps))
	for i, st := range stamps {
		out[i] = index.DocStamp{ID: st.ID, Rev: st.Rev, Title: st.Title}
	}
	return out, nil
}

func (d contractDocIndexSource) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d contractDocIndexSource) Gen() uint64                           { return d.s.Gen() }

func seedContractSearchIndex(t *testing.T, dir string, f *fixture, ds *documents.Store) {
	t.Helper()
	ix, err := index.Open(filepath.Join(dir, "index.db"))
	if err != nil {
		t.Fatalf("open index: %v", err)
	}
	t.Cleanup(func() { _ = ix.Close() })
	syncer := index.NewSyncer(ix, f.notes, f.store)
	syncer.SetDocuments(contractDocIndexSource{ds})
	if err := syncer.Sync(); err != nil {
		t.Fatalf("sync search index: %v", err)
	}
	f.cfg.Search = syncer
	f.h = New(f.cfg)
	f.login(t)
}

func mustGetJSON(t *testing.T, f *fixture, path string) []byte {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, path, ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET %s: status=%d body=%s", path, res.Code, res.Body.String())
	}
	return res.Body.Bytes()
}

func extractSyncEpoch(t *testing.T, raw []byte) string {
	t.Helper()
	var body struct {
		Epoch string `json:"epoch"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("decode sync epoch: %v", err)
	}
	if body.Epoch == "" {
		t.Fatal("GET /api/sync returned empty epoch")
	}
	return body.Epoch
}

func normalizeWireJSON(t *testing.T, raw []byte, replacements map[string]string) json.RawMessage {
	t.Helper()
	var val any
	if err := json.Unmarshal(raw, &val); err != nil {
		t.Fatalf("unmarshal live json: %v", err)
	}
	norm := normalizeWireValue("", "", val, replacements)
	b, err := json.Marshal(norm)
	if err != nil {
		t.Fatalf("marshal normalized json: %v", err)
	}
	return b
}

func normalizeWireValue(parentKey, key string, val any, replacements map[string]string) any {
	switch v := val.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, child := range v {
			out[k] = normalizeWireValue(key, k, child, replacements)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, child := range v {
			out[i] = normalizeWireValue(parentKey, key, child, replacements)
		}
		if key == "documents" {
			slices.SortFunc(out, func(a, b any) int {
				am, _ := a.(map[string]any)
				bm, _ := b.(map[string]any)
				aid, _ := am["id"].(string)
				bid, _ := bm["id"].(string)
				return strings.Compare(bid, aid)
			})
		}
		return out
	case string:
		return normalizeWireString(parentKey, key, v, replacements)
	default:
		return val
	}
}

func normalizeWireString(parentKey, key, val string, replacements map[string]string) string {
	out := val
	for oldVal, newVal := range replacements {
		if oldVal != "" {
			out = strings.ReplaceAll(out, oldVal, newVal)
		}
	}
	if parentKey == "field_clocks" && reRFC3339.MatchString(out) {
		return contractTimestampNs
	}
	if reRFC3339.MatchString(out) {
		return contractTimestamp
	}
	if key == "updated_label" && out != "" {
		return "Nov 1"
	}
	return out
}

func assertLiveWireInvariants(t *testing.T, endpoints map[string]json.RawMessage) {
	t.Helper()
	var searchResp struct {
		Hits []struct {
			Kind string `json:"kind"`
			Src  string `json:"src"`
		} `json:"hits"`
	}
	mustUnmarshal(t, endpoints["search"], &searchResp)
	kinds := map[string]bool{}
	for _, h := range searchResp.Hits {
		if h.Src == "" {
			t.Fatalf("search hit missing src: %+v", h)
		}
		kinds[h.Kind] = true
	}
	for _, wantKind := range []string{"note", "document", "chat"} {
		if !kinds[wantKind] {
			t.Fatalf("search hits missing kind %q: %+v", wantKind, searchResp.Hits)
		}
	}

	var docDetail struct {
		Document struct {
			OrigName  string `json:"orig_name"`
			PageCount int    `json:"page_count"`
			Fields    []any  `json:"fields"`
			LineItems []any  `json:"line_items"`
			UpdatedAt string `json:"updated_at"`
		} `json:"document"`
	}
	mustUnmarshal(t, endpoints["document_detail"], &docDetail)
	d := docDetail.Document
	if d.OrigName != "acme-q4-invoice.pdf" || d.PageCount != 3 || len(d.Fields) == 0 || len(d.LineItems) != 2 || d.UpdatedAt == "" {
		t.Fatalf("unexpected document detail payload: %+v", d)
	}
}

func mustUnmarshal(t *testing.T, raw json.RawMessage, dst any) {
	t.Helper()
	if err := json.Unmarshal(raw, dst); err != nil {
		t.Fatalf("unmarshal payload: %v", err)
	}
}

func marshalCanonicalJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal canonical json: %v", err)
	}
	return append(b, '\n')
}

func liveContractVectorPath(t *testing.T) string {
	t.Helper()
	_, thisFile, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot resolve current file path")
	}
	dir := filepath.Dir(thisFile)
	for range 8 {
		cand := filepath.Join(dir, "data", "contracts")
		if st, err := os.Stat(cand); err == nil && st.IsDir() {
			return filepath.Join(dir, liveVectorsRelPath)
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
