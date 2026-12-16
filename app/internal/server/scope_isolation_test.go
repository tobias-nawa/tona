// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/index"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type testDocIndexSource struct{ s *documents.Store }

func (d testDocIndexSource) DocStamps() ([]index.DocStamp, error) {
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
func (d testDocIndexSource) PageTexts(id string) ([]string, error) { return d.s.PageTexts(id) }
func (d testDocIndexSource) Gen() uint64                           { return d.s.Gen() }

type testSourceIndex struct{ put, purged map[string]bool }

func (t *testSourceIndex) Put(id, _, _ string) error {
	t.put[id] = true
	delete(t.purged, id)
	return nil
}
func (t *testSourceIndex) Purge(id string) error {
	t.purged[id] = true
	delete(t.put, id)
	return nil
}

func newScopeFixture(t *testing.T, engineURL string) (*fixture, *documents.Store, *index.Syncer) {
	t.Helper()
	f := newFixture(t, engineURL, "")
	docs, err := documents.Open(filepath.Join(t.TempDir(), "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { docs.Close() })
	ix, err := index.Open(filepath.Join(t.TempDir(), "index.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ix.Close() })
	docs.Index = ix
	syncer := index.NewSyncer(ix, f.notes, f.store)
	syncer.SetDocuments(testDocIndexSource{docs})
	if err := syncer.Sync(); err != nil {
		t.Fatal(err)
	}
	f.cfg.Documents = docs
	f.cfg.Search = syncer
	f.h = New(f.cfg)
	f.login(t)
	return f, docs, syncer
}

func TestChatMessageScopeExcludesFromSearch(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	c, err := f.store.Create("Budget talk")
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	_, err = f.store.Append(c.ID,
		chats.Message{Role: "user", Content: "Shared topic: quarterly pineapple forecast", Time: now},
		chats.Message{Role: "assistant", Content: "Isolated marker: zebra-quantum-991", Time: now.Add(time.Second)},
	)
	if err != nil {
		t.Fatal(err)
	}
	// Before locking, global search finds the secret token.
	if hits := scopeSearchHits(t, f, "zebra-quantum-991"); len(hits) != 1 {
		t.Fatalf("expected 1 hit before lock, got %d", len(hits))
	}
	// Lock message index 1 via PATCH endpoint.
	res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+c.ID+"/messages/1/scope", `{"scope":"local"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch scope: %d %s", res.Code, res.Body)
	}
	if hits := scopeSearchHits(t, f, "zebra-quantum-991"); len(hits) != 0 {
		t.Fatalf("local chat message leaked into global search: %+v", hits)
	}
	if hits := scopeSearchHits(t, f, "pineapple"); len(hits) != 1 {
		t.Fatalf("shared message in same chat should stay searchable, got %d", len(hits))
	}
	// Unlock restores it to global search.
	res = f.do(t, f.api(http.MethodPatch, "/api/chats/"+c.ID+"/messages/1/scope", `{"scope":"shared"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("unlock scope: %d %s", res.Code, res.Body)
	}
	if hits := scopeSearchHits(t, f, "zebra-quantum-991"); len(hits) != 1 {
		t.Fatalf("expected 1 hit after unlock, got %d", len(hits))
	}
}

func TestNoteScopeExcludesFromGlobalAndFindNotes(t *testing.T) {
	f, _, syncer := newScopeFixture(t, "http://127.0.0.1:1")
	if _, err := f.notes.Create("", "PrivateDiary", "# Private\n\nMarker obsidian-vault-42.\n"); err != nil {
		t.Fatal(err)
	}
	if hits := scopeSearchHits(t, f, "obsidian-vault-42"); len(hits) != 1 {
		t.Fatalf("expected note hit before lock, got %d", len(hits))
	}
	res := f.do(t, f.api(http.MethodPatch, "/api/notes/scope?path="+url.QueryEscape("PrivateDiary"), `{"scope":"local"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch note scope: %d %s", res.Code, res.Body)
	}
	if hits := scopeSearchHits(t, f, "obsidian-vault-42"); len(hits) != 0 {
		t.Fatalf("local note leaked into global search: %+v", hits)
	}
	if nh, err := syncer.FindNotes("obsidian-vault-42", 10); err != nil || len(nh) != 0 {
		t.Fatalf("local note leaked into FindNotes: %+v err=%v", nh, err)
	}
	if sh, err := f.notes.Search("obsidian-vault-42", 10); err != nil || len(sh) != 0 {
		t.Fatalf("local note leaked into notes.Store.Search: %+v err=%v", sh, err)
	}
	// Still readable and shows scope=local in tree.
	pg, err := f.notes.Page("PrivateDiary")
	if err != nil || pg.Scope != "local" {
		t.Fatalf("expected readable local page, got %+v err=%v", pg, err)
	}
	tree, err := f.notes.Tree()
	if err != nil || len(tree) != 1 || tree[0].Scope != "local" {
		t.Fatalf("expected tree node scope=local, got %+v err=%v", tree, err)
	}
}

func TestDocumentAndSourceScopeIsolationAcrossChats(t *testing.T) {
	f, docs, syncer := newScopeFixture(t, "http://127.0.0.1:1")
	srcIdx := &testSourceIndex{put: map[string]bool{}, purged: map[string]bool{}}
	f.files.Index = srcIdx

	src, err := f.files.Add("secret-notes.md", sources.Uploaded, "Uploaded", strings.NewReader("Confidential alpha-778 text"))
	if err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodPatch, "/api/sources/"+src.ID+"/scope", `{"scope":"local","scope_owner":"chatA"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch source scope: %d %s", res.Code, res.Body)
	}
	if !srcIdx.purged[src.ID] {
		t.Fatal("expected local source to be purged from search index")
	}

	doc, err := docs.Ingest(context.Background(), "private-invoice.txt",
		[]byte("Invoice\nSender: SecretCorp\nDate: 2025-05-01\nTotal: 500.00 EUR\nClause: cobalt-mirror-88\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	res = f.do(t, f.api(http.MethodPatch, "/api/documents/"+doc.ID+"/scope", `{"scope":"local","scope_owner":"chatA"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("patch doc scope: %d %s", res.Code, res.Body)
	}
	if hits := scopeSearchHits(t, f, "cobalt-mirror-88"); len(hits) != 0 {
		t.Fatalf("local doc leaked into global FTS5 search: %+v", hits)
	}

	docSearch := docSearchAdapter{syncer}
	chatA := &agent.Canvas{Sources: f.files, Documents: docs, DocSearch: docSearch, Chat: "chatA"}
	chatB := &agent.Canvas{Sources: f.files, Documents: docs, DocSearch: docSearch, Chat: "chatB"}

	// Owner chatA sees its local source and local document.
	if out := chatA.Call("list_sources", `{}`); !strings.Contains(out.Text, src.ID) {
		t.Fatalf("chatA should see its own local source, got: %s", out.Text)
	}
	if out := chatA.Call("read_source", `{"id":"`+src.ID+`"}`); !strings.Contains(out.Text, "alpha-778") {
		t.Fatalf("chatA should read its own local source, got: %s", out.Text)
	}
	qAgg := `{"mode":"aggregate","table":"documents","filters":{},"group_by":"none","metric":"sum","field":"amount"}`
	if out := chatA.Call("query_documents", qAgg); !strings.Contains(out.Text, "500.00") {
		t.Fatalf("chatA should query its own local document, got: %s", out.Text)
	}
	qSearch := `{"mode":"search","table":"documents","filters":{"text":"cobalt-mirror-88"},"group_by":"none","metric":"list","field":"amount"}`
	if out := chatA.Call("query_documents", qSearch); !strings.Contains(out.Text, doc.ID) {
		t.Fatalf("chatA text search should find its own local doc, got: %s", out.Text)
	}

	// Other chatB MUST NOT see chatA's local source or local document.
	if out := chatB.Call("list_sources", `{}`); strings.Contains(out.Text, src.ID) {
		t.Fatalf("chatB leaked chatA local source: %s", out.Text)
	}
	if out := chatB.Call("read_source", `{"id":"`+src.ID+`"}`); !out.Failed {
		t.Fatalf("chatB must not read chatA local source: %+v", out)
	}
	if out := chatB.Call("query_documents", qAgg); strings.Contains(out.Text, "500.00") {
		t.Fatalf("chatB leaked chatA local document aggregate: %s", out.Text)
	}
	if out := chatB.Call("query_documents", qSearch); strings.Contains(out.Text, doc.ID) {
		t.Fatalf("chatB leaked chatA local document text: %s", out.Text)
	}
}

func TestDocumentsLegacySQLiteMigrationAddsScopeColumns(t *testing.T) {
	dir := t.TempDir()
	tonaDir := filepath.Join(dir, ".tona")
	if err := os.MkdirAll(tonaDir, 0o700); err != nil {
		t.Fatal(err)
	}
	db, err := sql.Open("sqlite", filepath.Join(tonaDir, "documents.db"))
	if err != nil {
		t.Fatal(err)
	}
	_, err = db.Exec(`CREATE TABLE documents (
		id TEXT PRIMARY KEY, state TEXT NOT NULL, error_reason TEXT NOT NULL DEFAULT '',
		orig_name TEXT NOT NULL, rel_path TEXT NOT NULL, sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL,
		mime TEXT NOT NULL, title TEXT NOT NULL DEFAULT '', sender TEXT NOT NULL DEFAULT '',
		doc_type TEXT NOT NULL DEFAULT 'Other', doc_date TEXT NOT NULL DEFAULT '', amount TEXT NOT NULL DEFAULT '',
		currency TEXT NOT NULL DEFAULT '', deadline TEXT NOT NULL DEFAULT '',
		tags_json TEXT NOT NULL DEFAULT '[]', uncertain_json TEXT NOT NULL DEFAULT '[]',
		pages_json TEXT NOT NULL DEFAULT '[]', version INTEGER NOT NULL DEFAULT 1,
		created_at TEXT NOT NULL, updated_at TEXT NOT NULL
	);
	INSERT INTO documents(id,state,orig_name,rel_path,sha256,size_bytes,mime,title,created_at,updated_at)
	VALUES('legacy1','needs_you','old.txt','Inbox/old.txt','abc',10,'text/plain','Old Doc','2025-01-01T00:00:00Z','2025-01-01T00:00:00Z');`)
	_ = db.Close()
	if err != nil {
		t.Fatal(err)
	}
	st, err := documents.Open(dir)
	if err != nil {
		t.Fatalf("legacy Open failed: %v", err)
	}
	defer st.Close()
	doc, err := st.Get("legacy1")
	if err != nil || doc.Scope != documents.ScopeShared {
		t.Fatalf("expected migrated scope=shared, got %+v err=%v", doc, err)
	}
}

func TestKnowledgeGraphExcludesLocalItems(t *testing.T) {
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/tona/v1/context/ledger" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"lookback_enabled":true,"sessions":[{"session_id":"s1","entries":[
				{"id":"e1","kind":"fact","status":"active","scope":"local","text":"Private local fact"},
				{"id":"e2","kind":"fact","status":"active","scope":"work","files":["SecretNote.md"],"text":"References local note"},
				{"id":"e4","kind":"fact","status":"active","scope":"work","files":["FrontmatterSecret.md"],"text":"References frontmatter local note"},
				{"id":"e3","kind":"decision","status":"active","scope":"work","files":["Public.md"],"text":"Shared decision"}
			]}]}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer eng.Close()

	f, _, _ := newScopeFixture(t, eng.URL)
	if _, err := f.notes.Create("", "SecretNote", "Confidential"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("SecretNote", "local"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "FrontmatterSecret", "---\nscope: local\n---\nTop secret"); err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodGet, "/api/knowledge/graph", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("graph: %d %s", res.Code, res.Body)
	}
	var g KnowledgeGraph
	if err := json.Unmarshal(res.Body.Bytes(), &g); err != nil {
		t.Fatal(err)
	}
	if g.Stats.Entries != 1 {
		t.Fatalf("expected only 1 shared entry in graph, got %d: %+v", g.Stats.Entries, g.Nodes)
	}
}

func TestNotesLocalIsolationInAgentAndBacklinks(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	if _, err := f.notes.Create("", "Shared", "Shared content."); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "SidecarSecret", "Sidecar marker amber-11. See [Shared](Shared.md)."); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("SidecarSecret", "local"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "FrontSecret", "---\nscope: local\n---\nFront marker onyx-22. See [Shared](Shared.md)."); err != nil {
		t.Fatal(err)
	}
	if !f.notes.IsLocal("SidecarSecret") || !f.notes.IsLocal("FrontSecret") || f.notes.IsLocal("Shared") {
		t.Fatalf("IsLocal mismatch")
	}
	pg, err := f.notes.Page("Shared")
	if err != nil {
		t.Fatal(err)
	}
	if len(pg.Backlinks) != 0 {
		t.Fatalf("local pages leaked into shared backlinks: %+v", pg.Backlinks)
	}
	assertAgentEnvBlocksLocalNotes(t, f.notes)
}

func assertAgentEnvBlocksLocalNotes(t *testing.T, st *notes.Store) {
	t.Helper()
	fakeFind := func(string, int) ([]notes.Hit, error) {
		return []notes.Hit{
			{Path: "Shared", Snippet: "ok"},
			{Path: "SidecarSecret", Snippet: "leaked"},
			{Path: "FrontSecret", Snippet: "leaked"},
		}, nil
	}
	env := &agent.Env{Notes: st, Find: fakeFind, Actor: notes.Actor{By: "model", Task: "t1"}, Ask: func(string) bool { return true }, OpenPage: "Shared"}
	if out := env.Call("list_pages", `{}`); strings.Contains(out.Text, "Secret") {
		t.Fatalf("list_pages leaked local notes: %s", out.Text)
	}
	if out := env.Call("search_notes", `{"query":"marker"}`); strings.Contains(out.Text, "Secret") {
		t.Fatalf("search_notes leaked local notes: %s", out.Text)
	}
	blocked := [][2]string{
		{"read_page", `{"path":"SidecarSecret"}`},
		{"read_page", `{"path":"FrontSecret"}`},
		{"write_page", `{"path":"SidecarSecret","text":"overwrite"}`},
		{"append_to_page", `{"path":"FrontSecret","text":"append"}`},
		{"rename_page", `{"path":"SidecarSecret","name":"Renamed"}`},
		{"move_page", `{"path":"FrontSecret","parent":"Shared"}`},
		{"link_pages", `{"from":"Shared","to":"SidecarSecret"}`},
		{"link_pages", `{"from":"FrontSecret","to":"Shared"}`},
		{"delete_page", `{"path":"SidecarSecret"}`},
	}
	for _, tc := range blocked {
		if out := env.Call(tc[0], tc[1]); !out.Failed {
			t.Fatalf("%s(%s) should fail on non-open local note: %+v", tc[0], tc[1], out)
		}
	}
	openEnv := &agent.Env{Notes: st, Actor: notes.Actor{By: "model", Task: "t2"}, Ask: func(string) bool { return true }, OpenPage: "SidecarSecret"}
	if out := openEnv.Call("list_pages", `{}`); !strings.Contains(out.Text, "SidecarSecret") || strings.Contains(out.Text, "FrontSecret") {
		t.Fatalf("open local page list mismatch: %s", out.Text)
	}
	if out := openEnv.Call("read_page", `{"path":"SidecarSecret"}`); out.Failed || !strings.Contains(out.Text, "amber-11") {
		t.Fatalf("open local page should be readable: %+v", out)
	}
	if out := openEnv.Call("read_page", `{"path":"FrontSecret"}`); !out.Failed {
		t.Fatalf("other local page must stay blocked: %+v", out)
	}
}

func TestChatCompactionAndAutoTitleLocalIsolation(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	c, err := f.store.Create("")
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if _, err := f.store.Append(c.ID,
		chats.Message{Role: "user", Content: "Confidential quartz-helix-91 launch plan", Time: now},
		chats.Message{Role: "assistant", Content: "Shared emerald-orchard-22 overview", Time: now.Add(time.Second)},
	); err != nil {
		t.Fatal(err)
	}
	res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+c.ID+"/messages/0/scope", `{"scope":"local"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("lock msg 0: %d %s", res.Code, res.Body)
	}
	compacted, err := f.store.InsertCompact(c.ID, 2, "Summary with quartz-helix-91 and compact-marker-55", 2)
	if err != nil {
		t.Fatal(err)
	}
	if compacted.Messages[2].Role != chats.RoleCompact || compacted.Messages[2].Scope != chats.ScopeLocal {
		t.Fatalf("expected RoleCompact with ScopeLocal, got %+v", compacted.Messages[2])
	}
	if hits := scopeSearchHits(t, f, "quartz-helix-91"); len(hits) != 0 {
		t.Fatalf("locked message 0 leaked via auto-title or compact summary: %+v", hits)
	}
	if hits := scopeSearchHits(t, f, "compact-marker-55"); len(hits) != 0 {
		t.Fatalf("RoleCompact summary leaked into global FTS5: %+v", hits)
	}
	if hits := scopeSearchHits(t, f, "emerald-orchard-22"); len(hits) != 1 {
		t.Fatalf("shared message should remain searchable, got %+v", hits)
	}
	// Shared-only compaction summary must also stay out of FTS5.
	c2, err := f.store.Create("Plain chat")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.store.Append(c2.ID, chats.Message{Role: "user", Content: "Regular topic", Time: now}); err != nil {
		t.Fatal(err)
	}
	c2, err = f.store.InsertCompact(c2.ID, 1, "Shared-only compact-sentinel-77", 1)
	if err != nil {
		t.Fatal(err)
	}
	if c2.Messages[1].Scope != "" {
		t.Fatalf("shared-only compact should not be local, got %q", c2.Messages[1].Scope)
	}
	if hits := scopeSearchHits(t, f, "compact-sentinel-77"); len(hits) != 0 {
		t.Fatalf("shared RoleCompact leaked into global FTS5: %+v", hits)
	}
}

func scopeSearchHits(t *testing.T, f *fixture, query string) []index.Hit {
	t.Helper()
	res := f.do(t, f.api(http.MethodGet, "/api/search?q="+url.QueryEscape(query), ""))
	if res.Code != http.StatusOK {
		t.Fatalf("search %q: %d %s", query, res.Code, res.Body)
	}
	var body struct {
		Hits []index.Hit `json:"hits"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	return body.Hits
}

func TestSourceUploadScopedLocalAtomicExcludesFromSearchAndOtherChats(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	srcIdx := &testSourceIndex{put: map[string]bool{}, purged: map[string]bool{}}
	f.files.Index = srcIdx

	if _, err := f.notes.Create("", "PrivateDropNote", "# Private drop note\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("PrivateDropNote", notes.ScopeLocal); err != nil {
		t.Fatal(err)
	}

	upload := func(rawQuery, body string) *httptest.ResponseRecorder {
		req := f.api(http.MethodPost, "/api/sources?"+rawQuery, body)
		req.Header.Set("Content-Type", "application/octet-stream")
		return f.do(t, req)
	}

	if res := upload("name=bad.txt&scope=bogus", "x"); res.Code != http.StatusBadRequest {
		t.Fatalf("invalid scope = %d %s, want 400", res.Code, res.Body)
	}
	if res := upload("name=noowner.txt&scope=local", "x"); res.Code != http.StatusBadRequest {
		t.Fatalf("local scope without owner = %d %s, want 400", res.Code, res.Body)
	}

	res := upload("name=local-drop.txt&scope=local&scope_owner=PrivateDropNote", "Confidential sapphire-falcon-731")
	if res.Code != http.StatusCreated {
		t.Fatalf("scoped local upload = %d %s, want 201", res.Code, res.Body)
	}
	var uploaded struct {
		ID         string `json:"id"`
		Scope      string `json:"scope"`
		ScopeOwner string `json:"scope_owner"`
	}
	if err := json.Unmarshal(res.Body.Bytes(), &uploaded); err != nil {
		t.Fatal(err)
	}
	if uploaded.Scope != sources.ScopeLocal || uploaded.ScopeOwner != "PrivateDropNote" {
		t.Fatalf("unexpected uploaded source scope: %+v", uploaded)
	}
	if srcIdx.put[uploaded.ID] {
		t.Fatalf("local upload was transiently indexed into shared search index")
	}
	if hits := scopeSearchHits(t, f, "sapphire-falcon-731"); len(hits) != 0 {
		t.Fatalf("local source upload leaked into /api/search: %+v", hits)
	}
	chatB := &agent.Canvas{Sources: f.files, Chat: "chatB"}
	if out := chatB.Call("list_sources", `{}`); strings.Contains(out.Text, uploaded.ID) {
		t.Fatalf("chatB leaked local note source: %s", out.Text)
	}
	if out := chatB.Call("read_source", `{"id":"`+uploaded.ID+`"}`); !out.Failed {
		t.Fatalf("chatB read local note source: %+v", out)
	}
	attachBody, _ := json.Marshal(map[string]string{"path": "PrivateDropNote", "source_id": uploaded.ID})
	if aRes := f.do(t, f.api(http.MethodPost, "/api/notes/attach-source", string(attachBody))); aRes.Code != http.StatusOK {
		t.Fatalf("attach local source to owner note = %d %s", aRes.Code, aRes.Body)
	}
}
