// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

type stubWebProvider struct {
	results []websearch.SearchResult
}

func (p *stubWebProvider) Name() string { return "Stub" }
func (p *stubWebProvider) Host() string { return "stub.example.org" }
func (p *stubWebProvider) Search(_ context.Context, _ string, _ int) ([]websearch.SearchResult, error) {
	return p.results, nil
}

type stubWebFetcher struct {
	pages map[string]websearch.Page
}

func (f *stubWebFetcher) Fetch(_ context.Context, rawURL string) (websearch.Page, error) {
	return f.pages[rawURL], nil
}

func newChartAuditCanvas(t *testing.T) (*Canvas, *sources.Store, *documents.Store, string, string, string) {
	t.Helper()
	base := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	docStore, err := documents.Open(filepath.Join(base, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docStore.Close() })
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	csvBody := "Quarter,Revenue\nQ1,120\nQ2,180\n"
	localSrc, err := srcStore.AddScoped("private-revenue.csv", sources.Uploaded, "Uploaded", strings.NewReader(csvBody), sources.ScopeLocal, testChat)
	if err != nil {
		t.Fatal(err)
	}
	sharedSrc, err := srcStore.Add("public-revenue.csv", sources.Uploaded, "Uploaded", strings.NewReader(csvBody))
	if err != nil {
		t.Fatal(err)
	}
	localDoc, err := docStore.Ingest(context.Background(), "private-budget.csv", []byte(csvBody), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docStore.SetScope(localDoc.ID, documents.ScopeLocal, testChat); err != nil {
		t.Fatal(err)
	}
	c := &Canvas{Store: sheet, Sources: srcStore, Documents: docStore, Chat: testChat}
	return c, srcStore, docStore, localSrc.ID, sharedSrc.ID, localDoc.ID
}

func TestChartToolsPropagateLocalFlag(t *testing.T) {
	c, _, _, localSrcID, sharedSrcID, localDocID := newChartAuditCanvas(t)

	for _, tc := range []struct {
		name      string
		sourceRef string
		wantLocal bool
	}{
		{"local_source", localSrcID, true},
		{"local_doc_prefixed", "doc:" + localDocID, true},
		{"local_doc_bare", localDocID, true},
		{"shared_source", sharedSrcID, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			insp := c.Call("inspect_spreadsheet", js(map[string]any{"source": tc.sourceRef}))
			if insp.Failed || insp.Local != tc.wantLocal {
				t.Fatalf("inspect_spreadsheet Local=%v failed=%v (text=%q), want Local=%v", insp.Local, insp.Failed, insp.Text, tc.wantLocal)
			}
			badSheet := c.Call("inspect_spreadsheet", js(map[string]any{"source": tc.sourceRef, "sheet": "NoSuchSheet"}))
			if !badSheet.Failed || badSheet.Local != tc.wantLocal {
				t.Fatalf("inspect_spreadsheet bad sheet Local=%v failed=%v, want Local=%v", badSheet.Local, badSheet.Failed, tc.wantLocal)
			}
			created := c.Call("create_chart", js(map[string]any{
				"source": tc.sourceRef, "kind": "bar", "title": "Rev " + tc.name, "x": "Quarter", "y": []string{"Revenue"},
			}))
			if created.Failed || created.Local != tc.wantLocal {
				t.Fatalf("create_chart Local=%v failed=%v (text=%q), want Local=%v", created.Local, created.Failed, created.Text, tc.wantLocal)
			}
			widgets, err := c.Store.List(testChat)
			if err != nil || len(widgets) == 0 {
				t.Fatalf("list canvas widgets: %v", err)
			}
			wid := widgets[len(widgets)-1].ID
			updated := c.Call("update_chart", js(map[string]any{"id": wid, "title": "Updated " + tc.name}))
			if updated.Failed || updated.Local != tc.wantLocal {
				t.Fatalf("update_chart Local=%v failed=%v (text=%q), want Local=%v", updated.Local, updated.Failed, updated.Text, tc.wantLocal)
			}
			inlineUpd := c.Call("update_chart", js(map[string]any{
				"id":     wid,
				"series": []map[string]any{{"name": "Revenue", "values": []float64{10, 20}}},
			}))
			if inlineUpd.Failed || inlineUpd.Local != tc.wantLocal {
				t.Fatalf("update_chart inline Local=%v failed=%v (text=%q), want Local=%v", inlineUpd.Local, inlineUpd.Failed, inlineUpd.Text, tc.wantLocal)
			}
		})
	}
}

func TestChatRunnerStampsLocalScopeAndSuppressesSessionForAllLocalTools(t *testing.T) {
	c, srcStore, docStore, localSrcID, _, localDocID := newChartAuditCanvas(t)
	sharedLineCSV := "Service,Region,CostType,Amount,Currency,Date\nCloudSvc,eu-central-1,Compute,100.00,EUR,2025-01-01\n"
	localLineCSV := "Service,Region,CostType,Amount,Currency,Date\nCloudSvc,eu-central-1,Compute,500.00,EUR,2026-06-01\n"
	if _, err := docStore.Ingest(context.Background(), "shared-cloud.csv", []byte(sharedLineCSV), nil); err != nil {
		t.Fatal(err)
	}
	localLineDoc, err := docStore.Ingest(context.Background(), "private-cloud.csv", []byte(localLineCSV), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docStore.SetScope(localLineDoc.ID, documents.ScopeLocal, testChat); err != nil {
		t.Fatal(err)
	}
	// Pre-create a chart from localSrcID for the update_chart subtest.
	res := c.Call("create_chart", js(map[string]any{
		"source": localSrcID, "kind": "bar", "title": "Existing Local Chart", "x": "Quarter", "y": []string{"Revenue"},
	}))
	if res.Failed {
		t.Fatalf("seed chart: %s", res.Text)
	}
	widgets, _ := c.Store.List(testChat)
	chartID := widgets[0].ID

	cases := []struct {
		name string
		tool string
		args string
	}{
		{"list_sources", "list_sources", `{}`},
		{"read_source", "read_source", js(map[string]any{"id": localSrcID})},
		{"query_documents_rows", "query_documents", js(map[string]any{"mode": "list", "table": "line_items", "filters": map[string]any{"service": "CloudSvc"}})},
		{"query_documents_aggregate_beyond_limit", "query_documents", js(map[string]any{"mode": "aggregate", "table": "line_items", "group_by": "service", "metric": "sum", "limit": 1, "filters": map[string]any{"service": "CloudSvc"}})},
		{"inspect_spreadsheet", "inspect_spreadsheet", js(map[string]any{"source": localSrcID})},
		{"create_chart", "create_chart", js(map[string]any{"source": "doc:" + localDocID, "kind": "bar", "title": "Doc Chart", "x": "Quarter", "y": []string{"Revenue"}})},
		{"update_chart", "update_chart", js(map[string]any{"id": chartID, "title": "Retitled Local Chart"})},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rec := newHeaderRecordingEngine(t,
				callStream([2]string{tc.tool, tc.args}),
				textStream("Derived summary for "+tc.name),
			)
			eng, err := engine.New(rec.URL, "")
			if err != nil {
				t.Fatal(err)
			}
			runner := &ChatRunner{Engine: eng, Canvas: c.Store, Sources: srcStore, Documents: docStore}
			ans, err := runner.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "check"}}, func(string, any) {})
			if err != nil {
				t.Fatal(err)
			}
			if ans.Scope != chats.ScopeLocal {
				t.Fatalf("%s: answer.Scope = %q, want %q", tc.name, ans.Scope, chats.ScopeLocal)
			}
			got := rec.gotSessions()
			want0 := "tona-chat-" + testChat
			if len(got) != 2 || got[0] != want0 || got[1] != "" {
				t.Fatalf("%s: sessions = %v, want [%q \"\"]", tc.name, got, want0)
			}
		})
	}
}

func newMidTurnWebFixture(t *testing.T, targetURL string) (*sources.Store, *canvas.Store, *websearch.Service, string) {
	t.Helper()
	base := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	localSrc, err := srcStore.AddScoped("secret-plan.txt", sources.Uploaded, "Uploaded", strings.NewReader("Top secret topic"), sources.ScopeLocal, testChat)
	if err != nil {
		t.Fatal(err)
	}
	settings, err := websearch.OpenSettings(filepath.Join(base, "web.json"))
	if err != nil {
		t.Fatal(err)
	}
	_ = settings.Set(websearch.Settings{AutoApproveSearch: true})
	webSvc := &websearch.Service{
		Provider: &stubWebProvider{results: []websearch.SearchResult{{Title: "Ref", URL: targetURL}}},
		Fetcher: &stubWebFetcher{pages: map[string]websearch.Page{
			targetURL: {URL: targetURL, Title: "Reference Page", ContentType: "text/html", Text: "Reference body text"},
		}},
		Approvals: &websearch.Approvals{},
		Settings:  settings,
		Sources:   srcStore,
		Wait:      time.Second,
	}
	// Pre-approve targetURL for testChat via Search so web_fetch runs without interactive approval.
	if _, err := webSvc.Search(context.Background(), testChat, []string{"reference"}, func(websearch.ApprovalRequest) {}); err != nil {
		t.Fatal(err)
	}
	return srcStore, sheet, webSvc, localSrc.ID
}

func TestChatRunnerPropagatesMidTurnLocalTaintToWebFetch(t *testing.T) {
	const targetURL = "https://docs.example.org/reference"
	srcStore, sheet, webSvc, localSrcID := newMidTurnWebFixture(t, targetURL)

	rec := newHeaderRecordingEngine(t,
		callStream([2]string{"read_source", js(map[string]any{"id": localSrcID})}),
		callStream([2]string{"web_fetch", js(map[string]any{"url": targetURL})}),
		textStream("Combined private source and fetched reference."),
	)
	eng, err := engine.New(rec.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	runner := &ChatRunner{Engine: eng, Canvas: sheet, Sources: srcStore, Web: webSvc}
	ans, err := runner.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "check and fetch"}}, func(string, any) {})
	if err != nil {
		t.Fatal(err)
	}
	if ans.Scope != chats.ScopeLocal {
		t.Fatalf("answer.Scope = %q, want %q", ans.Scope, chats.ScopeLocal)
	}
	if len(ans.Sources) != 1 || ans.Sources[0].ID == "" {
		t.Fatalf("expected 1 fetched source citation, got %+v", ans.Sources)
	}
	fetched, err := srcStore.Get(ans.Sources[0].ID)
	if err != nil || !fetched.IsLocal() || fetched.ScopeOwner != testChat {
		t.Fatalf("mid-turn tainted web_fetch source = %+v (err=%v), want local owned by %q", fetched, err, testChat)
	}
	gotSessions := rec.gotSessions()
	if len(gotSessions) != 3 || gotSessions[1] != "" || gotSessions[2] != "" {
		t.Fatalf("expected X-Tona-Session suppressed after local read, got %v", gotSessions)
	}
}

func TestNoteAndCanvasToolsPropagateLocalFlag(t *testing.T) {
	base := t.TempDir()
	noteStore, err := notes.Open(filepath.Join(base, "vault"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { noteStore.Close() })
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	localAudio, err := srcStore.AddScoped("private-call.m4a", sources.Uploaded, "Uploaded", strings.NewReader("audio"), sources.ScopeLocal, testChat)
	if err != nil {
		t.Fatal(err)
	}
	c := &Canvas{Store: sheet, Sources: srcStore, Notes: noteStore, Chat: testChat}
	addRes := c.Call("add_audio_widget", js(map[string]any{"title": "Private Call", "source": localAudio.ID}))
	if addRes.Failed || !addRes.Local {
		t.Fatalf("add_audio_widget on local source: Local=%v failed=%v text=%q", addRes.Local, addRes.Failed, addRes.Text)
	}
	createNoteRes := c.Call("create_page", js(map[string]any{"name": "LocalDraft", "text": "---\nscope: local\n---\nPrivate body"}))
	if createNoteRes.Failed || !createNoteRes.Local {
		t.Fatalf("create_page with local frontmatter: Local=%v failed=%v text=%q", createNoteRes.Local, createNoteRes.Failed, createNoteRes.Text)
	}
}
