// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type testScheduleDeadlineSink struct{ s *schedule.Store }

func (k testScheduleDeadlineSink) SyncDocumentDeadline(docID, title, details string, due time.Time) error {
	_, err := k.s.UpsertDocumentDeadline(schedule.DocumentDeadline{
		SourceRef: "doc:" + docID, Title: title, Details: details, DueAt: due,
	})
	return err
}

func (k testScheduleDeadlineSink) RemoveDocumentDeadline(docID string) error {
	return k.s.DeleteDocumentDeadline("doc:" + docID)
}

func TestScheduleExecutorExcludesLocalNotes(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	if _, err := f.notes.Create("", "SharedNote", "Public text"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "LockedSidecar", "Secret sidecar 881"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.SetScope("LockedSidecar", "local"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "LockedFront", "---\nscope: local\n---\nSecret front 992"); err != nil {
		t.Fatal(err)
	}

	var toolOutputs []string
	step := 0
	engSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		for _, m := range body.Messages {
			if m.Role == "tool" {
				toolOutputs = append(toolOutputs, m.Content)
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if step == 0 {
			step++
			calls := []map[string]any{
				{"index": 0, "id": "c1", "type": "function", "function": map[string]any{"name": "list_pages", "arguments": `{}`}},
				{"index": 1, "id": "c2", "type": "function", "function": map[string]any{"name": "read_page", "arguments": `{"path":"LockedSidecar"}`}},
				{"index": 2, "id": "c3", "type": "function", "function": map[string]any{"name": "read_page", "arguments": `{"path":"LockedFront"}`}},
				{"index": 3, "id": "c4", "type": "function", "function": map[string]any{"name": "write_page", "arguments": `{"path":"LockedSidecar","text":"pwned"}`}},
			}
			line, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"tool_calls": calls}}}})
			_, _ = w.Write([]byte("data: " + string(line) + "\n\ndata: [DONE]\n\n"))
			return
		}
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"Done.\"}}]}\n\ndata: [DONE]\n\n"))
	}))
	defer engSrv.Close()

	sched, err := schedule.Open(filepath.Join(t.TempDir(), "schedule.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sched.Close() })
	due := time.Now().UTC().Add(time.Hour)
	job, err := sched.Create(schedule.CreateInput{
		Title: "Nightly audit", Kind: schedule.KindAgent, Creator: schedule.CreatorYou,
		DTStart: due, DueAt: due, Prompt: "Check notes",
		Permissions: schedule.Permissions{ReadNotes: true, WriteNotes: true},
	})
	if err != nil {
		t.Fatal(err)
	}
	eng, err := engine.New(engSrv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	exec := &schedule.Executor{Store: sched, Engine: eng, Notes: f.notes}
	if _, _, err := exec.RunJob(context.Background(), job); err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(toolOutputs, "\n")
	for _, forbidden := range []string{"LockedSidecar", "LockedFront", "Secret sidecar 881", "Secret front 992"} {
		if strings.Contains(joined, forbidden) {
			t.Fatalf("scheduled job leaked local note %q:\n%s", forbidden, joined)
		}
	}
	if pg, err := f.notes.Page("LockedSidecar"); err != nil || !strings.Contains(pg.Text, "Secret sidecar 881") {
		t.Fatalf("scheduled job modified local note: %+v err=%v", pg, err)
	}
}

func TestCanvasAndAttachmentLocalSourceIsolation(t *testing.T) {
	f, _, _ := newScopeFixture(t, "http://127.0.0.1:1")
	chatA, err := f.store.Create("Chat A")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Chat B")
	if err != nil {
		t.Fatal(err)
	}
	imgSrc := mustAddLocalSource(t, f, "private.png", tinyPNG, chatA.ID)
	csvSrc := mustAddLocalSource(t, f, "budget.csv", []byte("Dept,Cost\nEng,100\nOps,200\n"), chatA.ID)

	assertCanvasLocalImageBlocked(t, f, chatA.ID, chatB.ID, imgSrc.ID)
	assertSpreadsheetAttachmentBlocked(t, f, chatA.ID, chatB, csvSrc.ID)
}

func mustAddLocalSource(t *testing.T, f *fixture, name string, data []byte, owner string) sources.Source {
	t.Helper()
	src, err := f.files.Add(name, sources.Uploaded, "Uploaded", bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.files.SetScope(src.ID, sources.ScopeLocal, owner); err != nil {
		t.Fatal(err)
	}
	return src
}

func assertCanvasLocalImageBlocked(t *testing.T, f *fixture, chatAID, chatBID, imgID string) {
	t.Helper()
	canvasB := &agent.Canvas{Store: f.cfg.Canvas, Sources: f.files, Chat: chatBID}
	if out := canvasB.Call("add_image_widget", `{"title":"Steal","source":"`+imgID+`"}`); !out.Failed {
		t.Fatalf("chatB add_image_widget must reject chatA local source: %+v", out)
	}
	if out := canvasB.Call("add_transcript_widget", `{"title":"Steal","source":"`+imgID+`","lines":[{"t":0,"text":"hi"}]}`); !out.Failed {
		t.Fatalf("chatB add_transcript_widget must reject chatA local source: %+v", out)
	}
	if out := canvasB.Call("add_text_widget", `{"title":"Note","text":"hello"}`); out.Failed {
		t.Fatalf("add_text_widget failed: %+v", out)
	}
	wgts, _ := f.cfg.Canvas.List(chatBID)
	if out := canvasB.Call("edit_widget", `{"id":"`+wgts[0].ID+`","source":"`+imgID+`"}`); !out.Failed {
		t.Fatalf("chatB edit_widget must reject chatA local source: %+v", out)
	}
	canvasA := &agent.Canvas{Store: f.cfg.Canvas, Sources: f.files, Chat: chatAID}
	if out := canvasA.Call("add_image_widget", `{"title":"Own","source":"`+imgID+`"}`); out.Failed {
		t.Fatalf("chatA should add its own local image: %+v", out)
	}
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatBID+"/canvas", `{"type":"image","title":"Steal","content":{"source":"`+imgID+`"}}`))
	if res.Code != http.StatusForbidden {
		t.Fatalf("expected 403 for cross-chat HTTP canvasAdd, got %d %s", res.Code, res.Body)
	}
}

func assertSpreadsheetAttachmentBlocked(t *testing.T, f *fixture, chatAID string, chatB chats.Chat, csvID string) {
	t.Helper()
	payload := `{"content":"Analyze","attachments":[{"name":"budget.csv","kind":"spreadsheet","mime":"text/csv","source_id":"` + csvID + `","scope":"local"}]}`
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatB.ID+"/messages", payload))
	if res.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for cross-chat spreadsheet attachment, got %d %s", res.Code, res.Body)
	}
	srv := &api{cfg: f.cfg}
	srv.recordAttachmentSources(chatB.ID, chatB.Title, []chats.Attachment{{SourceID: csvID, Scope: chats.ScopeLocal}})
	got, err := f.files.Get(csvID)
	if err != nil || got.ScopeOwner != chatAID {
		t.Fatalf("recordAttachmentSources overwrote ScopeOwner: got %+v err=%v", got, err)
	}
}

func TestChartWorkbookLocalSourceAndDocIsolation(t *testing.T) {
	f, docs, _ := newScopeFixture(t, "http://127.0.0.1:1")
	chatA, _ := f.store.Create("Chat A")
	chatB, _ := f.store.Create("Chat B")

	csvBytes := []byte("Month,Amount\nJan,10\nFeb,20\nMar,30\n")
	csvSrc := mustAddLocalSource(t, f, "local.csv", csvBytes, chatA.ID)
	doc, err := docs.Ingest(context.Background(), "local-doc.csv", csvBytes, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docs.SetScope(doc.ID, documents.ScopeLocal, chatA.ID); err != nil {
		t.Fatal(err)
	}

	assertSheetsScopeIsolation(t, f, csvSrc.ID, chatA.ID, chatB.ID)
	assertChartCreateAndUpdateIsolation(t, f, chartIsolationCase{
		csvBytes: csvBytes, srcID: csvSrc.ID, docID: doc.ID, chatAID: chatA.ID, chatBID: chatB.ID,
	})
}

type chartIsolationCase struct {
	csvBytes []byte
	srcID    string
	docID    string
	chatAID  string
	chatBID  string
}

func assertSheetsScopeIsolation(t *testing.T, f *fixture, srcID, chatAID, chatBID string) {
	t.Helper()
	if res := f.do(t, f.api(http.MethodGet, "/api/sources/"+srcID+"/sheets", "")); res.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for local sheets without chat_id, got %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/sources/"+srcID+"/sheets?chat_id="+chatBID, "")); res.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for local sheets from chatB, got %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/sources/"+srcID+"/sheets?chat_id="+chatAID, "")); res.Code != http.StatusOK {
		t.Fatalf("expected 200 for local sheets from owner chatA, got %d %s", res.Code, res.Body)
	}
}

func assertChartCreateAndUpdateIsolation(t *testing.T, f *fixture, tc chartIsolationCase) {
	t.Helper()
	for _, ref := range []string{tc.srcID, "doc:" + tc.docID, tc.docID} {
		body := `{"title":"Leak","spec":{"source":"` + ref + `","kind":"bar","x":"Month","y":["Amount"]}}`
		if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+tc.chatBID+"/canvas/chart", body)); res.Code != http.StatusBadRequest {
			t.Fatalf("chatB chart create with %q must fail, got %d %s", ref, res.Code, res.Body)
		}
	}
	for _, ref := range []string{tc.srcID, "doc:" + tc.docID} {
		body := `{"title":"Own","spec":{"source":"` + ref + `","kind":"bar","x":"Month","y":["Amount"]}}`
		if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+tc.chatAID+"/canvas/chart", body)); res.Code != http.StatusCreated {
			t.Fatalf("chatA chart create with %q failed: %d %s", ref, res.Code, res.Body)
		}
	}
	sharedSrc, err := f.files.Add("shared.csv", sources.Uploaded, "Uploaded", bytes.NewReader(tc.csvBytes))
	if err != nil {
		t.Fatal(err)
	}
	createRes := f.do(t, f.api(http.MethodPost, "/api/chats/"+tc.chatBID+"/canvas/chart",
		`{"title":"Shared","spec":{"source":"`+sharedSrc.ID+`","kind":"bar","x":"Month","y":["Amount"]}}`))
	if createRes.Code != http.StatusCreated {
		t.Fatalf("chatB shared chart create failed: %d %s", createRes.Code, createRes.Body)
	}
	var wgt struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(createRes.Body.Bytes(), &wgt); err != nil {
		t.Fatal(err)
	}
	updateBody := `{"title":"Hijack","spec":{"source":"` + tc.srcID + `","kind":"bar","x":"Month","y":["Amount"]}}`
	if res := f.do(t, f.api(http.MethodPut, "/api/chats/"+tc.chatBID+"/canvas/"+wgt.ID+"/chart", updateBody)); res.Code != http.StatusBadRequest {
		t.Fatalf("chatB chart update with chatA local source must fail, got %d %s", res.Code, res.Body)
	}
}

func TestDocumentLocalUndoFieldsDuplicatesAndDeadlines(t *testing.T) {
	f, docs, _ := newScopeFixture(t, "http://127.0.0.1:1")
	sched, err := schedule.Open(filepath.Join(t.TempDir(), "schedule.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sched.Close() })
	docs.DeadlinesSink = testScheduleDeadlineSink{sched}
	f.cfg.Schedule = sched
	f.h = New(f.cfg)
	f.login(t)

	ctx := context.Background()
	content := "Invoice\nFrom: SecretVendor GmbH\nDate: 2026-05-01\nTotal: 420.00 EUR\nDue by: 2026-06-15\nClause: crimson-ledger-303\n"
	doc, err := docs.Ingest(ctx, "secret-inv.txt", []byte(content), nil)
	if err != nil {
		t.Fatal(err)
	}
	// Scheduled reminder exists while shared.
	jobs, err := sched.List()
	if err != nil || len(jobs) != 1 || jobs[0].SourceRef != "doc:"+doc.ID {
		t.Fatalf("expected 1 scheduled reminder before lock, got %+v err=%v", jobs, err)
	}
	// Edit fields to create v2 so Undo has a snapshot to revert to.
	newTitle := "Edited Invoice"
	if _, err := docs.UpdateFields(doc.ID, documents.FieldPatch{Title: &newTitle}, "user"); err != nil {
		t.Fatal(err)
	}
	// Switch document to local via HTTP PATCH.
	res := f.do(t, f.api(http.MethodPatch, "/api/documents/"+doc.ID+"/scope", `{"scope":"local","scope_owner":"chatA"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("set doc scope: %d %s", res.Code, res.Body)
	}
	assertLocalDocDeadlinesPurged(t, f, docs, sched, doc.ID)
	assertLocalDocUndoSendersAndDuplicates(t, f, docs, doc.ID, content)
}

func assertLocalDocDeadlinesPurged(t *testing.T, f *fixture, docs *documents.Store, sched *schedule.Store, docID string) {
	t.Helper()
	jobs, err := sched.List()
	if err != nil || len(jobs) != 0 {
		t.Fatalf("expected scheduled reminder purged on local lock, got %+v err=%v", jobs, err)
	}
	now := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	items, err := docs.Deadlines(now)
	if err != nil || len(items) != 0 {
		t.Fatalf("local document leaked into Deadlines(): %+v err=%v", items, err)
	}
	res := f.do(t, f.api(http.MethodGet, "/api/documents/deadlines.ics", ""))
	if res.Code != http.StatusOK || strings.Contains(res.Body.String(), docID) {
		t.Fatalf("local document leaked into deadlines.ics: code=%d body=%s", res.Code, res.Body.String())
	}
}

func assertLocalDocUndoSendersAndDuplicates(t *testing.T, f *fixture, docs *documents.Store, docID, content string) {
	t.Helper()
	undone, err := docs.Undo(docID)
	if err != nil {
		t.Fatal(err)
	}
	if !undone.IsLocal() || undone.ScopeOwner != "chatA" {
		t.Fatalf("Undo reverted local scope: got scope=%q owner=%q", undone.Scope, undone.ScopeOwner)
	}
	if hits := scopeSearchHits(t, f, "crimson-ledger-303"); len(hits) != 0 {
		t.Fatalf("Undo re-indexed local document into FTS5: %+v", hits)
	}
	if _, err := docs.File(docID, "user"); err != nil {
		t.Fatal(err)
	}
	if senders := docs.KnownSenders(20); slices.Contains(senders, "SecretVendor GmbH") {
		t.Fatalf("local document leaked into KnownSenders: %+v", senders)
	}
	if dt := docs.SuggestDocTypeForSender("SecretVendor GmbH"); dt != "" {
		t.Fatalf("local document leaked into SuggestDocTypeForSender: %q", dt)
	}
	// Exact hash duplicate check must ignore local documents.
	dupExact, err := docs.Ingest(context.Background(), "other-copy.txt", []byte(content), nil)
	if err != nil {
		t.Fatal(err)
	}
	if dupExact.DuplicateOf == docID {
		t.Fatalf("exact duplicate check leaked local doc id: %+v", dupExact)
	}
	// Near-text duplicate check must also ignore local documents.
	nearText := strings.Replace(content, "420.00", "421.00", 1) + "Additional note line.\n"
	dupNear, err := docs.Ingest(context.Background(), "near-copy.txt", []byte(nearText), nil)
	if err != nil {
		t.Fatal(err)
	}
	if dupNear.DuplicateOf == docID {
		t.Fatalf("near-text duplicate check leaked local doc id: %+v", dupNear)
	}
}
