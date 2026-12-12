// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/knowledge"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func newKnowledgeFixture(t *testing.T) (*fixture, *documents.Store, *knowledge.Syncer) {
	t.Helper()
	dir := t.TempDir()
	st, err := chats.Open(filepath.Join(dir, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	pg, err := notes.Open(filepath.Join(dir, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = pg.Close() })
	docs, err := documents.Open(filepath.Join(dir, "documents"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docs.Close() })
	srcs, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := knowledge.Open(filepath.Join(dir, ".tona", "knowledge.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ks.Close() })
	kg := knowledge.NewSyncer(ks, pg, docs, st, srcs)
	web := fstest.MapFS{"index.html": {Data: []byte("<!doctype html>")}}
	f := &fixture{store: st, notes: pg, files: srcs}
	f.cfg = Config{
		Port: testPort, Token: testToken, Chats: st, Notes: pg, Documents: docs, Sources: srcs,
		Knowledge: kg, Web: web,
	}
	f.h = New(f.cfg)
	f.login(t)
	return f, docs, kg
}

func seedKnowledgeSample(t *testing.T, f *fixture, docs *documents.Store) {
	t.Helper()
	if _, err := f.notes.Create("", "Customers", "# Customers\n\nCustomer overview.\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("Customers", "Sonnenberg Metallbau",
		"# Sonnenberg Metallbau\n\nContact: Frau Huber\nSystem: Helios-9\nDecision: Keep PDFs local\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := docs.Ingest(context.Background(), "aws-invoice.txt", []byte("Invoice from Amazon Web Services\nTotal: 148.20 EUR\n"), nil); err != nil {
		t.Fatal(err)
	}
}

func decodeGraphResp(t *testing.T, rec *httptest.ResponseRecorder) knowledge.GraphResponse {
	t.Helper()
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var g knowledge.GraphResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func TestWorkspaceKnowledgeHTTPRoutesAndControls(t *testing.T) {
	f, docs, _ := newKnowledgeFixture(t)
	seedKnowledgeSample(t, f, docs)

	g := decodeGraphResp(t, f.do(t, f.api(http.MethodGet, "/api/knowledge", "")))
	if len(g.Entities) < 3 || g.Stats.Total < 3 {
		t.Fatalf("expected >=3 entities, got %+v", g)
	}
	gOrg := decodeGraphResp(t, f.do(t, f.api(http.MethodGet, "/api/knowledge?kind=org&q=sonnenberg", "")))
	if len(gOrg.Entities) != 1 || gOrg.Entities[0].Kind != knowledge.KindOrg {
		t.Fatalf("expected 1 org matching sonnenberg, got %+v", gOrg.Entities)
	}
	entID := gOrg.Entities[0].ID

	verifyEntityDetailPinAndAsk(t, f, entID)
	verifyExportResetAndRebuild(t, f)
}

func verifyEntityDetailPinAndAsk(t *testing.T, f *fixture, entID string) {
	t.Helper()
	resDet := f.do(t, f.api(http.MethodGet, "/api/knowledge/entities/"+entID, ""))
	if resDet.Code != http.StatusOK {
		t.Fatalf("entity detail: %d %s", resDet.Code, resDet.Body.String())
	}
	var det knowledge.EntityDetail
	if err := json.Unmarshal(resDet.Body.Bytes(), &det); err != nil {
		t.Fatal(err)
	}
	if det.Entity.ID != entID || len(det.Sources) == 0 || len(det.Connections) == 0 {
		t.Fatalf("unexpected detail: %+v", det)
	}
	resPin := f.do(t, f.api(http.MethodPost, "/api/knowledge/entities/"+entID+"/pin", `{}`))
	if resPin.Code != http.StatusOK || !strings.Contains(resPin.Body.String(), `"pinned":true`) {
		t.Fatalf("pin toggle: %d %s", resPin.Code, resPin.Body.String())
	}
	resAsk := f.do(t, f.api(http.MethodPost, "/api/knowledge/ask", `{"query":"Who is the contact at Sonnenberg?","entity_id":"`+entID+`"}`))
	if resAsk.Code != http.StatusOK {
		t.Fatalf("ask: %d %s", resAsk.Code, resAsk.Body.String())
	}
	var askResp knowledge.AskResponse
	if err := json.Unmarshal(resAsk.Body.Bytes(), &askResp); err != nil || askResp.Answer == "" || len(askResp.Sources) == 0 {
		t.Fatalf("expected grounded answer and sources, got %+v err=%v", askResp, err)
	}
	if bad := f.do(t, f.api(http.MethodPost, "/api/knowledge/ask", `{"query":"   "}`)); bad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for empty query, got %d", bad.Code)
	}
}

func verifyExportResetAndRebuild(t *testing.T, f *fixture) {
	t.Helper()
	resExp := f.do(t, f.api(http.MethodGet, "/api/knowledge/export", ""))
	if resExp.Code != http.StatusOK || !strings.Contains(resExp.Header().Get("Content-Disposition"), "tona-knowledge.json") {
		t.Fatalf("export: %d hdr=%q", resExp.Code, resExp.Header().Get("Content-Disposition"))
	}
	gEmpty := decodeGraphResp(t, f.do(t, f.api(http.MethodPost, "/api/knowledge/reset", `{"rebuild":false}`)))
	if len(gEmpty.Entities) != 0 {
		t.Fatalf("expected empty after reset, got %+v", gEmpty.Entities)
	}
	gReb := decodeGraphResp(t, f.do(t, f.api(http.MethodPost, "/api/knowledge/rebuild", `{}`)))
	if len(gReb.Entities) < 3 {
		t.Fatalf("expected entities restored after rebuild, got %+v", gReb.Entities)
	}
}

func TestWorkspaceKnowledgeHTTPAuthGuards(t *testing.T) {
	f, _, _ := newKnowledgeFixture(t)
	unauth := httptest.NewRequest(http.MethodGet, "http://"+testHost+"/api/knowledge", nil)
	unauth.Host = testHost
	unauth.Header.Set("X-Tona-App", "1")
	if rec := f.do(t, unauth); rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without session, got %d", rec.Code)
	}
	noHdr := httptest.NewRequest(http.MethodPost, "http://"+testHost+"/api/knowledge/rebuild", strings.NewReader(`{}`))
	noHdr.Host = testHost
	noHdr.Header.Set("Origin", testOrigin)
	noHdr.Header.Set("Content-Type", "application/json")
	noHdr.AddCookie(f.cookie)
	if rec := f.do(t, noHdr); rec.Code != http.StatusForbidden {
		t.Fatalf("expected 403 without X-Tona-App header, got %d", rec.Code)
	}
}

func TestWorkspaceKnowledgeHTTPScopeIsolation(t *testing.T) {
	f, docs, _ := newKnowledgeFixture(t)
	docID, srcID := seedSecretsForScopeTest(t, f, docs)

	if res := f.do(t, f.api(http.MethodGet, "/api/knowledge", "")); res.Code != http.StatusOK || !strings.Contains(res.Body.String(), "BerylSecret") {
		t.Fatalf("expected initial shared sync to include BerylSecret: %s", res.Body.String())
	}
	for _, patch := range [][2]string{
		{"/api/notes/scope?path=ConfidentialRoot", `{"scope":"local"}`},
		{"/api/documents/" + docID + "/scope", `{"scope":"local","scope_owner":"c1"}`},
		{"/api/sources/" + srcID + "/scope", `{"scope":"local","scope_owner":"c1"}`},
	} {
		if res := f.do(t, f.api(http.MethodPatch, patch[0], patch[1])); res.Code != http.StatusOK {
			t.Fatalf("patch %s: %d %s", patch[0], res.Code, res.Body.String())
		}
	}
	assertHTTPKnowledgeClean(t, f, []string{"BerylSecret", "ZirconSecret", "CitrineSecret", "JadeSecret", "ConfidentialRoot"})
}

func seedSecretsForScopeTest(t *testing.T, f *fixture, docs *documents.Store) (string, string) {
	t.Helper()
	if _, err := f.notes.Create("", "ConfidentialRoot", "# ConfidentialRoot\n\nCompany: BerylSecret GmbH\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("ConfidentialRoot", "Child", "# Child\n\nSystem: ZirconSecret-8\n"); err != nil {
		t.Fatal(err)
	}
	doc, err := docs.Ingest(context.Background(), "citrine-doc.txt", []byte("From: CitrineSecret AG\n"), nil)
	if err != nil {
		t.Fatal(err)
	}
	src, err := f.files.Add("jade-secret.md", sources.Uploaded, "Uploaded", strings.NewReader("# JadeSecret\n\nCompany: JadeSecret SE\n"))
	if err != nil {
		t.Fatal(err)
	}
	return doc.ID, src.ID
}

func assertHTTPKnowledgeClean(t *testing.T, f *fixture, secrets []string) {
	t.Helper()
	for _, ep := range []string{"/api/knowledge", "/api/knowledge/export"} {
		body := f.do(t, f.api(http.MethodGet, ep, "")).Body.String()
		for _, s := range secrets {
			if strings.Contains(body, s) {
				t.Fatalf("%s leaked local-scoped %q: %s", ep, s, body)
			}
		}
	}
	resAsk := f.do(t, f.api(http.MethodPost, "/api/knowledge/ask", `{"query":"BerylSecret ZirconSecret CitrineSecret JadeSecret"}`))
	if strings.Contains(resAsk.Body.String(), "Secret") {
		t.Fatalf("/api/knowledge/ask leaked local-scoped content: %s", resAsk.Body.String())
	}
}

func TestWorkspaceKnowledgeChunkedOptionalJSONBodies(t *testing.T) {
	f, docs, _ := newKnowledgeFixture(t)
	seedKnowledgeSample(t, f, docs)

	resetReq := f.api(http.MethodPost, "/api/knowledge/reset", `{"rebuild":true}`)
	resetReq.ContentLength = -1
	g := decodeGraphResp(t, f.do(t, resetReq))
	if len(g.Entities) < 3 {
		t.Fatalf("chunked reset with rebuild=true dropped body: got %d entities", len(g.Entities))
	}

	rebReq := f.api(http.MethodPost, "/api/knowledge/rebuild", `{}`)
	rebReq.ContentLength = -1
	gReb := decodeGraphResp(t, f.do(t, rebReq))
	if len(gReb.Entities) < 3 {
		t.Fatalf("chunked rebuild failed: got %d entities", len(gReb.Entities))
	}
}
