// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

// TestPairedChatDropsCitationsAndSourcesThatBecameLocal pins that citations and web sources are checked live: a
// scope change after the answer was stored must hide them from a paired device.
func TestPairedChatDropsCitationsAndSourcesThatBecameLocal(t *testing.T) {
	r, dev := newPairedToolRig(t)
	f := r.f
	shared, err := r.docs.Ingest(t.Context(), "open.txt", []byte("open text"), nil)
	must(t, err)
	web, err := f.files.Add("page.html", sources.Uploaded, "Web", strings.NewReader("<p>x</p>"))
	must(t, err)
	_, err = f.store.Append(r.seed.chatID, chats.Message{
		Role: "assistant", Content: "answer", Time: time.Now().UTC(),
		Citations: []chats.Citation{
			{Kind: "document", ID: r.seed.localDoc, Title: "LOCAL-CITE-DOC"},
			{Kind: "document", ID: shared.ID, Title: "open"},
			{Kind: "note", ID: "LocalVault", Title: "LOCAL-CITE-NOTE"},
			{Kind: "note", ID: "EmptyPublic", Title: "EmptyPublic"},
		},
		Sources: []chats.WebSource{
			{ID: r.seed.localSrc, Title: "LOCAL-WEB-SRC", URL: "https://example.test/a", Host: "example.test", Kind: "page"},
			{ID: web.ID, Title: "open web", URL: "https://example.test/b", Host: "example.test", Kind: "page"},
		},
	})
	must(t, err)
	res := f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+r.seed.chatID, "", dev.DeviceToken))
	if res.Code != http.StatusOK {
		t.Fatalf("paired chat = %d %s", res.Code, res.Body)
	}
	body := res.Body.String()
	for _, secret := range []string{"LOCAL-CITE-DOC", "LOCAL-CITE-NOTE", "LOCAL-WEB-SRC"} {
		if strings.Contains(body, secret) {
			t.Fatalf("paired chat leaks %s: %s", secret, body)
		}
	}
	for _, kept := range []string{`"EmptyPublic"`, shared.ID, web.ID} {
		if !strings.Contains(body, kept) {
			t.Fatalf("paired chat lost shared entry %s: %s", kept, body)
		}
	}
	// A document that becomes local after the answer was stored disappears on the next read.
	_, err = r.docs.SetScope(shared.ID, documents.ScopeLocal, "")
	must(t, err)
	body = f.do(t, lanBearerRequest(http.MethodGet, "/api/chats/"+r.seed.chatID, "", dev.DeviceToken)).Body.String()
	if strings.Contains(body, shared.ID) {
		t.Fatalf("citation of a document that became local still served: %s", body)
	}
}

// TestPairedNoteNameCollisionWithLocalEntryAnswersAsUnwritable pins that create, rename, and move onto a name taken
// only by a local entry answer exactly like a path the device may not write, while a visible collision stays a 409.
func TestPairedNoteNameCollisionWithLocalEntryAnswersAsUnwritable(t *testing.T) {
	r, dev := newPairedToolRig(t)
	f := r.f
	_, err := f.notes.Create("EmptyPublic", "Moveme", "x")
	must(t, err)
	_, err = f.notes.Create("", "Plain", "x")
	must(t, err)
	_, err = f.notes.Create("EmptyPublic", "LocalTwin", "x")
	must(t, err)
	_, err = f.notes.Create("", "LocalTwin", "y")
	must(t, err)
	_, err = f.notes.SetScope("LocalTwin", "local")
	must(t, err)
	do := func(path, body string) (int, string) {
		res := f.do(t, lanBearerRequest(http.MethodPost, path, body, dev.DeviceToken))
		return res.Code, res.Body.String()
	}
	wantCode, wantBody := do("/api/notes/pages", `{"parent":"LocalVault","name":"Fresh","text":"x"}`)
	if wantCode != http.StatusNotFound {
		t.Fatalf("unwritable path = %d %s, want 404", wantCode, wantBody)
	}
	cases := map[string][2]string{
		"create": {"/api/notes/pages", `{"parent":"","name":"localvault","text":"x"}`},
		"rename": {"/api/notes/rename", `{"path":"Plain","name":"LOCALVAULT"}`},
		"move":   {"/api/notes/move", `{"path":"EmptyPublic/LocalTwin","parent":""}`},
	}
	for name, c := range cases {
		if code, body := do(c[0], c[1]); code != wantCode || body != wantBody {
			t.Errorf("paired %s onto a local name = %d %s, want %d %s", name, code, body, wantCode, wantBody)
		}
	}
	if code, body := do("/api/notes/pages", `{"parent":"","name":"emptypublic","text":"x"}`); code != http.StatusConflict {
		t.Errorf("paired create onto a visible name = %d %s, want 409", code, body)
	}
	if code, body := do("/api/notes/rename", `{"path":"EmptyPublic/Moveme","name":"LocalTwin"}`); code != http.StatusConflict {
		t.Errorf("paired rename onto a visible sibling name = %d %s, want 409", code, body)
	}
}

var canvasMutationCall = regexp.MustCompile(`\bs\.cfg\.Canvas\.(Edit|Delete|Undelete|Restore|Move|MoveAmong)\(`)

// TestCanvasHandlersMutateOnlyThroughWriter fails when a server file other than canvas_writer.go changes a widget
// through the full store. Every REST canvas handler is paired-scoped, so the paired visibility check has to run
// under the store lock (canvas.PairedStore), not in the handler before the write.
func TestCanvasHandlersMutateOnlyThroughWriter(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil || len(files) == 0 {
		t.Fatalf("glob: %v", err)
	}
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") || name == "canvas_writer.go" {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		if loc := canvasMutationCall.FindIndex(src); loc != nil {
			line := strings.Count(string(src[:loc[0]]), "\n") + 1
			t.Errorf("%s:%d mutates the canvas through the full store; use s.canvasWriterFor(r)", name, line)
		}
	}
}
