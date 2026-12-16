// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

func TestPairedLicensesRouteIsScoped(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	res := f.do(t, lanBearerRequest(http.MethodGet, "/api/licenses", "", dev.DeviceToken))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"license":"MIT"`) {
		t.Fatalf("paired GET /api/licenses = %d %s, want 200", res.Code, res.Body)
	}
}

func TestPairedClockFireIsScopedAndSilent(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	notifier := &stubClockNotifier{}
	f.cfg.Notifier = notifier
	f.h = New(f.cfg)
	f.login(t)
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hi", Time: time.Now().UTC()})
	target := time.Now().Add(-time.Second).UnixMilli()
	mk := func(local bool) canvas.Widget {
		w, err := f.cfg.Canvas.Add(chatID, canvas.Model, canvas.Clock, "Timer", canvas.Content{Local: local, Clock: &canvas.ClockState{
			Mode: canvas.ClockTimer, DurationSec: 1, Message: "ready", Running: true, StartedAt: target - 1000, TargetAt: target,
		}}, "")
		must(t, err)
		return w
	}
	local, shared := mk(true), mk(false)
	fire := func(id string) string { return "/api/chats/" + chatID + "/canvas/" + id + "/clock/fire" }

	if res := f.do(t, lanBearerRequest(http.MethodPost, fire(local.ID), `{}`, dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired fire local clock = %d %s, want 404", res.Code, res.Body)
	}
	cur, err := f.cfg.Canvas.Get(chatID, local.ID)
	must(t, err)
	if cur.Content.Clock.Fired || cur.Rev != local.Rev {
		t.Fatalf("paired call changed the local clock: %+v", cur)
	}
	res := f.do(t, lanBearerRequest(http.MethodPost, fire(shared.ID), `{}`, dev.DeviceToken))
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"fired":true`) || !strings.Contains(res.Body.String(), `"notified":false`) {
		t.Fatalf("paired fire shared clock = %d %s, want fired without notification", res.Code, res.Body)
	}
	if got := len(notifier.list()); got != 0 {
		t.Fatalf("paired clock fire raised %d desktop notifications, want 0", got)
	}
	if res := f.do(t, f.api(http.MethodPost, fire(local.ID), `{}`)); res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"notified":true`) {
		t.Fatalf("desktop fire local clock = %d %s, want notified", res.Code, res.Body)
	}
}

func TestPairedDocumentVersionRoutesHideLocalDocuments(t *testing.T) {
	f, docs, dev, _ := newPairedPrivacyFixture(t)
	ctx := context.Background()
	pub, err := docs.Ingest(ctx, "public.txt", []byte("PUBLIC-V1"), nil)
	must(t, err)
	loc, err := docs.Ingest(ctx, "private.txt", []byte("LOCAL-DOC-SECRET"), nil)
	must(t, err)
	_, err = docs.SetScope(loc.ID, documents.ScopeLocal, "")
	must(t, err)

	get := func(id, tail string) *httptest.ResponseRecorder {
		return f.do(t, lanBearerRequest(http.MethodGet, "/api/documents/"+id+"/versions/1/"+tail, "", dev.DeviceToken))
	}
	if res := get(loc.ID, "download"); res.Code != http.StatusNotFound || strings.Contains(res.Body.String(), "LOCAL-DOC-SECRET") {
		t.Fatalf("paired local version download = %d %s, want 404", res.Code, res.Body)
	}
	if res := get(loc.ID, "preview"); res.Code != http.StatusNotFound {
		t.Fatalf("paired local version preview = %d %s, want 404", res.Code, res.Body)
	}
	if res := get(pub.ID, "download"); res.Code != http.StatusOK || res.Body.String() != "PUBLIC-V1" {
		t.Fatalf("paired shared version download = %d %s, want 200 PUBLIC-V1", res.Code, res.Body)
	}
	if res := get(pub.ID, "preview"); res.Code == http.StatusForbidden {
		t.Fatalf("paired shared version preview = 403 desktop_only, want a scoped route")
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/documents/"+loc.ID+"/versions/1/download", "")); res.Code != http.StatusOK {
		t.Fatalf("desktop local version download = %d, want 200", res.Code)
	}
}

func TestPairedTodoRestoreIsScoped(t *testing.T) {
	f, _, dev, _ := newPairedPrivacyFixture(t)
	td, err := todos.Open(filepath.Join(t.TempDir(), "todos.db"))
	must(t, err)
	t.Cleanup(func() { _ = td.Close() })
	f.cfg.Todos = td
	f.h = New(f.cfg)
	shared, err := td.Create(todos.CreateInput{Title: "Shared"})
	must(t, err)
	local, err := td.Create(todos.CreateInput{Title: "Private", Scope: todos.ScopeLocal})
	must(t, err)
	must(t, td.Delete(shared.ID))

	body := func(id string) string { return fmt.Sprintf(`{"id":%q}`, id) }
	if res := f.do(t, lanBearerRequest(http.MethodPost, "/api/todos/restore", body(local.ID), dev.DeviceToken)); res.Code != http.StatusNotFound {
		t.Fatalf("paired restore local todo = %d %s, want 404", res.Code, res.Body)
	}
	res := f.do(t, lanBearerRequest(http.MethodPost, "/api/todos/restore", body(shared.ID), dev.DeviceToken))
	if res.Code != http.StatusOK {
		t.Fatalf("paired restore shared todo = %d %s, want 200", res.Code, res.Body)
	}
	var back todos.Todo
	must(t, json.Unmarshal(res.Body.Bytes(), &back))
	if back.ID != shared.ID || back.Scope == todos.ScopeLocal {
		t.Fatalf("restored todo = %+v", back)
	}
}

func TestPairedAppendCannotCompleteLocalFrontmatter(t *testing.T) {
	r, _ := newPairedToolRig(t)
	ctx := agent.WithPairedDevice(context.Background())
	for _, tc := range []struct{ path, text string }{
		{"OpenHeader", "scope: local\n---\nbody"},
		{"EmptyPublic", "---\nscope: local\n---\nbody"},
	} {
		args, _ := json.Marshal(map[string]string{"path": tc.path, "text": tc.text})
		res := r.canvas.RegistryFor(true).Run(ctx, "append_to_page", args, nil)
		if !res.Failed {
			t.Fatalf("paired append to %s completed a local header: %+v", tc.path, res)
		}
		if pg, err := r.f.notes.Page(tc.path); err != nil || pg.Scope == "local" || notes.HasLocalFrontmatter(pg.Text) {
			t.Fatalf("%s became local: %+v err=%v", tc.path, pg, err)
		}
	}
}
