// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT

package server

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"testing"

	syncpkg "github.com/tobias-nawa/tona/app/internal/sync"
	"github.com/tobias-nawa/tona/app/internal/syncstore"
)

func TestSyncWorksWithoutTodosStore(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	ss, err := syncstore.Open(filepath.Join(t.TempDir(), "sync.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	f.cfg.Sync = ss
	f.cfg.Todos = nil
	f.h = New(f.cfg)
	f.login(t)

	if _, err := f.store.Create("Sync chat without todos"); err != nil {
		t.Fatal(err)
	}
	if _, err := f.notes.Create("", "StandaloneNote", "# Standalone\n"); err != nil {
		t.Fatal(err)
	}

	res := f.do(t, f.api(http.MethodGet, "/api/sync?since=0", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/sync without todos = %d %s", res.Code, res.Body)
	}
	var pull syncpkg.PullResponse
	if err := json.Unmarshal(res.Body.Bytes(), &pull); err != nil {
		t.Fatalf("decode pull: %v", err)
	}
	if pull.ProtocolVersion != syncpkg.ProtocolVersion {
		t.Fatalf("protocol_version = %d, want %d", pull.ProtocolVersion, syncpkg.ProtocolVersion)
	}
	if len(pull.Notes) != 1 || len(pull.Chats) != 1 || len(pull.Todos) != 0 || pull.Cursor == 0 {
		t.Fatalf("unexpected pull without todos: %+v", pull)
	}
	assertPushWithoutTodos(t, f, pull.Notes[0].Rev)
}

func assertPushWithoutTodos(t *testing.T, f *fixture, noteRev int64) {
	t.Helper()
	pushRes := doSyncPush(t, f, syncpkg.PushRequest{
		ProtocolVersion: syncpkg.ProtocolVersion,
		ClientID:        "ios-no-todos",
		Ops: []syncpkg.PushOp{
			{
				OpID:     "op-note-ok",
				Kind:     syncpkg.OpNoteSave,
				EntityID: "StandaloneNote",
				BaseRev:  noteRev,
				Payload:  json.RawMessage(`{"text":"# Updated without todos\n"}`),
			},
			{
				OpID:     "op-todo-unavail",
				Kind:     syncpkg.OpTodoUpsert,
				EntityID: "0194f100-0001-7000-8000-000000000099",
				Payload:  json.RawMessage(`{"title":"Should fail"}`),
			},
		},
	})
	if pushRes.ProtocolVersion != syncpkg.ProtocolVersion || len(pushRes.Results) != 2 {
		t.Fatalf("unexpected pushRes: %+v", pushRes)
	}
	if pushRes.Results[0].Status != syncpkg.StatusApplied || pushRes.Results[0].NoteRev <= noteRev {
		t.Fatalf("note.save result = %+v, want applied", pushRes.Results[0])
	}
	if pushRes.Results[1].Status != syncpkg.StatusRejected || pushRes.Results[1].Error != "todos store unavailable" {
		t.Fatalf("todo.upsert result = %+v, want rejected todos store unavailable", pushRes.Results[1])
	}
}

func TestSyncProtocolVersionValidation(t *testing.T) {
	eng := newTodoStreamEngine(t)
	f, _, _ := newTodoFixture(t, eng.URL)

	// Pull returns protocol_version: 1 and rejects invalid query protocol_version.
	res := f.do(t, f.api(http.MethodGet, "/api/sync?since=0&protocol_version=1", ""))
	if res.Code != http.StatusOK {
		t.Fatalf("GET /api/sync?protocol_version=1 = %d %s", res.Code, res.Body)
	}
	var pull syncpkg.PullResponse
	if err := json.Unmarshal(res.Body.Bytes(), &pull); err != nil {
		t.Fatal(err)
	}
	if pull.ProtocolVersion != 1 {
		t.Fatalf("pull protocol_version = %d, want 1", pull.ProtocolVersion)
	}
	for _, bad := range []string{"0", "-1", "2", "abc"} {
		r := f.do(t, f.api(http.MethodGet, "/api/sync?protocol_version="+bad, ""))
		if r.Code != http.StatusBadRequest {
			t.Errorf("GET /api/sync?protocol_version=%s = %d, want 400", bad, r.Code)
		}
	}

	// Push defaults omitted protocol_version to 1, accepts 1, and rejects <1 or >1 with 400.
	for _, okBody := range []string{
		`{"client_id":"legacy-client","ops":[]}`,
		`{"protocol_version":1,"client_id":"v1-client","ops":[]}`,
	} {
		r := f.do(t, f.api(http.MethodPost, "/api/sync/push", okBody))
		if r.Code != http.StatusOK {
			t.Fatalf("POST /api/sync/push (%s) = %d %s", okBody, r.Code, r.Body)
		}
		var out syncpkg.PushResponse
		if err := json.Unmarshal(r.Body.Bytes(), &out); err != nil || out.ProtocolVersion != 1 {
			t.Fatalf("push resp (%s) = (%+v, %v), want protocol_version=1", okBody, out, err)
		}
	}
	for _, badBody := range []string{
		`{"protocol_version":0,"client_id":"c1","ops":[]}`,
		`{"protocol_version":-1,"client_id":"c1","ops":[]}`,
		`{"protocol_version":2,"client_id":"c1","ops":[]}`,
	} {
		r := f.do(t, f.api(http.MethodPost, "/api/sync/push", badBody))
		if r.Code != http.StatusBadRequest {
			t.Errorf("POST /api/sync/push (%s) = %d, want 400", badBody, r.Code)
		}
	}
}
