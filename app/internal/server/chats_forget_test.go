// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

type forgetEngine struct {
	*httptest.Server
	mu    sync.Mutex
	asked []string
}

func newForgetEngine(t *testing.T, answer string) *forgetEngine {
	t.Helper()
	fe := &forgetEngine{}
	fe.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/status" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"status":"ready","lookback":{"enabled":false}}`)
			return
		}
		if r.URL.Path != "/admin/forget" {
			http.NotFound(w, r)
			return
		}
		raw, _ := io.ReadAll(r.Body)
		fe.mu.Lock()
		fe.asked = append(fe.asked, string(raw))
		fe.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, answer)
	}))
	t.Cleanup(fe.Close)
	return fe
}

func withForgetQueue(t *testing.T, f *fixture) *engine.ForgetQueue {
	t.Helper()
	q := engine.NewForgetQueue(filepath.Join(t.TempDir(), "pending-forget.json"))
	f.cfg.ForgetQueue = q
	f.h = New(f.cfg)
	f.login(t)
	return q
}

func TestDeletingAChatAsksTheEngineToDeleteWhatItStored(t *testing.T) {
	fe := newForgetEngine(t, `{"files":1,"stash":0,"bytes":10,"lookback":1,"memory":2,"memory_kept":0}`)
	f := newFixture(t, fe.URL, "")
	q := withForgetQueue(t, f)
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+c.ID, ""))
	if res.Code != http.StatusNoContent {
		t.Fatalf("delete = %d: %s", res.Code, res.Body.String())
	}
	if len(fe.asked) != 1 || !strings.Contains(fe.asked[0], `"session":"tona-chat-`+c.ID+`"`) {
		t.Fatalf("the engine was asked %v", fe.asked)
	}
	if q.Pending() != 0 {
		t.Fatalf("nothing waits after an answer: %d", q.Pending())
	}
}

func TestDeletingAChatNamesNotesThatStay(t *testing.T) {
	fe := newForgetEngine(t, `{"files":0,"memory":1,"memory_kept":2}`)
	f := newFixture(t, fe.URL, "")
	withForgetQueue(t, f)
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+c.ID, ""))
	var out map[string]string
	if res.Code != http.StatusOK || json.Unmarshal(res.Body.Bytes(), &out) != nil ||
		!strings.Contains(out["notice"], "2 notes you asked Tona to remember stay in the project memory") {
		t.Fatalf("delete = %d: %s", res.Code, res.Body.String())
	}
}

func TestDeletingAChatWhileTheEngineIsOffKeepsTheWish(t *testing.T) {
	off := httptest.NewServer(http.NotFoundHandler())
	url := off.URL
	off.Close()
	f := newFixture(t, url, "")
	q := withForgetQueue(t, f)
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+c.ID, ""))
	var out map[string]string
	if res.Code != http.StatusOK || json.Unmarshal(res.Body.Bytes(), &out) != nil ||
		!strings.Contains(out["notice"], "as soon as the engine runs") {
		t.Fatalf("delete = %d: %s", res.Code, res.Body.String())
	}
	if q.Pending() != 1 {
		t.Fatalf("the wish waits: %d", q.Pending())
	}
	if get := f.do(t, f.api(http.MethodGet, "/api/chats/"+c.ID, "")); get.Code != http.StatusNotFound {
		t.Fatalf("the chat itself is gone: %d", get.Code)
	}
}
