// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// fakeMemoryEngine records what the app sends and answers the calls of the project memory contract.
type fakeMemoryEngine struct {
	mu    sync.Mutex
	calls []string
	bodys []string
	reply func(r *http.Request) (int, string)
}

func (f *fakeMemoryEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	f.mu.Lock()
	f.calls = append(f.calls, r.Method+" "+r.URL.Path)
	f.bodys = append(f.bodys, string(raw))
	f.mu.Unlock()
	status, body := f.reply(r)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(body))
}

func (f *fakeMemoryEngine) last() (string, string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls[len(f.calls)-1], f.bodys[len(f.bodys)-1]
}

func memoryApp(t *testing.T, reply func(r *http.Request) (int, string)) (http.Handler, *http.Cookie, *fakeMemoryEngine) {
	t.Helper()
	fake := &fakeMemoryEngine{reply: reply}
	srv := httptest.NewServer(fake)
	t.Cleanup(srv.Close)
	h := newTestAppWithEngine(t, srv.URL)
	return h, loginTestApp(t, h), fake
}

func sendAPI(h http.Handler, cookie *http.Cookie, method, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, "http://127.0.0.1:"+DefaultPort+path, strings.NewReader(body))
	req.Host = "127.0.0.1:" + DefaultPort
	req.Header.Set("Origin", "http://127.0.0.1:"+DefaultPort)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Tona-App", "1")
	req.AddCookie(cookie)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestMemoryProjectsAndDetailPassEntriesAsData(t *testing.T) {
	const markup = `<img src=x onerror=alert(1)> & "quotes"`
	h, cookie, _ := memoryApp(t, func(r *http.Request) (int, string) {
		if r.URL.Path == "/tona/v1/memory/projects" {
			return 200, `{"default_enabled":true,"projects":[{"key":"abc123","name":"garden","enabled":true,"entries":3}]}`
		}
		return 200, `{"key":"abc123","name":"garden","enabled":true,"entries":[{"id":"e1","kind":"rule","text":` +
			`"<img src=x onerror=alert(1)> & \"quotes\"","date":"2026-12-04","source":"user","status":"active"}]}`
	})
	rec := getAPI(h, cookie, "/api/memory/projects")
	if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"entries":3`) || !strings.Contains(rec.Body.String(), `"default_enabled":true`) || !strings.Contains(rec.Body.String(), `"projects"`) {
		t.Fatalf("projects: %d %s", rec.Code, rec.Body.String())
	}
	rec = getAPI(h, cookie, "/api/memory/projects/abc123")
	var got struct {
		Entries []struct{ Text string } `json:"entries"`
	}
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &got) != nil || len(got.Entries) != 1 || got.Entries[0].Text != markup {
		t.Fatalf("detail: %d %s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
		t.Fatalf("content type %q: entries must never be served as markup", ct)
	}
}

func TestMemoryProjectsMarkAMissingFolder(t *testing.T) {
	here := t.TempDir()
	h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) {
		return 200, `{"default_enabled":false,"projects":[{"key":"a","name":"here","path":` + strconvQuote(here) + `,"enabled":true},` +
			`{"key":"b","name":"gone","path":` + strconvQuote(here+"/moved") + `,"enabled":true},` +
			`{"key":"c","name":"nopath","enabled":false}]}`
	})
	var got struct {
		Projects []struct {
			Key           string `json:"key"`
			FolderMissing bool   `json:"folder_missing"`
			Path          string `json:"path"`
		} `json:"projects"`
	}
	rec := getAPI(h, cookie, "/api/memory/projects")
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &got) != nil || len(got.Projects) != 3 {
		t.Fatalf("%d %s", rec.Code, rec.Body.String())
	}
	if got.Projects[0].FolderMissing || !got.Projects[1].FolderMissing || got.Projects[2].FolderMissing || got.Projects[0].Path != here {
		t.Fatalf("missing flags wrong: %+v", got.Projects)
	}
}

func TestMemorySaysWhenLookbackIsOff(t *testing.T) {
	h, cookie, _ := memoryApp(t, func(r *http.Request) (int, string) {
		if r.URL.Path == "/tona/v1/memory/projects" {
			return 200, `{"default_enabled":false,"lookback_enabled":false,"projects":[]}`
		}
		return 200, `{"key":"a","name":"n","path":"","enabled":true,"entries":[],"lookback_enabled":false}`
	})
	for _, path := range []string{"/api/memory/projects", "/api/memory/projects/a"} {
		rec := getAPI(h, cookie, path)
		if rec.Code != 200 || !strings.Contains(rec.Body.String(), `"lookback_enabled":false`) {
			t.Fatalf("%s: %d %s", path, rec.Code, rec.Body.String())
		}
	}
}

func TestMemoryOmitsLookbackWhenTheEngineDoesNotSay(t *testing.T) {
	h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) { return 200, `{"default_enabled":false,"projects":[]}` })
	if rec := getAPI(h, cookie, "/api/memory/projects"); strings.Contains(rec.Body.String(), "lookback_enabled") {
		t.Fatalf("invented a field: %s", rec.Body.String())
	}
}

func strconvQuote(s string) string { b, _ := json.Marshal(s); return string(b) }

func TestMemoryAdoptChecksItsInput(t *testing.T) {
	h, cookie, fake := memoryApp(t, func(*http.Request) (int, string) { return 200, `{}` })
	if rec := sendAPI(h, cookie, "POST", "/api/memory/projects/k1/adopt", `{"from":"old1"}`); rec.Code != 200 {
		t.Fatalf("adopt: %d %s", rec.Code, rec.Body.String())
	}
	if call, body := fake.last(); call != "POST /tona/v1/memory/k1/adopt" || body != `{"from":"old1"}` {
		t.Fatalf("sent %q %q", call, body)
	}
	for _, body := range []string{`{"from":"k1"}`, `{"from":"../x"}`, `{}`} {
		if rec := sendAPI(h, cookie, "POST", "/api/memory/projects/k1/adopt", body); rec.Code != 400 {
			t.Fatalf("%s: %d", body, rec.Code)
		}
	}
}

func TestMemoryWritesReachTheContractCalls(t *testing.T) {
	h, cookie, fake := memoryApp(t, func(*http.Request) (int, string) { return 200, `{}` })
	cases := []struct{ method, path, body, wantCall, wantBody string }{
		{"PUT", "/api/memory/projects/k1", `{"enabled":true}`, "PUT /tona/v1/memory/k1", `{"enabled":true}`},
		{"POST", "/api/memory/projects/k1/entries", `{"kind":"dead_end","text":"  tried X  "}`, "POST /tona/v1/memory/k1/entries", `{"kind":"dead_end","text":"tried X"}`},
		{"PATCH", "/api/memory/projects/k1/entries/e2", `{"text":"new"}`, "PATCH /tona/v1/memory/k1/entries/e2", `{"text":"new"}`},
		{"PATCH", "/api/memory/projects/k1/entries/e2", `{"strength":"sure"}`, "PATCH /tona/v1/memory/k1/entries/e2", `{"strength":"sure"}`},
		{"PUT", "/api/memory/default", `{"enabled":true}`, "PUT /tona/v1/memory/default", `{"enabled":true}`},
		{"DELETE", "/api/memory/projects/k1/entries/e2", ``, "DELETE /tona/v1/memory/k1/entries/e2", ``},
		{"DELETE", "/api/memory/projects/k1", ``, "DELETE /tona/v1/memory/k1", ``},
		{"POST", "/api/memory/projects/k1/preview", `{"text":"add a table"}`, "POST /tona/v1/memory/k1/preview", `{"text":"add a table"}`},
	}
	for _, c := range cases {
		rec := sendAPI(h, cookie, c.method, c.path, c.body)
		if rec.Code >= 300 {
			t.Fatalf("%s %s: %d %s", c.method, c.path, rec.Code, rec.Body.String())
		}
		call, body := fake.last()
		if call != c.wantCall || body != c.wantBody {
			t.Fatalf("%s %s sent %q %q, want %q %q", c.method, c.path, call, body, c.wantCall, c.wantBody)
		}
	}
}

func TestMemoryRefusedEntryKeepsItsReason(t *testing.T) {
	h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) {
		return 422, `{"reason":"secret","message":"looks like a key"}`
	})
	rec := sendAPI(h, cookie, "POST", "/api/memory/projects/k1/entries", `{"kind":"rule","text":"password is hunter2"}`)
	if rec.Code != 422 || !strings.Contains(rec.Body.String(), `"reason":"secret"`) || !strings.Contains(rec.Body.String(), `entry_refused`) {
		t.Fatalf("refusal: %d %s", rec.Code, rec.Body.String())
	}
	if strings.Contains(rec.Body.String(), "hunter2") {
		t.Fatalf("the refused text must not come back: %s", rec.Body.String())
	}
	rec = sendAPI(h, cookie, "POST", "/api/memory/projects/k1/entries", `{"kind":"rule","text":"   "}`)
	if rec.Code != 422 || !strings.Contains(rec.Body.String(), `"reason":"empty"`) {
		t.Fatalf("empty: %d %s", rec.Code, rec.Body.String())
	}
}

func TestMemoryRejectsBadInputBeforeTheEngine(t *testing.T) {
	h, cookie, fake := memoryApp(t, func(*http.Request) (int, string) { return 200, `{}` })
	for _, c := range []struct{ method, path, body string }{
		{"GET", "/api/memory/projects/..%2F..%2Fadmin", ""},
		{"GET", "/api/memory/projects/a.b", ""},
		{"DELETE", "/api/memory/projects/k1/entries/e%2F1", ""},
		{"POST", "/api/memory/projects/k1/entries", `{"kind":"goal","text":"x"}`},
		{"PUT", "/api/memory/projects/k1", `{}`},
		{"PATCH", "/api/memory/projects/k1/entries/e1", `{"strength":"noted"}`},
		{"PATCH", "/api/memory/projects/k1/entries/e1", `{"text":"a","strength":"sure"}`},
		{"GET", "/api/memory/projects/default", ""},
		{"PUT", "/api/memory/default", `{}`},
	} {
		if rec := sendAPI(h, cookie, c.method, c.path, c.body); rec.Code != 400 && rec.Code != 404 {
			t.Fatalf("%s %s: %d %s", c.method, c.path, rec.Code, rec.Body.String())
		}
	}
	fake.mu.Lock()
	defer fake.mu.Unlock()
	if len(fake.calls) != 0 {
		t.Fatalf("the engine saw %v", fake.calls)
	}
}

func TestMemoryEngineStates(t *testing.T) {
	t.Run("offline", func(t *testing.T) {
		h := newTestAppWithEngine(t, "")
		rec := getAPI(h, loginTestApp(t, h), "/api/memory/projects")
		if rec.Code != 503 || !strings.Contains(rec.Body.String(), "engine_offline") {
			t.Fatalf("%d %s", rec.Code, rec.Body.String())
		}
	})
	t.Run("refused connection", func(t *testing.T) {
		srv := httptest.NewServer(http.NotFoundHandler())
		url := srv.URL
		srv.Close()
		h := newTestAppWithEngine(t, url)
		rec := getAPI(h, loginTestApp(t, h), "/api/memory/projects/k1")
		if rec.Code != 503 || !strings.Contains(rec.Body.String(), "engine_offline") {
			t.Fatalf("%d %s", rec.Code, rec.Body.String())
		}
	})
	t.Run("engine without memory", func(t *testing.T) {
		h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) { return 404, `{}` })
		rec := getAPI(h, cookie, "/api/memory/projects")
		if rec.Code != 501 || !strings.Contains(rec.Body.String(), "memory_unavailable") {
			t.Fatalf("%d %s", rec.Code, rec.Body.String())
		}
	})
	t.Run("unknown entry", func(t *testing.T) {
		h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) { return 404, `{}` })
		rec := sendAPI(h, cookie, "DELETE", "/api/memory/projects/k1/entries/e9", "")
		if rec.Code != 404 || !strings.Contains(rec.Body.String(), "not_found") {
			t.Fatalf("%d %s", rec.Code, rec.Body.String())
		}
	})
	t.Run("engine failure hides its text", func(t *testing.T) {
		h, cookie, _ := memoryApp(t, func(*http.Request) (int, string) { return 500, `secret stack trace` })
		rec := getAPI(h, cookie, "/api/memory/projects/k1")
		if rec.Code != 502 || strings.Contains(rec.Body.String(), "stack trace") {
			t.Fatalf("%d %s", rec.Code, rec.Body.String())
		}
	})
}

func TestMemoryNeedsASession(t *testing.T) {
	h, _, _ := memoryApp(t, func(*http.Request) (int, string) { return 200, `[]` })
	if rec := getAPI(h, nil, "/api/memory/projects"); rec.Code != 401 {
		t.Fatalf("without a session: %d", rec.Code)
	}
}
