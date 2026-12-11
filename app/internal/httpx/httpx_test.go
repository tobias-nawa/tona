// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package httpx

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

type deadlineRecorder struct {
	*httptest.ResponseRecorder
	readDeadlines  []time.Time
	writeDeadlines []time.Time
	flushes        int
	failWrite      bool
}

func (d *deadlineRecorder) SetReadDeadline(t time.Time) error {
	d.readDeadlines = append(d.readDeadlines, t)
	return nil
}

func (d *deadlineRecorder) SetWriteDeadline(t time.Time) error {
	d.writeDeadlines = append(d.writeDeadlines, t)
	return nil
}

func (d *deadlineRecorder) Flush() {
	d.flushes++
	d.ResponseRecorder.Flush()
}

func (d *deadlineRecorder) Write(p []byte) (int, error) {
	if d.failWrite {
		return 0, errors.New("client disconnected")
	}
	return d.ResponseRecorder.Write(p)
}

func TestReadJSONValidationAndLimits(t *testing.T) {
	type payload struct {
		Name string `json:"name"`
	}

	t.Run("valid", func(t *testing.T) {
		rec := &deadlineRecorder{ResponseRecorder: httptest.NewRecorder()}
		req := httptest.NewRequest(http.MethodPost, "/api/test", strings.NewReader(`{"name":"tona"}`))
		req.Header.Set("Content-Type", "application/json; charset=utf-8")
		var got payload
		if !ReadJSON(rec, req, &got, 1024) {
			t.Fatalf("expected valid JSON, got %d %s", rec.Code, rec.Body.String())
		}
		if got.Name != "tona" {
			t.Fatalf("got %q, want tona", got.Name)
		}
		if len(rec.readDeadlines) != 2 || rec.readDeadlines[0].IsZero() || !rec.readDeadlines[1].IsZero() {
			t.Fatalf("expected set+clear read deadlines, got %v", rec.readDeadlines)
		}
	})

	cases := []struct {
		name       string
		ct         string
		body       string
		limit      int64
		wantStatus int
		wantCode   string
	}{
		{"wrong content type", "text/plain", `{"name":"x"}`, 1024, http.StatusUnsupportedMediaType, "bad_request"},
		{"unknown field", "application/json", `{"name":"x","extra":1}`, 1024, http.StatusBadRequest, "bad_request"},
		{"trailing json", "application/json", `{"name":"x"}{"name":"y"}`, 1024, http.StatusBadRequest, "bad_request"},
		{"malformed json", "application/json", `{`, 1024, http.StatusBadRequest, "bad_request"},
		{"body too large", "application/json", `{"name":"` + strings.Repeat("a", 64) + `"}`, 16, http.StatusRequestEntityTooLarge, "too_large"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/api/test", strings.NewReader(tc.body))
			req.Header.Set("Content-Type", tc.ct)
			var got payload
			if ReadJSON(rec, req, &got, tc.limit) {
				t.Fatal("expected ReadJSON to reject input")
			}
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d (body: %s)", rec.Code, tc.wantStatus, rec.Body.String())
			}
			var env map[string]string
			if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
				t.Fatalf("decode error envelope: %v", err)
			}
			if env["error"] != tc.wantCode || env["message"] == "" {
				t.Fatalf("envelope = %+v, want code %q with message", env, tc.wantCode)
			}
		})
	}
}

func TestWriteJSONAndWriteError(t *testing.T) {
	rec := httptest.NewRecorder()
	WriteJSON(rec, http.StatusCreated, map[string]int{"count": 3})
	if rec.Code != http.StatusCreated {
		t.Fatalf("status = %d, want 201", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json; charset=utf-8" {
		t.Fatalf("Content-Type = %q", ct)
	}
	if strings.TrimSpace(rec.Body.String()) != `{"count":3}` {
		t.Fatalf("body = %q", rec.Body.String())
	}

	errRec := httptest.NewRecorder()
	WriteError(errRec, http.StatusConflict, "busy", "Try again.")
	if errRec.Code != http.StatusConflict {
		t.Fatalf("status = %d, want 409", errRec.Code)
	}
	var env map[string]string
	if err := json.Unmarshal(errRec.Body.Bytes(), &env); err != nil {
		t.Fatal(err)
	}
	if env["error"] != "busy" || env["message"] != "Try again." {
		t.Fatalf("unexpected error envelope: %+v", env)
	}
}

func TestSSEWriterAndDisconnectDrop(t *testing.T) {
	rec := &deadlineRecorder{ResponseRecorder: httptest.NewRecorder()}
	SetSSEHeaders(rec)
	if got := rec.Header().Get("Content-Type"); got != SSEContentType {
		t.Fatalf("Content-Type = %q, want %q", got, SSEContentType)
	}
	out := NewSSE(rec)
	if !out.OK() {
		t.Fatal("new SSE should be OK")
	}
	if !out.Send("delta", map[string]string{"text": "hello\nworld"}) {
		t.Fatal("first Send failed")
	}
	want := "event: delta\ndata: {\"text\":\"hello\\nworld\"}\n\n"
	if rec.Body.String() != want {
		t.Fatalf("SSE frame = %q, want %q", rec.Body.String(), want)
	}
	if rec.flushes != 1 {
		t.Fatalf("flushes = %d, want 1", rec.flushes)
	}

	rec.failWrite = true
	if out.Send("delta", map[string]string{"text": "dropped"}) {
		t.Fatal("expected Send to return false after write failure")
	}
	if out.OK() {
		t.Fatal("expected OK() false after write failure")
	}
	rec.failWrite = false
	if out.Send("done", map[string]string{"text": "later"}) {
		t.Fatal("expected subsequent Send calls to remain dropped")
	}
}

func TestWriteDeadlineHelpers(t *testing.T) {
	rec := &deadlineRecorder{ResponseRecorder: httptest.NewRecorder()}
	clearFn := WithWriteDeadline(rec, 2*time.Second)
	clearFn()
	ClearWriteDeadline(rec)
	if len(rec.writeDeadlines) != 3 {
		t.Fatalf("expected 3 write deadline calls, got %d", len(rec.writeDeadlines))
	}
	if rec.writeDeadlines[0].IsZero() || !rec.writeDeadlines[1].IsZero() || !rec.writeDeadlines[2].IsZero() {
		t.Fatalf("unexpected write deadlines: %v", rec.writeDeadlines)
	}
}

func TestSecurityHeadersAndCacheControl(t *testing.T) {
	h := SecurityHeaders(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	for _, tc := range []struct {
		method    string
		path      string
		wantCache string
	}{
		{http.MethodGet, "/js/app.js", "public, max-age=3600"},
		{http.MethodHead, "/fonts/inter.woff2", "public, max-age=3600"},
		{http.MethodGet, "/app.css", "public, max-age=3600"},
		{http.MethodGet, "/icon.svg", "public, max-age=3600"},
		{http.MethodGet, "/js/", "no-store"},
		{http.MethodPost, "/js/app.js", "no-store"},
		{http.MethodGet, "/", "no-store"},
		{http.MethodGet, "/api/chats", "no-store"},
	} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, nil))
		if got := rec.Header().Get("Cache-Control"); got != tc.wantCache {
			t.Errorf("%s %s Cache-Control = %q, want %q", tc.method, tc.path, got, tc.wantCache)
		}
		if rec.Header().Get("Content-Security-Policy") != CSP {
			t.Errorf("%s %s missing CSP", tc.method, tc.path)
		}
		if rec.Header().Get("X-Frame-Options") != "DENY" {
			t.Errorf("%s %s missing X-Frame-Options", tc.method, tc.path)
		}
	}
}

func TestParsePublicURLAndLocalServer(t *testing.T) {
	origin, host, https, err := ParsePublicURL("https://Tona.Example.COM:443/")
	if err != nil || origin != "https://tona.example.com" || host != "tona.example.com" || !https {
		t.Fatalf("ParsePublicURL valid = (%q, %q, %v, %v)", origin, host, https, err)
	}
	origin, host, https, err = ParsePublicURL("http://[2001:db8::1]:80")
	if err != nil || origin != "http://[2001:db8::1]" || host != "[2001:db8::1]" || https {
		t.Fatalf("ParsePublicURL IPv6 = (%q, %q, %v, %v)", origin, host, https, err)
	}
	for _, bad := range []string{
		"",
		"ftp://example.com",
		"https://user@example.com",
		"https://example.com/subpath",
		"https://example.com?q=1",
		"https://*.example.com",
	} {
		if _, _, _, err := ParsePublicURL(bad); err == nil {
			t.Errorf("ParsePublicURL(%q) unexpectedly succeeded", bad)
		}
	}

	cop := CrossOriginProtection("https://tona.example.com")
	if cop == nil {
		t.Fatal("CrossOriginProtection returned nil")
	}
	srv := NewLocalServer(http.NewServeMux())
	if srv.WriteTimeout != 0 || srv.ReadHeaderTimeout != 10*time.Second || srv.MaxHeaderBytes != 32<<10 {
		t.Fatalf("unexpected local server config: %+v", srv)
	}
}
