// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// upload sends a file the way the page does: the raw body with its name in the query.
func upload(t *testing.T, f *fixture, name, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "http://"+testHost+"/api/sources?name="+url.QueryEscape(name), strings.NewReader(body))
	req.Host = testHost
	req.Header.Set("X-Tona-App", "1")
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	req.Header.Set("Origin", testOrigin)
	req.Header.Set("Content-Type", "application/octet-stream")
	req.AddCookie(f.cookie)
	return f.do(t, req)
}

func TestSourcesFlowOverHTTP(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	res := upload(t, f, "Interview 03.md", "Bank matching takes three days.")
	if res.Code != http.StatusCreated {
		t.Fatalf("upload: %d %s", res.Code, res.Body)
	}
	pdf := upload(t, f, "Offer.pdf", "%PDF binary")
	if pdf.Code != http.StatusCreated {
		t.Fatalf("upload pdf: %d %s", pdf.Code, pdf.Body)
	}
	list := noteCall(t, f, "GET", "/api/sources", "", http.StatusOK)
	srcs := list["sources"].([]any)
	if len(srcs) != 2 || list["settings"].(map[string]any)["forget_days"].(float64) != 0 {
		t.Fatalf("list: %v", list)
	}
	md := srcs[1].(map[string]any)
	id := md["id"].(string)
	if md["name"] != "Interview 03.md" || md["has_text"] != true || md["kind"] != "uploaded" || md["forgotten_soon"] != false {
		t.Errorf("source: %v", md)
	}
	if got := noteCall(t, f, "GET", "/api/sources?q=three+days", "", http.StatusOK)["sources"].([]any); len(got) != 1 {
		t.Errorf("search: %v", got)
	}
	if got := noteCall(t, f, "GET", "/api/sources?kind=fetched", "", http.StatusOK)["sources"].([]any); len(got) != 0 {
		t.Errorf("filter: %v", got)
	}
	noteCall(t, f, "GET", "/api/sources?kind=bogus", "", http.StatusBadRequest)
	if txt := noteCall(t, f, "GET", "/api/sources/"+id+"/text", "", http.StatusOK); txt["text"] != "Bank matching takes three days." {
		t.Errorf("text: %v", txt)
	}
	noteCall(t, f, "GET", "/api/sources/"+srcs[0].(map[string]any)["id"].(string)+"/text", "", http.StatusNotFound)
	if k := noteCall(t, f, "PUT", "/api/sources/"+id+"/keep", `{"keep":true}`, http.StatusOK); k["keep"] != true {
		t.Errorf("keep: %v", k)
	}
	noteCall(t, f, "PUT", "/api/sources/settings", `{"forget_days":90}`, http.StatusOK)
	noteCall(t, f, "PUT", "/api/sources/settings", `{"forget_days":7}`, http.StatusBadRequest)
	if s := noteCall(t, f, "GET", "/api/sources/settings", "", http.StatusOK); s["forget_days"].(float64) != 90 {
		t.Errorf("settings: %v", s)
	}
	noteCall(t, f, "DELETE", "/api/sources/"+id, "", http.StatusNoContent)
	noteCall(t, f, "GET", "/api/sources/"+id, "", http.StatusNotFound)
	noteCall(t, f, "DELETE", "/api/sources/"+id, "", http.StatusNotFound)
}

func TestSourceOriginalIsAlwaysADownload(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	body := "<script>alert(1)</script>"
	res := upload(t, f, "evil\"\r\nX-Injected: 1.html", body)
	if res.Code != http.StatusCreated {
		t.Fatalf("upload: %d %s", res.Code, res.Body)
	}
	srcs := noteCall(t, f, "GET", "/api/sources", "", http.StatusOK)["sources"].([]any)
	id := srcs[0].(map[string]any)["id"].(string)
	got := f.do(t, f.api("GET", "/api/sources/"+id+"/original", ""))
	h := got.Header()
	if got.Code != 200 || got.Body.String() != body || h.Get("Content-Type") != "application/octet-stream" ||
		!strings.HasPrefix(h.Get("Content-Disposition"), "attachment") || h.Get("X-Injected") != "" ||
		h.Get("X-Content-Type-Options") != "nosniff" {
		t.Errorf("original: %d %v", got.Code, h)
	}
	if strings.ContainsAny(h.Get("Content-Disposition"), "\r\n") {
		t.Error("header injection through the file name")
	}
}

func TestSourceUploadRefusals(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	noteCall(t, f, "POST", "/api/sources?name=a.md", `{"x":1}`, http.StatusUnsupportedMediaType)
	if res := upload(t, f, "..", "x"); res.Code != http.StatusBadRequest {
		t.Errorf("bad name: %d", res.Code)
	}
	if res := upload(t, f, "", "x"); res.Code != http.StatusBadRequest {
		t.Errorf("no name: %d", res.Code)
	}
	for _, id := range []string{"zzzz", "..%2fx", strings.Repeat("0", 32)} {
		noteCall(t, f, "GET", "/api/sources/"+id, "", http.StatusNotFound)
		noteCall(t, f, "DELETE", "/api/sources/"+id, "", http.StatusNotFound)
	}
}

func TestSourceDeleteLeavesNothingOnDisk(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	upload(t, f, "secret.md", "UNIQUE-MARKER-77")
	srcs := noteCall(t, f, "GET", "/api/sources", "", http.StatusOK)["sources"].([]any)
	noteCall(t, f, "DELETE", "/api/sources/"+srcs[0].(map[string]any)["id"].(string), "", http.StatusNoContent)
	_ = filepath.WalkDir(f.filesDir, func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			if b, _ := os.ReadFile(p); strings.Contains(string(b), "UNIQUE-MARKER-77") || strings.Contains(string(b), "secret.md") {
				t.Errorf("content left in %s", p)
			}
		}
		return nil
	})
}

func TestSourceRoutesNeedEveryCheck(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	id := strings.Repeat("a", 32)
	routes := []struct{ method, path, body string }{
		{"GET", "/api/sources", ""}, {"POST", "/api/sources?name=a.md", ""}, {"GET", "/api/sources/" + id, ""},
		{"DELETE", "/api/sources/" + id, ""}, {"GET", "/api/sources/" + id + "/text", ""},
		{"GET", "/api/sources/" + id + "/original", ""}, {"PUT", "/api/sources/" + id + "/keep", `{"keep":true}`},
		{"GET", "/api/sources/settings", ""}, {"PUT", "/api/sources/settings", `{"forget_days":0}`},
	}
	for _, r := range routes {
		req := f.api(r.method, r.path, r.body)
		req.Header.Del("Cookie")
		if res := f.do(t, req); res.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without a session: %d", r.method, r.path, res.Code)
		}
		for name, change := range map[string]func(*http.Request){
			"foreign origin": func(q *http.Request) { q.Header.Set("Origin", "https://attacker.example") },
			"no app header":  func(q *http.Request) { q.Header.Del("X-Tona-App") },
			"cross-site":     func(q *http.Request) { q.Header.Set("Sec-Fetch-Site", "cross-site") },
			"wrong host":     func(q *http.Request) { q.Host = "attacker.example:8667" },
		} {
			req := f.api(r.method, r.path, r.body)
			change(req)
			if res := f.do(t, req); res.Code != http.StatusForbidden {
				t.Errorf("%s %s, %s: %d", r.method, r.path, name, res.Code)
			}
		}
	}
}
