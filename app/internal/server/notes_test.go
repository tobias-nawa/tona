package server

import (
	"encoding/json"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func noteCall(t *testing.T, f *fixture, method, path, body string, want int) map[string]any {
	t.Helper()
	res := f.do(t, f.api(method, path, body))
	if res.Code != want {
		t.Fatalf("%s %s %s: %d %s, want %d", method, path, body, res.Code, res.Body, want)
	}
	var out map[string]any
	_ = json.Unmarshal(res.Body.Bytes(), &out)
	return out
}

func TestNotesFlowOverHTTP(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"Home","text":"[plan](Home/Plan.md)"}`, http.StatusCreated)
	pg := noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"Home","name":"Plan","text":"plan"}`, http.StatusCreated)
	rev := pg["rev"].(string)
	saved := noteCall(t, f, "PUT", "/api/notes/page", `{"path":"Home/Plan","text":"plan 2","rev":"`+rev+`"}`, http.StatusOK)
	noteCall(t, f, "PUT", "/api/notes/page", `{"path":"Home/Plan","text":"x","rev":"`+rev+`"}`, http.StatusConflict)
	if saved["text"] != "plan 2" {
		t.Errorf("saved: %v", saved)
	}
	got := noteCall(t, f, "GET", "/api/notes/page?path="+url.QueryEscape("Home/Plan"), "", http.StatusOK)
	if bl := got["backlinks"].([]any); len(bl) != 1 {
		t.Errorf("backlinks: %v", bl)
	}
	tree := noteCall(t, f, "GET", "/api/notes", "", http.StatusOK)
	if n := tree["tree"].([]any); len(n) != 1 {
		t.Errorf("tree: %v", tree)
	}
	vs := noteCall(t, f, "GET", "/api/notes/versions?path=Home%2FPlan", "", http.StatusOK)["versions"].([]any)
	if len(vs) != 2 {
		t.Fatalf("versions: %v", vs)
	}
	old := vs[1].(map[string]any)["id"].(string)
	if v := noteCall(t, f, "GET", "/api/notes/version?path=Home%2FPlan&id="+old, "", http.StatusOK); v["text"] != "plan" {
		t.Errorf("version: %v", v)
	}
	noteCall(t, f, "POST", "/api/notes/restore", `{"path":"Home/Plan","version":"`+old+`"}`, http.StatusOK)
	noteCall(t, f, "POST", "/api/notes/links", `{"path":"Home","text":"[a](Home/Plan.md)"}`, http.StatusOK)
	noteCall(t, f, "POST", "/api/notes/rename", `{"path":"Home/Plan","name":"Big"}`, http.StatusOK)
	noteCall(t, f, "POST", "/api/notes/move", `{"path":"Home/Big","parent":""}`, http.StatusOK)
	if p := noteCall(t, f, "GET", "/api/notes/page?path=Home", "", http.StatusOK); !strings.Contains(p["text"].(string), "(Big.md)") {
		t.Errorf("link not rewritten: %v", p["text"])
	}
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"Big","name":"Kid","text":""}`, http.StatusCreated)
	e := noteCall(t, f, "POST", "/api/notes/delete", `{"path":"Big","children":false}`, http.StatusConflict)
	if e["error"] != "has_children" || e["count"].(float64) != 1 {
		t.Errorf("delete answer: %v", e)
	}
	del := noteCall(t, f, "POST", "/api/notes/delete", `{"path":"Big","children":true}`, http.StatusOK)
	noteCall(t, f, "POST", "/api/notes/trash/restore", `{"entry":"`+del["id"].(string)+`"}`, http.StatusOK)
	if j := noteCall(t, f, "GET", "/api/notes/journal", "", http.StatusOK)["entries"].([]any); len(j) < 6 {
		t.Errorf("journal: %v", j)
	}
	noteCall(t, f, "POST", "/api/notes/undo", `{}`, http.StatusOK)
	noteCall(t, f, "POST", "/api/notes/trash/restore", `{"entry":"nope"}`, http.StatusNotFound)
}

func TestNotesRoutesNeedEveryCheck(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	routes := []struct{ method, path, body string }{
		{"GET", "/api/notes", ""}, {"GET", "/api/notes/page?path=A", ""}, {"POST", "/api/notes/pages", `{"parent":"","name":"A","text":""}`},
		{"PUT", "/api/notes/page", `{"path":"A","text":"","rev":""}`}, {"POST", "/api/notes/delete", `{"path":"A","children":true}`},
		{"POST", "/api/notes/undo", `{}`},
	}
	for _, r := range routes {
		// no session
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
		if r.method != "GET" {
			req := f.api(r.method, r.path, r.body)
			req.Header.Del("Origin")
			if res := f.do(t, req); res.Code != http.StatusForbidden {
				t.Errorf("%s %s without Origin: %d", r.method, r.path, res.Code)
			}
			req = f.api(r.method, r.path, r.body)
			req.Header.Set("Content-Type", "text/plain")
			if res := f.do(t, req); res.Code != http.StatusUnsupportedMediaType {
				t.Errorf("%s %s as text/plain: %d", r.method, r.path, res.Code)
			}
		}
	}
	tree := noteCall(t, f, "GET", "/api/notes", "", http.StatusOK)
	if tree["tree"] == nil || tree["skipped"] == nil || len(tree["tree"].([]any)) != 0 {
		t.Errorf("an empty tree is [] and no page was created by a refused request: %v", tree)
	}
}

func TestNotesRefuseBadPathsAndSizes(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	secret := filepath.Join(t.TempDir(), "secret.md")
	_ = os.WriteFile(secret, []byte("SECRET"), 0o600)
	for _, p := range []string{"../x", "..%2F..%2Fetc%2Fpasswd", "/etc/passwd", "A/../B", ".tona-history", "A%5CB", "a%00b", secret, "CON", ""} {
		for _, path := range []string{"/api/notes/page?path=", "/api/notes/versions?path="} {
			res := f.do(t, f.api("GET", path+p, ""))
			if res.Code != http.StatusBadRequest && res.Code != http.StatusNotFound {
				t.Errorf("%s%s: %d %s", path, p, res.Code, res.Body)
			}
		}
	}
	for _, name := range []string{"../x", "a/b", "..", "CON", "x.md", ".hidden", ""} {
		body, _ := json.Marshal(map[string]string{"parent": "", "name": name, "text": ""})
		noteCall(t, f, "POST", "/api/notes/pages", string(body), http.StatusBadRequest)
	}
	big, _ := json.Marshal(map[string]string{"parent": "", "name": "Big", "text": strings.Repeat("x", 256<<10+1)})
	noteCall(t, f, "POST", "/api/notes/pages", string(big), http.StatusRequestEntityTooLarge)
	huge := `{"parent":"","name":"Huge","text":"` + strings.Repeat("x", maxNoteBody) + `"}`
	noteCall(t, f, "POST", "/api/notes/pages", huge, http.StatusRequestEntityTooLarge)
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"A","text":"","extra":1}`, http.StatusBadRequest)
	noteCall(t, f, "POST", "/api/notes/pages", `{"parent":"","name":"A","text":"a\u0000b"}`, http.StatusBadRequest)
	noteCall(t, f, "GET", "/api/notes/version?path=A&id=..%2F..%2Fx", "", http.StatusNotFound)
	if tree := noteCall(t, f, "GET", "/api/notes", "", http.StatusOK); len(tree["tree"].([]any)) != 0 {
		t.Errorf("refused requests created pages: %v", tree)
	}
}
