// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func newChat(t *testing.T, f *fixture) string {
	t.Helper()
	return createChat(t, f).ID
}

func TestCanvasFlowOverHTTP(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	chat := newChat(t, f)
	base := "/api/chats/" + chat + "/canvas"
	a := noteCall(t, f, "POST", base, `{"type":"text","title":"Notes","content":{"text":"one"}}`, http.StatusCreated)
	b := noteCall(t, f, "POST", base, `{"type":"table","title":"Table","content":{"columns":["A"],"rows":[["1"]]}}`, http.StatusCreated)
	if a["by"] != "you" || a["rev"].(float64) != 1 {
		t.Errorf("widget: %v", a)
	}
	list := noteCall(t, f, "GET", base, "", http.StatusOK)
	if len(list["widgets"].([]any)) != 2 || list["widgets"].([]any)[0].(map[string]any)["versions"] != nil {
		t.Errorf("list: %v", list)
	}
	id := a["id"].(string)
	e := noteCall(t, f, "PUT", base+"/"+id, `{"title":"Notes 2","content":{"text":"two"},"rev":1}`, http.StatusOK)
	if e["rev"].(float64) != 2 || e["content"].(map[string]any)["text"] != "two" {
		t.Errorf("edit: %v", e)
	}
	noteCall(t, f, "PUT", base+"/"+id, `{"content":{"text":"stale"},"rev":1}`, http.StatusConflict)
	noteCall(t, f, "POST", base+"/"+b["id"].(string)+"/move", `{"to":0}`, http.StatusNoContent)
	if l := noteCall(t, f, "GET", base, "", http.StatusOK)["widgets"].([]any); l[0].(map[string]any)["type"] != "table" {
		t.Errorf("move: %v", l)
	}
	vs := noteCall(t, f, "GET", base+"/"+id+"/versions", "", http.StatusOK)["versions"].([]any)
	if len(vs) != 2 {
		t.Fatalf("versions: %v", vs)
	}
	first := vs[1].(map[string]any)["id"].(string)
	r := noteCall(t, f, "POST", base+"/"+id+"/restore", `{"version":"`+first+`"}`, http.StatusOK)
	if r["content"].(map[string]any)["text"] != "one" {
		t.Errorf("restore: %v", r)
	}
	noteCall(t, f, "DELETE", base+"/"+id, "", http.StatusNoContent)
	gone := noteCall(t, f, "GET", base, "", http.StatusOK)
	if len(gone["widgets"].([]any)) != 1 || len(gone["deleted"].([]any)) != 1 {
		t.Errorf("after delete: %v", gone)
	}
	noteCall(t, f, "POST", base+"/"+id+"/undelete", `{}`, http.StatusOK)
	noteCall(t, f, "POST", base, `{"type":"text","title":"","content":{"text":"x"}}`, http.StatusBadRequest)
	noteCall(t, f, "POST", base, `{"type":"image","title":"x","content":{"source":"0123456789abcdef0123456789abcdef"}}`, http.StatusBadRequest)
	noteCall(t, f, "POST", base, `{"type":"text","title":"x","content":{"text":"x"},"by":"model"}`, http.StatusBadRequest) // the browser cannot claim to be the model
	noteCall(t, f, "PUT", base+"/zzzz", `{"title":"x"}`, http.StatusNotFound)
	// Deleting the chat takes its canvas along.
	noteCall(t, f, "DELETE", "/api/chats/"+chat, "", http.StatusNoContent)
	noteCall(t, f, "GET", base, "", http.StatusNotFound)
}

func TestCanvasNeedsAChatAndAGoodID(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	for _, id := range []string{"nope", strings.Repeat("0", 32), "..%2f..%2fx"} {
		noteCall(t, f, "GET", "/api/chats/"+id+"/canvas", "", http.StatusNotFound)
		noteCall(t, f, "POST", "/api/chats/"+id+"/canvas", `{"type":"text","title":"x","content":{"text":"x"}}`, http.StatusNotFound)
	}
}

func uploadFile(t *testing.T, f *fixture, name, body string) string {
	t.Helper()
	res := upload(t, f, name, body)
	if res.Code != http.StatusCreated {
		t.Fatalf("upload %s: %d %s", name, res.Code, res.Body)
	}
	return strings.Split(strings.Split(res.Body.String(), `"id":"`)[1], `"`)[0]
}

func TestImageAndAudioWidgetsComeFromSources(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	chat := newChat(t, f)
	base := "/api/chats/" + chat + "/canvas"
	audio := uploadFile(t, f, "talk.m4a", "audio-bytes")
	img := uploadFile(t, f, "board.png", "png-bytes")
	text := uploadFile(t, f, "notes.md", "text")
	noteCall(t, f, "POST", base, `{"type":"audio","title":"Talk","content":{"source":"`+audio+`"}}`, http.StatusCreated)
	noteCall(t, f, "POST", base, `{"type":"image","title":"Board","content":{"source":"`+img+`"}}`, http.StatusCreated)
	noteCall(t, f, "POST", base, `{"type":"image","title":"Wrong kind","content":{"source":"`+audio+`"}}`, http.StatusBadRequest)
	noteCall(t, f, "POST", base, `{"type":"audio","title":"Text","content":{"source":"`+text+`"}}`, http.StatusBadRequest)
	// The player reads the file through /media with ranges; the type comes from the name, never from the content.
	res := f.do(t, f.api("GET", "/media/"+audio, ""))
	h := res.Header()
	if res.Code != 200 || h.Get("Content-Type") != "audio/mp4" || res.Body.String() != "audio-bytes" ||
		h.Get("X-Content-Type-Options") != "nosniff" || !strings.Contains(h.Get("Content-Security-Policy"), "sandbox") {
		t.Errorf("media: %d %v", res.Code, h)
	}
	req := f.api("GET", "/media/"+audio, "")
	req.Header.Set("Range", "bytes=2-5")
	if part := f.do(t, req); part.Code != http.StatusPartialContent || part.Body.String() != "dio-" {
		t.Errorf("range: %d %q", part.Code, part.Body)
	}
	if res := f.do(t, f.api("GET", "/media/"+text, "")); res.Code != http.StatusUnsupportedMediaType {
		t.Errorf("a text source is not media: %d", res.Code)
	}
	svg := uploadFile(t, f, "x.svg", "<svg onload=alert(1)/>")
	if res := f.do(t, f.api("GET", "/media/"+svg, "")); res.Code != http.StatusUnsupportedMediaType {
		t.Errorf("svg must never be served inline: %d", res.Code)
	}
	if res := f.do(t, f.api("GET", "/media/zzzz", "")); res.Code != http.StatusNotFound {
		t.Errorf("bad id: %d", res.Code)
	}
	// Another site cannot embed it, and a visit without the session gets nothing.
	cross := f.api("GET", "/media/"+audio, "")
	cross.Header.Set("Sec-Fetch-Site", "cross-site")
	if res := f.do(t, cross); res.Code != http.StatusForbidden {
		t.Errorf("cross-site embed: %d", res.Code)
	}
	anon := httptest.NewRequest("GET", "http://"+testHost+"/media/"+audio, nil)
	anon.Host = testHost
	if res := f.do(t, anon); res.Code != http.StatusUnauthorized {
		t.Errorf("no session: %d", res.Code)
	}
}

func TestCanvasRoutesNeedEveryCheck(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	chat := newChat(t, f)
	base := "/api/chats/" + chat + "/canvas"
	wgt := "0123456789abcdef"
	routes := []struct{ method, path, body string }{
		{"GET", base, ""}, {"POST", base, `{"type":"text","title":"x","content":{"text":"x"}}`},
		{"PUT", base + "/" + wgt, `{"title":"x"}`}, {"DELETE", base + "/" + wgt, ""},
		{"POST", base + "/" + wgt + "/move", `{"to":0}`}, {"POST", base + "/" + wgt + "/undelete", `{}`},
		{"GET", base + "/" + wgt + "/versions", ""}, {"POST", base + "/" + wgt + "/restore", `{"version":"x"}`},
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
