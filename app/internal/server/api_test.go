// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/chats"
)

const answerSSE = ": parked\n\n" +
	"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Let me think.\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n" +
	"data: {\"choices\":[{\"delta\":{\"content\":\" there.\"}}]}\n\n" +
	"data: [DONE]\n\n"

func createChat(t *testing.T, f *fixture) chats.Chat {
	t.Helper()
	res := f.do(t, f.api(http.MethodPost, "/api/chats", `{"title":""}`))
	if res.Code != http.StatusCreated {
		t.Fatalf("create: %d %s", res.Code, res.Body)
	}
	var c chats.Chat
	if err := json.Unmarshal(res.Body.Bytes(), &c); err != nil {
		t.Fatal(err)
	}
	return c
}

func TestChatStreamsAndStoresTheAnswer(t *testing.T) {
	fe := newFakeEngine(t, answerSSE)
	f := newFixture(t, fe.URL, "engine-key-123")
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"Say hello"}`))
	if res.Code != http.StatusOK || !strings.HasPrefix(res.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("send: %d %s", res.Code, res.Header().Get("Content-Type"))
	}
	out := res.Body.String()
	for _, want := range []string{
		"event: start\ndata: {\"id\":\"" + c.ID + "\",\"title\":\"Say hello\"",
		"event: delta\ndata: {\"reasoning\":\"Let me think.\",\"text\":\"\"}\n\n",
		"event: delta\ndata: {\"reasoning\":\"\",\"text\":\"Hello\"}\n\n",
		"event: done\ndata: {\"role\":\"assistant\",\"content\":\"Hello there.\",\"reasoning\":\"Let me think.\"",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("stream lacks %q:\n%s", want, out)
		}
	}
	if fe.auth != "Bearer engine-key-123" {
		t.Errorf("engine key not forwarded: %q", fe.auth)
	}
	if !strings.Contains(fe.body, `{"role":"user","content":"Say hello"}`) || !strings.Contains(fe.body, `"name":"add_table_widget"`) {
		t.Errorf("engine request: %s", fe.body)
	}
	got, _ := f.store.Get(c.ID)
	if len(got.Messages) != 2 || got.Messages[1].Content != "Hello there." || got.Messages[1].Stopped {
		t.Errorf("stored chat: %+v", got.Messages)
	}
	// The next turn carries the history, without the reasoning
	f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"Again"}`))
	if !strings.Contains(fe.body, `{"role":"assistant","content":"Hello there."},{"role":"user","content":"Again"}`) ||
		strings.Contains(fe.body, "Let me think") {
		t.Errorf("second request: %s", fe.body)
	}
}

func TestEngineDown(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:"+closedPort(t), "")
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hi"}`))
	var body map[string]string
	_ = json.Unmarshal(res.Body.Bytes(), &body)
	if res.Code != http.StatusServiceUnavailable || body["error"] != "engine_down" ||
		!strings.Contains(body["message"], "tona start") {
		t.Errorf("engine down: %d %v", res.Code, body)
	}
	got, _ := f.store.Get(c.ID)
	if len(got.Messages) != 0 {
		t.Errorf("nothing reached the model, the browser keeps the text in its input: %+v", got.Messages)
	}
	st := f.do(t, f.api(http.MethodGet, "/api/engine", ""))
	if !strings.Contains(st.Body.String(), `"running":false`) {
		t.Errorf("engine status: %s", st.Body)
	}
}

func TestEngineFailsMidAnswer(t *testing.T) {
	fe := newFakeEngine(t, "data: {\"choices\":[{\"delta\":{\"content\":\"Half\"}}]}\n\n"+
		"data: {\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\"}}\n\n")
	f := newFixture(t, fe.URL, "")
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"hi"}`))
	if !strings.Contains(res.Body.String(), "event: error\ndata: {\"error\":\"engine_error\"") {
		t.Errorf("no error event:\n%s", res.Body)
	}
	got, _ := f.store.Get(c.ID)
	if len(got.Messages) != 2 || got.Messages[1].Content != "Half" || !got.Messages[1].Stopped {
		t.Errorf("partial answer: %+v", got.Messages)
	}
}

func TestChatCRUD(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	c := createChat(t, f)
	if res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+c.ID, `{"title":"Month-end close"}`)); res.Code != http.StatusOK {
		t.Errorf("rename: %d %s", res.Code, res.Body)
	}
	if res := f.do(t, f.api(http.MethodPatch, "/api/chats/"+c.ID, `{"title":""}`)); res.Code != http.StatusBadRequest {
		t.Errorf("empty title: %d", res.Code)
	}
	list := f.do(t, f.api(http.MethodGet, "/api/chats", ""))
	if !strings.Contains(list.Body.String(), `"title":"Month-end close"`) {
		t.Errorf("list: %s", list.Body)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/chats/..%2f..%2fsecret", "")); res.Code != http.StatusNotFound {
		t.Errorf("traversal id: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"  "}`)); res.Code != http.StatusBadRequest {
		t.Errorf("empty message: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodDelete, "/api/chats/"+c.ID, "")); res.Code != http.StatusNoContent {
		t.Errorf("delete: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/chats/"+c.ID, "")); res.Code != http.StatusNotFound {
		t.Errorf("get after delete: %d", res.Code)
	}
	if res := f.do(t, f.api(http.MethodGet, "/api/nothing", "")); res.Code != http.StatusNotFound {
		t.Errorf("unknown route: %d", res.Code)
	}
}

func TestBodyLimit(t *testing.T) {
	f := newFixture(t, "http://127.0.0.1:1", "")
	c := createChat(t, f)
	big := `{"content":"` + strings.Repeat("a", maxBody) + `"}`
	if res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", big)); res.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("big body: %d", res.Code)
	}
}

func TestLoadToken(t *testing.T) {
	p := filepath.Join(t.TempDir(), "tona", "app-token")
	a, err := LoadToken(p, false)
	if err != nil || !tokenPattern.MatchString(a) {
		t.Fatalf("create: %q, %v", a, err)
	}
	if b, _ := LoadToken(p, false); b != a {
		t.Error("token changed between starts")
	}
	if c, _ := LoadToken(p, true); c == a {
		t.Error("--new-token kept the token")
	}
	if runtime.GOOS == "windows" {
		return
	}
	if info, _ := os.Stat(p); info.Mode().Perm() != 0o600 {
		t.Errorf("token file mode %o", info.Mode().Perm())
	}
	if err := os.Chmod(p, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadToken(p, false); err == nil {
		t.Error("readable token file accepted")
	}
}

func TestStreamPlainClipsReasoningAndContentToBudget(t *testing.T) {
	reasoning := strings.Repeat("\u00e4", (200<<10)/2)
	content := strings.Repeat("€", (100<<10)/3)
	rDelta, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"reasoning_content": reasoning}}}})
	cDelta, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]string{"content": content}}}})
	sse := "data: " + string(rDelta) + "\n\ndata: " + string(cDelta) + "\n\ndata: [DONE]\n\n"

	fe := newFakeEngine(t, sse)
	f := newFixture(t, fe.URL, "")
	f.cfg.ChatAgent = nil
	f.h = New(f.cfg)
	f.login(t)

	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"explain"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("send: %d %s", res.Code, res.Body.String())
	}
	if strings.Contains(res.Body.String(), "event: error") || !strings.Contains(res.Body.String(), "event: done") {
		t.Fatalf("expected done without store error, got tail=%q", res.Body.String()[max(0, res.Body.Len()-200):])
	}
	got, err := f.store.Get(c.ID)
	if err != nil || len(got.Messages) != 2 {
		t.Fatalf("stored chat: len=%d err=%v", len(got.Messages), err)
	}
	ans := got.Messages[1]
	if !ans.Stopped || !utf8.ValidString(ans.Content) || !utf8.ValidString(ans.Reasoning) {
		t.Fatalf("stored answer invalid: stopped=%v validContent=%v validReasoning=%v",
			ans.Stopped, utf8.ValidString(ans.Content), utf8.ValidString(ans.Reasoning))
	}
	if ans.Content != content || len(ans.Content)+len(ans.Reasoning) > chats.MaxContent {
		t.Fatalf("unexpected stored sizes: content=%d reasoning=%d limit=%d", len(ans.Content), len(ans.Reasoning), chats.MaxContent)
	}
}

func TestImageForModelWithoutVisionHasItsOwnCode(t *testing.T) {
	eng := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = io.WriteString(w, `{"status":"ok","n_ctx":4096}`)
			return
		}
		w.WriteHeader(http.StatusBadRequest)
		_, _ = io.WriteString(w, `{"error":{"message":"this model cannot read images: it has no vision tower loaded"}}`)
	}))
	defer eng.Close()
	f := newFixture(t, eng.URL, "")
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"what is this?"}`))
	var body map[string]string
	_ = json.Unmarshal(res.Body.Bytes(), &body)
	if res.Code != http.StatusBadRequest || body["error"] != "no_vision" || strings.Contains(body["message"], "tower") {
		t.Errorf("no vision: %d %v", res.Code, body)
	}
}
