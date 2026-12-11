// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNewRefusesPlainHTTPBeyondLoopback(t *testing.T) {
	for _, ok := range []string{"http://127.0.0.1:8662", "http://localhost:8662", "http://[::1]:8662", "https://box.example:8443"} {
		if _, err := New(ok, ""); err != nil {
			t.Errorf("New(%q): %v", ok, err)
		}
	}
	bad := []string{
		"http://192.168.1.5:8662", "http://box.example:8662", "ftp://127.0.0.1", "http://user:pw@127.0.0.1:8662",
		"http://127.0.0.1:8662/v1", "http://127.0.0.1:8662/?x=1", "127.0.0.1:8662", "https://",
	}
	for _, raw := range bad {
		if _, err := New(raw, ""); err == nil {
			t.Errorf("New(%q) accepted", raw)
		}
	}
}

func TestStreamReadsDeltasCommentsAndDone(t *testing.T) {
	body := ": parked\n\n" +
		"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\r\n\r\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n" +
		"event: x\nid: 3\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n" +
		"data: [DONE]\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"after done\"}}]}\n\n"
	s := newStream(io.NopCloser(strings.NewReader(body)))
	var got []Delta
	for {
		d, err := s.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, d)
	}
	want := []Delta{{Reasoning: "think"}, {Text: "Hel"}, {Text: "lo"}}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("delta %d: got %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestStreamErrors(t *testing.T) {
	cases := map[string]string{
		"engine error":  "data: {\"error\":{\"message\":\"out of memory\"}}\n\n",
		"bad json":      "data: {nope\n\n",
		"cut short":     "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
		"line too long": "data: \"" + strings.Repeat("x", maxLine+10) + "\"\n\n",
	}
	for name, body := range cases {
		s := newStream(io.NopCloser(strings.NewReader(body)))
		var err error
		for err == nil {
			_, err = s.Next()
		}
		if errors.Is(err, io.EOF) {
			t.Errorf("%s: ended cleanly, want an error", name)
		}
	}
}

func TestChatSendsKeyAndHistory(t *testing.T) {
	var auth, sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	c, err := New(srv.URL, "secret-key")
	if err != nil {
		t.Fatal(err)
	}
	s, err := c.Chat(context.Background(), []Message{{Role: "user", Content: "hello"}})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	d, err := s.Next()
	if err != nil || d.Text != "hi" {
		t.Fatalf("got %+v, %v", d, err)
	}
	if auth != "Bearer secret-key" {
		t.Errorf("Authorization = %q", auth)
	}
	if !strings.Contains(sent, `"stream":true`) || !strings.Contains(sent, `"content":"hello"`) {
		t.Errorf("request body %s", sent)
	}
}

func TestChatErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, `{"status":"loading","error":{"message":"tona-server is still loading the model"}}`)
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	_, err := c.Chat(context.Background(), nil)
	var he *HTTPError
	if !errors.As(err, &he) || !he.Loading() || he.Message != "tona-server is still loading the model" {
		t.Errorf("loading engine: %v", err)
	}
	if st := c.Health(context.Background()); !st.Running || !st.Loading {
		t.Errorf("Health of a loading engine: %+v", st)
	}

	down, _ := New("http://127.0.0.1:"+freePort(t), "")
	if _, err := down.Chat(context.Background(), nil); !errors.Is(err, ErrNotRunning) {
		t.Errorf("stopped engine: %v", err)
	}
	if st := down.Health(context.Background()); st.Running {
		t.Errorf("Health of a stopped engine: %+v", st)
	}
}

func TestHealthReadsContext(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"status":"ok","n_ctx":32768}`)
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	if st := c.Health(context.Background()); !st.Running || st.Context != 32768 {
		t.Errorf("Health: %+v", st)
	}
}

func TestReadKeyFile(t *testing.T) {
	dir := t.TempDir()
	if k, err := ReadKeyFile(""); k != "" || err != nil {
		t.Errorf("empty path: %q, %v", k, err)
	}
	if err := os.WriteFile(filepath.Join(dir, "none"), []byte("should-not-read\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Chdir(dir)
	if k, err := ReadKeyFile("none"); k != "" || err != nil {
		t.Errorf("none sentinel read literal file: %q, %v", k, err)
	}
	if k, err := ReadKeyFile(filepath.Join(dir, "missing")); k != "" || err != nil {
		t.Errorf("missing file: %q, %v", k, err)
	}
	p := filepath.Join(dir, "api-key")
	if err := os.WriteFile(p, []byte("abc123\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if k, err := ReadKeyFile(p); k != "abc123" || err != nil {
		t.Errorf("key file: %q, %v", k, err)
	}
}

// freePort returns a port that nothing listens on right now.
func freePort(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	ln.Close()
	return port
}

func TestStreamCollectsFunctionCalls(t *testing.T) {
	body := "data: {\"choices\":[{\"delta\":{\"content\":\"Looking.\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"read_page\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"A\\\"}\"}}]}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"list_pages\",\"arguments\":\"{}\"}}]}}]}\n\ndata: [DONE]\n\n"
	s := newStream(io.NopCloser(strings.NewReader(body)))
	d, err := s.Next()
	if err != nil || d.Text != "Looking." {
		t.Fatalf("first delta: %+v %v", d, err)
	}
	if _, err := s.Next(); err != io.EOF {
		t.Fatalf("end: %v", err)
	}
	calls := s.Calls()
	if len(calls) != 2 || calls[0].ID != "c1" || calls[0].Function.Name != "read_page" || calls[0].Function.Arguments != `{"path":"A"}` ||
		calls[1].Function.Name != "list_pages" || calls[0].Type != "function" {
		t.Errorf("calls: %+v", calls)
	}
}

func TestStreamRefusesTooManyOrTooLargeCalls(t *testing.T) {
	many := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":99,\"id\":\"x\",\"function\":{\"name\":\"a\",\"arguments\":\"{}\"}}]}}]}\n\n"
	if _, err := newStream(io.NopCloser(strings.NewReader(many))).Next(); err == nil {
		t.Error("an index of 99 was accepted")
	}
	chunk := "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"x\",\"function\":{\"name\":\"a\",\"arguments\":\"" + strings.Repeat("a", 300<<10) + "\"}}]}}]}\n\n"
	s := newStream(io.NopCloser(strings.NewReader(chunk + chunk)))
	var err error
	for i := 0; i < 3 && err == nil; i++ {
		_, err = s.Next()
	}
	if err == nil {
		t.Error("an argument text over the limit was accepted")
	}
}

func TestChatToolsSendsTheFunctionList(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		got = string(b)
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	tools := []Tool{{Type: "function", Function: ToolDef{Name: "f", Description: "d", Parameters: []byte(`{"type":"object"}`)}}}
	s, err := c.ChatTools(context.Background(), []Message{{Role: "tool", Content: "r", ToolCallID: "c1"}}, tools)
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
	for _, want := range []string{`"tools":[{"type":"function","function":{"name":"f"`, `"tool_call_id":"c1"`} {
		if !strings.Contains(got, want) {
			t.Errorf("request lacks %s: %s", want, got)
		}
	}
	if s2, _ := c.Chat(context.Background(), nil); s2 != nil {
		s2.Close()
	}
	if strings.Contains(got, `"tools":null`) {
		t.Error("tools null")
	}
	if s3, err := c.WithModel("ornith-35b").Chat(context.Background(), nil); err != nil {
		t.Fatal(err)
	} else {
		s3.Close()
	}
	if !strings.Contains(got, `"model":"ornith-35b"`) {
		t.Errorf("request lacks model field: %s", got)
	}
}

func TestCompleteJSONSendsResponseFormatSchema(t *testing.T) {
	var sent string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"{\"doc_type\":\"Invoice\"}"}}]}`)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	schema := []byte(`{"type":"object","properties":{"doc_type":{"type":"string"}},"additionalProperties":false}`)
	got, err := c.CompleteJSON(context.Background(), []Message{{Role: "user", Content: "extract"}}, "document_fields", schema)
	if err != nil {
		t.Fatal(err)
	}
	if got != `{"doc_type":"Invoice"}` {
		t.Fatalf("got %q", got)
	}
	for _, want := range []string{`"stream":false`, `"temperature":0`, `"response_format":{"type":"json_schema"`, `"name":"document_fields"`, `"strict":true`} {
		if !strings.Contains(sent, want) {
			t.Errorf("request missing %s: %s", want, sent)
		}
	}
}

func TestSwitchModelCallsAdminSwitch(t *testing.T) {
	var gotPath, gotBody, gotAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotAuth = r.Header.Get("Authorization")
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		_, _ = io.WriteString(w, `{"status":"switched","model":"qwen4-35b-a3b","display_name":"Qwen4 35B","state":"loaded","n_ctx":131072,"loaded":true}`)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "secret-key")
	if err != nil {
		t.Fatal(err)
	}
	if err := c.SwitchModel(context.Background(), "qwen4-35b-a3b", true); err != nil {
		t.Fatal(err)
	}
	if gotPath != "/admin/switch" || gotAuth != "Bearer secret-key" ||
		!strings.Contains(gotBody, `"qwen4-35b-a3b"`) || !strings.Contains(gotBody, `"force":true`) {
		t.Fatalf("unexpected request: path=%q auth=%q body=%q", gotPath, gotAuth, gotBody)
	}
}

func TestStatusReadsLookbackEnabled(t *testing.T) {
	cases := []struct {
		name string
		body string
		want bool
	}{
		{"enabled", `{"ready":true,"n_ctx":32768,"lookback":{"mode":"auto","enabled":true}}`, true},
		{"disabled", `{"ready":true,"n_ctx":32768,"lookback":{"mode":"off","enabled":false}}`, false},
		{"absent", `{"ready":true,"n_ctx":32768}`, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()
			c, err := New(srv.URL, "")
			if err != nil {
				t.Fatal(err)
			}
			st := c.StatusInfo(context.Background())
			if !st.Running || st.LookbackEnabled != tc.want {
				t.Fatalf("StatusInfo(%s) = %+v, want LookbackEnabled=%v", tc.name, st, tc.want)
			}
		})
	}
}

func TestStatusReadsRealServerStatusShape(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/status" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, `{"ready":true,"model_id":"mini-ornith-random-weights","config":{"model":"mini-ornith.gguf","n_ctx":4096}}`)
	}))
	defer srv.Close()
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	st := c.StatusInfo(context.Background())
	if !st.Running || st.Loading || st.Model != "mini-ornith-random-weights" || st.Context != 4096 {
		t.Fatalf("StatusInfo = %+v, want running ready mini-ornith-random-weights n_ctx=4096", st)
	}
}

func TestWithSessionIDSendsHeader(t *testing.T) {
	var seen []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seen = append(seen, r.Header.Get("X-Tona-Session"))
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), `"stream":false`) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()

	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	chatCtx := WithSessionID(context.Background(), " tona-chat-abc123\r\n ")
	st, err := c.Chat(chatCtx, []Message{{Role: "user", Content: "hello"}})
	if err != nil {
		t.Fatal(err)
	}
	st.Close()

	compCtx := WithSessionID(context.Background(), "tona-doc-42")
	if _, err := c.Complete(compCtx, []Message{{Role: "user", Content: "extract"}}); err != nil {
		t.Fatal(err)
	}

	blankCtx := WithSessionID(context.Background(), "   ")
	st2, err := c.Chat(blankCtx, []Message{{Role: "user", Content: "no header"}})
	if err != nil {
		t.Fatal(err)
	}
	st2.Close()

	want := []string{"tona-chat-abc123", "tona-doc-42", ""}
	if len(seen) != len(want) {
		t.Fatalf("seen %v, want %v", seen, want)
	}
	for i := range want {
		if seen[i] != want[i] {
			t.Errorf("call %d X-Tona-Session = %q, want %q", i, seen[i], want[i])
		}
	}
}

func TestCodingActive409Envelopes(t *testing.T) {
	cases := []struct {
		name       string
		headerCode string
		body       string
		wantModel  string
		wantProj   string
		wantRetry  int64
	}{
		{
			name:       "openai_nested",
			headerCode: "coding_active",
			body:       `{"error":{"type":"conflict_error","code":"coding_active","message":"Coding agent is active.","details":{"coding_active":true,"coding_model":"coder-iq1_m","coding_project":"tona","retry_after_ms":12500}}}`,
			wantModel:  "coder-iq1_m",
			wantProj:   "tona",
			wantRetry:  12500,
		},
		{
			name:       "anthropic_nested",
			headerCode: "coding_active",
			body:       `{"type":"error","error":{"type":"conflict_error","code":"coding_active","message":"Coding agent is active.","details":{"coding_active":true,"coding_model":"inkling-2-mini","coding_project":"web","retry_after_ms":8000}}}`,
			wantModel:  "inkling-2-mini",
			wantProj:   "web",
			wantRetry:  8000,
		},
		{
			name:       "legacy_flat",
			headerCode: "",
			body:       `{"error":"coding_active","message":"Busy","coding_active":true,"coding_model":"coder","coding_project":"repo"}`,
			wantModel:  "coder",
			wantProj:   "repo",
			wantRetry:  0,
		},
		{
			name:       "header_only",
			headerCode: "coding_active",
			body:       `{"error":{"type":"conflict_error","message":"Busy"}}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				if tc.headerCode != "" {
					w.Header().Set("X-Tona-Error-Code", tc.headerCode)
				}
				w.WriteHeader(http.StatusConflict)
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()
			c, err := New(srv.URL, "")
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
			var ce *CodingActiveError
			if !errors.As(err, &ce) || !errors.Is(err, ErrCodingActive) {
				t.Fatalf("got %v, want CodingActiveError", err)
			}
			if ce.Model != tc.wantModel || ce.Project != tc.wantProj || ce.RetryAfterMS != tc.wantRetry {
				t.Fatalf("got %+v, want model=%q proj=%q retry=%d", ce, tc.wantModel, tc.wantProj, tc.wantRetry)
			}
		})
	}
}
