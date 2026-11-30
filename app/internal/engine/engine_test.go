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
