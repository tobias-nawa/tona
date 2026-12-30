// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package engine

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func forgetServer(t *testing.T, status int, calls *[]map[string]any) *Client {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/admin/forget" || r.Method != http.MethodPost {
			t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		*calls = append(*calls, body)
		w.WriteHeader(status)
		if status == http.StatusOK {
			_, _ = w.Write([]byte(`{"files":2,"stash":1,"bytes":4096,"lookback":1,"memory":3,"memory_kept":2}`))
		} else {
			_, _ = w.Write([]byte(`{"error":{"code":"busy","message":"the server is loading or stopping, try again"}}`))
		}
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestForgetSendsTheSessionNameAndReadsTheCounts(t *testing.T) {
	var calls []map[string]any
	c := forgetServer(t, http.StatusOK, &calls)
	r, err := c.Forget(context.Background(), ChatSessionName("abc"), false)
	if err != nil || r.Files != 2 || r.Memory != 3 || r.MemoryKept != 2 || r.Bytes != 4096 {
		t.Fatalf("result %+v err %v", r, err)
	}
	if calls[0]["session"] != "tona-chat-abc" || calls[0]["all"] != nil {
		t.Fatalf("body %v", calls[0])
	}
	if _, err := c.Forget(context.Background(), "", true); err != nil || calls[1]["all"] != true || calls[1]["session"] != nil {
		t.Fatalf("all: %v %v", calls[1], err)
	}
}

func TestChatHeaderIsSentWithoutASessionID(t *testing.T) {
	var got http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer srv.Close()
	c, _ := New(srv.URL, "")
	// A local chat suppresses the session ID but still names its chat
	ctx := WithChatID(WithoutSessionID(context.Background()), "c1")
	_, _ = c.Complete(ctx, []Message{{Role: "user", Content: "hi"}})
	if got.Get("X-Tona-Chat") != "tona-chat-c1" || got.Get("X-Tona-Session") != "" {
		t.Fatalf("headers %v", got)
	}
}

func TestQueueKeepsWishesUntilTheEngineAnswers(t *testing.T) {
	q := NewForgetQueue(filepath.Join(t.TempDir(), "pending.json"))
	if err := q.Add("tona-chat-a"); err != nil {
		t.Fatal(err)
	}
	_ = q.Add("tona-chat-a")
	_ = q.Add("tona-chat-b")
	if q.Pending() != 2 {
		t.Fatalf("pending %d", q.Pending())
	}
	if fi, err := os.Stat(q.path); err != nil || (runtime.GOOS != "windows" && fi.Mode().Perm() != 0o600) {
		t.Fatalf("file %v %v", fi, err)
	}
	var calls []map[string]any
	busy := forgetServer(t, http.StatusServiceUnavailable, &calls)
	if _, err := q.Flush(context.Background(), busy); err == nil || q.Pending() != 2 {
		t.Fatalf("a busy engine keeps both wishes: %v pending %d", err, q.Pending())
	}
	ok := forgetServer(t, http.StatusOK, &calls)
	sum, err := q.Flush(context.Background(), ok)
	if err != nil || q.Pending() != 0 || sum.Files != 4 {
		t.Fatalf("flush: %+v %v pending %d", sum, err, q.Pending())
	}
	if _, err := os.Stat(q.path); !os.IsNotExist(err) {
		t.Fatalf("the file is gone when nothing waits: %v", err)
	}
	// "All" covers the single wishes
	_ = q.Add("tona-chat-c")
	_ = q.AddAll()
	if q.Pending() != 1 {
		t.Fatalf("all replaces single wishes: %d", q.Pending())
	}
}

func TestQueueFlushDoesNotDropConcurrentAddAll(t *testing.T) {
	q := NewForgetQueue(filepath.Join(t.TempDir(), "pending.json"))
	if err := q.AddAll(); err != nil {
		t.Fatal(err)
	}
	entered := make(chan struct{})
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-entered:
		default:
			close(entered)
			<-release
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{}`))
	}))
	t.Cleanup(srv.Close)
	c, err := New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() {
		_, ferr := q.Flush(context.Background(), c)
		done <- ferr
	}()
	<-entered
	if err := q.AddAll(); err != nil {
		t.Fatal(err)
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if q.Pending() != 1 {
		t.Fatalf("concurrent AddAll must remain pending, got %d", q.Pending())
	}
}

func TestQueuePreservesCorruptFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "pending.json")
	for _, raw := range []string{`{broken`, `{"version":2,"all":true}`} {
		if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
			t.Fatal(err)
		}
		q := NewForgetQueue(path)
		if err := q.Add("tona-chat-x"); err == nil {
			t.Fatalf("expected error for %q", raw)
		}
		if got := q.Pending(); got != 0 {
			t.Fatalf("expected pending 0 for %q, got %d", raw, got)
		}
		if _, err := q.Flush(context.Background(), nil); err == nil {
			t.Fatalf("expected flush error for %q", raw)
		}
		after, err := os.ReadFile(path)
		if err != nil || string(after) != raw {
			t.Fatalf("corrupt file changed: %q err=%v", string(after), err)
		}
	}
}
