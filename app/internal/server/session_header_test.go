// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/todos"
)

func TestAppRoutesSendDistinctSessionHeaders(t *testing.T) {
	var mu sync.Mutex
	var sessions []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/chat/completions" {
			mu.Lock()
			sessions = append(sessions, r.Header.Get("X-Tona-Session"))
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n")
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	f, ts, _ := newTodoFixture(t, srv.URL)
	c := createChat(t, f)
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+c.ID+"/messages", `{"content":"Hi"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("chat send = %d: %s", res.Code, res.Body.String())
	}

	resNotes := f.do(t, f.api(http.MethodPost, "/api/notes/chat", `{"page":"Work/Plan","content":"Hi"}`))
	if resNotes.Code != http.StatusOK {
		t.Fatalf("notes chat = %d: %s", resNotes.Code, resNotes.Body.String())
	}

	resTodoList := f.do(t, f.api(http.MethodPost, "/api/todos/ask", `{"view":"today","content":"Hi"}`))
	if resTodoList.Code != http.StatusOK {
		t.Fatalf("todos ask = %d: %s", resTodoList.Code, resTodoList.Body.String())
	}

	item, err := ts.Create(todos.CreateInput{Title: "Review invoices"})
	if err != nil {
		t.Fatal(err)
	}
	resTodoItem := f.do(t, f.api(http.MethodPost, "/api/todos/"+item.ID+"/ask", `{"content":"Hi"}`))
	if resTodoItem.Code != http.StatusOK {
		t.Fatalf("todo item ask = %d: %s", resTodoItem.Code, resTodoItem.Body.String())
	}

	mu.Lock()
	got := append([]string(nil), sessions...)
	mu.Unlock()
	if len(got) < 4 {
		t.Fatalf("expected >= 4 engine calls, got %v", got)
	}
	if got[0] != "tona-chat-"+c.ID {
		t.Errorf("main chat X-Tona-Session = %q, want %q", got[0], "tona-chat-"+c.ID)
	}
	if !strings.HasPrefix(got[1], "tona-notes-") {
		t.Errorf("notes chat X-Tona-Session = %q, want prefix tona-notes-", got[1])
	}
	if got[2] != "tona-todos-list" {
		t.Errorf("todos ask X-Tona-Session = %q, want tona-todos-list", got[2])
	}
	if got[3] != "tona-todos-"+item.ID {
		t.Errorf("todo item ask X-Tona-Session = %q, want %q", got[3], "tona-todos-"+item.ID)
	}
}
