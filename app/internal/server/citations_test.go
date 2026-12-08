// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

func newCitationFakeEngine(t *testing.T) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		w.Header().Set("Content-Type", "text/event-stream")
		if len(req.Messages) > 0 && req.Messages[len(req.Messages)-1].Role == "tool" {
			_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"EC2 total checked.\"}}]}\n\ndata: [DONE]\n\n"))
			return
		}
		args := `{"mode":"aggregate","table":"line_items","group_by":"service","metric":"sum","filters":{"service":"EC2"}}`
		call, _ := json.Marshal(map[string]any{
			"choices": []map[string]any{{
				"delta": map[string]any{
					"tool_calls": []map[string]any{{
						"index": 0, "id": "call_doc", "type": "function",
						"function": map[string]string{"name": "query_documents", "arguments": args},
					}},
				},
			}},
		})
		_, _ = w.Write([]byte("data: " + string(call) + "\n\ndata: [DONE]\n\n"))
	}))
}

func newCitationServerFixture(t *testing.T) (*fixture, *documents.Store) {
	t.Helper()
	base := t.TempDir()
	chatStore, err := chats.Open(filepath.Join(base, "chats"))
	if err != nil {
		t.Fatal(err)
	}
	docStore, err := documents.Open(filepath.Join(base, "docs"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = docStore.Close() })
	srcStore, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	cvStore, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	fake := newCitationFakeEngine(t)
	t.Cleanup(fake.Close)
	eng, err := engine.New(fake.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	h := New(Config{
		Port:      testPort,
		Token:     testToken,
		Engine:    eng,
		Chats:     chatStore,
		Documents: docStore,
		Sources:   srcStore,
		Canvas:    cvStore,
		ChatAgent: &agent.ChatRunner{Engine: eng, Canvas: cvStore, Sources: srcStore, Documents: docStore},
	})
	f := &fixture{h: h, store: chatStore}
	f.login(t)
	return f, docStore
}

func parseSSEDoneMessage(t *testing.T, body string) chats.Message {
	t.Helper()
	for _, block := range strings.Split(body, "\n\n") {
		if payload, ok := strings.CutPrefix(block, "event: done\ndata: "); ok {
			var msg chats.Message
			if err := json.Unmarshal([]byte(payload), &msg); err != nil {
				t.Fatalf("decode done event: %v (%s)", err, payload)
			}
			return msg
		}
	}
	t.Fatalf("missing done SSE event in body: %s", body)
	return chats.Message{}
}

func TestStreamEmitsAndPersistsCitationsWithLocalScopeGuard(t *testing.T) {
	f, docStore := newCitationServerFixture(t)
	sharedCSV := "Service,Region,CostType,Amount,Currency,Date\nEC2,eu-central-1,Compute,88.50,EUR,2025-05-01\n"
	sharedDoc, err := docStore.Ingest(context.Background(), "cloud-may.csv", []byte(sharedCSV), nil)
	if err != nil {
		t.Fatal(err)
	}
	privateCSV := "Service,Region,CostType,Amount,Currency,Date\nEC2,eu-central-1,Compute,999.00,EUR,2025-05-02\n"
	privateDoc, err := docStore.Ingest(context.Background(), "private-may.csv", []byte(privateCSV), nil)
	if err != nil {
		t.Fatal(err)
	}
	chatA, err := f.store.Create("Owner chat")
	if err != nil {
		t.Fatal(err)
	}
	chatB, err := f.store.Create("Other chat")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := docStore.SetScope(privateDoc.ID, documents.ScopeLocal, chatA.ID); err != nil {
		t.Fatal(err)
	}

	// Chat B must see only sharedDoc in both SSE done event and persisted chat message, never chat A's local doc.
	res := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatB.ID+"/messages", `{"content":"Sum EC2 costs"}`))
	if res.Code != http.StatusOK {
		t.Fatalf("status %d: %s", res.Code, res.Body.String())
	}
	doneMsg := parseSSEDoneMessage(t, res.Body.String())
	if len(doneMsg.Citations) != 1 || doneMsg.Citations[0].ID != sharedDoc.ID || doneMsg.Citations[0].Kind != "document" || doneMsg.Citations[0].Page != 1 {
		t.Fatalf("SSE done citations mismatch: %+v (want only %s)", doneMsg.Citations, sharedDoc.ID)
	}
	persisted, err := f.store.Get(chatB.ID)
	if err != nil {
		t.Fatal(err)
	}
	last := persisted.Messages[len(persisted.Messages)-1]
	if len(last.Citations) != 1 || last.Citations[0].ID != sharedDoc.ID {
		t.Fatalf("persisted citations mismatch: %+v", last.Citations)
	}
}
