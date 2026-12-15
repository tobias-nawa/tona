// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package schedule

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/engine"
)

type capturedChatReq struct {
	method string
	path   string
	body   map[string]any
}

func newModelCaptureEngine(t *testing.T, steps ...string) (*engine.Client, func() []capturedChatReq) {
	t.Helper()
	var (
		mu   sync.Mutex
		idx  int
		reqs []capturedChatReq
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, "invalid json", http.StatusBadRequest)
			return
		}
		mu.Lock()
		reqs = append(reqs, capturedChatReq{method: r.Method, path: r.URL.Path, body: body})
		step := "data: [DONE]\n\n"
		if idx < len(steps) {
			step = steps[idx]
			idx++
		}
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(step))
	}))
	t.Cleanup(srv.Close)
	eng, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	return eng, func() []capturedChatReq {
		mu.Lock()
		defer mu.Unlock()
		return append([]capturedChatReq(nil), reqs...)
	}
}

func TestExecutorForwardsConfiguredJobModel(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "# Home\n")
	eng, getReqs := newModelCaptureEngine(
		t,
		jobToolSSE("c1", "list_pages", `{}`),
		jobTextSSE("Checked notes with qwen35-coder."),
	)
	job, err := store.Create(CreateInput{
		Title:       "Code review digest",
		Kind:        KindAgent,
		Creator:     CreatorAgent,
		Model:       "qwen35-coder",
		DueAt:       time.Now().Add(time.Hour),
		RRule:       "FREQ=DAILY",
		Permissions: Permissions{ReadNotes: true},
	})
	if err != nil {
		t.Fatal(err)
	}

	exec := &Executor{Store: store, Engine: eng, Notes: pages}
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil || rec.Status != "ok" {
		t.Fatalf("RunJob: rec=%+v err=%v", rec, err)
	}
	if rec.Model != "qwen35-coder" {
		t.Fatalf("RunRecord.Model = %q, want %q", rec.Model, "qwen35-coder")
	}
	stored, err := store.GetRun(rec.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Model != "qwen35-coder" {
		t.Fatalf("schedule_runs.model = %q, want %q", stored.Model, "qwen35-coder")
	}

	reqs := getReqs()
	if len(reqs) != 2 {
		t.Fatalf("engine request count = %d, want 2", len(reqs))
	}
	for i, req := range reqs {
		if req.method != http.MethodPost || req.path != "/v1/chat/completions" {
			t.Fatalf("req[%d] = %s %s, want POST /v1/chat/completions", i, req.method, req.path)
		}
		got, ok := req.body["model"].(string)
		if !ok || got != "qwen35-coder" {
			t.Fatalf("req[%d] model = (%v, ok=%v), want %q", i, req.body["model"], ok, "qwen35-coder")
		}
	}
}

func TestExecutorOmitsModelWhenJobModelEmpty(t *testing.T) {
	store, pages := openTestScheduleAndNotes(t, "# Home\n")
	eng, getReqs := newModelCaptureEngine(t, jobTextSSE("Done with default model."))
	job, err := store.Create(CreateInput{
		Title:   "Default model check",
		Kind:    KindAgent,
		Creator: CreatorAgent,
		Model:   "",
		DueAt:   time.Now().Add(time.Hour),
		RRule:   "FREQ=DAILY",
	})
	if err != nil {
		t.Fatal(err)
	}

	exec := &Executor{Store: store, Engine: eng, Notes: pages}
	_, rec, err := exec.RunJob(context.Background(), job)
	if err != nil || rec.Status != "ok" {
		t.Fatalf("RunJob: rec=%+v err=%v", rec, err)
	}
	stored, err := store.GetRun(rec.RunID)
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	if stored.Model != "" {
		t.Fatalf("schedule_runs.model = %q, want empty", stored.Model)
	}

	reqs := getReqs()
	if len(reqs) != 1 {
		t.Fatalf("engine request count = %d, want 1", len(reqs))
	}
	if reqs[0].method != http.MethodPost || reqs[0].path != "/v1/chat/completions" {
		t.Fatalf("req[0] = %s %s, want POST /v1/chat/completions", reqs[0].method, reqs[0].path)
	}
	if val, present := reqs[0].body["model"]; present {
		t.Fatalf("req[0] unexpectedly included model=%v when job.Model is empty", val)
	}
}
