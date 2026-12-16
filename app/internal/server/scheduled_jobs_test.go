// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"bufio"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"testing/fstest"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type schedScriptEngine struct {
	mu    sync.Mutex
	steps []string
	idx   int
	srv   *httptest.Server
}

func newSchedScriptEngine(t *testing.T, steps ...string) *schedScriptEngine {
	t.Helper()
	se := &schedScriptEngine{steps: steps}
	se.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		se.mu.Lock()
		step := "data: [DONE]\n\n"
		if se.idx < len(se.steps) {
			step = se.steps[se.idx]
			se.idx++
		}
		se.mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(step))
	}))
	t.Cleanup(se.srv.Close)
	return se
}

type schedRig struct {
	srv    *httptest.Server
	origin string
	cookie *http.Cookie
	chats  *chats.Store
	notes  *notes.Store
	sched  *schedule.Store
}

func newSchedRig(t *testing.T, steps ...string) *schedRig {
	t.Helper()
	base := t.TempDir()
	store, _ := chats.Open(filepath.Join(base, "chats"))
	pages, err := notes.Open(filepath.Join(base, "notes"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { pages.Close() })
	_, _ = pages.Create("", "Home", "# Home\n\nOriginal text.\n")
	files, _ := sources.Open(filepath.Join(base, "sources"))
	sheets, _ := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return false })
	sched, err := schedule.Open(filepath.Join(base, "scheduled.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sched.Close() })
	se := newSchedScriptEngine(t, steps...)
	eng, _ := engine.New(se.srv.URL, "")
	approvals := &schedule.Approvals{}
	exec := &schedule.Executor{Store: sched, Engine: eng, Notes: pages}
	srv := httptest.NewUnstartedServer(nil)
	u, _ := url.Parse("http://" + srv.Listener.Addr().String())
	port := u.Port()
	cfg := Config{
		Port: port, Token: testToken, Engine: eng, Chats: store, Notes: pages, Sources: files, Canvas: sheets,
		Schedule: sched, Clock: schedule.NewClock(sched, nil), ScheduleApprovals: approvals, JobExecutor: exec,
		ChatAgent: &agent.ChatRunner{
			Engine: eng, Canvas: sheets, Sources: files, Schedule: sched, ScheduleApprovals: approvals,
		},
		Web: fstest.MapFS{"index.html": {Data: []byte("<!doctype html>")}},
	}
	srv.Config.Handler = New(cfg)
	srv.Start()
	t.Cleanup(srv.Close)
	rig := &schedRig{srv: srv, origin: "http://127.0.0.1:" + port, chats: store, notes: pages, sched: sched}
	resp := rig.do(t, "POST", "/api/session", `{"token":"`+testToken+`"}`)
	resp.Body.Close()
	if cs := resp.Cookies(); len(cs) > 0 {
		rig.cookie = cs[0]
	}
	return rig
}

func (r *schedRig) do(t *testing.T, method, path, body string) *http.Response {
	t.Helper()
	var req *http.Request
	if body != "" {
		req, _ = http.NewRequest(method, r.origin+path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
	} else {
		req, _ = http.NewRequest(method, r.origin+path, nil)
	}
	req.Header.Set("Origin", r.origin)
	req.Header.Set("Sec-Fetch-Site", "same-origin")
	req.Header.Set("X-Tona-App", "1")
	if r.cookie != nil {
		req.AddCookie(r.cookie)
	}
	resp, err := r.srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func (r *schedRig) sendChat(t *testing.T, chatID, text string, onApproval func(schedule.ApprovalRequest)) []schedule.ApprovalRequest {
	t.Helper()
	resp := r.do(t, "POST", "/api/chats/"+chatID+"/messages", fmt.Sprintf(`{"content":%q}`, text))
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat send status: %d", resp.StatusCode)
	}
	var ev string
	var out []schedule.ApprovalRequest
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "event: ") {
			ev = strings.TrimPrefix(line, "event: ")
		} else if strings.HasPrefix(line, "data: ") && ev == "schedule_approval" {
			var req schedule.ApprovalRequest
			if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &req); err != nil {
				t.Fatal(err)
			}
			out = append(out, req)
			if onApproval != nil {
				onApproval(req)
			}
		}
	}
	return out
}

func schedToolSSE(id, name, args string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{
				"role": "assistant",
				"tool_calls": []map[string]any{{
					"index":    0,
					"id":       id,
					"type":     "function",
					"function": map[string]string{"name": name, "arguments": args},
				}},
			},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func schedTextSSE(text string) string {
	b, _ := json.Marshal(map[string]any{
		"choices": []map[string]any{{
			"delta": map[string]any{"role": "assistant", "content": text},
		}},
	})
	return fmt.Sprintf("data: %s\n\ndata: [DONE]\n\n", b)
}

func TestScheduleToolOneOffDirectAndDeniedApprovalLeavesZeroRows(t *testing.T) {
	rig := newSchedRig(t,
		schedToolSSE("c1", "schedule", `{"action":"add","title":"Call dentist","when":"tomorrow 9:00","kind":"reminder"}`),
		schedTextSSE("Reminder set."),
		schedToolSSE("c2", "schedule", `{"action":"add","title":"Weekly audit","when":"every Friday 8:00","kind":"agent","model":"Coder small","permissions":{"read_documents":true,"write_notes":true},"prompt":"Audit docs"}`),
		schedTextSSE("Declined."),
	)
	chat, _ := rig.chats.Create("Reminders")

	// 1. One-off user reminder creates directly with zero approval cards.
	approvals := rig.sendChat(t, chat.ID, "Remind me to call dentist", nil)
	if len(approvals) != 0 {
		t.Fatalf("one-off reminder should not ask for approval: %+v", approvals)
	}
	jobs, _ := rig.sched.List()
	if len(jobs) != 1 || jobs[0].Title != "Call dentist" {
		t.Fatalf("expected 1 direct reminder, got %+v", jobs)
	}

	// 2. Recurring agent job emits approval card; declining leaves ZERO new rows.
	approvals = rig.sendChat(t, chat.ID, "Set weekly audit", func(req schedule.ApprovalRequest) {
		r2 := rig.do(t, "POST", "/api/scheduled/approval", fmt.Sprintf(`{"id":%q,"allow":false}`, req.ID))
		r2.Body.Close()
		if r2.StatusCode != http.StatusNoContent {
			t.Fatalf("decline status: %d", r2.StatusCode)
		}
	})
	if len(approvals) != 1 || approvals[0].Items[0].Reads != "Documents only" || approvals[0].Items[0].Writes != "Notes" {
		t.Fatalf("unexpected approval card payload: %+v", approvals)
	}
	if jobsAfter, _ := rig.sched.List(); len(jobsAfter) != 1 {
		t.Fatalf("declined approval must leave zero new rows, got %+v", jobsAfter)
	}
}

func TestScheduleApprovalRunHistoryAndUndoAPI(t *testing.T) {
	rig := newSchedRig(t,
		schedToolSSE("c1", "schedule", `{"action":"add","title":"Weekly audit","when":"every Friday 8:00","kind":"agent","model":"Coder small","permissions":{"read_documents":true,"write_notes":true},"prompt":"Update Home"}`),
		schedTextSSE("Scheduled."),
		schedToolSSE("c2", "append_to_page", `{"path":"Home","text":"- Audited 2 invoices."}`),
		schedTextSSE("Audited 2 invoices."),
	)
	chat, _ := rig.chats.Create("Agent jobs")
	approvals := rig.sendChat(t, chat.ID, "Set weekly audit", func(req schedule.ApprovalRequest) {
		r2 := rig.do(t, "POST", "/api/scheduled/approval", fmt.Sprintf(`{"id":%q,"allow":true}`, req.ID))
		r2.Body.Close()
	})
	if len(approvals) != 1 {
		t.Fatalf("expected approval card, got %+v", approvals)
	}
	jobs, _ := rig.sched.List()
	if len(jobs) != 1 || jobs[0].Kind != schedule.KindAgent {
		t.Fatalf("expected 1 approved agent job, got %+v", jobs)
	}
	jobID := jobs[0].ID

	// Run on demand via HTTP API.
	runResp := rig.do(t, "POST", "/api/scheduled/"+jobID+"/run", `{}`)
	var runBody struct {
		Run runRecordDTO `json:"run"`
	}
	_ = json.NewDecoder(runResp.Body).Decode(&runBody)
	runResp.Body.Close()
	if runResp.StatusCode != http.StatusOK || !runBody.Run.CanUndo {
		t.Fatalf("run now: status=%d body=%+v", runResp.StatusCode, runBody)
	}
	if txt, _ := rig.notes.Text("Home"); !strings.Contains(txt, "Audited 2 invoices.") {
		t.Fatalf("Home not updated by job run: %q", txt)
	}

	// Verify GET /runs lists the run, then 1-click Undo restores Home cleanly.
	listResp := rig.do(t, "GET", "/api/scheduled/"+jobID+"/runs", "")
	var listBody struct {
		Runs           []runRecordDTO `json:"runs"`
		DailyRunsUsed  int            `json:"daily_runs_used"`
		DailyRunsLimit int            `json:"daily_runs_limit"`
	}
	_ = json.NewDecoder(listResp.Body).Decode(&listBody)
	listResp.Body.Close()
	if len(listBody.Runs) != 1 || listBody.DailyRunsUsed != 1 || listBody.DailyRunsLimit != schedule.MaxAgentRunsPerDay {
		t.Fatalf("runs list: %+v", listBody)
	}

	undoResp := rig.do(t, "POST", "/api/scheduled/"+jobID+"/runs/"+runBody.Run.RunID+"/undo", `{}`)
	undoResp.Body.Close()
	if undoResp.StatusCode != http.StatusOK {
		t.Fatalf("undo status: %d", undoResp.StatusCode)
	}
	if txt, _ := rig.notes.Text("Home"); txt != "# Home\n\nOriginal text.\n" {
		t.Fatalf("Home after API undo = %q, want exact original", txt)
	}
}

func TestScheduleApprovalRunHistoryAndUndoRefusedAfterUserEditAPI(t *testing.T) {
	rig := newSchedRig(t,
		schedToolSSE("c1", "schedule", `{"action":"add","title":"Weekly audit","when":"every Friday 8:00","kind":"agent","model":"Coder small","permissions":{"read_documents":true,"write_notes":true},"prompt":"Update Home"}`),
		schedTextSSE("Scheduled."),
		schedToolSSE("c2", "append_to_page", `{"path":"Home","text":"- Audited 2 invoices."}`),
		schedTextSSE("Audited 2 invoices."),
	)
	chat, _ := rig.chats.Create("Agent jobs")
	approvals := rig.sendChat(t, chat.ID, "Set weekly audit", func(req schedule.ApprovalRequest) {
		r2 := rig.do(t, "POST", "/api/scheduled/approval", fmt.Sprintf(`{"id":%q,"allow":true}`, req.ID))
		r2.Body.Close()
	})
	if len(approvals) != 1 {
		t.Fatalf("expected approval card, got %+v", approvals)
	}
	jobs, _ := rig.sched.List()
	if len(jobs) != 1 || jobs[0].Kind != schedule.KindAgent {
		t.Fatalf("expected 1 approved agent job, got %+v", jobs)
	}
	jobID := jobs[0].ID

	// Run on demand via HTTP API.
	runResp := rig.do(t, "POST", "/api/scheduled/"+jobID+"/run", `{}`)
	var runBody struct {
		Run runRecordDTO `json:"run"`
	}
	_ = json.NewDecoder(runResp.Body).Decode(&runBody)
	runResp.Body.Close()
	if runResp.StatusCode != http.StatusOK || !runBody.Run.CanUndo {
		t.Fatalf("run now: status=%d body=%+v", runResp.StatusCode, runBody)
	}
	if txt, _ := rig.notes.Text("Home"); !strings.Contains(txt, "Audited 2 invoices.") {
		t.Fatalf("Home not updated by job run: %q", txt)
	}

	// Verify GET /runs lists the run, then Undo is refused once the user edited the page.
	listResp := rig.do(t, "GET", "/api/scheduled/"+jobID+"/runs", "")
	var listBody struct {
		Runs           []runRecordDTO `json:"runs"`
		DailyRunsUsed  int            `json:"daily_runs_used"`
		DailyRunsLimit int            `json:"daily_runs_limit"`
	}
	_ = json.NewDecoder(listResp.Body).Decode(&listBody)
	listResp.Body.Close()
	if len(listBody.Runs) != 1 || listBody.DailyRunsUsed != 1 || listBody.DailyRunsLimit != schedule.MaxAgentRunsPerDay {
		t.Fatalf("runs list: %+v", listBody)
	}

	cur, err := rig.notes.Page("Home")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rig.notes.Save("Home", "# Home\n\nEdited after the run.\n", cur.Rev); err != nil {
		t.Fatal(err)
	}
	conflict := rig.do(t, "POST", "/api/scheduled/"+jobID+"/runs/"+runBody.Run.RunID+"/undo", `{}`)
	conflict.Body.Close()
	if conflict.StatusCode != http.StatusConflict {
		t.Fatalf("undo after user edit: status %d, want 409", conflict.StatusCode)
	}
	if txt, _ := rig.notes.Text("Home"); txt != "# Home\n\nEdited after the run.\n" {
		t.Fatalf("user edit lost by refused undo: %q", txt)
	}
}
