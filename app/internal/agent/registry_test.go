// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/sources"
)

type customEchoHandler struct {
	name   string
	domain string
}

func (h customEchoHandler) Spec() engine.Tool {
	return tool(h.name, "Echo input text.", `{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}`)
}

func (h customEchoHandler) Run(_ context.Context, rawArgs json.RawMessage, emit EmitFunc) Result {
	var in struct {
		Msg string `json:"msg"`
	}
	if err := json.Unmarshal(rawArgs, &in); err != nil {
		return fail("Bad echo args", "Error: invalid JSON")
	}
	if emit != nil {
		emit("custom_hook", map[string]string{"msg": in.Msg})
	}
	res := Result{Text: "echo:" + in.Msg, Summary: "Echoed " + in.Msg}
	res.MarkChanged(h.domain)
	return res
}

func TestToolRegistryOrderingDuplicatesAndDispatch(t *testing.T) {
	reg := NewToolRegistry()
	if err := reg.Register(nil); err == nil {
		t.Fatal("expected error for nil handler")
	}
	if err := reg.Register(customEchoHandler{name: "   "}); err == nil {
		t.Fatal("expected error for empty tool name")
	}

	names := []string{"zeta_tool", "alpha_tool", "middle_tool"}
	for _, n := range names {
		if err := reg.Register(customEchoHandler{name: n, domain: DomainNote}); err != nil {
			t.Fatalf("Register(%q): %v", n, err)
		}
	}
	if err := reg.Register(customEchoHandler{name: "alpha_tool"}); err == nil {
		t.Fatal("expected duplicate registration error for alpha_tool")
	}

	specs := reg.Specs()
	gotNames := make([]string, len(specs))
	for i, s := range specs {
		gotNames[i] = s.Function.Name
	}
	if !reflect.DeepEqual(gotNames, names) {
		t.Fatalf("Specs order = %v, want %v", gotNames, names)
	}

	var hooked string
	res := reg.Run(context.Background(), "alpha_tool", json.RawMessage(`{"msg":"hi"}`), func(ev string, v any) {
		if ev == "custom_hook" {
			hooked = v.(map[string]string)["msg"]
		}
	})
	if res.Failed || res.Text != "echo:hi" || !res.HasChanged(DomainNote) || hooked != "hi" {
		t.Fatalf("unexpected custom dispatch result: res=%+v hooked=%q", res, hooked)
	}

	unknown := reg.Run(context.Background(), "no_such_tool", json.RawMessage(`{}`), nil)
	if !unknown.Failed || !strings.Contains(unknown.Text, "no_such_tool") {
		t.Fatalf("expected unknown tool failure, got %+v", unknown)
	}
}

func TestResultChangedDomainsDedupAndSSEPropagation(t *testing.T) {
	var r Result
	r.MarkChanged("")
	r.MarkChanged(DomainNote)
	r.MarkChanged(DomainNote)
	r.MarkChanged(DomainTodo)
	r.MarkChanged(DomainSchedule)
	if !reflect.DeepEqual(r.ChangedDomains, []string{DomainNote, DomainTodo, DomainSchedule}) {
		t.Fatalf("ChangedDomains = %v", r.ChangedDomains)
	}
	if !r.HasChanged(DomainNote) || !r.HasChanged(DomainTodo) || !r.HasChanged(DomainSchedule) || r.HasChanged("other") {
		t.Fatalf("HasChanged mismatch for %+v", r.ChangedDomains)
	}

	reg := NewToolRegistry()
	reg.MustRegister(customEchoHandler{name: "custom_sync", domain: DomainSchedule})
	reg.MustRegisterFunc(
		tool("multi_domain", "Marks multiple domains.", `{"type":"object","properties":{},"required":[]}`),
		func(context.Context, json.RawMessage, EmitFunc) Result {
			res := Result{Text: "ok", Summary: "Updated note and todo"}
			res.MarkChanged(DomainNote)
			res.MarkChanged(DomainTodo)
			return res
		},
	)

	var payloads []map[string]any
	emit := func(ev string, v any) {
		if ev == "tool" {
			payloads = append(payloads, v.(map[string]any))
		}
	}
	runChatTool(context.Background(), reg, engine.ToolCall{
		ID:       "c1",
		Function: engine.FunctionCall{Name: "custom_sync", Arguments: `{"msg":"ping"}`},
	}, 1, emit)
	runChatTool(context.Background(), reg, engine.ToolCall{
		ID:       "c2",
		Function: engine.FunctionCall{Name: "multi_domain", Arguments: `{}`},
	}, 2, emit)

	if len(payloads) != 2 {
		t.Fatalf("expected 2 tool events, got %d", len(payloads))
	}
	if payloads[0]["schedule_changed"] != true {
		t.Fatalf("expected schedule_changed=true, got %+v", payloads[0])
	}
	if payloads[1]["note_changed"] != true || payloads[1]["todo_changed"] != true {
		t.Fatalf("expected note_changed and todo_changed, got %+v", payloads[1])
	}
}

func TestChatRunnerExtraToolEndToEnd(t *testing.T) {
	dir := t.TempDir()
	srcStore, err := sources.Open(filepath.Join(dir, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	cvsStore, err := canvas.Open(filepath.Join(dir, "canvas"), func(string, string) bool { return false })
	if err != nil {
		t.Fatal(err)
	}

	step := 0
	var sawToolName bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Tools []engine.Tool `json:"tools"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		for _, tl := range body.Tools {
			if tl.Function.Name == "custom_ping" {
				sawToolName = true
			}
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if step == 0 {
			step++
			_, _ = w.Write([]byte(callStream([2]string{"custom_ping", `{"msg":"ok"}`})))
			return
		}
		_, _ = w.Write([]byte(textStream("Pong received.")))
	}))
	defer srv.Close()

	cli, err := engine.New(srv.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	var sawDomainChanged bool
	runner := &ChatRunner{
		Engine:     cli,
		Canvas:     cvsStore,
		Sources:    srcStore,
		ExtraTools: []ToolHandler{customEchoHandler{name: "custom_ping", domain: "custom"}},
	}
	ans, err := runner.Run(context.Background(), strings.Repeat("ab", 16), []engine.Message{{Role: "user", Content: "ping"}}, func(ev string, v any) {
		if ev == "tool" {
			if m, ok := v.(map[string]any); ok && m["custom_changed"] == true {
				sawDomainChanged = true
			}
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if !sawToolName || !sawDomainChanged || !strings.Contains(ans.Content, "Pong") {
		t.Fatalf("sawTool=%v sawChanged=%v ans=%+v", sawToolName, sawDomainChanged, ans)
	}
}

func TestCanvasToolsHonorContextCancellation(t *testing.T) {
	fx := newAudit1118Fixture(t)
	c := &Canvas{
		Store:     fx.canvas,
		Sources:   fx.sources,
		Documents: fx.docs,
		Todos:     fx.todos,
		Chat:      testChat,
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	tools := []string{
		"calculate",
		"list_canvas",
		"inspect_spreadsheet",
		"create_chart",
		"update_chart",
		"get_current_time",
		"add_clock_widget",
		"query_documents",
		"list_sources",
		"read_source",
		"list_todos",
		"complete_todo",
	}
	for _, name := range tools {
		res := c.CallWithContext(ctx, name, `{}`, nil)
		if !res.Failed || !strings.Contains(strings.ToLower(res.Text), "canceled") {
			t.Errorf("%s with canceled ctx: got failed=%v text=%q", name, res.Failed, res.Text)
		}
	}
}
