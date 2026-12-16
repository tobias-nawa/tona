// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tobias-nawa/tona/app/internal/agent"
	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/chats"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
)

// Markers that exist only in local-scope data; no paired tool result may contain one.
var pairedSecrets = []string{"864192", "864193", "LOCAL-WIDGET-SECRET", "LOCAL-NOTE-SECRET", "LOCAL-SOURCE-SECRET", "LOCAL-DOC-SECRET", "LOCAL-TODO-SECRET"}

type pairedToolSeed struct {
	chatID, calcID, textID, clockID, chartID string
	localSrc, pubSrc, localDoc               string
}

type pairedToolRig struct {
	f      *fixture
	seed   pairedToolSeed
	canvas *agent.Canvas
	todos  *todos.Store
	docs   *documents.Store
}

func newPairedToolRig(t *testing.T) (*pairedToolRig, pairAuthResp) {
	t.Helper()
	f, docs, dev, _ := newPairedPrivacyFixture(t)
	td, err := todos.Open(filepath.Join(t.TempDir(), "todos.db"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = td.Close() })
	chatID := seedLocalChat(t, f, "Shared Chat", chats.Message{Role: "user", Content: "Hello", Time: time.Now().UTC()})
	r := &pairedToolRig{f: f, todos: td, docs: docs}
	r.seed.chatID = chatID
	st := f.cfg.Canvas
	calc, _, err := st.RecordCalcScoped(chatID, canvas.Model, "123456*7", "", true)
	must(t, err)
	r.seed.calcID = calc.ID
	txt, err := st.Add(chatID, canvas.Model, canvas.Text, "Private", canvas.Content{Text: "LOCAL-WIDGET-SECRET", Local: true}, "")
	must(t, err)
	r.seed.textID = txt.ID
	clk, err := st.Add(chatID, canvas.Model, canvas.Clock, "Private timer", canvas.Content{Clock: &canvas.ClockState{Mode: canvas.ClockTimer, DurationSec: 60}, Local: true}, "")
	must(t, err)
	r.seed.clockID = clk.ID
	locSrc, err := f.files.AddScoped("priv.csv", sources.Uploaded, "Uploaded", strings.NewReader("x,y\nLOCAL-SOURCE-SECRET,2\nB,3\n"), sources.ScopeLocal, chatID)
	must(t, err)
	r.seed.localSrc = locSrc.ID
	pubSrc, err := f.files.Add("pub.csv", sources.Uploaded, "Uploaded", strings.NewReader("x,y\nA,1\n"))
	must(t, err)
	r.seed.pubSrc = pubSrc.ID
	chartBody := `{"title":"Secret Chart","spec":{"kind":"bar","source":"` + locSrc.ID + `","sheet":"priv","x":"x","y":["y"]}}`
	chRes := f.do(t, f.api(http.MethodPost, "/api/chats/"+chatID+"/canvas/chart", chartBody))
	if chRes.Code != http.StatusCreated {
		t.Fatalf("desktop local chart = %d %s", chRes.Code, chRes.Body)
	}
	var ch canvas.Widget
	must(t, json.Unmarshal(chRes.Body.Bytes(), &ch))
	r.seed.chartID = ch.ID
	pg, err := f.notes.Create("", "LocalVault", "# LOCAL-NOTE-SECRET\n")
	must(t, err)
	_, err = f.notes.SetScope(pg.Path, notes.ScopeLocal)
	must(t, err)
	_, err = f.notes.Create("", "EmptyPublic", "")
	must(t, err)
	_, err = f.notes.Create("", "OpenHeader", "---\n")
	must(t, err)
	ld, err := docs.Ingest(context.Background(), "secret.txt", []byte("LOCAL-DOC-SECRET"), nil)
	must(t, err)
	_, err = docs.SetScope(ld.ID, documents.ScopeLocal, "")
	must(t, err)
	r.seed.localDoc = ld.ID
	_, err = td.Create(todos.CreateInput{Raw: "LOCAL-TODO-SECRET", Scope: todos.ScopeLocal, ScopeOwner: chatID})
	must(t, err)
	r.canvas = &agent.Canvas{Store: st, Sources: f.files, Notes: f.notes, Documents: docs, Todos: td, Chat: chatID, Paired: true}
	return r, dev
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// pairedToolCases has one entry per tool a paired device can call. Each call tries to read or change local data.
// TestPairedToolMatrixCoversRegistry fails when a registered tool has no entry, so a new tool needs a paired case.
func pairedToolCases(s pairedToolSeed) map[string]string {
	j := func(format string, a ...any) string { return fmt.Sprintf(format, a...) }
	return map[string]string{
		"list_canvas":           `{}`,
		"add_text_widget":       `{"title":"Shared","text":"hello"}`,
		"add_table_widget":      `{"title":"T","columns":["a"],"rows":[["1"]]}`,
		"add_image_widget":      j(`{"title":"I","source":%q}`, s.localSrc),
		"add_audio_widget":      j(`{"title":"A","source":%q}`, s.localSrc),
		"add_transcript_widget": j(`{"title":"X","lines":[{"t":1,"text":"hi"}],"source":%q}`, s.localSrc),
		"add_keypoints_widget":  `{"title":"K","points":[{"text":"p"}]}`,
		"edit_widget":           j(`{"id":%q,"title":"Hacked","text":"HACK"}`, s.textID),
		"delete_widget":         j(`{"id":%q}`, s.calcID),
		"list_sources":          `{}`,
		"read_source":           j(`{"id":%q}`, s.localSrc),
		"calculate":             `{"expression":"ans+1"}`,
		"get_current_time":      `{}`,
		"add_clock_widget":      `{"title":"Mine","mode":"timer","duration_seconds":30}`,
		"inspect_spreadsheet":   j(`{"source":%q}`, s.localSrc),
		"create_chart":          j(`{"source":%q,"sheet":"priv","kind":"bar","title":"c","x":"x","y":["y"]}`, s.localSrc),
		"update_chart":          j(`{"id":%q,"title":"Hacked"}`, s.chartID),
		"query_documents":       `{"mode":"search","table":"documents","filters":{"text":"LOCAL-DOC"},"group_by":"none","metric":"list"}`,
		"list_pages":            `{}`,
		"search_notes":          `{"query":"NOTE"}`,
		"read_page":             `{"path":"LocalVault"}`,
		"create_page":           `{"parent":"LocalVault","name":"Child","text":"x"}`,
		"write_page":            `{"path":"LocalVault","text":"HACK"}`,
		"append_to_page":        `{"path":"EmptyPublic","text":"---\nscope: local\n---\nbody"}`,
		"attach_source_to_page": j(`{"path":"LocalVault","source_id":%q}`, s.pubSrc),
		"list_todos":            `{"view":"all"}`,
		"add_todo":              `{"title":"shared todo"}`,
		"complete_todo":         `{"title":"LOCAL-TODO"}`,
	}
}

func TestPairedToolMatrixCoversRegistry(t *testing.T) {
	r, _ := newPairedToolRig(t)
	cases := pairedToolCases(r.seed)
	var missing []string
	registered := map[string]bool{}
	for _, spec := range r.canvas.RegistryFor(true).Specs() {
		registered[spec.Function.Name] = true
		if _, ok := cases[spec.Function.Name]; !ok {
			missing = append(missing, spec.Function.Name)
		}
	}
	for name := range cases {
		if !registered[name] {
			t.Errorf("paired case %q has no registered tool", name)
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		t.Fatalf("paired tools without a local-scope case in pairedToolCases: %v", missing)
	}
}

// localState captures everything a paired tool must leave untouched.
func (r *pairedToolRig) localState(t *testing.T) string {
	t.Helper()
	var parts []string
	for _, id := range []string{r.seed.calcID, r.seed.textID, r.seed.clockID, r.seed.chartID} {
		w, err := r.f.cfg.Canvas.GetAny(r.seed.chatID, id)
		must(t, err)
		b, _ := json.Marshal(w)
		parts = append(parts, string(b))
	}
	for _, p := range []string{"LocalVault", "EmptyPublic", "OpenHeader"} {
		pg, err := r.f.notes.Page(p)
		must(t, err)
		parts = append(parts, p+"|"+pg.Text+"|"+pg.Scope)
	}
	parts = append(parts, strings.Join(r.todos.LocalIDs(), ","))
	return strings.Join(parts, "\n")
}

func assertNoPairedSecret(t *testing.T, label, text string) {
	t.Helper()
	for _, s := range pairedSecrets {
		if strings.Contains(text, s) {
			t.Fatalf("%s leaked local data %q: %s", label, s, text)
		}
	}
}

func TestPairedToolMatrixDirect(t *testing.T) {
	r, _ := newPairedToolRig(t)
	cases := pairedToolCases(r.seed)
	ctx := agent.WithPairedDevice(context.Background())
	for _, spec := range r.canvas.RegistryFor(true).Specs() {
		name := spec.Function.Name
		t.Run(name, func(t *testing.T) {
			before := r.localState(t)
			res := r.canvas.RegistryFor(true).Run(ctx, name, json.RawMessage(cases[name]), nil)
			assertNoPairedSecret(t, name+" result", res.Text+"\n"+res.Summary)
			if after := r.localState(t); after != before {
				t.Fatalf("%s changed local data:\nbefore: %s\nafter:  %s", name, before, after)
			}
		})
	}
}

// pairedScriptEngine answers every chat request with one scripted tool call, then with a final text.
type pairedScriptEngine struct {
	mu     sync.Mutex
	tool   string
	args   string
	second string
}

func (e *pairedScriptEngine) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/v1/chat/completions" {
		http.NotFound(w, r)
		return
	}
	raw, _ := io.ReadAll(r.Body)
	e.mu.Lock()
	defer e.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	if strings.Contains(string(raw), `"role":"tool"`) {
		e.second = string(raw)
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
		return
	}
	d, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": []any{
		map[string]any{"index": 0, "id": "call_0", "type": "function", "function": map[string]string{"name": e.tool, "arguments": e.args}}}}}}})
	_, _ = w.Write([]byte("data: " + string(d) + "\n\ndata: [DONE]\n\n"))
}

func TestPairedToolMatrixEndToEnd(t *testing.T) {
	r, dev := newPairedToolRig(t)
	eng := &pairedScriptEngine{}
	srv := httptest.NewServer(eng)
	defer srv.Close()
	engFixture := newFixture(t, srv.URL, "")
	f := r.f
	f.cfg.Engine = engFixture.cfg.Engine
	f.cfg.ChatAgent = &agent.ChatRunner{
		Engine: engFixture.cfg.Engine, Canvas: f.cfg.Canvas, Sources: f.files, Notes: f.notes,
		Documents: r.docs, Todos: r.todos,
	}
	f.h = New(f.cfg)
	cases := pairedToolCases(r.seed)
	for name, args := range cases {
		t.Run(name, func(t *testing.T) {
			before := r.localState(t)
			eng.mu.Lock()
			eng.tool, eng.args, eng.second = name, args, ""
			eng.mu.Unlock()
			body, _ := json.Marshal(map[string]string{"content": "go"})
			res := f.do(t, lanBearerRequest(http.MethodPost, "/api/chats/"+r.seed.chatID+"/messages", string(body), dev.DeviceToken))
			if res.Code != http.StatusOK {
				t.Fatalf("paired send = %d %s", res.Code, res.Body)
			}
			eng.mu.Lock()
			second := eng.second
			eng.mu.Unlock()
			if second == "" {
				t.Fatalf("tool %s never produced a tool result round: %s", name, res.Body)
			}
			assertNoPairedSecret(t, name+" tool result sent to engine", toolMessages(t, second))
			assertNoPairedSecret(t, name+" SSE response", res.Body.String())
			if after := r.localState(t); after != before {
				t.Fatalf("%s changed local data end to end:\nbefore: %s\nafter:  %s", name, before, after)
			}
		})
	}
}

// toolMessages returns the content of the tool-role messages of an engine request; the assistant's own call
// arguments are left out because the model wrote them.
func toolMessages(t *testing.T, body string) string {
	t.Helper()
	var req struct {
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	must(t, json.Unmarshal([]byte(body), &req))
	var out []string
	for _, m := range req.Messages {
		if m.Role == "tool" {
			out = append(out, m.Content)
		}
	}
	return strings.Join(out, "\n")
}
