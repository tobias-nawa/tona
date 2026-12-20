// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/canvas"
	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

// Budget of the prompt a new chat sends in an empty workspace (system prompt plus tool schemas), in approximate tokens.
// A measured chat of the full set sent about 6,900 tokens (#1513); the approximation below counts 6,400 for it and 5,050
// for an empty workspace. The ceilings leave about 9% headroom; raising one needs a tool-calling eval (just test-app-tools).
const (
	maxEmptyWorkspaceTokens = 5500
	maxFullWorkspaceTokens  = 7000
)

var tokenPiece = regexp.MustCompile(`\p{L}+|\p{N}+|[^\s\p{L}\p{N}]+`)

// approxTokens estimates BPE tokens without a tokenizer file: a run of letters costs one token per four letters, a run of
// digits one per three, and a run of marks one per two (a BPE merges `":"` and `},{`). JSON schemas are mark-heavy, so a bytes/4 estimate undercounts them.
func approxTokens(s string) int {
	n := 0
	for _, p := range tokenPiece.FindAllString(s, -1) {
		r := utf8.RuneCountInString(p)
		switch {
		case unicode.IsLetter([]rune(p)[0]):
			n += int(math.Ceil(float64(r) / 4))
		case unicode.IsDigit([]rune(p)[0]):
			n += int(math.Ceil(float64(r) / 3))
		default:
			n += int(math.Ceil(float64(r) / 2))
		}
	}
	return n
}

func promptTokens(t *testing.T, tools []engine.Tool) int {
	t.Helper()
	raw, err := json.Marshal(tools)
	if err != nil {
		t.Fatal(err)
	}
	return approxTokens(chatSystemAt(time.Date(2026, 12, 8, 9, 15, 0, 0, time.UTC))) + approxTokens(string(raw))
}

func chatCanvas() *Canvas {
	return &Canvas{
		Documents: &documents.Store{}, Web: &websearch.Service{}, Schedule: &schedule.Store{},
		Notes: &notes.Store{}, Sources: &sources.Store{}, Todos: &todos.Store{},
	}
}

func names(tools []engine.Tool) map[string]bool {
	out := map[string]bool{}
	for _, tl := range tools {
		out[tl.Function.Name] = true
	}
	return out
}

func TestEmptyWorkspaceSendsASmallerPrompt(t *testing.T) {
	reg := chatCanvas().Registry()
	full := promptTokens(t, reg.Specs())
	empty := promptTokens(t, reg.SpecsFor(ToolMaterial{}))
	t.Logf("approximate prompt tokens: full set %d, empty workspace %d (%d tools of %d)",
		full, empty, len(reg.SpecsFor(ToolMaterial{})), len(reg.Specs()))
	if empty > maxEmptyWorkspaceTokens {
		t.Errorf("empty-workspace prompt is about %d tokens, budget %d", empty, maxEmptyWorkspaceTokens)
	}
	if full > maxFullWorkspaceTokens {
		t.Errorf("full tool set is about %d tokens, budget %d", full, maxFullWorkspaceTokens)
	}
	if empty >= full {
		t.Errorf("an empty workspace sends %d tokens, not fewer than the full set (%d)", empty, full)
	}
}

func TestToolGroupsFollowTheMaterial(t *testing.T) {
	reg := chatCanvas().Registry()
	cases := []struct {
		m             ToolMaterial
		shown, hidden []string
	}{
		{ToolMaterial{}, []string{"create_page", "add_todo", "create_chart", "calculate", "add_text_widget", "add_transcript_widget"},
			[]string{"list_sources", "read_source", "add_audio_widget", "add_image_widget", "attach_source_to_page", "query_documents", "inspect_spreadsheet"}},
		{ToolMaterial{Sources: true}, []string{"list_sources", "add_audio_widget", "attach_source_to_page", "inspect_spreadsheet"}, []string{"query_documents"}},
		{ToolMaterial{Documents: true}, []string{"query_documents", "inspect_spreadsheet"}, []string{"list_sources", "add_audio_widget"}},
		{ToolMaterial{Sources: true, Documents: true}, []string{"list_sources", "query_documents", "inspect_spreadsheet"}, nil},
	}
	for _, c := range cases {
		got := names(reg.SpecsFor(c.m))
		for _, n := range c.shown {
			if !got[n] {
				t.Errorf("%+v: %s is missing", c.m, n)
			}
		}
		for _, n := range c.hidden {
			if got[n] {
				t.Errorf("%+v: %s is sent although nothing backs it", c.m, n)
			}
		}
	}
	if full := reg.SpecsFor(ToolMaterial{Sources: true, Documents: true}); len(full) != len(reg.Specs()) {
		t.Errorf("with all material every tool is sent: %d of %d", len(full), len(reg.Specs()))
	}
}

func TestHiddenToolsStillRun(t *testing.T) {
	c := chatCanvas()
	if h, ok := c.Registry().Get("list_sources"); !ok || h == nil {
		t.Fatal("a hidden tool must stay registered")
	}
}

func TestChatRunnerSendsOnlyTheToolsTheWorkspaceCanUse(t *testing.T) {
	base := t.TempDir()
	files, err := sources.Open(filepath.Join(base, "sources"))
	if err != nil {
		t.Fatal(err)
	}
	sheet, err := canvas.Open(filepath.Join(base, "canvas"), func(string, string) bool { return true })
	if err != nil {
		t.Fatal(err)
	}
	f := newFake(t, textStream("one"), textStream("two"))
	eng, err := engine.New(f.URL, "")
	if err != nil {
		t.Fatal(err)
	}
	r := &ChatRunner{Engine: eng, Canvas: sheet, Sources: files}
	ask := func() string {
		if _, err := r.Run(context.Background(), testChat, []engine.Message{{Role: "user", Content: "hi"}}, func(string, any) {}); err != nil {
			t.Fatal(err)
		}
		return f.bodies[len(f.bodies)-1]
	}
	if body := ask(); strings.Contains(body, `"list_sources"`) || !strings.Contains(body, `"add_text_widget"`) {
		t.Errorf("an empty workspace sends the source tools, or misses the canvas tools")
	}
	if _, err := files.Add("a.txt", sources.Uploaded, "Uploaded from this PC", strings.NewReader("text")); err != nil {
		t.Fatal(err)
	}
	if body := ask(); !strings.Contains(body, `"list_sources"`) {
		t.Errorf("a workspace with a file must send the source tools")
	}
}

// The eval keeps a static copy of the chat tools (bench/agent/app_tools_schemas.py). Its list of tools left out of an
// empty workspace must be the list SpecsFor leaves out, so `just test-app-tools` measures what the chat sends.
func TestEvalToolListMatchesTheGoGroups(t *testing.T) {
	src, err := os.ReadFile(filepath.Join("..", "..", "..", "bench", "agent", "app_tools_schemas.py"))
	if err != nil {
		t.Fatal(err)
	}
	block := regexp.MustCompile(`(?s)EMPTY_WORKSPACE_HIDDEN = \((.*?)\)`).FindSubmatch(src)
	if block == nil {
		t.Fatal("EMPTY_WORKSPACE_HIDDEN is missing from app_tools_schemas.py")
	}
	var python []string
	for _, m := range regexp.MustCompile(`"([a-z_]+)"`).FindAllSubmatch(block[1], -1) {
		python = append(python, string(m[1]))
	}
	reg := chatCanvas().Registry()
	sent := names(reg.SpecsFor(ToolMaterial{}))
	var hidden []string
	for _, tl := range reg.Specs() {
		if !sent[tl.Function.Name] {
			hidden = append(hidden, tl.Function.Name)
		}
	}
	sort.Strings(python)
	sort.Strings(hidden)
	if strings.Join(python, ",") != strings.Join(hidden, ",") {
		t.Errorf("eval list %v differs from the tools an empty workspace leaves out %v", python, hidden)
	}
}
