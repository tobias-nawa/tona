// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/tobias-nawa/tona/app/internal/documents"
	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/notes"
	"github.com/tobias-nawa/tona/app/internal/schedule"
	"github.com/tobias-nawa/tona/app/internal/sources"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

// Objective size ceilings with ~15-20% headroom above the current baseline (tools/agent_files/local-tool-design.md).
// Update these only alongside a measured tool-calling eval (`just test-app-tools`).
const (
	maxChatSystemBytes  = 1700  // #611 baseline: 1437 bytes; #631: 1660 bytes; #688 weekday: 1671 bytes
	maxNotesSystemBytes = 700   // #611 baseline: 594 bytes (+17.8%)
	maxChatToolCount    = 32    // #611 (18) + #641 (1) + #640 (1) + #631 (7) + #637 (3) + #688 (1) = 31
	maxNotesToolCount   = 12    // #611 (10) + #631 attach_source_to_page (1) = 11
	maxChatToolsBytes   = 15500 // 31 chat tools (~15.0 KB)
	maxNotesToolsBytes  = 3100  // 11 notes tools: 2794 bytes (+11.0%)
	maxToolDescChars    = 125   // #611 baseline: 106 chars (query_documents, +17.9%)
	maxParamDescChars   = 98    // #611 baseline: 82 chars (schedule.when, +19.5%)
)

func fullChatTools() []engine.Tool {
	c := &Canvas{
		Documents: &documents.Store{},
		Web:       &websearch.Service{},
		Schedule:  &schedule.Store{},
		Notes:     &notes.Store{},
		Sources:   &sources.Store{},
		Todos:     &todos.Store{},
	}
	return c.Tools()
}

func TestPromptAndToolBudgets(t *testing.T) {
	chatSys := chatSystemAt(time.Date(2026, 12, 8, 9, 15, 0, 0, time.UTC))
	notesSys := system("")
	chatTools := fullChatTools()
	notesTools := Tools()

	chatRaw, err := json.Marshal(chatTools)
	if err != nil {
		t.Fatalf("marshal chat tools: %v", err)
	}
	notesRaw, err := json.Marshal(notesTools)
	if err != nil {
		t.Fatalf("marshal notes tools: %v", err)
	}

	chatToolMax, chatToolName, chatParamMax, chatParamPath := checkDescBudgets(t, "chat", chatTools)
	notesToolMax, notesToolName, notesParamMax, notesParamPath := checkDescBudgets(t, "notes", notesTools)

	t.Logf("chat_system: %d bytes (%d chars)", len(chatSys), utf8.RuneCountInString(chatSys))
	t.Logf("notes_system: %d bytes (%d chars)", len(notesSys), utf8.RuneCountInString(notesSys))
	t.Logf("chat_tools: count=%d json_bytes=%d max_tool_desc=%d (%s) max_param_desc=%d (%s)",
		len(chatTools), len(chatRaw), chatToolMax, chatToolName, chatParamMax, chatParamPath)
	t.Logf("notes_tools: count=%d json_bytes=%d max_tool_desc=%d (%s) max_param_desc=%d (%s)",
		len(notesTools), len(notesRaw), notesToolMax, notesToolName, notesParamMax, notesParamPath)

	checkBudget(t, "chat system prompt bytes", len(chatSys), maxChatSystemBytes)
	checkBudget(t, "notes system prompt bytes", len(notesSys), maxNotesSystemBytes)
	checkBudget(t, "chat tool count", len(chatTools), maxChatToolCount)
	checkBudget(t, "notes tool count", len(notesTools), maxNotesToolCount)
	checkBudget(t, "chat tools JSON bytes", len(chatRaw), maxChatToolsBytes)
	checkBudget(t, "notes tools JSON bytes", len(notesRaw), maxNotesToolsBytes)
}

func checkBudget(t *testing.T, label string, got, limit int) {
	t.Helper()
	if got > limit {
		t.Errorf("%s = %d exceeds budget %d (see tools/agent_files/local-tool-design.md)", label, got, limit)
	}
}

func checkDescBudgets(t *testing.T, profile string, tools []engine.Tool) (toolMax int, toolName string, paramMax int, paramPath string) {
	t.Helper()
	for _, tl := range tools {
		n := utf8.RuneCountInString(tl.Function.Description)
		if n > toolMax {
			toolMax, toolName = n, tl.Function.Name
		}
		checkBudget(t, fmt.Sprintf("%s tool %s description chars", profile, tl.Function.Name), n, maxToolDescChars)
		var schema map[string]any
		if err := json.Unmarshal(tl.Function.Parameters, &schema); err != nil {
			t.Fatalf("unmarshal %s schema: %v", tl.Function.Name, err)
		}
		walkParamDescs(tl.Function.Name, schema, func(path, desc string) {
			dn := utf8.RuneCountInString(desc)
			if dn > paramMax {
				paramMax, paramPath = dn, path
			}
			checkBudget(t, fmt.Sprintf("%s param %s description chars", profile, path), dn, maxParamDescChars)
		})
	}
	return toolMax, toolName, paramMax, paramPath
}

func walkParamDescs(prefix string, node map[string]any, visit func(path, desc string)) {
	props, ok := node["properties"].(map[string]any)
	if !ok {
		return
	}
	for name, raw := range props {
		prop, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		path := prefix + "." + name
		if desc, ok := prop["description"].(string); ok {
			visit(path, desc)
		}
		walkParamDescs(path, prop, visit)
		if items, ok := prop["items"].(map[string]any); ok {
			walkParamDescs(path+"[]", items, visit)
		}
	}
}

func TestSystemPromptSameDayKVStability(t *testing.T) {
	morning := time.Date(2026, 12, 8, 9, 15, 0, 0, time.UTC)
	evening := time.Date(2026, 12, 8, 18, 42, 59, 0, time.UTC)
	if a, b := chatSystemAt(morning), chatSystemAt(evening); a != b {
		t.Fatalf("chatSystemAt differs within the same UTC day (KV-cache prefix bust):\nmorning: %s\nevening: %s", a, b)
	}

	cet := time.FixedZone("CET", 3600)
	mCET := time.Date(2026, 12, 8, 9, 15, 0, 0, cet)
	eCET := time.Date(2026, 12, 8, 18, 42, 59, 0, cet)
	if a, b := chatSystemAt(mCET), chatSystemAt(eCET); a != b {
		t.Fatalf("chatSystemAt differs within the same CET day (KV-cache prefix bust):\nmorning: %s\nevening: %s", a, b)
	}

	nextDay := time.Date(2026, 12, 9, 9, 15, 0, 0, time.UTC)
	if chatSystemAt(morning) == chatSystemAt(nextDay) {
		t.Fatal("chatSystemAt did not update date across calendar days")
	}

	// Notes system prompt must be 100% static across page switches; open-page context attaches to the latest user message.
	base := system("")
	withPage := system("Projects/Roadmap")
	if base != withPage {
		t.Fatalf("notes system() changed across pages (KV-cache prefix bust):\nbase: %q\nwithPage: %q", base, withPage)
	}
	if strings.Contains(withPage, "Projects/Roadmap") {
		t.Fatalf("open page leaked into notes system prompt: %q", withPage)
	}
	h, err := OpenHistory(t.TempDir() + "/notes-chat.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(Msg{Role: "user", Content: "Summarize this"}); err != nil {
		t.Fatal(err)
	}
	r := &Runner{History: h}
	mA, mB := r.messages("A/B"), r.messages("C/D")
	if mA[0].Content != mB[0].Content {
		t.Fatalf("notes system prompt changed across pages:\nA=%q\nB=%q", mA[0].Content, mB[0].Content)
	}
	if !strings.Contains(mA[1].Content, "The page the user has open: A/B") {
		t.Fatalf("latest user message missing open page: %q", mA[1].Content)
	}
	if stored := h.Messages()[0].Content; stored != "Summarize this" {
		t.Fatalf("Runner.messages mutated stored history: %q", stored)
	}
}

func TestToolDefinitionsDeterministicOrderAndBytes(t *testing.T) {
	for _, tc := range []struct {
		name  string
		build func() []engine.Tool
	}{
		{"chat", fullChatTools},
		{"notes", Tools},
	} {
		a, err := json.Marshal(tc.build())
		if err != nil {
			t.Fatalf("%s first marshal: %v", tc.name, err)
		}
		b, err := json.Marshal(tc.build())
		if err != nil {
			t.Fatalf("%s second marshal: %v", tc.name, err)
		}
		if !bytes.Equal(a, b) {
			t.Fatalf("%s tool serialization is non-deterministic across calls", tc.name)
		}
	}
}

func TestToolSchemaStructuralInvariants(t *testing.T) {
	for _, tc := range []struct {
		profile string
		tools   []engine.Tool
	}{
		{"chat", fullChatTools()},
		{"notes", Tools()},
	} {
		checkProfileSchemaInvariants(t, tc.profile, tc.tools)
	}
}

func checkProfileSchemaInvariants(t *testing.T, profile string, tools []engine.Tool) {
	t.Helper()
	seen := make(map[string]bool, len(tools))
	for i, tl := range tools {
		name := tl.Function.Name
		if name == "" || strings.TrimSpace(name) != name {
			t.Errorf("%s tool[%d] has empty or untrimmed name %q", profile, i, name)
			continue
		}
		if seen[name] {
			t.Errorf("%s duplicate tool name %q", profile, name)
		}
		seen[name] = true
		if tl.Type != "function" {
			t.Errorf("%s tool %s has type %q, want %q", profile, name, tl.Type, "function")
		}
		desc := tl.Function.Description
		if desc == "" || strings.TrimSpace(desc) != desc {
			t.Errorf("%s tool %s has empty or untrimmed description %q", profile, name, desc)
		}
		var schema map[string]any
		if err := json.Unmarshal(tl.Function.Parameters, &schema); err != nil {
			t.Errorf("%s tool %s invalid parameters JSON: %v", profile, name, err)
			continue
		}
		checkObjectSchema(t, fmt.Sprintf("%s.%s", profile, name), schema)
	}
}

func checkObjectSchema(t *testing.T, path string, schema map[string]any) {
	t.Helper()
	if typ, _ := schema["type"].(string); typ != "object" {
		t.Errorf("%s: schema type = %q, want %q", path, typ, "object")
		return
	}
	for _, poly := range []string{"oneOf", "anyOf", "allOf"} {
		if _, exists := schema[poly]; exists {
			t.Errorf("%s: uses polymorphic keyword %q (see tools/agent_files/local-tool-design.md)", path, poly)
		}
	}
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Errorf("%s: missing properties object", path)
		return
	}
	checkRequiredFields(t, path, schema, props)
	for propName, raw := range props {
		prop, ok := raw.(map[string]any)
		if !ok {
			t.Errorf("%s.%s: property schema is not a JSON object", path, propName)
			continue
		}
		checkPropertySchema(t, path+"."+propName, prop)
	}
}

func checkRequiredFields(t *testing.T, path string, schema, props map[string]any) {
	t.Helper()
	rawReq, hasReq := schema["required"]
	if !hasReq {
		return
	}
	reqList, ok := rawReq.([]any)
	if !ok {
		t.Errorf("%s: required is not an array", path)
		return
	}
	for _, item := range reqList {
		field, ok := item.(string)
		if !ok || field == "" {
			t.Errorf("%s: required contains non-string or empty entry %#v", path, item)
			continue
		}
		if _, exists := props[field]; !exists {
			t.Errorf("%s: required field %q does not exist in properties", path, field)
		}
	}
}

func checkPropertySchema(t *testing.T, path string, prop map[string]any) {
	t.Helper()
	for _, poly := range []string{"oneOf", "anyOf", "allOf"} {
		if _, exists := prop[poly]; exists {
			t.Errorf("%s: uses polymorphic keyword %q", path, poly)
		}
	}
	typ, _ := prop["type"].(string)
	if typ == "" {
		t.Errorf("%s: property missing explicit JSON type", path)
		return
	}
	if typ == "object" {
		if _, hasProps := prop["properties"]; hasProps {
			checkObjectSchema(t, path, prop)
		}
	}
	if typ == "array" {
		if items, ok := prop["items"].(map[string]any); ok {
			checkPropertySchema(t, path+"[]", items)
		}
	}
}
