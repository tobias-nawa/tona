// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"
)

const evalToolsFile = "app_tools_chat.json"

// evalTools is what the tool-calling eval (bench/agent) sends as the chat: the system prompt of a fixed day and the two
// tool sets a new chat can get, with and without files in the workspace.
func evalTools() ([]byte, error) {
	day := time.Date(2026, 12, 8, 12, 0, 0, 0, time.FixedZone("{tz}", 0))
	reg := chatCanvas().Registry()
	out := struct {
		System string `json:"system"`
		Full   any    `json:"tools_full"`
		Empty  any    `json:"tools_empty"`
	}{chatSystemAt(day), reg.SpecsFor(ToolMaterial{Sources: true, Documents: true}), reg.SpecsFor(ToolMaterial{})}
	b, err := json.MarshalIndent(out, "", "  ")
	return append(b, '\n'), err
}

// The eval reads bench/agent/app_tools_chat.json instead of keeping its own copy of the tools, so `just test-app-tools`
// measures what the chat sends. TONA_UPDATE_EVAL_TOOLS=1 go test ./internal/agent rewrites the file.
func TestEvalToolsFileIsCurrent(t *testing.T) {
	path := filepath.Join("..", "..", "..", "bench", "agent", evalToolsFile)
	want, err := evalTools()
	if err != nil {
		t.Fatal(err)
	}
	if os.Getenv("TONA_UPDATE_EVAL_TOOLS") == "1" {
		if err := os.WriteFile(path, want, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("%s is stale: run TONA_UPDATE_EVAL_TOOLS=1 scripts/go.sh -C app test ./internal/agent -run EvalTools", evalToolsFile)
	}
}
