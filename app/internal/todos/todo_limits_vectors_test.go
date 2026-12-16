// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package todos

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestTodoLimitsVectors keeps the shared contract vector in step with the server limits, so the
// mobile clients that mirror them cannot drift from what the server accepts.
func TestTodoLimitsVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "data", "contracts", "vectors", "todo_limits_vectors.json"))
	if err != nil {
		t.Fatalf("read vectors: %v", err)
	}
	var vec struct {
		MaxTitle       int  `json:"max_title"`
		MaxSubtasks    int  `json:"max_subtasks"`
		MaxListName    int  `json:"max_list_name"`
		MaxSubtaskText int  `json:"max_subtask_text"`
		DerivedCapped  bool `json:"derived_list_names_within_max"`
	}
	if err := json.Unmarshal(raw, &vec); err != nil {
		t.Fatalf("decode vectors: %v", err)
	}
	if vec.MaxTitle != MaxTitle || vec.MaxSubtasks != MaxSubtasks || vec.MaxListName != MaxListName {
		t.Fatalf("vector %+v differs from server limits title=%d subtasks=%d list=%d",
			vec, MaxTitle, MaxSubtasks, MaxListName)
	}
	if !vec.DerivedCapped {
		t.Fatal("vector must state that derived list names stay within max_list_name")
	}
	// The subtask text cap is the title cap in cleanSubtasks; assert the behavior, not a constant.
	if _, err := cleanTitle(strings.Repeat("a", vec.MaxTitle)); err != nil {
		t.Fatalf("title at the limit rejected: %v", err)
	}
	if _, err := cleanTitle(strings.Repeat("a", vec.MaxTitle+1)); err == nil {
		t.Fatal("title over the limit accepted")
	}
	if _, err := cleanListName(strings.Repeat("a", vec.MaxListName+1)); err == nil {
		t.Fatal("list name over the limit accepted")
	}
	if _, err := cleanSubtasks([]Subtask{{Text: strings.Repeat("a", vec.MaxSubtaskText+1)}}); err == nil {
		t.Fatal("subtask text over the limit accepted")
	}
	if _, err := cleanSubtasks(make([]Subtask, vec.MaxSubtasks+1)); err == nil {
		t.Fatal("subtask count over the limit accepted")
	}
}
