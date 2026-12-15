// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/todos"
)

func TestTrimTodoHistoryKeepsNewestWithinBudget(t *testing.T) {
	var h []todos.PlanTurn
	for i := 0; i < 20; i++ {
		h = append(h, todos.PlanTurn{Role: "user", Content: strings.Repeat("x", 4<<10)})
	}
	h[len(h)-1].Content = "newest"
	got := trimTodoHistory(h)
	total := 0
	for _, m := range got {
		total += len(m.Content)
	}
	if total > maxTodoHistoryBytes || len(got) == 0 || got[len(got)-1].Content != "newest" {
		t.Fatalf("trim kept %d turns, %d bytes", len(got), total)
	}
	if len(trimTodoHistory(nil)) != 0 {
		t.Fatal("nil history must stay empty")
	}
}

// A history above the old 32 KiB read cap must be trimmed, not rejected.
func TestTodoHistoryOverOldCapIsAccepted(t *testing.T) {
	if maxTodoBody <= 32<<10 {
		t.Fatalf("maxTodoBody %d must exceed the old 32 KiB cap", maxTodoBody)
	}
	big := []todos.PlanTurn{{Role: "user", Content: strings.Repeat("y", 40<<10)}}
	if got := trimTodoHistory(big); len(got) != 0 {
		t.Fatalf("oversized single turn should be dropped, got %d", len(got))
	}
}
