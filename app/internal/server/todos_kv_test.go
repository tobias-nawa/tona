// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package server

import (
	"strings"
	"testing"

	"github.com/tobias-nawa/tona/app/internal/todos"
)

func TestTodoAskMessagesPreserveStaticSystemPrompt(t *testing.T) {
	history := []todos.PlanTurn{
		{Role: "user", Content: "What is urgent?"},
		{Role: "assistant", Content: "Pay electricity first."},
	}
	listA := buildTodoListAskMessages("today", "Home", []todos.Todo{{Title: "Pay electricity", DueDate: "2026-12-09"}}, "Next?", history)
	listB := buildTodoListAskMessages("upcoming", "Work", []todos.Todo{{Title: "Ship release", Done: true}}, "And now?", history)
	if listA[0].Role != "system" || listA[0].Content != listB[0].Content {
		t.Fatalf("todo list system prompt changed:\nA=%q\nB=%q", listA[0].Content, listB[0].Content)
	}
	if strings.Contains(listA[0].Content, "Pay electricity") || strings.Contains(listA[0].Content, "Current view:") {
		t.Fatalf("dynamic todo list context leaked into system prompt: %q", listA[0].Content)
	}
	lastA := listA[len(listA)-1]
	if lastA.Role != "user" || !strings.Contains(lastA.Content, "Current view: today (list: Home)") || !strings.Contains(lastA.Content, "Pay electricity") {
		t.Fatalf("latest user message missing list snapshot: %q", lastA.Content)
	}
	if history[0].Content != "What is urgent?" {
		t.Fatalf("history slice was mutated: %+v", history)
	}

	s := &api{}
	t1 := todos.Todo{ID: "t1", Title: "Review contract", DueDate: "2026-12-10", DueBucket: "upcoming", Subtasks: []todos.Subtask{{Text: "Check fee"}}}
	t2 := todos.Todo{ID: "t2", Title: "Book flight", ListName: "Travel"}
	m1 := s.buildTodoAskMessages(t1, "What should I watch for?", history)
	m2 := s.buildTodoAskMessages(t2, "Any deadline?", history)
	if m1[0].Role != "system" || m1[0].Content != m2[0].Content {
		t.Fatalf("single-todo system prompt changed:\n1=%q\n2=%q", m1[0].Content, m2[0].Content)
	}
	if strings.Contains(m1[0].Content, "Review contract") {
		t.Fatalf("dynamic task fields leaked into system prompt: %q", m1[0].Content)
	}
	lastM1 := m1[len(m1)-1]
	if lastM1.Role != "user" || !strings.Contains(lastM1.Content, "Task: Review contract") || !strings.Contains(lastM1.Content, "Check fee") {
		t.Fatalf("latest user message missing task details: %q", lastM1.Content)
	}
}
