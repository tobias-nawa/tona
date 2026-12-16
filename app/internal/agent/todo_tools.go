// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/tobias-nawa/tona/app/internal/engine"
	"github.com/tobias-nawa/tona/app/internal/todos"
	"github.com/tobias-nawa/tona/app/internal/websearch"
)

func (c *Canvas) registerTodoTools(reg *ToolRegistry) {
	if c.Todos == nil {
		return
	}
	specs := todoTools()
	reg.MustRegisterFunc(specs[0], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.callListTodos(string(raw))
	})
	reg.MustRegisterFunc(specs[1], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		return c.callAddTodo(ctx, string(raw))
	})
	reg.MustRegisterFunc(specs[2], func(ctx context.Context, raw json.RawMessage, _ EmitFunc) Result {
		if errRes := canceledResult(ctx); errRes != nil {
			return *errRes
		}
		return c.callCompleteTodo(ctx, string(raw))
	})
}

func todoTools() []engine.Tool {
	return []engine.Tool{
		tool("list_todos", "List workspace todos across manual tasks, note checkboxes, and document deadlines.",
			`{"type":"object","properties":{"view":{"type":"string","enum":["today","upcoming","all","completed"]},"list":{"type":"string"}},"required":[]}`),
		tool("add_todo", "Add a task to the workspace todo list.",
			`{"type":"object","properties":{"title":{"type":"string"},"due":{"type":"string","description":"today, tomorrow, next week, or YYYY-MM-DD."},"list":{"type":"string"}},"required":["title"]}`),
		tool("complete_todo", "Mark a workspace todo done or reopen it by id or title.",
			`{"type":"object","properties":{"id":{"type":"string"},"title":{"type":"string"},"done":{"type":"boolean"}},"required":[]}`),
	}
}

func (c *Canvas) callListTodos(raw string) Result {
	var a struct {
		View string `json:"view"`
		List string `json:"list"`
	}
	if len(raw) > 4<<10 || (strings.TrimSpace(raw) != "" && json.Unmarshal([]byte(raw), &a) != nil) {
		return fail("Unreadable arguments for list_todos", "Error: arguments must be a JSON object")
	}
	view := strings.TrimSpace(a.View)
	if strings.TrimSpace(a.List) != "" {
		view = "list"
	} else if view == "" {
		view = "today"
	}
	resp, err := c.Todos.List(view, a.List)
	if err != nil {
		return fail("Listing todos failed", "Error: could not read todos")
	}
	if len(resp.Todos) == 0 {
		return Result{
			Text:    fmt.Sprintf("No todos in view %q (today=%d, upcoming=%d, all_open=%d, completed=%d).", view, resp.Counts.Today, resp.Counts.Upcoming, resp.Counts.All, resp.Counts.Completed),
			Summary: "Checked todos (0 found)",
		}
	}
	var b strings.Builder
	limit := min(len(resp.Todos), 40)
	for i := 0; i < limit; i++ {
		t := resp.Todos[i]
		mark := "[ ]"
		if t.Done {
			mark = "[x]"
		}
		fmt.Fprintf(&b, "%s %s | id=%s | due=%s | list=%s | source=%s\n",
			mark, t.Title, t.ID, t.DueDate, t.ListName, t.SourceLabel)
	}
	return Result{
		Text:    b.String(),
		Summary: fmt.Sprintf("Listed %d todos (%s)", len(resp.Todos), view),
	}
}

func (c *Canvas) callAddTodo(ctx context.Context, raw string) Result {
	var a struct {
		Title string `json:"title"`
		Due   string `json:"due"`
		List  string `json:"list"`
	}
	if len(raw) > 8<<10 || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for add_todo", "Error: arguments must be a JSON object")
	}
	isLocal := websearch.LocalScopeFromContext(ctx)
	in := todos.CreateInput{
		Raw:        a.Title,
		ListName:   a.List,
		SourceKind: todos.SourceAI,
	}
	if isLocal {
		in.Scope = todos.ScopeLocal
		if !c.Paired {
			in.ScopeOwner = c.Chat // a paired turn has no owning desktop chat session
		}
	}
	due := strings.TrimSpace(a.Due)
	if due != "" {
		if len(due) == 10 && due[4] == '-' && due[7] == '-' {
			in.DueDate = due
		} else {
			in.Raw = strings.TrimSpace(a.Title + " " + due)
		}
	}
	created, err := c.Todos.Create(in)
	if err != nil {
		return fail("Adding todo failed", "Error: invalid todo title or due date")
	}
	return Result{
		Text:           fmt.Sprintf("Added todo %s: %s (due=%s, list=%s)", created.ID, created.Title, created.DueDate, created.ListName),
		Summary:        fmt.Sprintf("Added todo %q", created.Title),
		ChangedDomains: []string{DomainTodo},
		Local:          isLocal,
	}
}

func (c *Canvas) callCompleteTodo(ctx context.Context, raw string) Result {
	if websearch.LocalScopeFromContext(ctx) {
		return fail(
			"Updating todo blocked in local-only conversation",
			"Error: cannot update shared workspace todos or note checkboxes from a local-only conversation.",
		)
	}
	var a struct {
		ID    string `json:"id"`
		Title string `json:"title"`
		Done  *bool  `json:"done"`
	}
	if len(raw) > 4<<10 || json.Unmarshal([]byte(raw), &a) != nil {
		return fail("Unreadable arguments for complete_todo", "Error: arguments must be a JSON object")
	}
	done := true
	if a.Done != nil {
		done = *a.Done
	}
	id := strings.TrimSpace(a.ID)
	if id == "" && strings.TrimSpace(a.Title) != "" {
		id = c.findTodoIDByTitle(a.Title, done)
	}
	if id == "" {
		return fail("Todo not found", "Error: specify a valid todo id or matching title from list_todos")
	}
	updated, err := c.Todos.Update(id, todos.UpdateInput{Done: &done})
	if err != nil {
		return fail("Updating todo failed", "Error: todo not found or could not be updated")
	}
	verb := "Completed"
	if !updated.Done {
		verb = "Reopened"
	}
	return Result{
		Text:           fmt.Sprintf("%s todo %s: %s", verb, updated.ID, updated.Title),
		Summary:        fmt.Sprintf("%s todo %q", verb, updated.Title),
		ChangedDomains: []string{DomainTodo},
	}
}

func (c *Canvas) findTodoIDByTitle(query string, wantDone bool) string {
	view := "all"
	if !wantDone {
		view = "completed"
	}
	resp, err := c.Todos.List(view, "")
	if err != nil {
		return ""
	}
	q := strings.ToLower(strings.TrimSpace(query))
	for _, t := range resp.Todos {
		if strings.EqualFold(t.Title, q) {
			return t.ID
		}
	}
	for _, t := range resp.Todos {
		if strings.Contains(strings.ToLower(t.Title), q) {
			return t.ID
		}
	}
	return ""
}
